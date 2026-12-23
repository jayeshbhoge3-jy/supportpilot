"""Hybrid retrieval pipeline (PRD 5.4, listing 5.4).

Query -> optional rewrite -> dense top 20 and BM25 top 20 in parallel (`asyncio.gather`)
-> Reciprocal Rank Fusion -> optional reranker -> final 4 chunks -> grounding threshold
`T_ground`. If ChromaDB or the embedder is unavailable the pipeline degrades to BM25
only and flags the outcome instead of failing the turn.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from supportpilot.app.retrieval.fusion import rrf_fuse
from supportpilot.app.retrieval.rewrite import rewrite_query
from supportpilot.app.retrieval.scoring import baseline_score
from supportpilot.config import Settings
from supportpilot.domain.retrieval import (
    KeywordHit,
    RetrievalOutcome,
    RetrievedChunk,
    StoredChunk,
    VectorHit,
)
from supportpilot.logging import get_logger
from supportpilot.ports.cache import CacheBackend
from supportpilot.ports.retrieval import (
    Embedder,
    KbStore,
    KeywordIndex,
    Reranker,
    VectorIndex,
)

log = get_logger(__name__)


@dataclass(frozen=True)
class _Candidate:
    chunk: StoredChunk
    fused_score: float
    fused_rank: int
    dense_score: float | None
    keyword_score: float | None
    effective_score: float


class HybridRetrievalService:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        vector_index: VectorIndex,
        keyword_index: KeywordIndex,
        kb_store: KbStore,
        *,
        reranker: Reranker | None = None,
        cache: CacheBackend | None = None,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._vectors = vector_index
        self._keyword = keyword_index
        self._store = kb_store
        self._reranker = reranker
        self._cache = cache

    async def _dense_search(self, query: str) -> tuple[list[VectorHit], bool]:
        try:
            normalized = " ".join(query.lower().split())
            emb_key = hashlib.sha256(
                f"{self._settings.embed_model}|{normalized}".encode()
            ).hexdigest()[:32]
            embedding: list[float] | None = None
            if self._cache is not None and self._settings.cache_ttl_faq_s > 0:
                embedding = await self._cache.get_embedding(emb_key)
            if embedding is None:
                embedding = await self._embedder.embed_query(query)
                if self._cache is not None and self._settings.cache_ttl_faq_s > 0:
                    await self._cache.set_embedding(
                        emb_key,
                        embedding,
                        ttl_s=self._settings.cache_ttl_faq_s,
                    )
            hits = await self._vectors.query(
                embedding,
                n=self._settings.dense_n,
            )
            return hits, False
        except Exception as exc:
            log.warning("dense_retrieval_degraded", error=type(exc).__name__)
            return [], True

    async def _keyword_search(self, query: str) -> list[KeywordHit]:
        try:
            return await self._keyword.search(query, n=self._settings.bm25_n)
        except Exception as exc:
            log.warning("keyword_retrieval_failed", error=type(exc).__name__)
            return []

    async def _rerank_scores(self, query: str, chunks: list[StoredChunk]) -> list[float] | None:
        reranker = self._reranker
        if reranker is None or not self._settings.rerank_enabled:
            return None
        try:
            scores = await reranker.score(
                query,
                [f"{chunk.document_title}\n{chunk.heading_path}\n{chunk.text}" for chunk in chunks],
            )
            if len(scores) != len(chunks):
                raise ValueError("reranker returned the wrong number of scores")
            return [float(score) for score in scores]
        except Exception as exc:
            log.warning("rerank_failed", error=type(exc).__name__)
            return None

    async def search(
        self,
        query: str,
        *,
        history: Sequence[str] = (),
    ) -> RetrievalOutcome:
        used_query, rewritten = rewrite_query(query, history)
        (dense_hits, dense_degraded), keyword_hits = await asyncio.gather(
            self._dense_search(used_query),
            self._keyword_search(used_query),
        )

        dense_scores = {hit.chunk_id: hit.score for hit in dense_hits}
        keyword_scores = {hit.chunk_id: hit.score for hit in keyword_hits}
        fused = rrf_fuse(
            [
                [hit.chunk_id for hit in dense_hits],
                [hit.chunk_id for hit in keyword_hits],
            ],
            k=self._settings.t_rrf_k,
            limit=self._settings.rerank_n,
        )
        chunk_ids = [uuid.UUID(str(item.item)) for item in fused]
        stored = await self._store.get_chunks(chunk_ids)

        candidates: list[StoredChunk] = []
        fused_scores: dict[uuid.UUID, float] = {}
        fused_ranks: dict[uuid.UUID, int] = {}
        for rank, item in enumerate(fused, start=1):
            chunk_id = uuid.UUID(str(item.item))
            chunk = stored.get(chunk_id)
            if chunk is None:
                continue
            candidates.append(chunk)
            fused_scores[chunk_id] = item.score
            fused_ranks[chunk_id] = rank

        rerank_started = time.perf_counter()
        rerank_scores = await self._rerank_scores(used_query, candidates)
        rerank_ms = (
            int((time.perf_counter() - rerank_started) * 1000)
            if rerank_scores is not None
            else None
        )
        degraded = dense_degraded
        if rerank_scores is None and self._reranker is not None and self._settings.rerank_enabled:
            # The reranker was requested but failed; the baseline scorer keeps the
            # pipeline available and the degradation is visible in traces.
            degraded = True

        dense_available = bool(dense_hits) and not dense_degraded
        baseline_scores = [
            baseline_score(
                used_query,
                f"{chunk.document_title}\n{chunk.heading_path}\n{chunk.text}",
                dense_scores.get(chunk.id, 0.0) if dense_available else None,
            )
            for chunk in candidates
        ]
        effective_scores = rerank_scores if rerank_scores is not None else baseline_scores

        ranked: list[_Candidate] = []
        for index, chunk in enumerate(candidates):
            ranked.append(
                _Candidate(
                    chunk=chunk,
                    fused_score=fused_scores[chunk.id],
                    fused_rank=fused_ranks[chunk.id],
                    dense_score=dense_scores.get(chunk.id),
                    keyword_score=keyword_scores.get(chunk.id),
                    effective_score=round(float(effective_scores[index]), 6),
                )
            )
        ranked.sort(key=lambda item: (-item.effective_score, item.fused_rank, str(item.chunk.id)))
        best_score = ranked[0].effective_score if ranked else 0.0
        ground_threshold = (
            self._settings.t_ground_rerank if rerank_scores is not None else self._settings.t_ground
        )
        not_found = not ranked or best_score < ground_threshold

        hits: tuple[RetrievedChunk, ...] = ()
        if not not_found:
            selected = ranked[: max(0, self._settings.final_k)]
            hits = tuple(
                RetrievedChunk(
                    chunk_id=item.chunk.id,
                    document_id=item.chunk.document_id,
                    title=item.chunk.document_title,
                    heading_path=item.chunk.heading_path,
                    source_path=item.chunk.source_path,
                    ordinal=item.chunk.ordinal,
                    text=item.chunk.text,
                    score=item.effective_score,
                    fused_score=item.fused_score,
                    dense_score=item.dense_score,
                    keyword_score=item.keyword_score,
                    doc_version=item.chunk.doc_version,
                )
                for item in selected
            )

        return RetrievalOutcome(
            query=query,
            used_query=used_query,
            rewritten=rewritten,
            hits=hits,
            best_score=best_score,
            not_found=not_found,
            degraded=degraded,
            dense_count=len(dense_hits),
            keyword_count=len(keyword_hits),
            candidate_count=len(candidates),
            rewrite_skipped=not rewritten,
            reranked=rerank_scores is not None,
            rerank_ms=rerank_ms,
            ground_threshold=ground_threshold,
        )
