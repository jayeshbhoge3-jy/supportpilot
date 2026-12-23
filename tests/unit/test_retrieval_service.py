"""Hybrid retrieval pipeline tests with in-memory fakes (PRD 5.4, Phase 5)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest

from supportpilot.adapters.retrieval import InMemoryKeywordIndex
from supportpilot.app.retrieval.service import HybridRetrievalService
from supportpilot.config import Settings
from supportpilot.domain.retrieval import (
    KeywordDocument,
    KeywordHit,
    StoredChunk,
    VectorHit,
    VectorRecord,
)

CHUNK_A = uuid.UUID(int=1)
CHUNK_B = uuid.UUID(int=2)
CHUNK_C = uuid.UUID(int=3)


def stored(
    chunk_id: uuid.UUID,
    *,
    title: str = "Returns",
    heading: str = "Returns > Window",
    text: str = "Returns are accepted within 30 days of delivery.",
    source_path: str | None = None,
    ordinal: int = 0,
) -> StoredChunk:
    return StoredChunk(
        id=chunk_id,
        document_id=uuid.UUID(int=1000),
        document_title=title,
        source_path=source_path or f"kb/{title.lower()}.md",
        doc_version=1,
        ordinal=ordinal,
        heading_path=heading,
        text=text,
        token_count=len(text.split()),
        embedding_model="fake-embed",
    )


@dataclass
class FakeEmbedder:
    model_name: str = "fake-embed"
    error: Exception | None = None
    queries: list[str] = field(default_factory=list)

    async def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.1] * 4 for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        if self.error is not None:
            raise self.error
        return [0.2] * 4


@dataclass
class FakeVectorIndex:
    hits: list[VectorHit] = field(default_factory=list)
    error: Exception | None = None
    queries: list[tuple[list[float], int]] = field(default_factory=list)

    async def upsert(self, records: Sequence[VectorRecord]) -> None:
        return None

    async def query(
        self,
        embedding: Sequence[float],
        *,
        n: int,
        where: dict[str, object] | None = None,
    ) -> list[VectorHit]:
        del where
        self.queries.append((list(embedding), n))
        if self.error is not None:
            raise self.error
        return self.hits[:n]

    async def delete(self, chunk_ids: Sequence[uuid.UUID]) -> None:
        return None

    async def reset(self) -> None:
        return None

    async def count(self) -> int:
        return len(self.hits)


@dataclass
class FakeKeywordIndex:
    hits: list[KeywordHit] = field(default_factory=list)
    error: Exception | None = None
    queries: list[tuple[str, int]] = field(default_factory=list)

    async def rebuild(self, documents: Sequence[KeywordDocument]) -> None:
        return None

    async def search(self, query: str, *, n: int) -> list[KeywordHit]:
        self.queries.append((query, n))
        if self.error is not None:
            raise self.error
        return self.hits[:n]


@dataclass
class FakeKbStore:
    chunks: dict[uuid.UUID, StoredChunk] = field(default_factory=dict)
    missing: set[uuid.UUID] = field(default_factory=set)

    async def get_active_document(self, source_path: str) -> None:
        del source_path
        return None

    async def latest_version(self, source_path: str) -> int:
        del source_path
        return 0

    async def create_version(self, version: object) -> None:
        del version

    async def archive_document(self, document_id: uuid.UUID) -> list[uuid.UUID]:
        del document_id
        return []

    async def delete_version(self, document_id: uuid.UUID) -> list[uuid.UUID]:
        del document_id
        return []

    async def delete_by_source_path(self, source_path: str) -> list[uuid.UUID]:
        del source_path
        return []

    async def list_active_chunks(self) -> list[StoredChunk]:
        return list(self.chunks.values())

    async def get_chunks(self, chunk_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, StoredChunk]:
        return {
            chunk_id: self.chunks[chunk_id]
            for chunk_id in chunk_ids
            if chunk_id in self.chunks and chunk_id not in self.missing
        }

    async def count_active_chunks(self) -> int:
        return len(self.chunks)


@dataclass
class FakeReranker:
    scores: list[float] = field(default_factory=list)
    error: Exception | None = None
    calls: list[tuple[str, list[str]]] = field(default_factory=list)

    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        if self.error is not None:
            raise self.error
        return self.scores


def make_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "env": "ci",
        "dense_n": 20,
        "bm25_n": 20,
        "rerank_n": 20,
        "final_k": 4,
        "t_ground": 0.5,
        "t_rrf_k": 60,
        "rerank_enabled": True,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def make_service(
    *,
    settings: Settings | None = None,
    embedder: FakeEmbedder | None = None,
    vectors: FakeVectorIndex | None = None,
    keyword: FakeKeywordIndex | None = None,
    store: FakeKbStore | None = None,
    reranker: FakeReranker | None = None,
) -> HybridRetrievalService:
    return HybridRetrievalService(
        settings or make_settings(),
        embedder or FakeEmbedder(),
        vectors or FakeVectorIndex(),
        keyword or FakeKeywordIndex(),
        store or FakeKbStore(),
        reranker=reranker,
    )


@pytest.mark.req("FR-15")
async def test_dense_and_keyword_search_run_in_parallel() -> None:
    dense_entered = asyncio.Event()
    keyword_entered = asyncio.Event()

    class CoordinatedVector(FakeVectorIndex):
        async def query(
            self,
            embedding: Sequence[float],
            *,
            n: int,
            where: dict[str, object] | None = None,
        ) -> list[VectorHit]:
            del embedding, n, where
            dense_entered.set()
            await asyncio.wait_for(keyword_entered.wait(), timeout=1.0)
            return [VectorHit(chunk_id=CHUNK_A, score=0.8)]

    class CoordinatedKeyword(FakeKeywordIndex):
        async def search(self, query: str, *, n: int) -> list[KeywordHit]:
            del query, n
            keyword_entered.set()
            await asyncio.wait_for(dense_entered.wait(), timeout=1.0)
            return [KeywordHit(chunk_id=CHUNK_A, score=3.0)]

    service = make_service(
        vectors=CoordinatedVector(),
        keyword=CoordinatedKeyword(),
        store=FakeKbStore(chunks={CHUNK_A: stored(CHUNK_A)}),
    )

    outcome = await asyncio.wait_for(service.search("return window"), timeout=3.0)

    assert dense_entered.is_set() and keyword_entered.is_set()
    assert outcome.degraded is False
    assert outcome.dense_count == 1
    assert outcome.keyword_count == 1
    assert outcome.hits[0].chunk_id == CHUNK_A


async def test_rrf_orders_candidates_and_final_k_truncates() -> None:
    dense = [
        VectorHit(chunk_id=CHUNK_A, score=0.7),
        VectorHit(chunk_id=CHUNK_B, score=0.7),
        VectorHit(chunk_id=CHUNK_C, score=0.7),
    ]
    keyword = [
        KeywordHit(chunk_id=CHUNK_C, score=5.0),
        KeywordHit(chunk_id=CHUNK_A, score=4.0),
    ]
    text = "return policy"
    store = FakeKbStore(
        chunks={
            chunk_id: stored(chunk_id, text=text, heading="Returns")
            for chunk_id in (CHUNK_A, CHUNK_B, CHUNK_C)
        }
    )
    service = make_service(
        settings=make_settings(final_k=2, t_ground=0.0),
        vectors=FakeVectorIndex(hits=dense),
        keyword=FakeKeywordIndex(hits=keyword),
        store=store,
    )

    outcome = await service.search("return policy")

    # A: dense rank 1 + keyword rank 2; C: dense rank 3 + keyword rank 1; B: dense rank 2.
    expected_a = 1 / 61 + 1 / 62
    expected_c = 1 / 63 + 1 / 61
    expected_b = 1 / 62
    assert [hit.chunk_id for hit in outcome.hits] == [CHUNK_A, CHUNK_C]
    assert outcome.hits[0].fused_score == pytest.approx(expected_a)
    assert outcome.hits[1].fused_score == pytest.approx(expected_c)
    assert expected_a > expected_c > expected_b
    assert outcome.candidate_count == 3


async def test_threshold_rejects_low_relevance_as_not_found() -> None:
    store = FakeKbStore(
        chunks={CHUNK_A: stored(CHUNK_A, text="Shipping takes three days.", heading="Shipping")}
    )
    service = make_service(
        settings=make_settings(t_ground=0.95),
        vectors=FakeVectorIndex(hits=[VectorHit(chunk_id=CHUNK_A, score=0.6)]),
        keyword=FakeKeywordIndex(),
        store=store,
    )

    outcome = await service.search("zebra")

    assert outcome.not_found is True
    assert outcome.hits == ()
    assert 0.0 < outcome.best_score < 0.95
    assert outcome.candidate_count == 1


async def test_empty_candidates_are_not_found() -> None:
    service = make_service()
    outcome = await service.search("anything")
    assert outcome.not_found is True
    assert outcome.hits == ()
    assert outcome.best_score == 0.0
    assert outcome.candidate_count == 0


async def test_dense_failure_degrades_to_bm25_only() -> None:
    text = "Policy POL-RET-30 allows returns within 30 days."
    store = FakeKbStore(chunks={CHUNK_A: stored(CHUNK_A, text=text)})
    service = make_service(
        embedder=FakeEmbedder(error=RuntimeError("embedder offline")),
        vectors=FakeVectorIndex(hits=[VectorHit(chunk_id=CHUNK_B, score=0.9)]),
        keyword=FakeKeywordIndex(hits=[KeywordHit(chunk_id=CHUNK_A, score=4.0)]),
        store=store,
    )

    outcome = await service.search("POL-RET-30")

    assert outcome.degraded is True
    assert outcome.dense_count == 0
    assert outcome.keyword_count == 1
    assert outcome.not_found is False
    assert [hit.chunk_id for hit in outcome.hits] == [CHUNK_A]
    assert outcome.hits[0].dense_score is None
    assert outcome.hits[0].keyword_score == 4.0
    assert outcome.hits[0].score == 1.0


async def test_both_retrievers_failing_is_not_found_and_degraded() -> None:
    service = make_service(
        embedder=FakeEmbedder(error=RuntimeError("no model")),
        vectors=FakeVectorIndex(),
        keyword=FakeKeywordIndex(error=RuntimeError("no index")),
    )

    outcome = await service.search("return window")

    assert outcome.degraded is True
    assert outcome.not_found is True
    assert outcome.hits == ()
    assert outcome.dense_count == 0
    assert outcome.keyword_count == 0


async def test_bm25_exact_policy_code_ranks_matching_chunk_first() -> None:
    keyword = InMemoryKeywordIndex()
    documents = [
        KeywordDocument(chunk_id=CHUNK_A, text="Returns policy code POL-RET-30"),
        KeywordDocument(chunk_id=CHUNK_B, text="Shipping policy code POL-SHIP-05"),
        KeywordDocument(chunk_id=CHUNK_C, text="Returns are accepted within 30 days"),
    ]
    await keyword.rebuild(documents)

    hits = await keyword.search("POL-RET-30", n=3)

    assert hits[0].chunk_id == CHUNK_A
    assert hits[0].score > 0
    assert all(hit.score < hits[0].score for hit in hits[1:])

    store = FakeKbStore(
        chunks={
            CHUNK_A: stored(CHUNK_A, text="Returns policy code POL-RET-30"),
            CHUNK_B: stored(CHUNK_B, text="Shipping policy code POL-SHIP-05", title="Shipping"),
        }
    )
    service = HybridRetrievalService(
        make_settings(),
        FakeEmbedder(),
        FakeVectorIndex(hits=[]),
        keyword,
        store,
    )
    outcome = await service.search("POL-RET-30")
    assert outcome.not_found is False
    assert outcome.hits[0].chunk_id == CHUNK_A
    assert outcome.hits[0].keyword_score is not None
    assert all(hit.score < outcome.hits[0].score for hit in outcome.hits[1:])


async def test_dense_hit_can_answer_without_lexical_overlap() -> None:
    text = "Refunds are issued to the original payment method after a return is approved."
    store = FakeKbStore(chunks={CHUNK_C: stored(CHUNK_C, text=text, title="Refunds")})
    embedder = FakeEmbedder()
    service = make_service(
        embedder=embedder,
        vectors=FakeVectorIndex(hits=[VectorHit(chunk_id=CHUNK_C, score=0.85)]),
        keyword=FakeKeywordIndex(hits=[]),
        store=store,
    )

    outcome = await service.search("How do I get my money back?")

    assert outcome.degraded is False
    assert outcome.keyword_count == 0
    assert outcome.not_found is False
    assert [hit.chunk_id for hit in outcome.hits] == [CHUNK_C]
    assert outcome.hits[0].dense_score == 0.85
    assert outcome.hits[0].keyword_score is None
    assert "money" in embedder.queries[-1]


async def test_reranker_reorders_and_threshold_uses_rerank_score() -> None:
    store = FakeKbStore(
        chunks={
            CHUNK_A: stored(CHUNK_A, text="return policy alpha"),
            CHUNK_B: stored(CHUNK_B, text="return policy beta"),
            CHUNK_C: stored(CHUNK_C, text="return policy gamma"),
        }
    )
    reranker = FakeReranker(scores=[0.9, 0.8, 0.1])
    service = make_service(
        settings=make_settings(rerank_enabled=True, t_ground=0.5, final_k=3),
        vectors=FakeVectorIndex(
            hits=[
                VectorHit(chunk_id=CHUNK_A, score=0.7),
                VectorHit(chunk_id=CHUNK_B, score=0.7),
                VectorHit(chunk_id=CHUNK_C, score=0.7),
            ]
        ),
        keyword=FakeKeywordIndex(),
        store=store,
        reranker=reranker,
    )

    outcome = await service.search("return policy")

    assert len(reranker.calls) == 1
    assert reranker.calls[0][0] == "return policy"
    assert [hit.chunk_id for hit in outcome.hits] == [CHUNK_A, CHUNK_B, CHUNK_C]
    assert [hit.score for hit in outcome.hits] == [0.9, 0.8, 0.1]
    assert outcome.hits[0].keyword_score is None
    assert outcome.degraded is False

    assert outcome.reranked is True
    assert outcome.ground_threshold == -6.5
    assert outcome.hits[0].score == 0.9

    reranker.scores = [-8.0, -9.0, -10.0]
    low = await service.search("return policy")
    assert low.not_found is True
    assert low.best_score == -8.0
    assert low.hits == ()


async def test_reranker_can_be_disabled_and_failure_degrades() -> None:
    store = FakeKbStore(chunks={CHUNK_A: stored(CHUNK_A)})
    reranker = FakeReranker(scores=[0.99])
    disabled = make_service(
        settings=make_settings(rerank_enabled=False),
        vectors=FakeVectorIndex(hits=[VectorHit(chunk_id=CHUNK_A, score=0.8)]),
        store=store,
        reranker=reranker,
    )
    outcome = await disabled.search("return window")
    assert reranker.calls == []
    assert outcome.degraded is False
    assert len(outcome.hits) == 1

    failing = FakeReranker(error=RuntimeError("model missing"))
    service = make_service(
        settings=make_settings(rerank_enabled=True),
        vectors=FakeVectorIndex(hits=[VectorHit(chunk_id=CHUNK_A, score=0.8)]),
        store=store,
        reranker=failing,
    )
    degraded = await service.search("return window")
    assert len(failing.calls) == 1
    assert degraded.degraded is True
    assert not degraded.not_found
    assert len(degraded.hits) == 1


async def test_missing_stored_chunk_is_skipped() -> None:
    store = FakeKbStore(chunks={CHUNK_A: stored(CHUNK_A)}, missing={CHUNK_A})
    service = make_service(
        vectors=FakeVectorIndex(hits=[VectorHit(chunk_id=CHUNK_A, score=0.9)]),
        store=store,
    )
    outcome = await service.search("return window")
    assert outcome.candidate_count == 0
    assert outcome.not_found is True
    assert outcome.dense_count == 1


async def test_follow_up_question_is_rewritten_with_history() -> None:
    embedder = FakeEmbedder()
    keyword = FakeKeywordIndex(hits=[KeywordHit(chunk_id=CHUNK_A, score=2.0)])
    store = FakeKbStore(chunks={CHUNK_A: stored(CHUNK_A)})
    service = make_service(
        embedder=embedder,
        keyword=keyword,
        store=store,
        vectors=FakeVectorIndex(hits=[VectorHit(chunk_id=CHUNK_A, score=0.8)]),
    )

    outcome = await service.search(
        "Can I return it?",
        history=["What is your return window?"],
    )

    expected_query = "What is your return window? Can I return it?"
    assert outcome.rewritten is True
    assert outcome.rewrite_skipped is False
    assert outcome.used_query == expected_query
    assert outcome.query == "Can I return it?"
    assert embedder.queries == [expected_query]
    assert keyword.queries == [(expected_query, 20)]

    plain = await service.search("How much is shipping?", history=["What is your return window?"])
    assert plain.rewritten is False
    assert plain.rewrite_skipped is True
    assert plain.used_query == "How much is shipping?"
