"""In-process BM25 keyword index rebuilt from active chunks (PRD 5.4).

Uses BM25+ so scores stay non-negative on small corpora (Okapi's IDF can go negative
when a term appears in most documents, which breaks small demo/test indexes).
"""

from __future__ import annotations

import asyncio
import re
import threading
import uuid
from collections.abc import Sequence
from typing import Any

from supportpilot.domain.retrieval import KeywordDocument, KeywordHit

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class InMemoryKeywordIndex:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ids: tuple[str, ...] = ()
        self._model: Any = None

    def _rebuild_sync(self, documents: Sequence[KeywordDocument]) -> None:
        from rank_bm25 import BM25Plus  # type: ignore[import-untyped]

        corpus: list[list[str]] = []
        ids: list[str] = []
        for document in documents:
            tokens = tokenize(document.text)
            if not tokens:
                continue
            ids.append(str(document.chunk_id))
            corpus.append(tokens)
        model = BM25Plus(corpus) if corpus else None
        with self._lock:
            self._ids = tuple(ids)
            self._model = model

    def _search_sync(self, query: str, n: int) -> list[KeywordHit]:
        if n <= 0:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        with self._lock:
            model = self._model
            ids = self._ids
        if model is None or not ids:
            return []
        scores = model.get_scores(tokens)
        hits: list[tuple[str, float]] = []
        for raw_id, raw_score in zip(ids, scores, strict=False):
            score = float(raw_score)
            if score <= 0.0:
                continue
            hits.append((raw_id, score))
        hits.sort(key=lambda item: (-item[1], item[0]))
        return [KeywordHit(chunk_id=_as_uuid(raw_id), score=score) for raw_id, score in hits[:n]]

    async def rebuild(self, documents: Sequence[KeywordDocument]) -> None:
        await asyncio.to_thread(self._rebuild_sync, list(documents))

    async def search(self, query: str, *, n: int) -> list[KeywordHit]:
        return await asyncio.to_thread(self._search_sync, query, n)


def _as_uuid(value: str) -> uuid.UUID:
    return uuid.UUID(value)
