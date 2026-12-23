"""Ports for ingestion and hybrid retrieval (PRD 7.2, FR-13 to FR-17).

Adapters implement these Protocols; the application and graph depend only on them.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any, Protocol

from supportpilot.domain.retrieval import (
    KbDocumentRecord,
    KbDocumentSummary,
    KeywordDocument,
    KeywordHit,
    NewDocumentVersion,
    RetrievalOutcome,
    StoredChunk,
    VectorHit,
    VectorRecord,
)


class Embedder(Protocol):
    """Local embedding model. Text batches are embedded by the ingest service."""

    model_name: str
    dimension: int

    async def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class VectorIndex(Protocol):
    """Dense vector index keyed by `kb_chunks.id`."""

    async def upsert(self, records: Sequence[VectorRecord]) -> None: ...

    async def query(
        self,
        embedding: Sequence[float],
        *,
        n: int,
        where: dict[str, Any] | None = None,
    ) -> list[VectorHit]: ...

    async def delete(self, chunk_ids: Sequence[uuid.UUID]) -> None: ...

    async def reset(self) -> None: ...

    async def count(self) -> int: ...


class KeywordIndex(Protocol):
    """In-process lexical index rebuilt from active chunks."""

    async def rebuild(self, documents: Sequence[KeywordDocument]) -> None: ...

    async def search(self, query: str, *, n: int) -> list[KeywordHit]: ...


class KbStore(Protocol):
    """PostgreSQL system of record for KB documents and chunk text."""

    async def get_active_document(self, source_path: str) -> KbDocumentRecord | None: ...

    async def latest_version(self, source_path: str) -> int: ...

    async def create_version(self, version: NewDocumentVersion) -> None: ...

    async def archive_document(self, document_id: uuid.UUID) -> list[uuid.UUID]: ...

    async def delete_version(self, document_id: uuid.UUID) -> list[uuid.UUID]: ...

    async def delete_by_source_path(self, source_path: str) -> list[uuid.UUID]: ...

    async def list_active_chunks(self) -> list[StoredChunk]: ...

    async def get_chunks(self, chunk_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, StoredChunk]: ...

    async def count_active_chunks(self) -> int: ...

    async def list_documents(
        self, *, status: str | None = None, limit: int = 100
    ) -> list[KbDocumentSummary]: ...

    async def get_document(self, document_id: uuid.UUID) -> KbDocumentSummary | None: ...


class Reranker(Protocol):
    """Cross-encoder or baseline scorer returning one score per candidate."""

    async def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class Retriever(Protocol):
    """Query-time hybrid retrieval used by the graph's retrieve node."""

    async def search(self, query: str, *, history: Sequence[str] = ()) -> RetrievalOutcome: ...
