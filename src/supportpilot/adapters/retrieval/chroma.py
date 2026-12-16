"""ChromaDB dense vector index (PRD 4.4).

Collection `kb_chunks_v1`: cosine distance, vector ID = `kb_chunks.id`, metadata
`document_id`, `doc_version`, `heading_path`, `ordinal`, `source_path`. Chunk text is
never stored here; it is fetched from PostgreSQL by ID.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import urllib.parse
import uuid
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from supportpilot.domain.retrieval import VectorHit, VectorRecord

COLLECTION_NAME = "kb_chunks_v1"
COLLECTION_METADATA = {"hnsw:space": "cosine"}
UPSERT_BATCH_SIZE = 100

_T = TypeVar("_T")


def _is_stale_collection(exc: Exception) -> bool:
    """True when Chroma rejected a handle that another process replaced."""
    cls = type(exc)
    return cls.__name__ == "NotFoundError" and cls.__module__.startswith("chromadb")


class ChromaVectorIndex:
    def __init__(self, url: str, *, collection_name: str = COLLECTION_NAME) -> None:
        parsed = urllib.parse.urlparse(url)
        self._host = parsed.hostname or "localhost"
        self._port = parsed.port or 8000
        self._collection_name = collection_name
        self._client: Any = None
        self._collection: Any = None
        self._lock = threading.Lock()

    def _get_collection(self) -> Any:
        with self._lock:
            if self._collection is None:
                import chromadb

                self._client = chromadb.HttpClient(host=self._host, port=self._port)
                self._collection = self._client.get_or_create_collection(
                    name=self._collection_name,
                    metadata=COLLECTION_METADATA,
                )
            return self._collection

    def _with_collection(self, operation: Callable[[Any], _T]) -> _T:
        """Run `operation`, refreshing the handle if reindex replaced the collection.

        `make reindex` drops and recreates the Chroma collection from another process.
        A long-running API can still hold the old collection ID, so a stale-handle 404
        must trigger one refresh instead of degrading dense retrieval until restart.
        """
        try:
            return operation(self._get_collection())
        except Exception as exc:
            if not _is_stale_collection(exc):
                raise
            with self._lock:
                self._collection = None
            return operation(self._get_collection())

    def _upsert_sync(self, records: Sequence[VectorRecord]) -> None:
        def work(collection: Any) -> None:
            for start in range(0, len(records), UPSERT_BATCH_SIZE):
                batch = records[start : start + UPSERT_BATCH_SIZE]
                if not batch:
                    continue
                collection.upsert(
                    ids=[str(record.chunk_id) for record in batch],
                    embeddings=[list(record.embedding) for record in batch],
                    metadatas=[
                        {
                            "document_id": str(record.document_id),
                            "doc_version": record.doc_version,
                            "heading_path": record.heading_path,
                            "ordinal": record.ordinal,
                            "source_path": record.source_path,
                        }
                        for record in batch
                    ],
                )

        self._with_collection(work)

    def _query_sync(
        self,
        embedding: Sequence[float],
        n: int,
        where: dict[str, Any] | None,
    ) -> list[VectorHit]:
        def work(collection: Any) -> list[VectorHit]:
            count = int(collection.count())
            if count <= 0 or n <= 0:
                return []
            result = collection.query(
                query_embeddings=[list(embedding)],
                n_results=min(n, count),
                where=where,
                include=["metadatas", "distances"],
            )
            ids = (result.get("ids") or [[]])[0]
            distances = (result.get("distances") or [[]])[0]
            hits: list[VectorHit] = []
            for raw_id, distance in zip(ids, distances, strict=False):
                hits.append(
                    VectorHit(
                        chunk_id=uuid.UUID(str(raw_id)),
                        score=1.0 - float(distance),
                    )
                )
            return hits

        return self._with_collection(work)

    def _delete_sync(self, chunk_ids: Sequence[uuid.UUID]) -> None:
        def work(collection: Any) -> None:
            ids = [str(chunk_id) for chunk_id in chunk_ids]
            for start in range(0, len(ids), UPSERT_BATCH_SIZE):
                batch = ids[start : start + UPSERT_BATCH_SIZE]
                if batch:
                    collection.delete(ids=batch)

        self._with_collection(work)

    def _reset_sync(self) -> None:
        with self._lock:
            if self._client is None:
                import chromadb

                self._client = chromadb.HttpClient(host=self._host, port=self._port)
            with contextlib.suppress(Exception):
                self._client.delete_collection(name=self._collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata=COLLECTION_METADATA,
            )

    async def upsert(self, records: Sequence[VectorRecord]) -> None:
        if not records:
            return
        await asyncio.to_thread(self._upsert_sync, list(records))

    async def query(
        self,
        embedding: Sequence[float],
        *,
        n: int,
        where: dict[str, Any] | None = None,
    ) -> list[VectorHit]:
        return await asyncio.to_thread(self._query_sync, list(embedding), n, where)

    async def delete(self, chunk_ids: Sequence[uuid.UUID]) -> None:
        if not chunk_ids:
            return
        await asyncio.to_thread(self._delete_sync, list(chunk_ids))

    async def reset(self) -> None:
        await asyncio.to_thread(self._reset_sync)

    async def count(self) -> int:
        def _count() -> int:
            return self._with_collection(lambda collection: int(collection.count()))

        return await asyncio.to_thread(_count)
