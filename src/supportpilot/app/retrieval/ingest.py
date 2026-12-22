"""Document ingestion, versioning, deletion and reindexing (PRD 5.4, FR-13, FR-17).

Ordering on update is deliberate: insert the new version and its vectors first, then
archive the previous version and delete its vectors, so searchers never observe a gap.
Unchanged files (same `content_hash`) add zero chunks. Deletion removes rows from
PostgreSQL and vectors from ChromaDB; BM25 is refreshed via the Redis `kb_changed`
signal.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from supportpilot.app.guardrails.injection import screen_injection
from supportpilot.app.retrieval.parsing import (
    SUPPORTED_SUFFIXES,
    IngestRejected,
    load_document,
    parse_chunks,
)
from supportpilot.config import Settings
from supportpilot.domain.retrieval import (
    KeywordDocument,
    NewChunk,
    NewDocumentVersion,
    StoredChunk,
    VectorRecord,
)
from supportpilot.logging import get_logger
from supportpilot.ports.kb import KbChangeNotifier
from supportpilot.ports.retrieval import Embedder, KbStore, VectorIndex

log = get_logger(__name__)

EMBED_BATCH_SIZE = 32


@dataclass(frozen=True)
class IngestResult:
    source_path: str
    action: str  # created | updated | skipped | deleted | rejected
    version: int | None = None
    chunks: int = 0
    reason: str | None = None
    document_id: uuid.UUID | None = None


def ingest_screen_reason(text: str) -> str | None:
    """Return a rejection reason when KB content scores high-risk (T-02, T-05)."""
    verdict = screen_injection(text)
    return "prompt_injection" if verdict.risk == "high" else None


@dataclass(frozen=True)
class ReindexResult:
    chunks: int
    batches: int
    documents: int


async def embed_in_batches(
    embedder: Embedder,
    texts: Sequence[str],
    *,
    batch_size: int = EMBED_BATCH_SIZE,
) -> list[list[float]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        if not batch:
            continue
        embedded = await embedder.embed_passages(batch)
        if len(embedded) != len(batch):
            raise ValueError("embedder returned the wrong number of vectors")
        vectors.extend(embedded)
    return vectors


def keyword_documents(chunks: Sequence[StoredChunk]) -> list[KeywordDocument]:
    return [
        KeywordDocument(
            chunk_id=chunk.id,
            text=f"{chunk.document_title}\n{chunk.heading_path}\n{chunk.text}",
        )
        for chunk in chunks
    ]


class IngestService:
    def __init__(
        self,
        settings: Settings,
        kb_store: KbStore,
        embedder: Embedder,
        vector_index: VectorIndex,
        *,
        notifier: KbChangeNotifier | None = None,
    ) -> None:
        self._settings = settings
        self._store = kb_store
        self._embedder = embedder
        self._vectors = vector_index
        self._notifier = notifier

    async def _notify(self) -> None:
        if self._notifier is None:
            return
        try:
            await self._notifier.notify()
        except Exception as exc:
            log.warning("kb_notify_failed", error=type(exc).__name__)

    async def ingest_path(self, path: Path, *, source_path: str) -> IngestResult:
        try:
            document = load_document(
                path,
                source_path=source_path,
                max_bytes=self._settings.max_upload_bytes,
            )
        except IngestRejected as exc:
            return IngestResult(source_path=source_path, action="rejected", reason=exc.reason)

        # L3 screen at ingest time: poisoned KB documents are rejected before they
        # can be embedded, stored or retrieved into a prompt (PRD 10.2 T-02, T-05).
        if (screen_reason := ingest_screen_reason(document.text)) is not None:
            log.warning(
                "ingest_rejected",
                source_path=source_path,
                reason=screen_reason,
            )
            return IngestResult(
                source_path=source_path,
                action="rejected",
                reason=screen_reason,
            )

        content_hash = hashlib.sha256(document.text.encode("utf-8")).hexdigest()
        existing = await self._store.get_active_document(source_path)
        if existing is not None and existing.content_hash == content_hash:
            return IngestResult(
                source_path=source_path,
                action="skipped",
                version=existing.version,
                chunks=0,
                reason="unchanged",
                document_id=existing.id,
            )

        parsed = parse_chunks(document)
        if not parsed.chunks:
            return IngestResult(
                source_path=source_path,
                action="rejected",
                reason="empty_document",
            )

        vectors = await embed_in_batches(
            self._embedder,
            [chunk.text for chunk in parsed.chunks],
        )
        version_number = await self._store.latest_version(source_path) + 1
        document_id = uuid.uuid4()
        chunk_ids = [uuid.uuid4() for _ in parsed.chunks]
        new_chunks = tuple(
            NewChunk(
                id=chunk_ids[index],
                ordinal=chunk.ordinal,
                heading_path=chunk.heading_path,
                text=chunk.text,
                token_count=chunk.token_count,
                embedding_model=self._embedder.model_name,
            )
            for index, chunk in enumerate(parsed.chunks)
        )
        version = NewDocumentVersion(
            id=document_id,
            source_path=source_path,
            title=parsed.title,
            version=version_number,
            content_hash=content_hash,
            chunks=new_chunks,
        )
        records = [
            VectorRecord(
                chunk_id=chunk_ids[index],
                embedding=tuple(vectors[index]),
                document_id=document_id,
                doc_version=version_number,
                heading_path=chunk.heading_path,
                ordinal=chunk.ordinal,
                source_path=source_path,
            )
            for index, chunk in enumerate(parsed.chunks)
        ]

        await self._store.create_version(version)
        try:
            await self._vectors.upsert(records)
        except Exception:
            await self._store.delete_version(document_id)
            raise

        if existing is not None:
            old_chunk_ids = await self._store.archive_document(existing.id)
            if old_chunk_ids:
                await self._vectors.delete(old_chunk_ids)

        await self._notify()
        return IngestResult(
            source_path=source_path,
            action="updated" if existing is not None else "created",
            version=version_number,
            chunks=len(new_chunks),
            document_id=document_id,
        )

    async def ingest_directory(
        self,
        directory: Path,
        *,
        prefix: str | None = None,
        skip_private: bool = True,
    ) -> list[IngestResult]:
        root = directory.resolve()
        if not root.exists():
            return []
        results: list[IngestResult] = []
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            if skip_private and any(part.startswith(("_", ".")) for part in relative.parts):
                continue
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            relative_posix = relative.as_posix()
            source_path = f"{prefix.strip('/')}/{relative_posix}" if prefix else relative_posix
            results.append(await self.ingest_path(path, source_path=source_path))
        return results

    async def delete_source(self, source_path: str) -> IngestResult:
        chunk_ids = await self._store.delete_by_source_path(source_path)
        if chunk_ids:
            await self._vectors.delete(chunk_ids)
            await self._notify()
        return IngestResult(
            source_path=source_path,
            action="deleted" if chunk_ids else "skipped",
            chunks=len(chunk_ids),
            reason=None if chunk_ids else "not_found",
        )

    async def reindex_all(self) -> ReindexResult:
        """Drop and recreate ChromaDB from active PostgreSQL chunks (PRD 4.4)."""
        await self._vectors.reset()
        chunks = await self._store.list_active_chunks()
        if not chunks:
            await self._notify()
            return ReindexResult(chunks=0, batches=0, documents=0)
        vectors = await embed_in_batches(
            self._embedder,
            [chunk.text for chunk in chunks],
        )
        records = [
            VectorRecord(
                chunk_id=chunk.id,
                embedding=tuple(vectors[index]),
                document_id=chunk.document_id,
                doc_version=chunk.doc_version,
                heading_path=chunk.heading_path,
                ordinal=chunk.ordinal,
                source_path=chunk.source_path,
            )
            for index, chunk in enumerate(chunks)
        ]
        await self._vectors.upsert(records)
        await self._notify()
        documents = len({chunk.source_path for chunk in chunks})
        batches = (len(chunks) + EMBED_BATCH_SIZE - 1) // EMBED_BATCH_SIZE
        return ReindexResult(chunks=len(chunks), batches=batches, documents=documents)
