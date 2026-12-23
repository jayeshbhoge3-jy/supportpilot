"""PostgreSQL system of record for KB documents and chunk text (PRD 4.3, 5.4)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from supportpilot.adapters.db.models import KbChunk, KbDocument
from supportpilot.domain.retrieval import (
    KbDocumentRecord,
    KbDocumentSummary,
    NewDocumentVersion,
    StoredChunk,
)


def _latest_active_subquery() -> Any:
    return (
        select(
            KbDocument.source_path.label("source_path"),
            func.max(KbDocument.version).label("version"),
        )
        .where(KbDocument.status == "active")
        .group_by(KbDocument.source_path)
        .subquery()
    )


class DbKbStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._factory = session_factory

    @staticmethod
    def _document_record(document: KbDocument) -> KbDocumentRecord:
        return KbDocumentRecord(
            id=document.id,
            source_path=document.source_path,
            title=document.title,
            version=document.version,
            content_hash=document.content_hash,
            status=document.status,
        )

    @staticmethod
    def _stored_chunk(chunk: KbChunk, document: KbDocument) -> StoredChunk:
        return StoredChunk(
            id=chunk.id,
            document_id=document.id,
            document_title=document.title,
            source_path=document.source_path,
            doc_version=document.version,
            ordinal=chunk.ordinal,
            heading_path=chunk.heading_path,
            text=chunk.text,
            token_count=chunk.token_count,
            embedding_model=chunk.embedding_model,
        )

    async def get_active_document(self, source_path: str) -> KbDocumentRecord | None:
        async with self._factory() as session:
            stmt = (
                select(KbDocument)
                .where(
                    KbDocument.source_path == source_path,
                    KbDocument.status == "active",
                )
                .order_by(KbDocument.version.desc())
                .limit(1)
            )
            document = (await session.execute(stmt)).scalar_one_or_none()
            return self._document_record(document) if document is not None else None

    async def latest_version(self, source_path: str) -> int:
        async with self._factory() as session:
            stmt = select(func.coalesce(func.max(KbDocument.version), 0)).where(
                KbDocument.source_path == source_path
            )
            return int((await session.execute(stmt)).scalar_one())

    async def create_version(self, version: NewDocumentVersion) -> None:
        async with self._factory() as session, session.begin():
            session.add(
                KbDocument(
                    id=version.id,
                    source_path=version.source_path,
                    title=version.title,
                    version=version.version,
                    content_hash=version.content_hash,
                    status="active",
                )
            )
            await session.flush()
            for chunk in version.chunks:
                session.add(
                    KbChunk(
                        id=chunk.id,
                        document_id=version.id,
                        ordinal=chunk.ordinal,
                        heading_path=chunk.heading_path,
                        text=chunk.text,
                        token_count=chunk.token_count,
                        embedding_model=chunk.embedding_model,
                    )
                )

    async def archive_document(self, document_id: uuid.UUID) -> list[uuid.UUID]:
        async with self._factory() as session, session.begin():
            document = await session.get(KbDocument, document_id)
            if document is None:
                return []
            chunk_ids = list(
                (
                    await session.execute(
                        select(KbChunk.id).where(KbChunk.document_id == document_id)
                    )
                ).scalars()
            )
            document.status = "archived"
            return chunk_ids

    async def delete_version(self, document_id: uuid.UUID) -> list[uuid.UUID]:
        async with self._factory() as session, session.begin():
            chunk_ids = list(
                (
                    await session.execute(
                        select(KbChunk.id).where(KbChunk.document_id == document_id)
                    )
                ).scalars()
            )
            await session.execute(delete(KbChunk).where(KbChunk.document_id == document_id))
            await session.execute(delete(KbDocument).where(KbDocument.id == document_id))
            return chunk_ids

    async def delete_by_source_path(self, source_path: str) -> list[uuid.UUID]:
        async with self._factory() as session, session.begin():
            document_ids = list(
                (
                    await session.execute(
                        select(KbDocument.id).where(KbDocument.source_path == source_path)
                    )
                ).scalars()
            )
            if not document_ids:
                return []
            chunk_ids = list(
                (
                    await session.execute(
                        select(KbChunk.id).where(KbChunk.document_id.in_(document_ids))
                    )
                ).scalars()
            )
            await session.execute(delete(KbChunk).where(KbChunk.document_id.in_(document_ids)))
            await session.execute(delete(KbDocument).where(KbDocument.id.in_(document_ids)))
            return chunk_ids

    async def list_active_chunks(self) -> list[StoredChunk]:
        async with self._factory() as session:
            latest = _latest_active_subquery()
            stmt = (
                select(KbChunk, KbDocument)
                .join(KbDocument, KbChunk.document_id == KbDocument.id)
                .join(
                    latest,
                    (KbDocument.source_path == latest.c.source_path)
                    & (KbDocument.version == latest.c.version),
                )
                .where(KbDocument.status == "active")
                .order_by(KbDocument.source_path, KbChunk.ordinal)
            )
            rows = (await session.execute(stmt)).all()
            return [self._stored_chunk(chunk, document) for chunk, document in rows]

    async def get_chunks(self, chunk_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, StoredChunk]:
        wanted = list(chunk_ids)
        if not wanted:
            return {}
        async with self._factory() as session:
            latest = _latest_active_subquery()
            stmt = (
                select(KbChunk, KbDocument)
                .join(KbDocument, KbChunk.document_id == KbDocument.id)
                .join(
                    latest,
                    (KbDocument.source_path == latest.c.source_path)
                    & (KbDocument.version == latest.c.version),
                )
                .where(
                    KbDocument.status == "active",
                    KbChunk.id.in_(wanted),
                )
            )
            rows = (await session.execute(stmt)).all()
            return {chunk.id: self._stored_chunk(chunk, document) for chunk, document in rows}

    async def count_active_chunks(self) -> int:
        async with self._factory() as session:
            latest = _latest_active_subquery()
            stmt = (
                select(func.count(KbChunk.id))
                .join(KbDocument, KbChunk.document_id == KbDocument.id)
                .join(
                    latest,
                    (KbDocument.source_path == latest.c.source_path)
                    & (KbDocument.version == latest.c.version),
                )
                .where(KbDocument.status == "active")
            )
            return int((await session.execute(stmt)).scalar_one())

    async def list_documents(
        self, *, status: str | None = None, limit: int = 100
    ) -> list[KbDocumentSummary]:
        limit = max(1, min(limit, 200))
        async with self._factory() as session:
            stmt = (
                select(KbDocument, func.count(KbChunk.id).label("chunk_count"))
                .outerjoin(KbChunk, KbChunk.document_id == KbDocument.id)
                .group_by(KbDocument.id)
            )
            if status is not None:
                stmt = stmt.where(KbDocument.status == status)
            stmt = stmt.order_by(KbDocument.source_path.asc(), KbDocument.version.desc()).limit(
                limit
            )
            rows = (await session.execute(stmt)).all()
            return [
                KbDocumentSummary(
                    id=doc.id,
                    source_path=doc.source_path,
                    title=doc.title,
                    version=doc.version,
                    status=doc.status,
                    chunk_count=int(chunk_count or 0),
                    content_hash=doc.content_hash,
                    created_at=doc.created_at,
                )
                for doc, chunk_count in rows
            ]

    async def get_document(self, document_id: uuid.UUID) -> KbDocumentSummary | None:
        async with self._factory() as session:
            stmt = (
                select(KbDocument, func.count(KbChunk.id).label("chunk_count"))
                .outerjoin(KbChunk, KbChunk.document_id == KbDocument.id)
                .where(KbDocument.id == document_id)
                .group_by(KbDocument.id)
            )
            row = (await session.execute(stmt)).first()
            if row is None:
                return None
            doc, chunk_count = row
            return KbDocumentSummary(
                id=doc.id,
                source_path=doc.source_path,
                title=doc.title,
                version=doc.version,
                status=doc.status,
                chunk_count=int(chunk_count or 0),
                content_hash=doc.content_hash,
                created_at=doc.created_at,
            )
