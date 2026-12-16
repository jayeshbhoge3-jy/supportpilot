"""Ingestion, versioning, deletion and reindexing against PostgreSQL, Chroma and Redis.

Acceptance (PRD Phase 5, FR-13/FR-17): md/txt/pdf are ingestible, oversized and
unsupported files are rejected, unchanged documents add zero chunks, an update creates
version n+1 and removes the old chunks/vectors, deletion removes a document from both
indexes, PostgreSQL and ChromaDB hold the same number of active chunks, `reindex`
rebuilds the collection from PostgreSQL, and Redis `kb_changed` refreshes BM25.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

import pytest
import pytest_asyncio
from redis.asyncio import Redis

from supportpilot.adapters.db.session import create_engine, create_session_factory
from supportpilot.adapters.retrieval import (
    ChromaVectorIndex,
    DbKbStore,
    FastEmbedEmbedder,
    InMemoryKeywordIndex,
    RedisKbNotifier,
    listen_kb_changes,
)
from supportpilot.adapters.retrieval.redis_kb import KB_CHANGED_CHANNEL
from supportpilot.app.retrieval.ingest import IngestService, keyword_documents
from supportpilot.config import Settings, get_settings
from supportpilot.domain.retrieval import StoredChunk

pytestmark = pytest.mark.integration


def minimal_pdf(text: str, title: str = "Northlane Return Policy") -> bytes:
    """A one-page PDF with extractable text and document metadata."""

    def esc(value: str) -> str:
        return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    parts: list[str] = []
    y = 720
    for line in text.split("\n"):
        parts.append(f"BT /F1 12 Tf 72 {y} Td ({esc(line)}) Tj ET")
        y -= 18
    content = "\n".join(parts).encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Title (" + esc(title).encode("latin-1") + b") >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info 6 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)


class RagHarness:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.engine = create_engine(settings)
        self.store = DbKbStore(create_session_factory(self.engine))
        self.embedder = FastEmbedEmbedder(settings.embed_model)
        self.vector = ChromaVectorIndex(settings.chroma_url)
        self.keyword = InMemoryKeywordIndex()
        self.notifier = RedisKbNotifier(settings.redis_url)
        self.service = IngestService(
            settings,
            self.store,
            self.embedder,
            self.vector,
            notifier=self.notifier,
        )
        self.created_sources: list[str] = []

    def source(self, name: str) -> str:
        source_path = f"kb-test/{uuid.uuid4().hex}/{name}"
        self.created_sources.append(source_path)
        return source_path

    async def active_chunks(self, source_path: str) -> list[StoredChunk]:
        return [
            chunk
            for chunk in await self.store.list_active_chunks()
            if chunk.source_path == source_path
        ]

    async def rebuild_keyword(self) -> None:
        await self.keyword.rebuild(keyword_documents(await self.store.list_active_chunks()))

    async def assert_store_and_vectors_agree(self) -> None:
        assert await self.store.count_active_chunks() == await self.vector.count()

    async def all_vector_ids(self) -> set[uuid.UUID]:
        count = await self.vector.count()
        if count == 0:
            return set()
        embedding = await self.embedder.embed_query("policy")
        hits = await self.vector.query(embedding, n=count)
        return {hit.chunk_id for hit in hits}

    async def close(self) -> None:
        for source_path in reversed(self.created_sources):
            with contextlib.suppress(Exception):
                await self.service.delete_source(source_path)
        await self.engine.dispose()


@pytest_asyncio.fixture
async def rag() -> AsyncIterator[RagHarness]:
    harness = RagHarness(get_settings())
    try:
        yield harness
    finally:
        await harness.close()


async def wait_for[T](check: Callable[[], Awaitable[T]], *, timeout: float = 15.0) -> T:
    """Poll an async predicate until it returns a truthy value."""
    deadline = time.monotonic() + timeout
    while True:
        result = await check()
        if result:
            return result
        if time.monotonic() >= deadline:
            raise AssertionError("condition was not met before the timeout")
        await asyncio.sleep(0.1)


async def test_ingest_unchanged_update_delete_roundtrip(rag: RagHarness, tmp_path: Path) -> None:
    source_path = rag.source("returns.md")
    path = tmp_path / "returns.md"
    path.write_text(
        "# Returns Test\n\n"
        "## Window\n\n"
        "Returns are accepted within 30 days of delivery. Unique marker zqxoldphrase.\n",
        encoding="utf-8",
    )

    created = await rag.service.ingest_path(path, source_path=source_path)
    assert created.action == "created"
    assert created.version == 1
    assert created.chunks == 1
    assert created.document_id is not None
    active = await rag.store.get_active_document(source_path)
    assert active is not None and active.version == 1
    assert active.id == created.document_id

    first_chunks = await rag.active_chunks(source_path)
    assert len(first_chunks) == 1
    assert first_chunks[0].document_title == "Returns Test"
    assert first_chunks[0].heading_path == "Returns Test > Window"
    assert "zqxoldphrase" in first_chunks[0].text
    old_ids = {chunk.id for chunk in first_chunks}
    await rag.assert_store_and_vectors_agree()

    unchanged = await rag.service.ingest_path(path, source_path=source_path)
    assert unchanged.action == "skipped"
    assert unchanged.reason == "unchanged"
    assert unchanged.chunks == 0
    assert unchanged.version == 1
    assert unchanged.document_id == created.document_id
    await rag.assert_store_and_vectors_agree()

    path.write_text(
        "# Returns Test\n\n## Window\n\nThe refreshed policy mentions a new marker zqxnewphrase.\n",
        encoding="utf-8",
    )
    updated = await rag.service.ingest_path(path, source_path=source_path)
    assert updated.action == "updated"
    assert updated.version == 2
    assert updated.chunks == 1
    assert updated.document_id != created.document_id

    latest = await rag.store.get_active_document(source_path)
    assert latest is not None and latest.version == 2
    assert latest.id == updated.document_id
    second_chunks = await rag.active_chunks(source_path)
    assert len(second_chunks) == 1
    assert second_chunks[0].id not in old_ids
    assert "zqxnewphrase" in second_chunks[0].text
    assert await rag.store.get_chunks(list(old_ids)) == {}
    await rag.assert_store_and_vectors_agree()

    vector_ids = await rag.all_vector_ids()
    assert old_ids.isdisjoint(vector_ids)
    assert {chunk.id for chunk in second_chunks} <= vector_ids

    await rag.rebuild_keyword()
    new_hits = await rag.keyword.search("zqxnewphrase", n=5)
    assert new_hits and new_hits[0].chunk_id == second_chunks[0].id
    old_hits = await rag.keyword.search("zqxoldphrase", n=20)
    assert all(hit.chunk_id not in old_ids for hit in old_hits)

    deleted = await rag.service.delete_source(source_path)
    assert deleted.action == "deleted"
    # Both the archived v1 chunk rows and the active v2 chunk are removed.
    assert deleted.chunks == 2
    assert await rag.store.get_active_document(source_path) is None
    assert await rag.active_chunks(source_path) == []
    assert await rag.store.get_chunks([second_chunks[0].id]) == {}
    await rag.assert_store_and_vectors_agree()
    assert second_chunks[0].id not in await rag.all_vector_ids()

    await rag.rebuild_keyword()
    remaining = await rag.keyword.search("zqxnewphrase", n=20)
    assert all(hit.chunk_id != second_chunks[0].id for hit in remaining)

    missing = await rag.service.delete_source(source_path)
    assert missing.action == "skipped"
    assert missing.reason == "not_found"


async def test_ingest_markdown_text_and_pdf_and_reject_bad_files(
    rag: RagHarness, tmp_path: Path
) -> None:
    text_source = rag.source("shipping-rates.txt")
    text_path = tmp_path / "shipping-rates.txt"
    text_path.write_text("Standard shipping costs $4.99.", encoding="utf-8")
    text_result = await rag.service.ingest_path(text_path, source_path=text_source)
    assert text_result.action == "created"
    text_chunks = await rag.active_chunks(text_source)
    assert len(text_chunks) == 1
    assert text_chunks[0].document_title == "Shipping Rates"
    assert text_chunks[0].heading_path == "Shipping Rates"
    assert "4.99" in text_chunks[0].text

    pdf_source = rag.source("warranty.pdf")
    pdf_path = tmp_path / "warranty.pdf"
    pdf_path.write_bytes(minimal_pdf("Warranty covers defects for 12 months.\nPage 1 of 2"))
    pdf_result = await rag.service.ingest_path(pdf_path, source_path=pdf_source)
    assert pdf_result.action == "created"
    pdf_chunks = await rag.active_chunks(pdf_source)
    assert len(pdf_chunks) == 1
    assert pdf_chunks[0].document_title == "Northlane Return Policy"
    assert "Warranty covers defects for 12 months." in pdf_chunks[0].text
    assert "Page 1 of 2" not in pdf_chunks[0].text
    await rag.assert_store_and_vectors_agree()

    oversized_source = rag.source("oversized.txt")
    oversized = tmp_path / "oversized.txt"
    oversized.write_bytes(b"x" * (rag.settings.max_upload_bytes + 1))
    oversized_result = await rag.service.ingest_path(oversized, source_path=oversized_source)
    assert oversized_result.action == "rejected"
    assert oversized_result.reason == "file_too_large"
    assert await rag.store.get_active_document(oversized_source) is None

    unsupported_source = rag.source("notes.docx")
    unsupported = tmp_path / "notes.docx"
    unsupported.write_text("not a supported document", encoding="utf-8")
    unsupported_result = await rag.service.ingest_path(unsupported, source_path=unsupported_source)
    assert unsupported_result.action == "rejected"
    assert unsupported_result.reason == "unsupported_type"

    empty_source = rag.source("empty.md")
    empty = tmp_path / "empty.md"
    empty.write_text("   \n\n  ", encoding="utf-8")
    empty_result = await rag.service.ingest_path(empty, source_path=empty_source)
    assert empty_result.action == "rejected"
    assert empty_result.reason == "empty_document"

    await rag.assert_store_and_vectors_agree()


async def test_reindex_rebuilds_chroma_from_active_chunks(rag: RagHarness) -> None:
    active = await rag.store.list_active_chunks()
    assert active, "the Northlane KB must be ingested before integration tests run"

    result = await rag.service.reindex_all()

    assert result.chunks == len(active)
    assert result.documents == len({chunk.source_path for chunk in active})
    assert result.batches == (len(active) + 31) // 32
    assert await rag.vector.count() == len(active)
    assert await rag.store.count_active_chunks() == await rag.vector.count()
    vector_ids = await rag.all_vector_ids()
    assert vector_ids == {chunk.id for chunk in active}


async def test_stale_vector_handle_recovers_after_reindex(rag: RagHarness) -> None:
    """A long-running API must recover when reindex replaces the Chroma collection."""
    active = await rag.store.list_active_chunks()
    assert active

    observer = ChromaVectorIndex(rag.settings.chroma_url)
    embedding = await rag.embedder.embed_query("return window")
    assert await observer.query(embedding, n=3)
    assert await observer.count() == len(active)

    await rag.service.reindex_all()

    hits = await observer.query(embedding, n=3)
    assert hits
    assert {hit.chunk_id for hit in hits} <= {chunk.id for chunk in active}
    assert await observer.count() == len(active)


async def test_redis_kb_changed_rebuilds_keyword_index(rag: RagHarness, tmp_path: Path) -> None:
    redis = Redis.from_url(rag.settings.redis_url, decode_responses=True)
    keyword = InMemoryKeywordIndex()
    reloads = 0

    async def on_change() -> None:
        nonlocal reloads
        await keyword.rebuild(keyword_documents(await rag.store.list_active_chunks()))
        reloads += 1

    listener = asyncio.create_task(listen_kb_changes(redis, on_change, retry_delay_s=0.05))
    try:

        async def subscribed() -> bool:
            entries = await redis.pubsub_numsub(KB_CHANGED_CHANNEL)
            return bool(entries) and int(entries[0][1]) >= 1

        await wait_for(subscribed, timeout=10.0)

        source_path = rag.source("redis-sync.md")
        path = tmp_path / "redis-sync.md"
        path.write_text(
            "# Redis Sync\n\nThis document mentions zqxredisrebuild once.\n",
            encoding="utf-8",
        )
        created = await rag.service.ingest_path(path, source_path=source_path)
        assert created.action == "created"
        created_chunks = await rag.active_chunks(source_path)
        assert len(created_chunks) == 1
        created_id = created_chunks[0].id

        async def new_indexed() -> bool:
            hits = await keyword.search("zqxredisrebuild", n=5)
            return bool(hits) and hits[0].chunk_id == created_id

        await wait_for(new_indexed)

        deleted = await rag.service.delete_source(source_path)
        assert deleted.action == "deleted"
        assert deleted.chunks == 1

        async def old_removed() -> bool:
            hits = await keyword.search("zqxredisrebuild", n=20)
            return all(hit.chunk_id != created_id for hit in hits)

        await wait_for(old_removed)
        assert reloads >= 2
    finally:
        listener.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await listener
        await redis.aclose()
