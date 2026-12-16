"""Read-only access to active policy chunk text for citation drawers (PRD 5.5)."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Path

from supportpilot.api.deps import KbStoreDep, PrincipalDep
from supportpilot.api.errors import Problem
from supportpilot.api.schemas import KbChunkOut
from supportpilot.domain.retrieval import StoredChunk

router = APIRouter(prefix="/v1/kb", tags=["knowledge-base"])


def _chunk_out(chunk: StoredChunk) -> KbChunkOut:
    return KbChunkOut(
        chunk_id=chunk.id,
        title=chunk.document_title,
        heading_path=chunk.heading_path,
        source_path=chunk.source_path,
        text=chunk.text,
        doc_version=chunk.doc_version,
    )


@router.get("/chunks/{chunk_id}", response_model=KbChunkOut)
async def get_chunk(
    chunk_id: Annotated[uuid.UUID, Path()],
    principal: PrincipalDep,
    kb_store: KbStoreDep,
) -> KbChunkOut:
    del principal
    chunks = await kb_store.get_chunks([chunk_id])
    chunk = chunks.get(chunk_id)
    if chunk is None:
        raise Problem(404, "Not found", type_slug="chunk-not-found")
    return _chunk_out(chunk)
