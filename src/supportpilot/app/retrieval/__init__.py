"""Retrieval domain logic, pipeline services and graph helpers."""

from supportpilot.app.retrieval.chunking import (
    chunk_markdown,
    chunk_plain_text,
    count_tokens,
)
from supportpilot.app.retrieval.citations import extract_markers, validate_citations
from supportpilot.app.retrieval.fusion import rrf_fuse
from supportpilot.app.retrieval.ingest import (
    EMBED_BATCH_SIZE,
    IngestResult,
    IngestService,
    ReindexResult,
    embed_in_batches,
)
from supportpilot.app.retrieval.parsing import IngestRejected, SourceDocument, load_document
from supportpilot.app.retrieval.rewrite import needs_rewrite, rewrite_query
from supportpilot.app.retrieval.service import HybridRetrievalService

__all__ = [
    "EMBED_BATCH_SIZE",
    "HybridRetrievalService",
    "IngestRejected",
    "IngestResult",
    "IngestService",
    "ReindexResult",
    "SourceDocument",
    "chunk_markdown",
    "chunk_plain_text",
    "count_tokens",
    "embed_in_batches",
    "extract_markers",
    "load_document",
    "needs_rewrite",
    "rewrite_query",
    "rrf_fuse",
    "validate_citations",
]
