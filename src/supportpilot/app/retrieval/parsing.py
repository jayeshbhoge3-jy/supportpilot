"""Document parsing for ingestion: md, txt and pdf (PRD FR-13, 5.4).

PDF extraction uses pypdf lazily so the core service does not need the optional
`rag` extra unless a PDF is actually ingested.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

from supportpilot.app.retrieval.chunking import (
    DEFAULT_OVERLAP_TOKENS,
    DEFAULT_TARGET_TOKENS,
    ParsedChunks,
    chunk_markdown,
    chunk_plain_text,
    count_tokens,
    extract_markdown_title,
    normalize_text,
)

SUPPORTED_SUFFIXES = frozenset({".md", ".markdown", ".txt", ".pdf"})


class IngestRejected(Exception):
    """A file cannot be ingested (too large, unsupported type, unreadable)."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class SourceDocument:
    source_path: str
    title: str
    text: str
    suffix: str


def humanize_stem(name: str) -> str:
    stem = Path(name).stem
    words = re.sub(r"[-_]+", " ", stem).strip()
    return words.title() if words else "Untitled"


def _decode_utf8(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestRejected("invalid_encoding") from exc


def extract_pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:  # malformed PDF
        raise IngestRejected("unreadable_pdf") from exc
    return "\n".join(pages)


def extract_pdf_title(data: bytes, fallback: str) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        title = (reader.metadata.title if reader.metadata is not None else None) or ""
    except Exception:
        title = ""
    clean = str(title).strip()
    return clean or fallback


def load_document(
    path: Path,
    *,
    source_path: str,
    max_bytes: int,
) -> SourceDocument:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise IngestRejected("unsupported_type")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise IngestRejected("unreadable") from exc
    if size > max_bytes:
        raise IngestRejected("file_too_large")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise IngestRejected("unreadable") from exc
    if len(data) > max_bytes:
        raise IngestRejected("file_too_large")

    fallback_title = humanize_stem(source_path)
    if suffix in {".md", ".markdown"}:
        text = normalize_text(_decode_utf8(data))
        title = extract_markdown_title(text) or fallback_title
        return SourceDocument(source_path=source_path, title=title, text=text, suffix=suffix)
    if suffix == ".txt":
        text = normalize_text(_decode_utf8(data))
        return SourceDocument(
            source_path=source_path, title=fallback_title, text=text, suffix=suffix
        )
    title = extract_pdf_title(data, fallback_title)
    text = normalize_text(extract_pdf_text(data), strip_page_markers=True)
    return SourceDocument(source_path=source_path, title=title, text=text, suffix=suffix)


def parse_chunks(
    document: SourceDocument,
    *,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> ParsedChunks:
    if document.suffix in {".md", ".markdown"}:
        return chunk_markdown(
            document.text,
            fallback_title=document.title,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
        )
    return chunk_plain_text(
        document.text,
        title=document.title,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
    )


def document_word_count(text: str) -> int:
    return count_tokens(text)


__all__ = [
    "SUPPORTED_SUFFIXES",
    "IngestRejected",
    "SourceDocument",
    "extract_pdf_text",
    "humanize_stem",
    "load_document",
    "parse_chunks",
]
