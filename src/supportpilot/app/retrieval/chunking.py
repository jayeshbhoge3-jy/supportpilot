"""Structure-aware chunking for policy documents (PRD 5.4, 6.3).

Rules:
- split on headings first (`heading_path` like "Returns > Refund window");
- then pack paragraphs, list items and table rows up to the target token budget;
- never split inside a table row or list item (oversized ones stay whole);
- overlap adjacent chunks inside a section by up to `overlap_tokens`, using whole
  atomic units whenever possible;
- plain text and extracted PDF text use the document title as heading path.

Tokens are approximated with whitespace-separated words so chunk sizes are
deterministic and dependency-free.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from supportpilot.domain.retrieval import ChunkDraft

DEFAULT_TARGET_TOKENS = 400
DEFAULT_OVERLAP_TOKENS = 60

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_PAGE_MARKER = re.compile(r"^\s*(?:page\s+)?\d+(?:\s*(?:/|of)\s*\d+)?\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedChunks:
    title: str
    chunks: tuple[ChunkDraft, ...]


@dataclass(frozen=True)
class _Unit:
    kind: str  # paragraph | list_item | table_row | overlap
    heading_path: str
    text: str
    token_count: int


def count_tokens(text: str) -> int:
    return len(text.split())


def normalize_text(text: str, *, strip_page_markers: bool = False) -> str:
    """Normalize newlines and whitespace, strip boilerplate and edge blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    if strip_page_markers:
        cleaned: list[str] = []
        for line in lines:
            if _PAGE_MARKER.match(line):
                continue
            cleaned.append(line)
        lines = cleaned
    out: list[str] = []
    blank = False
    for line in lines:
        if not line.strip():
            if out and not blank:
                out.append("")
            blank = True
            continue
        out.append(line)
        blank = False
    while out and not out[0]:
        out.pop(0)
    while out and not out[-1]:
        out.pop()
    return "\n".join(out)


def extract_markdown_title(text: str) -> str | None:
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = _HEADING.match(line)
        if match and len(match.group(1)) == 1:
            return match.group(2).strip()
    return None


def _is_table_row(line: str) -> bool:
    stripped = line.lstrip()
    return stripped.startswith("|") and stripped.count("|") >= 2


def _split_oversized_paragraph(text: str, target_tokens: int) -> list[str]:
    if count_tokens(text) <= target_tokens:
        return [text]
    sentences = [part.strip() for part in _SENTENCE_SPLIT.split(text) if part.strip()]
    if len(sentences) <= 1:
        sentences = [text]
    pieces: list[str] = []
    for sentence in sentences:
        words = sentence.split()
        if len(words) <= target_tokens:
            pieces.append(sentence)
            continue
        for start in range(0, len(words), target_tokens):
            pieces.append(" ".join(words[start : start + target_tokens]))
    return pieces


def _units_from_markdown(
    text: str, fallback_title: str, target_tokens: int
) -> tuple[str, list[_Unit]]:
    title = extract_markdown_title(text) or fallback_title
    stack: list[tuple[int, str]] = []
    units: list[_Unit] = []
    paragraph: list[str] = []
    in_fence = False

    def heading_path() -> str:
        if stack:
            return " > ".join(item for _, item in stack)
        return title

    def flush_paragraph() -> None:
        if not paragraph:
            return
        raw = "\n".join(paragraph).strip()
        paragraph.clear()
        if not raw:
            return
        path = heading_path()
        for piece in _split_oversized_paragraph(raw, target_tokens):
            units.append(
                _Unit(
                    kind="paragraph",
                    heading_path=path,
                    text=piece,
                    token_count=count_tokens(piece),
                )
            )

    lines = text.split("\n")
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            paragraph.append(line)
            index += 1
            continue
        if in_fence:
            paragraph.append(line)
            index += 1
            continue
        if not stripped:
            flush_paragraph()
            index += 1
            continue

        heading = _HEADING.match(line)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            heading_text = heading.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading_text))
            index += 1
            continue

        if _is_table_row(line):
            flush_paragraph()
            path = heading_path()
            units.append(
                _Unit(
                    kind="table_row",
                    heading_path=path,
                    text=line.strip(),
                    token_count=count_tokens(line),
                )
            )
            index += 1
            continue

        if _LIST_ITEM.match(line):
            flush_paragraph()
            path = heading_path()
            item_lines = [line.rstrip()]
            index += 1
            while index < len(lines):
                nxt = lines[index]
                if not nxt.strip():
                    break
                if _HEADING.match(nxt) or _is_table_row(nxt) or _LIST_ITEM.match(nxt):
                    break
                item_lines.append(nxt.rstrip())
                index += 1
            item_text = "\n".join(item_lines).strip()
            units.append(
                _Unit(
                    kind="list_item",
                    heading_path=path,
                    text=item_text,
                    token_count=count_tokens(item_text),
                )
            )
            continue

        paragraph.append(line.rstrip())
        index += 1

    flush_paragraph()
    return title, units


def _overlap_tail(previous: list[_Unit], overlap_tokens: int) -> list[_Unit]:
    if overlap_tokens <= 0 or not previous:
        return []
    selected: list[_Unit] = []
    remaining = overlap_tokens
    for unit in reversed(previous):
        if unit.token_count <= remaining:
            selected.append(unit)
            remaining -= unit.token_count
            if remaining <= 0:
                break
            continue
        # Never split a list item or table row. Paragraphs may be trimmed by words.
        if unit.kind == "paragraph" and remaining > 0:
            words = unit.text.split()
            tail = " ".join(words[-remaining:])
            selected.append(
                _Unit(
                    kind="overlap",
                    heading_path=unit.heading_path,
                    text=tail,
                    token_count=count_tokens(tail),
                )
            )
        break
    selected.reverse()
    return selected


def _join_units(units: list[_Unit]) -> str:
    parts: list[str] = []
    for index, unit in enumerate(units):
        if index == 0:
            parts.append(unit.text)
            continue
        previous = units[index - 1]
        if previous.kind == unit.kind and unit.kind in {"list_item", "table_row"}:
            separator = "\n"
        elif previous.kind in {"paragraph", "overlap"} and unit.kind in {
            "paragraph",
            "overlap",
        }:
            separator = "\n\n"
        else:
            separator = "\n"
        parts.append(separator + unit.text)
    return "".join(parts).strip()


def _pack_units(
    units: list[_Unit],
    *,
    target_tokens: int,
    overlap_tokens: int,
) -> list[ChunkDraft]:
    chunks: list[ChunkDraft] = []
    current: list[_Unit] = []
    current_tokens = 0
    current_path: str | None = None

    def flush() -> None:
        nonlocal current, current_tokens, current_path
        if not current:
            return
        text = _join_units(current)
        chunks.append(
            ChunkDraft(
                ordinal=len(chunks),
                heading_path=current[0].heading_path,
                text=text,
                token_count=count_tokens(text),
            )
        )
        current = []
        current_tokens = 0
        current_path = None

    for unit in units:
        if current and unit.heading_path != current_path:
            flush()
        if current_path is None:
            current_path = unit.heading_path
        if current and current_tokens + unit.token_count > target_tokens:
            previous = list(current)
            flush()
            current = _overlap_tail(previous, overlap_tokens)
            current_tokens = sum(item.token_count for item in current)
            current_path = unit.heading_path
        current.append(unit)
        current_tokens += unit.token_count
    flush()
    return [replace(chunk, ordinal=index) for index, chunk in enumerate(chunks)]


def chunk_markdown(
    text: str,
    *,
    fallback_title: str = "Untitled",
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> ParsedChunks:
    normalized = normalize_text(text)
    title, units = _units_from_markdown(normalized, fallback_title, target_tokens)
    chunks = _pack_units(units, target_tokens=target_tokens, overlap_tokens=overlap_tokens)
    return ParsedChunks(title=title, chunks=tuple(chunks))


def chunk_plain_text(
    text: str,
    *,
    title: str,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> ParsedChunks:
    normalized = normalize_text(text)
    units: list[_Unit] = []
    for block in re.split(r"\n\s*\n", normalized):
        for piece in _split_oversized_paragraph(block.strip(), target_tokens):
            if piece:
                units.append(
                    _Unit(
                        kind="paragraph",
                        heading_path=title,
                        text=piece,
                        token_count=count_tokens(piece),
                    )
                )
    chunks = _pack_units(units, target_tokens=target_tokens, overlap_tokens=overlap_tokens)
    return ParsedChunks(title=title, chunks=tuple(chunks))


__all__ = [
    "DEFAULT_OVERLAP_TOKENS",
    "DEFAULT_TARGET_TOKENS",
    "ParsedChunks",
    "chunk_markdown",
    "chunk_plain_text",
    "count_tokens",
    "extract_markdown_title",
    "normalize_text",
]
