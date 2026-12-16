"""Citation marker parsing and validation (PRD FR-16).

Markers are `[n]` referencing the 1-based position of a retrieved chunk in the
evidence block. An answer with no markers, or with a marker that does not map to a
retrieved chunk, fails validation and is never sent (the graph escalates instead).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from supportpilot.domain.retrieval import Citation, CitationCheck, RetrievedChunk

_MARKER = re.compile(r"\[(\d{1,3})\]")


def extract_markers(text: str) -> list[int]:
    """Return marker numbers in order of first appearance (duplicates collapsed)."""
    seen: set[int] = set()
    ordered: list[int] = []
    for match in _MARKER.finditer(text):
        value = int(match.group(1))
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def validate_citations(
    text: str,
    chunks: Sequence[RetrievedChunk],
) -> CitationCheck:
    markers = extract_markers(text)
    if not chunks:
        return CitationCheck(
            valid=False,
            citations=(),
            cited_numbers=tuple(markers),
            invalid_numbers=(),
            reason="no_evidence",
        )
    if not markers:
        return CitationCheck(
            valid=False,
            citations=(),
            cited_numbers=(),
            invalid_numbers=(),
            reason="missing_citations",
        )
    limit = len(chunks)
    invalid = tuple(sorted(number for number in markers if number < 1 or number > limit))
    if invalid:
        return CitationCheck(
            valid=False,
            citations=(),
            cited_numbers=tuple(markers),
            invalid_numbers=invalid,
            reason="unknown_citation",
        )
    citations: list[Citation] = []
    for number in sorted(markers):
        chunk = chunks[number - 1]
        citations.append(chunk.citation(number))
    return CitationCheck(
        valid=True,
        citations=tuple(citations),
        cited_numbers=tuple(markers),
        invalid_numbers=(),
        reason=None,
    )


def citation_dicts(check: CitationCheck) -> list[dict[str, object]]:
    return [citation.as_dict() for citation in check.citations]


__all__ = ["citation_dicts", "extract_markers", "validate_citations"]
