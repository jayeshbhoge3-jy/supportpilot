"""Citations, query rewrite and baseline scoring (PRD FR-16, Phase 5)."""

from __future__ import annotations

import uuid

from supportpilot.app.retrieval.citations import (
    citation_dicts,
    extract_markers,
    validate_citations,
)
from supportpilot.app.retrieval.rewrite import needs_rewrite, rewrite_query
from supportpilot.app.retrieval.scoring import (
    baseline_score,
    content_terms,
    lexical_coverage,
)
from supportpilot.domain.retrieval import (
    EVIDENCE_CLOSE,
    EVIDENCE_OPEN,
    RetrievedChunk,
    evidence_block,
)


def chunk(index: int, *, title: str = "Returns") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.UUID(int=index),
        document_id=uuid.UUID(int=100 + index),
        title=title,
        heading_path=f"{title} > Refund window",
        source_path=f"kb/{title.lower()}.md",
        ordinal=index,
        text=f"Chunk body {index}",
        score=0.9,
    )


def test_extract_markers_orders_first_appearance_and_collapses_duplicates() -> None:
    assert extract_markers("See [2], then [1] and again [2].") == [2, 1]
    assert extract_markers("No markers here.") == []
    assert extract_markers("[1][3]") == [1, 3]


def test_validate_citations_maps_markers_to_chunks() -> None:
    chunks = [chunk(1), chunk(2)]
    check = validate_citations("Use [2] then [1] and repeat [2].", chunks)

    assert check.valid is True
    assert check.reason is None
    assert check.cited_numbers == (2, 1)
    assert [citation.n for citation in check.citations] == [1, 2]
    assert check.citations[0].chunk_id == chunks[0].chunk_id
    assert check.citations[1].chunk_id == chunks[1].chunk_id
    assert check.citations[0].title == "Returns"
    assert check.citations[0].heading_path == "Returns > Refund window"
    assert citation_dicts(check) == [
        {
            "n": 1,
            "chunk_id": str(chunks[0].chunk_id),
            "title": "Returns",
            "heading_path": "Returns > Refund window",
        },
        {
            "n": 2,
            "chunk_id": str(chunks[1].chunk_id),
            "title": "Returns",
            "heading_path": "Returns > Refund window",
        },
    ]


def test_validate_citations_rejects_missing_and_invalid_markers() -> None:
    chunks = [chunk(1), chunk(2)]

    missing = validate_citations("No marker at all.", chunks)
    assert missing.valid is False
    assert missing.reason == "missing_citations"
    assert missing.citations == ()

    unknown = validate_citations("Bad [3] and [1].", chunks)
    assert unknown.valid is False
    assert unknown.reason == "unknown_citation"
    assert unknown.invalid_numbers == (3,)
    assert unknown.citations == ()

    zero = validate_citations("Zero [0].", chunks)
    assert zero.valid is False
    assert zero.reason == "unknown_citation"
    assert zero.invalid_numbers == (0,)

    no_evidence = validate_citations("Cites [1].", [])
    assert no_evidence.valid is False
    assert no_evidence.reason == "no_evidence"


def test_evidence_block_is_delimited_and_numbered() -> None:
    chunks = [chunk(1), chunk(2, title="Shipping")]
    block = evidence_block(chunks)

    assert block.startswith(EVIDENCE_OPEN)
    assert block.endswith(EVIDENCE_CLOSE)
    assert (
        f"[1] title: Returns | section: Returns > Refund window | chunk_id: {chunks[0].chunk_id}"
        in block
    )
    assert (
        f"[2] title: Shipping | section: Shipping > Refund window | "
        f"chunk_id: {chunks[1].chunk_id}" in block
    )
    assert "[/1]" in block and "[/2]" in block


def test_rewrite_detects_pronouns_and_ellipsis() -> None:
    assert needs_rewrite("Can I return it?") is True
    assert needs_rewrite("Do they accept gift cards?") is True
    assert needs_rewrite("What about final sale items?") is True
    assert needs_rewrite("And shipping costs?") is True
    assert needs_rewrite("What is your return window?") is False
    assert needs_rewrite("   ") is False


def test_rewrite_query_uses_recent_history_only_when_needed() -> None:
    history = ["What is your return window?", "What about final sale items?"]

    rewritten, used = rewrite_query("Can I return them?", history)
    assert used is True
    assert rewritten == (
        "What is your return window? What about final sale items? Can I return them?"
    )

    single, used_single = rewrite_query("Can I return them?", history, max_context_turns=1)
    assert used_single is True
    assert single == "What about final sale items? Can I return them?"

    plain, skipped = rewrite_query("How much is shipping?", history)
    assert skipped is False
    assert plain == "How much is shipping?"

    no_history, skipped_history = rewrite_query("Can I return it?", [])
    assert skipped_history is False
    assert no_history == "Can I return it?"

    empty, skipped_empty = rewrite_query("   ", history)
    assert skipped_empty is False
    assert empty == ""


def test_content_terms_remove_stopwords_and_stem() -> None:
    assert content_terms("How do customers request refunds?") == ["request", "refund"]
    assert content_terms("shipping stopped warranties") == ["ship", "stop", "warranty"]
    assert content_terms("class returns") == ["class", "return"]
    assert content_terms("What is it?") == []
    assert content_terms("POL-RET-30") == ["pol-ret-30"]


def test_lexical_coverage_counts_query_terms_in_text() -> None:
    assert lexical_coverage("return window", "The return window is 30 days.") == 1.0
    assert lexical_coverage("return window", "The return policy is strict.") == 0.5
    assert lexical_coverage("warranty", "Shipping takes 3 days.") == 0.0
    assert lexical_coverage("What is it?", "anything") == 0.0


def test_baseline_score_combines_coverage_and_normalized_dense() -> None:
    # Dense is clamped to [0.50, 0.90] before normalization.
    full_coverage = "return window"
    text = "return window policy"
    assert baseline_score(full_coverage, text, None) == 1.0
    assert baseline_score(full_coverage, text, 0.50) == 0.25
    assert baseline_score(full_coverage, text, 0.90) == 1.0
    assert baseline_score(full_coverage, text, 0.70) == 0.25 + 0.75 * 0.5
    assert baseline_score(full_coverage, text, 0.10) == 0.25
    assert baseline_score(full_coverage, text, 0.99) == 1.0
    # Coverage below 1.0 and dense above ceiling stays bounded for realistic inputs.
    partial = baseline_score("warranty return", "return window policy", 0.70)
    assert partial == 0.25 * 0.5 + 0.75 * 0.5
    assert 0.0 <= baseline_score("warranty", "shipping", 0.50) <= 1.0
