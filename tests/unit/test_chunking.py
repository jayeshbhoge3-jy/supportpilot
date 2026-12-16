"""Structure-aware chunking and document parsing (PRD 5.4, FR-13)."""

from __future__ import annotations

from pathlib import Path

import pytest

from supportpilot.app.retrieval.chunking import (
    chunk_markdown,
    chunk_plain_text,
    count_tokens,
    extract_markdown_title,
    normalize_text,
)
from supportpilot.app.retrieval.parsing import (
    IngestRejected,
    humanize_stem,
    load_document,
    parse_chunks,
)


def _minimal_pdf(text: str, title: str = "Northlane Policy") -> bytes:
    def esc(value: str) -> str:
        return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    content = f"BT /F1 12 Tf 72 720 Td ({esc(text)}) Tj ET".encode("latin-1")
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


def test_markdown_heading_path_tracks_hierarchy() -> None:
    parsed = chunk_markdown(
        "# Returns\n\nIntro paragraph.\n\n"
        "## Refund window\n\nYou may request a return within 30 days.\n\n"
        "### Exclusions\n\nFinal sale items are excluded.\n",
    )

    assert parsed.title == "Returns"
    paths = [chunk.heading_path for chunk in parsed.chunks]
    assert paths == [
        "Returns",
        "Returns > Refund window",
        "Returns > Refund window > Exclusions",
    ]
    assert "within 30 days" in parsed.chunks[1].text
    assert [chunk.ordinal for chunk in parsed.chunks] == [0, 1, 2]
    assert all(chunk.token_count == count_tokens(chunk.text) for chunk in parsed.chunks)


def test_markdown_title_falls_back_when_missing_and_ignores_fences() -> None:
    assert extract_markdown_title("```\n# Not a title\n```\n\n# Real Title\n") == "Real Title"
    parsed = chunk_markdown("Just text without a heading.", fallback_title="Fallback")
    assert parsed.title == "Fallback"
    assert parsed.chunks[0].heading_path == "Fallback"


def test_fenced_code_heading_is_not_treated_as_heading() -> None:
    parsed = chunk_markdown(
        "# Guide\n\n## Snippet\n\n```bash\n# this is a comment, not a heading\necho hello\n```\n",
    )

    assert len(parsed.chunks) == 1
    assert parsed.chunks[0].heading_path == "Guide > Snippet"
    assert "# this is a comment, not a heading" in parsed.chunks[0].text
    assert "echo hello" in parsed.chunks[0].text


def test_long_list_item_and_table_row_are_never_split() -> None:
    long_item = "- " + " ".join(f"itemword{index}" for index in range(18))
    long_row = "| " + " | ".join(f"cellword{index}" for index in range(9)) + " |"
    text = (
        "# Policy\n\n"
        "## Rules\n\n"
        f"{long_item}\n"
        "- short second item\n\n"
        "| Column A | Column B |\n"
        "| --- | --- |\n"
        f"{long_row}\n"
        "| shorter | row |\n"
    )

    parsed = chunk_markdown(text, target_tokens=8, overlap_tokens=2)

    assert any(long_item in chunk.text for chunk in parsed.chunks)
    assert any(long_row in chunk.text for chunk in parsed.chunks)
    for chunk in parsed.chunks:
        # A chunk ending mid-row or mid-item would contain a prefix of the marker
        # without the closing marker.
        if "| cellword0" in chunk.text:
            assert long_row in chunk.text
        if "- itemword0" in chunk.text:
            assert long_item in chunk.text
    assert all(chunk.heading_path == "Policy > Rules" for chunk in parsed.chunks)


def test_list_item_continuation_lines_stay_attached() -> None:
    parsed = chunk_markdown(
        "# Policy\n\n## Steps\n\n- First line of the item\n  continuation line\n- Second item\n",
        target_tokens=100,
    )
    assert len(parsed.chunks) == 1
    assert "- First line of the item\n  continuation line" in parsed.chunks[0].text


def test_overlap_carries_tail_of_previous_paragraph() -> None:
    first = "one two three four five six seven eight nine ten eleven twelve"
    second = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    parsed = chunk_markdown(
        f"# Guide\n\n{first}\n\n{second}\n",
        target_tokens=20,
        overlap_tokens=5,
    )

    assert len(parsed.chunks) == 2
    overlap = "eight nine ten eleven twelve"
    assert parsed.chunks[0].text.endswith(overlap)
    assert parsed.chunks[1].text.startswith(overlap)
    assert second in parsed.chunks[1].text
    assert parsed.chunks[1].token_count == 5 + 12


def test_overlap_never_splits_a_list_item_or_table_row() -> None:
    parsed = chunk_markdown(
        "# Guide\n\n"
        "## Rules\n\n"
        "- " + " ".join(f"word{index}" for index in range(10)) + "\n\n"
        "- " + " ".join(f"other{index}" for index in range(10)) + "\n",
        target_tokens=12,
        overlap_tokens=5,
    )
    assert len(parsed.chunks) == 2
    # A list item larger than the overlap budget is not trimmed into a second chunk.
    tail_words = parsed.chunks[0].text.split()[-5:]
    assert not parsed.chunks[1].text.startswith(" ".join(tail_words))


def test_everything_in_one_section_stays_together_under_budget() -> None:
    parsed = chunk_markdown("# Shipping\n\n## Rates\n\nStandard is $4.99.\n\nExpress is $12.99.\n")
    assert len(parsed.chunks) == 1
    assert parsed.chunks[0].token_count < 400
    assert "Standard is $4.99." in parsed.chunks[0].text
    assert "Express is $12.99." in parsed.chunks[0].text


def test_plain_text_uses_title_as_heading_path() -> None:
    parsed = chunk_plain_text(
        "First paragraph with several words.\n\nSecond paragraph here.",
        title="Plain Policy",
    )
    assert parsed.title == "Plain Policy"
    assert all(chunk.heading_path == "Plain Policy" for chunk in parsed.chunks)
    assert len(parsed.chunks) == 1


def test_normalize_text_collapses_blanks_and_strips_page_markers() -> None:
    raw = "\r\n\r\nIntro line  \r\n\r\n\r\nPage 1 of 2\r\n12\r\nBody line\r\n\r\n"
    cleaned = normalize_text(raw, strip_page_markers=True)
    assert cleaned == "Intro line\n\nBody line"
    assert normalize_text("a\r\n\r\n\r\nb") == "a\n\nb"


def test_empty_document_produces_no_chunks() -> None:
    parsed = chunk_markdown("", fallback_title="Empty")
    assert parsed.chunks == ()
    assert parsed.title == "Empty"


def test_humanize_stem() -> None:
    assert humanize_stem("shipping-rates.txt") == "Shipping Rates"
    assert humanize_stem("return_window.md") == "Return Window"
    assert Path("kb/returns.md").stem == "returns"


def test_load_document_markdown_and_text(tmp_path: Path) -> None:
    md = tmp_path / "returns.md"
    md.write_text("# Returns\n\nWithin 30 days.", encoding="utf-8")
    document = load_document(md, source_path="kb/returns.md", max_bytes=1024)
    assert document.title == "Returns"
    assert document.source_path == "kb/returns.md"
    assert document.suffix == ".md"
    assert document.text == "# Returns\n\nWithin 30 days."

    txt = tmp_path / "shipping-rates.txt"
    txt.write_text("Standard shipping costs $4.99.", encoding="utf-8")
    plain = load_document(txt, source_path="kb/shipping-rates.txt", max_bytes=1024)
    assert plain.title == "Shipping Rates"
    assert parse_chunks(plain).chunks[0].heading_path == "Shipping Rates"


def test_load_document_pdf_extracts_text_and_metadata(tmp_path: Path) -> None:
    pdf = tmp_path / "warranty.pdf"
    pdf.write_bytes(_minimal_pdf("Warranty covers defects for 12 months.", title="Warranty PDF"))
    document = load_document(pdf, source_path="kb/warranty.pdf", max_bytes=4096)
    assert document.suffix == ".pdf"
    assert document.title == "Warranty PDF"
    assert "Warranty covers defects for 12 months." in document.text
    parsed = parse_chunks(document)
    assert parsed.title == "Warranty PDF"
    assert parsed.chunks
    assert parsed.chunks[0].heading_path == "Warranty PDF"


def test_load_document_rejects_bad_inputs(tmp_path: Path) -> None:
    big = tmp_path / "big.txt"
    big.write_text("x" * 100, encoding="utf-8")
    with pytest.raises(IngestRejected) as too_large:
        load_document(big, source_path="big.txt", max_bytes=10)
    assert too_large.value.reason == "file_too_large"

    unknown = tmp_path / "notes.docx"
    unknown.write_text("hello", encoding="utf-8")
    with pytest.raises(IngestRejected) as unsupported:
        load_document(unknown, source_path="notes.docx", max_bytes=1024)
    assert unsupported.value.reason == "unsupported_type"

    bad_utf8 = tmp_path / "broken.txt"
    bad_utf8.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(IngestRejected) as encoding:
        load_document(bad_utf8, source_path="broken.txt", max_bytes=1024)
    assert encoding.value.reason == "invalid_encoding"

    missing = tmp_path / "missing.md"
    with pytest.raises(IngestRejected) as unreadable:
        load_document(missing, source_path="missing.md", max_bytes=1024)
    assert unreadable.value.reason == "unreadable"
