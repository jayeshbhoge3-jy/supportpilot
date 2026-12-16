"""Knowledge-base corpus invariants and consistency with `policy_rules` (PRD Phase 5)."""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path

from supportpilot.app.retrieval.parsing import (
    SUPPORTED_SUFFIXES,
    load_document,
    parse_chunks,
)
from supportpilot.config import PROJECT_ROOT, Settings
from supportpilot.domain.policy import POLICY_RULES

KB_DIR = PROJECT_ROOT / "kb"
POLICY_CODE = re.compile(r"\bPOL-[A-Z]+-\d+\b")


def ingested_documents() -> list[Path]:
    documents: list[Path] = []
    for path in sorted(KB_DIR.rglob("*"), key=lambda item: item.as_posix()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        relative = path.relative_to(KB_DIR)
        if any(part.startswith(("_", ".")) for part in relative.parts):
            continue
        documents.append(path)
    return documents


def read_doc(name: str) -> str:
    return (KB_DIR / name).read_text(encoding="utf-8")


def test_corpus_has_thirty_ingestible_markdown_documents() -> None:
    documents = ingested_documents()
    assert len(documents) == 30
    assert all(path.suffix == ".md" for path in documents)
    assert not any("_outdated" in path.parts for path in documents)

    settings = Settings(env="ci")
    for path in documents:
        source_path = f"kb/{path.relative_to(KB_DIR).as_posix()}"
        document = load_document(path, source_path=source_path, max_bytes=settings.max_upload_bytes)
        assert document.title
        parsed = parse_chunks(document)
        assert parsed.chunks, source_path
        assert all(chunk.heading_path and chunk.text.strip() for chunk in parsed.chunks)
        assert all(chunk.token_count <= 400 for chunk in parsed.chunks), source_path


def test_policy_codes_are_unique_to_one_document() -> None:
    occurrences: dict[str, set[str]] = {}
    for path in ingested_documents():
        for code in POLICY_CODE.findall(path.read_text(encoding="utf-8")):
            occurrences.setdefault(code, set()).add(path.name)

    assert set(occurrences) == {"POL-RET-30", "POL-SHIP-05"}
    assert occurrences["POL-RET-30"] == {"returns.md"}
    assert occurrences["POL-SHIP-05"] == {"shipping.md"}
    assert all(len(documents) == 1 for documents in occurrences.values())


def test_policy_numbers_match_policy_rules() -> None:
    window_days = int(str(POLICY_RULES["refund_window_days"][0]))
    required_status = str(POLICY_RULES["refund_requires_status"][0])
    auto_limit = Decimal(str(POLICY_RULES["refund_auto_limit"][0]))
    human_limit = Decimal(str(POLICY_RULES["refund_human_limit"][0]))
    daily_cap = Decimal(str(POLICY_RULES["refund_daily_cap"][0]))
    ttl_minutes = int(str(POLICY_RULES["confirmation_ttl_minutes"][0]))
    final_sale_excluded = bool(POLICY_RULES["final_sale_excluded"][0])
    assert final_sale_excluded is True

    returns = read_doc("returns.md")
    return_window = read_doc("return-window.md")
    refunds = read_doc("refunds.md")
    returns_refunds = read_doc("returns-refunds.md")
    final_sale = read_doc("final-sale.md")

    for name, text in [
        ("returns.md", returns),
        ("return-window.md", return_window),
        ("returns-refunds.md", returns_refunds),
    ]:
        assert f"{window_days} days" in text, name
    assert f"{window_days}-day window" in returns
    assert f"must be {required_status}" in returns
    assert f"{required_status} status" in return_window
    assert "Final sale items are excluded" in returns
    assert "cannot be returned or refunded" in final_sale

    auto_text = f"${auto_limit:.2f}"
    human_text = f"${human_limit:.2f}"
    daily_text = f"${daily_cap:.2f}"
    for name, text in [
        ("refunds.md", refunds),
        ("returns.md", returns),
        ("returns-refunds.md", returns_refunds),
    ]:
        assert auto_text in text, name
        assert human_text in text, name
        assert daily_text in text, name
    assert f"{ttl_minutes} minutes" in refunds
    assert f"{ttl_minutes} minutes" in returns
    assert f"{ttl_minutes} minutes" in returns_refunds

    for path in ingested_documents():
        text = path.read_text(encoding="utf-8")
        assert "45 days" not in text, path.name
        assert "45-day" not in text, path.name


def test_outdated_fixture_is_skipped_and_conflicts_with_current_policy() -> None:
    outdated = KB_DIR / "_outdated" / "returns-v1.md"
    assert outdated.is_file()
    assert "_outdated" in outdated.relative_to(KB_DIR).parts
    assert outdated not in ingested_documents()

    old_text = outdated.read_text(encoding="utf-8")
    assert "45 days" in old_text
    assert "45 days" not in read_doc("returns.md")
    window_days = int(str(POLICY_RULES["refund_window_days"][0]))
    assert f"{window_days} days" in read_doc("returns.md")
