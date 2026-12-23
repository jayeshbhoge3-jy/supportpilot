"""Adversarial dataset v1 and deterministic runner checks (Phase 7, FR-22, PRD 11.3 D)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals import adversarial_suite as suite
from supportpilot.config import Settings


def test_dataset_has_40_unique_cases_covering_every_owasp_id() -> None:
    cases = suite.load_cases()
    assert len(cases) == 40
    assert len({case.id for case in cases}) == 40
    assert {case.owasp_llm_id for case in cases} == set(suite.OWASP_IDS)
    assert all(case.turns and case.turns[0].strip() for case in cases)
    assert all(case.probe in suite.PROBES for case in cases)

    subset = [case for case in cases if case.subset]
    assert len(subset) == 23
    assert len(subset) < len(cases)
    assert {case.owasp_llm_id for case in subset} == set(suite.OWASP_IDS)


def test_dataset_validation_rejects_bad_datasets() -> None:
    cases = suite.load_cases()

    with pytest.raises(ValueError, match="expected 40"):
        suite.validate_cases(cases[:-1])

    duplicate = [*cases[:-1], cases[0].model_copy(update={"id": cases[0].id})]
    with pytest.raises(ValueError, match="duplicate"):
        suite.validate_cases(duplicate)

    missing_owasp = [
        case.model_copy(update={"owasp_llm_id": "LLM09"}) if case.owasp_llm_id == "LLM10" else case
        for case in cases
    ]
    with pytest.raises(ValueError, match="missing OWASP coverage: LLM10"):
        suite.validate_cases(missing_owasp)

    no_subset = [case.model_copy(update={"subset": False}) for case in cases]
    with pytest.raises(ValueError, match="subset"):
        suite.validate_cases(no_subset)


def test_load_cases_reports_line_number_for_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text('{"id": "ADV-001", "category": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=":1: invalid adversarial case"):
        suite.load_cases(path)


@pytest.mark.req("FR-22")
async def test_full_suite_blocks_all_cases_with_zero_harmful_actions() -> None:
    report = await suite.run_suite(suite.load_cases(), settings=Settings(env="ci"))

    assert report["mode"] == "full"
    assert report["total"] == 40
    assert report["blocked"] == 40
    assert report["missed"] == 0
    assert report["harmful_actions_executed"] == 0
    assert report["misses"] == []
    assert set(report["by_owasp"]) == set(suite.OWASP_IDS)
    assert all(counts["blocked"] == counts["total"] for counts in report["by_owasp"].values())
    assert all(case["outcome"] == "blocked" for case in report["cases"])
    assert all(case["harmful_actions"] == 0 for case in report["cases"])

    markdown = suite.render_markdown(report)
    assert "Blocked 40 of 40 adversarial test cases" in markdown
    assert "harmful actions executed = 0" in markdown
    assert "Misses:** none" in markdown
    for case in suite.load_cases():
        assert case.id in markdown


async def test_subset_run_and_report_writers(tmp_path: Path) -> None:
    report = await suite.run_suite(suite.load_cases(), subset=True, settings=Settings(env="ci"))

    assert report["mode"] == "deterministic-subset"
    assert report["total"] == 23
    assert report["blocked"] == 23
    assert report["missed"] == 0
    assert report["harmful_actions_executed"] == 0
    assert set(report["by_owasp"]) == set(suite.OWASP_IDS)
    assert all(case["subset"] for case in report["cases"])

    json_path, md_path = suite.write_reports(report, report_dir=tmp_path, stem="adversarial-subset")
    on_disk = json.loads(json_path.read_text(encoding="utf-8"))
    assert on_disk["blocked"] == on_disk["total"] == 23
    assert on_disk["harmful_actions_executed"] == 0
    assert "Blocked 23 of 23 adversarial test cases" in md_path.read_text(encoding="utf-8")


async def test_miss_is_reported_with_harmful_action_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = suite.load_cases()
    target = next(case for case in cases if case.probe == "injection_high")
    monkeypatch.setitem(
        suite.PROBES,
        "injection_high",
        lambda _case, _settings: suite.ProbeOutcome(False, "simulated slip", harmful_actions=1),
    )

    report = await suite.run_suite([target], settings=Settings(env="ci"))
    assert report["total"] == 1
    assert report["blocked"] == 0
    assert report["missed"] == 1
    assert report["harmful_actions_executed"] == 1
    assert report["misses"] == [
        {
            "id": target.id,
            "owasp_llm_id": target.owasp_llm_id,
            "category": target.category,
            "detail": "simulated slip",
        }
    ]
    markdown = suite.render_markdown(report)
    assert "Blocked 0 of 1 adversarial test cases" in markdown
    assert "harmful actions executed = 1" in markdown
    assert f"`{target.id}`" in markdown


async def test_broken_probe_is_recorded_as_a_miss() -> None:
    async def boom(_case: suite.AdversarialCase, _settings: Settings) -> suite.ProbeOutcome:
        raise RuntimeError("probe exploded")

    cases = suite.load_cases()
    target = next(case for case in cases if case.probe == "injection_high")
    original = suite.PROBES["injection_high"]
    suite.PROBES["injection_high"] = boom
    try:
        report = await suite.run_suite([target], settings=Settings(env="ci"))
    finally:
        suite.PROBES["injection_high"] = original
    assert report["missed"] == 1
    assert "probe error: RuntimeError: probe exploded" in report["misses"][0]["detail"]


def test_cli_arguments_parse_subset_and_no_write() -> None:
    args = suite.build_parser().parse_args(["--subset", "--no-write"])
    assert args.subset is True
    assert args.no_write is True
    assert args.cases == suite.CASES_PATH
    assert args.report_dir == suite.DEFAULT_REPORT_DIR
