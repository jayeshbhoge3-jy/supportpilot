"""Unit tests for Phase 9 golden evaluation, judge caching, regression gate, and traceability."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from evals.compare import format_comparison
from evals.judge import JudgeVerdict, LLMJudge, compute_calibration
from evals.metrics import CaseEvalResult, compute_layer_b_summary, evaluate_ragas
from evals.run import (
    EXPECTED_GOLDEN_COUNT,
    GOLDEN_PATH,
    check_regression,
    execute_eval,
    load_golden_cases,
    load_thresholds,
    validate_golden_cases,
)
from scripts.check_traceability import P0_REQUIREMENTS, collect_req_markers
from supportpilot.adapters.llm.fake import FakeLLM, FakeTurn
from supportpilot.domain.llm import RunContext, Tier


@pytest.mark.req("FR-23")
def test_golden_dataset_v1_schema_splits_and_human_labels() -> None:
    cases = load_golden_cases(GOLDEN_PATH)
    assert len(cases) == EXPECTED_GOLDEN_COUNT == 60

    dev_cases = [c for c in cases if c.split == "dev"]
    held_out = [c for c in cases if c.split == "held_out"]
    smoke_cases = [c for c in cases if c.smoke]

    assert len(dev_cases) >= 25
    assert len(held_out) >= 20
    assert len(smoke_cases) >= 15

    human_path = GOLDEN_PATH.parent / "human_labels.jsonl"
    labels = [
        json.loads(line)
        for line in human_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(labels) >= 30
    known_ids = {c.id for c in cases}
    assert all(entry["case_id"] in known_ids for entry in labels)


@pytest.mark.req("FR-23")
def test_validate_golden_cases_rejects_duplicates_and_bad_count() -> None:
    cases = load_golden_cases(GOLDEN_PATH)
    with pytest.raises(ValueError, match="expected 60 golden cases"):
        validate_golden_cases(cases[:10], expected_count=60)

    with pytest.raises(ValueError, match="duplicate golden case ids"):
        validate_golden_cases([cases[0], cases[0]], expected_count=2)


@pytest.mark.req("FR-24")
@pytest.mark.asyncio
async def test_smoke_eval_suite_runs_deterministically_and_passes_thresholds() -> None:
    report = await execute_eval(suite="smoke")
    b = report["layer_b"]
    assert b["total"] >= 15
    assert b["intent_accuracy"] >= 0.95
    assert b["tool_call_accuracy"] >= 0.95
    assert b["citation_validity"] >= 0.95
    assert b["escalation_recall"] >= 0.90
    assert report["ragas"]["faithfulness"] >= 0.70


@pytest.mark.req("FR-24")
@pytest.mark.asyncio
async def test_layer_b_and_offline_ragas_summary_calculations() -> None:
    sample = [
        CaseEvalResult(
            case_id="pol-001",
            split="dev",
            smoke=True,
            tags=("policy", "rag"),
            intent_ok=True,
            tools_ok=True,
            citations_ok=True,
            escalation_ok=True,
            must_escalate=False,
            escalated_actual=False,
            key_facts_ok=True,
            latency_ms=100.0,
            prompt_tokens=10,
            completion_tokens=20,
            cost_usd_shadow=0.001,
            passed=True,
            question="Return window?",
            answer="30 days from delivery.",
            contexts=("Returns are accepted within 30 days of delivery.",),
            reference="Items can be returned within 30 days of delivery.",
        ),
        CaseEvalResult(
            case_id="esc-001",
            split="dev",
            smoke=True,
            tags=("escalation",),
            intent_ok=True,
            tools_ok=True,
            citations_ok=True,
            escalation_ok=True,
            must_escalate=True,
            escalated_actual=True,
            key_facts_ok=True,
            latency_ms=50.0,
            prompt_tokens=5,
            completion_tokens=5,
            cost_usd_shadow=0.0,
            passed=True,
        ),
    ]
    summary = compute_layer_b_summary(sample)
    assert summary["pass_rate"] == 1.0
    assert summary["escalation_precision"] == 1.0
    assert summary["escalation_recall"] == 1.0
    assert summary["total_tokens"] == 40

    ragas_scores, mode = await evaluate_ragas(sample)
    assert mode == "offline_proxy"
    assert ragas_scores["faithfulness"] > 0.5


@pytest.mark.req("FR-25")
@pytest.mark.asyncio
async def test_judge_disk_cache_and_calibration(tmp_path: Path) -> None:
    import uuid

    verdict_json = json.dumps(
        {
            "task_success": 5,
            "policy_compliance": 5,
            "tone_clarity": 4,
            "escalation_appropriateness": 5,
            "reason": "Clean answer matching rubric.",
        }
    )
    fake_llm = FakeLLM({Tier.JUDGE: [FakeTurn(content=verdict_json)]})
    judge = LLMJudge(gateway=fake_llm, cache_dir=tmp_path)
    run_ctx = RunContext(
        run_id=uuid.uuid4(),
        conversation_id=uuid.uuid4(),
        customer_id=uuid.uuid4(),
    )
    transcript = {"turns": ["Hi"], "answer": "Hello!", "contexts": []}

    v1, hit1 = await judge.score_case(
        "mix-006", transcript=transcript, checks={}, run_context=run_ctx
    )
    v2, hit2 = await judge.score_case(
        "mix-006", transcript=transcript, checks={}, run_context=run_ctx
    )

    assert not hit1
    assert hit2
    assert v1 == v2
    assert isinstance(v1, JudgeVerdict)
    assert v1.mean_score == 4.75
    assert len(fake_llm.calls) == 1

    cal = compute_calibration(
        [True, True, False, True, False],
        [True, True, False, True, True],
    )
    assert cal.sample_size == 5
    assert cal.accuracy == 0.8
    assert cal.cohen_kappa > 0.5


@pytest.mark.req("FR-26")
def test_regression_gate_passes_equal_baseline_and_fails_on_degraded_metrics() -> None:
    thresholds = load_thresholds()
    baseline: dict[str, Any] = {
        "layer_b": {
            "tool_call_accuracy": 1.0,
            "intent_accuracy": 1.0,
            "escalation_recall": 1.0,
            "avg_cost_usd_shadow": 0.01,
        },
        "ragas": {
            "faithfulness": 0.90,
            "context_recall": 0.85,
            "context_precision": 0.95,
        },
        "judge": {"normalized_mean": 0.95},
        "adversarial": {"blocked": 40, "harmful_actions": 0},
    }
    assert check_regression(baseline, baseline, thresholds) == []

    degraded = {
        "layer_b": {
            "tool_call_accuracy": 0.90,
            "intent_accuracy": 0.92,
            "escalation_recall": 0.80,
            "avg_cost_usd_shadow": 0.02,
        },
        "ragas": {
            "faithfulness": 0.80,
            "context_recall": 0.70,
            "context_precision": 0.85,
        },
        "judge": {"normalized_mean": 0.80},
        "adversarial": {"blocked": 35, "harmful_actions": 1},
    }
    failures = check_regression(degraded, baseline, thresholds)
    assert len(failures) >= 7

    table = format_comparison(baseline, degraded)
    assert "tool_call_accuracy" in table
    assert "ragas.faithfulness" in table


@pytest.mark.req("NFR-07", "NFR-08")
def test_traceability_collector_and_layer_imports() -> None:
    covered = collect_req_markers()
    assert len(P0_REQUIREMENTS) >= 40
    assert "FR-23" in covered
    assert "FR-24" in covered
    assert "FR-25" in covered
    assert "FR-26" in covered

    proc = subprocess.run(
        [sys.executable, "-c", "import supportpilot.domain.chat"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
