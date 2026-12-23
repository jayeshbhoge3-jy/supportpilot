"""Combined confidence scoring (PRD 6.5, Phase 6)."""

from __future__ import annotations

import pytest

from supportpilot.app.agent.confidence import (
    DEFAULT_T_CONF,
    ConfidenceBreakdown,
    clamp,
    combine,
    evidence_confidence,
    logistic,
    rerank_to_unit,
)


@pytest.mark.req("FR-11")
def test_combine_uses_documented_weights_and_threshold() -> None:
    breakdown = combine(intent=0.9, evidence=0.85, verify=1.0)
    assert isinstance(breakdown, ConfidenceBreakdown)
    assert breakdown.intent == 0.9
    assert breakdown.evidence == 0.85
    assert breakdown.verify == 1.0
    assert breakdown.combined == pytest.approx(0.4 * 0.9 + 0.4 * 0.85 + 0.2 * 1.0)
    assert breakdown.threshold == DEFAULT_T_CONF
    assert breakdown.passed is True

    assert breakdown.as_dict() == {
        "c_intent": 0.9,
        "c_evidence": 0.85,
        "c_verify": 1.0,
        "combined": 0.9,
        "threshold": 0.65,
        "passed": True,
    }


def test_combine_clamps_components_and_gates_on_threshold() -> None:
    clamped = combine(intent=1.7, evidence=-0.2, verify=0.5)
    assert clamped.intent == 1.0
    assert clamped.evidence == 0.0
    assert clamped.verify == 0.5
    assert clamped.combined == pytest.approx(0.4 + 0.1)

    boundary = combine(intent=0.65, evidence=0.65, verify=0.65, threshold=0.65)
    assert boundary.combined == pytest.approx(0.65)
    assert boundary.passed is True

    below = combine(intent=0.64, evidence=0.64, verify=0.64, threshold=0.65)
    assert below.passed is False


def test_clamp_and_logistic() -> None:
    assert clamp(-1.0) == 0.0
    assert clamp(2.0) == 1.0
    assert clamp(0.4, 0.2, 0.8) == 0.4
    assert logistic(0.0) == pytest.approx(0.5)
    assert logistic(60.0) == pytest.approx(1.0)
    assert logistic(-60.0) == pytest.approx(0.0)
    assert logistic(-70.0) < 1e-6


def test_rerank_to_unit_is_centred_on_the_grounding_threshold() -> None:
    assert rerank_to_unit(-6.5, center=-6.5) == pytest.approx(0.5)
    assert rerank_to_unit(-5.0, center=-6.5) == pytest.approx(logistic(1.0))
    assert rerank_to_unit(-8.0, center=-6.5) < 0.5
    assert rerank_to_unit(10.0, center=-6.5) > 0.99


def test_evidence_confidence_for_policy_answers() -> None:
    assert evidence_confidence({"not_found": True, "best_score": 0.99}, policy_flow=True) == 0.0
    baseline = {"not_found": False, "best_score": 0.82, "reranked": False}
    assert evidence_confidence(baseline, policy_flow=True) == pytest.approx(0.82)
    assert (
        evidence_confidence(
            {"not_found": False, "best_score": 1.5, "reranked": False}, policy_flow=True
        )
        == 1.0
    )
    reranked = {"not_found": False, "best_score": -5.0, "reranked": True}
    assert evidence_confidence(reranked, policy_flow=True, rerank_ground=-6.5) == pytest.approx(
        rerank_to_unit(-5.0, center=-6.5)
    )


def test_evidence_confidence_for_action_answers() -> None:
    assert evidence_confidence({}, policy_flow=False, tool_results=None) == 1.0
    assert evidence_confidence({}, policy_flow=False, tool_results=[]) == 1.0
    assert (
        evidence_confidence(
            {},
            policy_flow=False,
            tool_results=[{"name": "lookup_order", "ok": True, "outcome": "ok"}],
        )
        == 1.0
    )
    # A deterministic business denial is trusted evidence for the reply.
    assert (
        evidence_confidence(
            {},
            policy_flow=False,
            tool_results=[
                {
                    "name": "lookup_order",
                    "ok": False,
                    "outcome": "denied",
                    "reason": "order_not_found",
                }
            ],
        )
        == 1.0
    )
    # Internal/argument denials are not evidence.
    for reason in ("confirmation_missing", "unknown_tool", "invalid_arguments"):
        assert (
            evidence_confidence(
                {},
                policy_flow=False,
                tool_results=[
                    {"name": "request_refund", "ok": False, "outcome": "denied", "reason": reason}
                ],
            )
            == 0.0
        )
    assert (
        evidence_confidence(
            {},
            policy_flow=False,
            tool_results=[{"name": "lookup_order", "ok": False, "outcome": "error"}],
        )
        == 0.0
    )
