"""Combined answer confidence (PRD 6.5).

Three independent signals feed the final gate:

* ``c_intent`` - classifier JSON confidence.
* ``c_evidence`` - policy questions use the grounding score (the cross-encoder
  top score mapped through a logistic curve when reranking is on, otherwise the
  already-normalised baseline score). Actions use tool success.
* ``c_verify`` - deterministic output rules (valid citations, no PII, no
  unauthorised promise).

``combined = 0.4 * c_intent + 0.4 * c_evidence + 0.2 * c_verify`` and a reply is
sent only when the combined score reaches ``T_conf``. Hard triggers (explicit
request, guardrail, tool failure, sentiment, over-limit refunds, budgets and
provider outages) are evaluated before this gate and cannot be outvoted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

WEIGHT_INTENT = 0.4
WEIGHT_EVIDENCE = 0.4
WEIGHT_VERIFY = 0.2

DEFAULT_T_CONF = 0.65
"""Fallback when a caller has no Settings; the graph always passes ``t_conf``."""

_INTERNAL_DENIALS = frozenset(
    {
        "confirmation_missing",
        "invalid_arguments",
        "one_write_at_a_time",
        "tool_unavailable",
        "unknown_tool",
    }
)


@dataclass(frozen=True)
class ConfidenceBreakdown:
    intent: float
    evidence: float
    verify: float
    combined: float
    threshold: float
    passed: bool

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "c_intent": round(self.intent, 4),
            "c_evidence": round(self.evidence, 4),
            "c_verify": round(self.verify, 4),
            "combined": round(self.combined, 4),
            "threshold": self.threshold,
            "passed": self.passed,
        }


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


RERANK_SCALE = 1.5
"""Logistic temperature for cross-encoder logits (calibrated in Phase 6)."""


def logistic(value: float) -> float:
    """Numerically stable logistic for logits in the reranker's range."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-min(value, 60.0)))
    exponent = math.exp(max(value, -60.0))
    return exponent / (1.0 + exponent)


def rerank_to_unit(score: float, *, center: float, scale: float = RERANK_SCALE) -> float:
    """Map an unbounded cross-encoder logit to 0..1.

    The curve is centred on the calibrated grounding threshold so the decision
    boundary is 0.5 evidence: comfortably above it is strong evidence, and a
    score below it is rejected by the grounding gate before confidence matters.
    The baseline scorer is already normalised and does not use this.
    """
    return logistic((score - center) / scale)


def evidence_confidence(
    retrieval: dict[str, Any],
    *,
    policy_flow: bool,
    tool_results: list[dict[str, Any]] | None = None,
    rerank_ground: float = 0.0,
) -> float:
    if policy_flow:
        if bool(retrieval.get("not_found")):
            return 0.0
        best = float(retrieval.get("best_score") or 0.0)
        if retrieval.get("reranked"):
            return rerank_to_unit(best, center=rerank_ground)
        return clamp(best)
    results = tool_results or []
    if not results:
        # Chitchat and clarifying questions do not need retrieved evidence.
        return 1.0
    if any(bool(item.get("ok")) for item in results):
        return 1.0
    # A deterministic business denial (unknown order/ticket, ineligible refund)
    # is trusted evidence for the answer; internal/argument denials are not.
    for item in results:
        if item.get("outcome") == "denied" and item.get("reason") not in _INTERNAL_DENIALS:
            return 1.0
    return 0.0


def combine(
    *,
    intent: float,
    evidence: float,
    verify: float,
    threshold: float = DEFAULT_T_CONF,
) -> ConfidenceBreakdown:
    combined = (
        WEIGHT_INTENT * clamp(intent)
        + WEIGHT_EVIDENCE * clamp(evidence)
        + WEIGHT_VERIFY * clamp(verify)
    )
    return ConfidenceBreakdown(
        intent=clamp(intent),
        evidence=clamp(evidence),
        verify=clamp(verify),
        combined=round(combined, 6),
        threshold=threshold,
        passed=combined >= threshold,
    )
