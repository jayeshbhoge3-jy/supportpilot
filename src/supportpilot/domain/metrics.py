"""Aggregated run/tool/escalation metrics (PRD 11.2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal


@dataclass(frozen=True)
class RunMetrics:
    """Database-derived metrics for ``/metrics`` (never PII)."""

    runs_total: int = 0
    runs_by_status: dict[str, int] = field(default_factory=dict)
    escalated_runs: int = 0
    fallback_runs: int = 0
    ttft_ms_sum: int = 0
    ttft_ms_count: int = 0
    latency_ms_sum: int = 0
    latency_ms_count: int = 0
    prompt_tokens_total: int = 0
    completion_tokens_total: int = 0
    cost_usd_shadow_total: Decimal = Decimal("0")
    tool_calls_by_outcome: dict[str, int] = field(default_factory=dict)
    denied_by_reason: dict[str, int] = field(default_factory=dict)
    escalations_by_reason: dict[str, int] = field(default_factory=dict)
    daily_tokens_used: int = 0
