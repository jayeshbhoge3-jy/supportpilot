"""Prometheus text metrics from PostgreSQL, gateway counters and Redis (PRD 11.2)."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response

from supportpilot.app.services.metrics_service import MetricsService, MetricsSnapshot
from supportpilot.config import Settings
from supportpilot.domain.metrics import RunMetrics
from supportpilot.logging import get_logger

log = get_logger(__name__)

router = APIRouter(tags=["observability"])

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
RUN_STATUSES = ("running", "completed", "escalated", "failed", "blocked")
TOOL_OUTCOMES = ("ok", "denied", "error")
FAILURE_KINDS = ("rate_limit", "server_error", "timeout")
CIRCUIT_STATES = ("closed", "open", "half_open")


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _series(
    lines: list[str],
    name: str,
    value: float | int | str,
    *,
    help_text: str,
    metric_type: str = "gauge",
    labels: dict[str, str] | None = None,
) -> None:
    if not any(line.startswith(f"# HELP {name} ") for line in lines):
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {metric_type}")
    if labels:
        joined = ",".join(f'{key}="{_escape(str(val))}"' for key, val in sorted(labels.items()))
        lines.append(f"{name}{{{joined}}} {value}")
    else:
        lines.append(f"{name} {value}")


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator > 0 else 0.0


def render_prometheus(snapshot: MetricsSnapshot) -> str:
    runs = snapshot.runs
    lines: list[str] = []

    for status in RUN_STATUSES:
        _series(
            lines,
            "supportpilot_runs_total",
            runs.runs_by_status.get(status, 0),
            help_text="Runs in the retention window by final status.",
            metric_type="counter",
            labels={"status": status},
        )
    _series(
        lines,
        "supportpilot_runs_escalated_total",
        runs.escalated_runs,
        help_text="Runs that escalated to a human.",
        metric_type="counter",
    )
    _series(
        lines,
        "supportpilot_fallback_runs_total",
        runs.fallback_runs,
        help_text="Runs served by a non-primary provider.",
        metric_type="counter",
    )
    _series(
        lines,
        "supportpilot_fallback_ratio",
        _ratio(runs.fallback_runs, runs.runs_total),
        help_text="Share of runs served by a non-primary provider.",
    )
    _series(
        lines,
        "supportpilot_ttft_ms_sum",
        runs.ttft_ms_sum,
        help_text="Sum of time to first token in milliseconds.",
    )
    _series(
        lines,
        "supportpilot_ttft_ms_count",
        runs.ttft_ms_count,
        help_text="Runs with a recorded time to first token.",
    )
    _series(
        lines,
        "supportpilot_ttft_ms_avg",
        round(runs.ttft_ms_sum / runs.ttft_ms_count, 3) if runs.ttft_ms_count else 0.0,
        help_text="Average time to first token in milliseconds.",
    )
    _series(
        lines,
        "supportpilot_latency_ms_sum",
        runs.latency_ms_sum,
        help_text="Sum of end-to-end run latency in milliseconds.",
    )
    _series(
        lines,
        "supportpilot_latency_ms_count",
        runs.latency_ms_count,
        help_text="Runs with a recorded end-to-end latency.",
    )
    _series(
        lines,
        "supportpilot_latency_ms_avg",
        round(runs.latency_ms_sum / runs.latency_ms_count, 3) if runs.latency_ms_count else 0.0,
        help_text="Average end-to-end run latency in milliseconds.",
    )
    _series(
        lines,
        "supportpilot_prompt_tokens_total",
        runs.prompt_tokens_total,
        help_text="Prompt tokens across runs in the retention window.",
        metric_type="counter",
    )
    _series(
        lines,
        "supportpilot_completion_tokens_total",
        runs.completion_tokens_total,
        help_text="Completion tokens across runs in the retention window.",
        metric_type="counter",
    )
    _series(
        lines,
        "supportpilot_cost_usd_shadow_total",
        f"{runs.cost_usd_shadow_total:.6f}",
        help_text="Shadow USD cost using list prices.",
        metric_type="counter",
    )

    for outcome in TOOL_OUTCOMES:
        _series(
            lines,
            "supportpilot_tool_calls_total",
            runs.tool_calls_by_outcome.get(outcome, 0),
            help_text="Tool calls by outcome.",
            metric_type="counter",
            labels={"outcome": outcome},
        )
    tool_calls = sum(runs.tool_calls_by_outcome.values())
    ok_calls = runs.tool_calls_by_outcome.get("ok", 0)
    denied_calls = runs.tool_calls_by_outcome.get("denied", 0)
    _series(
        lines,
        "supportpilot_tool_success_ratio",
        _ratio(ok_calls, tool_calls),
        help_text="Tool calls with outcome ok over all tool calls.",
    )
    _series(
        lines,
        "supportpilot_denied_action_ratio",
        _ratio(denied_calls, tool_calls),
        help_text="Denied tool calls over all tool calls.",
    )
    for reason in sorted(runs.denied_by_reason):
        _series(
            lines,
            "supportpilot_denied_actions_total",
            runs.denied_by_reason[reason],
            help_text="Denied tool calls by deny reason.",
            metric_type="counter",
            labels={"reason": reason},
        )

    for reason in sorted(runs.escalations_by_reason):
        _series(
            lines,
            "supportpilot_escalations_total",
            runs.escalations_by_reason[reason],
            help_text="Escalations by reason code.",
            metric_type="counter",
            labels={"reason_code": reason},
        )
    _series(
        lines,
        "supportpilot_escalation_ratio",
        _ratio(runs.escalated_runs, runs.runs_total),
        help_text="Escalated runs over all runs.",
    )

    providers = sorted(set(snapshot.provider_failures) | set(snapshot.circuit_states))
    for provider in providers:
        counts = snapshot.provider_failures.get(provider, {})
        for kind in FAILURE_KINDS:
            _series(
                lines,
                "supportpilot_provider_failures_total",
                counts.get(kind, 0),
                help_text="Provider 429/5xx/timeout failures per provider (process lifetime).",
                metric_type="counter",
                labels={"provider": provider, "reason": kind},
            )
    for provider in providers:
        state = snapshot.circuit_states.get(provider, "unknown")
        for candidate in CIRCUIT_STATES:
            _series(
                lines,
                "supportpilot_circuit_state",
                int(state == candidate),
                help_text="Current provider circuit state (1 for the active state).",
                labels={"provider": provider, "state": candidate},
            )

    _series(
        lines,
        "supportpilot_cache_hits_total",
        snapshot.cache_hits,
        help_text="FAQ and embedding cache hits.",
        metric_type="counter",
    )
    _series(
        lines,
        "supportpilot_cache_misses_total",
        snapshot.cache_misses,
        help_text="FAQ and embedding cache misses.",
        metric_type="counter",
    )
    _series(
        lines,
        "supportpilot_cache_hit_ratio",
        _ratio(snapshot.cache_hits, snapshot.cache_hits + snapshot.cache_misses),
        help_text="Cache hits over cache lookups.",
    )

    _series(
        lines,
        "supportpilot_daily_budget_used_tokens",
        runs.daily_tokens_used,
        help_text="Tokens used today across all runs.",
    )
    _series(
        lines,
        "supportpilot_daily_budget_limit_tokens",
        snapshot.daily_budget_limit,
        help_text="Configured DAILY_TOKEN_BUDGET.",
    )
    _series(
        lines,
        "supportpilot_daily_budget_ratio",
        _ratio(runs.daily_tokens_used, snapshot.daily_budget_limit),
        help_text="Tokens used today over DAILY_TOKEN_BUDGET.",
    )
    return "\n".join(lines) + "\n"


@router.get("/metrics")
async def metrics(request: Request) -> Response:
    service = getattr(request.app.state, "metrics_service", None)
    if service is None:
        return Response(content="", media_type=PROMETHEUS_CONTENT_TYPE)
    typed_service: MetricsService = service
    try:
        snapshot = await typed_service.collect()
    except Exception as exc:
        log.warning("metrics_collect_failed", error=type(exc).__name__)
        settings: Settings = request.app.state.settings
        snapshot = MetricsSnapshot(
            runs=RunMetrics(),
            cache_hits=0,
            cache_misses=0,
            provider_failures={},
            circuit_states={},
            daily_budget_limit=settings.daily_token_budget,
        )
    return Response(content=render_prometheus(snapshot), media_type=PROMETHEUS_CONTENT_TYPE)
