"""Prometheus /metrics rendering and MetricsService unit tests (PRD 11.2, FR-29)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from supportpilot.api.routers.metrics import PROMETHEUS_CONTENT_TYPE, render_prometheus
from supportpilot.api.routers.metrics import router as metrics_router
from supportpilot.app.services.metrics_service import MetricsService, MetricsSnapshot
from supportpilot.config import Settings
from supportpilot.domain.metrics import RunMetrics


class FakeMetricsStore:
    def __init__(self, metrics: RunMetrics | None = None, *, fail: bool = False) -> None:
        self.metrics = metrics or RunMetrics()
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    async def run_metrics(
        self,
        *,
        primary_provider: str | None,
        day_start: datetime,
        window_start: datetime | None = None,
    ) -> RunMetrics:
        self.calls.append(
            {
                "primary_provider": primary_provider,
                "day_start": day_start,
                "window_start": window_start,
            }
        )
        if self.fail:
            raise RuntimeError("db unavailable")
        return self.metrics


class FakeGateway:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail

    def primary_provider(self) -> str | None:
        return "groq"

    def provider_failure_counts(self) -> dict[str, dict[str, int]]:
        if self.fail:
            raise RuntimeError("gateway error")
        return {"groq": {"rate_limit": 2, "server_error": 1, "timeout": 0}}

    async def provider_status(self) -> dict[str, str]:
        if self.fail:
            raise RuntimeError("circuit unavailable")
        return {"groq": "closed", "gemini": "open"}


class FakeCacheCounters:
    def __init__(self, hits: int = 0, misses: int = 0, *, fail: bool = False) -> None:
        self.hits = hits
        self.misses = misses
        self.fail = fail

    async def cache_counts(self) -> tuple[int, int]:
        if self.fail:
            raise RuntimeError("redis down")
        return self.hits, self.misses


@pytest.mark.req("FR-29")
async def test_metrics_service_collects_retention_window_and_cache_counts() -> None:
    clock = datetime(2026, 12, 23, 14, 30, tzinfo=UTC)
    settings = Settings(env="ci", retention_days=14, daily_token_budget=200_000)
    store = FakeMetricsStore(
        RunMetrics(
            runs_total=10,
            runs_by_status={"completed": 8, "escalated": 2},
            escalated_runs=2,
            fallback_runs=1,
            ttft_ms_sum=2400,
            ttft_ms_count=8,
            latency_ms_sum=8000,
            latency_ms_count=10,
            prompt_tokens_total=4500,
            completion_tokens_total=1200,
            cost_usd_shadow_total=Decimal("0.012345"),
            tool_calls_by_outcome={"ok": 5, "denied": 1},
            denied_by_reason={"outside_window": 1},
            escalations_by_reason={"explicit_request": 2},
            daily_tokens_used=5700,
        )
    )
    service = MetricsService(
        settings,
        store,
        FakeGateway(),  # type: ignore[arg-type]
        FakeCacheCounters(hits=7, misses=3),
        clock=clock,
    )

    snapshot = await service.collect()
    assert snapshot.cache_hits == 7
    assert snapshot.cache_misses == 3
    assert snapshot.circuit_states == {"groq": "closed", "gemini": "open"}
    assert store.calls[0]["day_start"] == datetime(2026, 12, 23, 0, 0, tzinfo=UTC)
    assert store.calls[0]["window_start"] == datetime(2026, 12, 9, 14, 30, tzinfo=UTC)

    body = render_prometheus(snapshot)
    assert "# TYPE supportpilot_runs_total counter" in body
    assert 'supportpilot_runs_total{status="completed"} 8' in body
    assert "# TYPE supportpilot_tool_calls_total counter" in body
    assert 'supportpilot_denied_actions_total{reason="outside_window"} 1' in body
    assert "supportpilot_cache_hit_ratio 0.7" in body
    assert 'supportpilot_circuit_state{provider="gemini",state="open"} 1' in body
    assert "supportpilot_cost_usd_shadow_total 0.012345" in body


@pytest.mark.req("FR-29")
async def test_metrics_service_degrades_gracefully_when_dependencies_fail() -> None:
    settings = Settings(env="ci", daily_token_budget=150_000)
    service = MetricsService(
        settings,
        FakeMetricsStore(fail=True),
        FakeGateway(fail=True),  # type: ignore[arg-type]
        FakeCacheCounters(fail=True),
    )

    snapshot = await service.collect()
    assert snapshot.runs.runs_total == 0
    assert snapshot.cache_hits == 0
    assert snapshot.provider_failures == {}
    assert snapshot.circuit_states == {}
    assert snapshot.daily_budget_limit == 150_000


@pytest.mark.req("FR-29")
def test_metrics_endpoint_returns_prometheus_text_and_handles_errors() -> None:
    app = FastAPI()
    app.include_router(metrics_router)
    app.state.settings = Settings(env="ci", daily_token_budget=100_000)

    class BrokenService:
        async def collect(self) -> MetricsSnapshot:
            raise RuntimeError("boom")

    app.state.metrics_service = BrokenService()
    client = TestClient(app)
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(PROMETHEUS_CONTENT_TYPE.split(";")[0])
    assert "supportpilot_daily_budget_limit_tokens 100000" in response.text
    assert f"#{uuid.uuid4()}" not in response.text
