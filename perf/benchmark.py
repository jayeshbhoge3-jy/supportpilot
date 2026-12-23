"""In-process FastAPI + FakeLLM throughput and latency measurement script (PRD Phase 10)."""

from __future__ import annotations

import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from supportpilot.adapters.cache import InMemoryCacheBackend
from supportpilot.api.main import create_app
from supportpilot.config import Settings
from supportpilot.domain.metrics import RunMetrics


class _NoopMetricsStore:
    async def run_metrics(
        self,
        *,
        primary_provider: str | None,
        day_start: datetime,
        window_start: datetime | None = None,
    ) -> RunMetrics:
        del primary_provider, day_start, window_start
        return RunMetrics()


def _pct(samples: list[float], p: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, round((p / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 2)


def run_benchmark(iterations: int = 50) -> dict[str, Any]:
    settings = Settings(env="ci", llm_mode="fake", checkpointer="memory")
    app = create_app(settings)
    health_ms: list[float] = []
    metrics_ms: list[float] = []

    with TestClient(app) as client:
        app.state.metrics_service._store = _NoopMetricsStore()
        app.state.metrics_service._cache = InMemoryCacheBackend()
        for _ in range(iterations):
            t0 = time.perf_counter()
            r = client.get("/healthz")
            assert r.status_code == 200
            health_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            m = client.get("/metrics")
            assert m.status_code == 200
            metrics_ms.append((time.perf_counter() - t1) * 1000.0)

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "in_process_testclient_fake_llm",
        "iterations": iterations,
        "healthz_ms": {
            "p50": _pct(health_ms, 50),
            "p95": _pct(health_ms, 95),
            "p99": _pct(health_ms, 99),
            "mean": round(statistics.mean(health_ms), 2),
        },
        "metrics_ms": {
            "p50": _pct(metrics_ms, 50),
            "p95": _pct(metrics_ms, 95),
            "p99": _pct(metrics_ms, 99),
            "mean": round(statistics.mean(metrics_ms), 2),
        },
    }
    hz = report["healthz_ms"]
    mt = report["metrics_ms"]
    Path("perf/report.md").write_text(
        "\n".join(
            [
                "# SupportPilot Performance Benchmark Report",
                "",
                f"- Generated: `{report['generated_at']}`",
                "- Mode: `in_process_testclient_fake_llm` "
                "(`ENV=ci`, `LLM_MODE=fake`, `CHECKPOINTER=memory`, in-memory stubs)",
                f"- Iterations per endpoint: `{iterations}`",
                "",
                "| Endpoint / Flow | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) |",
                "| --- | ---: | ---: | ---: | ---: |",
                f"| `GET /healthz` | {hz['p50']} | {hz['p95']} | {hz['p99']} | {hz['mean']} |",
                f"| `GET /metrics` | {mt['p50']} | {mt['p95']} | {mt['p99']} | {mt['mean']} |",
                "",
                "> Note: Full multi-container Locust runs against PostgreSQL + Redis + ChromaDB "
                "run via `locust -f perf/locustfile.py --host http://localhost:8000`.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
