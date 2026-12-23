"""Unit tests for Phase 11 arq worker settings and retention sweep."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import pytest

from supportpilot.worker.jobs import reseed_demo, run_retention_sweep
from supportpilot.worker.settings import WorkerSettings


def test_worker_settings_exposes_expected_jobs_and_crons() -> None:
    fn_names = {fn.__name__ for fn in WorkerSettings.functions}
    assert {
        "ingest_document",
        "reindex_all",
        "run_eval",
        "retention_sweep",
        "reseed_demo",
        "consistency_check",
    } <= fn_names
    assert len(WorkerSettings.cron_jobs) >= 2


@pytest.mark.asyncio
async def test_reseed_demo_is_blocked_in_production_or_non_demo(monkeypatch: Any) -> None:
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.setenv("JWT_SECRET", "real-prod-jwt-secret-value")
    monkeypatch.setenv("ADMIN_SESSION_SECRET", "real-prod-admin-secret-value")
    monkeypatch.setenv("CORS_ORIGINS", '["https://support.example.com"]')
    monkeypatch.setenv("LLM_MODE", "fake")
    from supportpilot.config import get_settings

    get_settings.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="forbidden"):
            await reseed_demo({})
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_retention_sweep_executes_three_cleanup_deletes() -> None:
    executed: list[Any] = []

    class _FakeResult:
        def __init__(self, rowcount: int) -> None:
            self.rowcount = rowcount

    class _FakeSession:
        async def execute(self, stmt: Any) -> _FakeResult:
            executed.append(stmt)
            return _FakeResult(len(executed))

    @asynccontextmanager
    async def _begin() -> Any:
        yield

    class _FakeSessionWrapper:
        def __init__(self) -> None:
            self._inner = _FakeSession()

        def begin(self) -> Any:
            return _begin()

        async def execute(self, stmt: Any) -> _FakeResult:
            return await self._inner.execute(stmt)

        async def __aenter__(self) -> _FakeSessionWrapper:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

    counts = await run_retention_sweep(
        session_factory=_FakeSessionWrapper,
        retention_days=14,
        now=datetime(2026, 12, 23, tzinfo=UTC),
    )
    assert len(executed) == 3
    assert counts == {
        "idempotency_keys_deleted": 1,
        "conversations_deleted": 2,
        "audit_rows_deleted": 3,
    }
