"""Compose database, gateway and cache signals for /metrics (PRD 11.2)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from supportpilot.config import Settings
from supportpilot.domain.metrics import RunMetrics
from supportpilot.logging import get_logger
from supportpilot.ports.llm import LLMGateway
from supportpilot.ports.metrics import CacheCounters, MetricsStore

log = get_logger(__name__)

FAILURE_KINDS = ("rate_limit", "server_error", "timeout")


@dataclass(frozen=True)
class MetricsSnapshot:
    runs: RunMetrics
    cache_hits: int
    cache_misses: int
    provider_failures: dict[str, dict[str, int]]
    circuit_states: dict[str, str]
    daily_budget_limit: int


class MetricsService:
    def __init__(
        self,
        settings: Settings,
        store: MetricsStore,
        gateway: LLMGateway,
        cache: CacheCounters,
        *,
        clock: datetime | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._gateway = gateway
        self._cache = cache
        self._clock = clock

    async def collect(self) -> MetricsSnapshot:
        now = self._clock or datetime.now(UTC)
        day_start = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        window_start = now.astimezone(UTC) - timedelta(days=self._settings.retention_days)
        try:
            runs = await self._store.run_metrics(
                primary_provider=self._gateway.primary_provider(),
                day_start=day_start,
                window_start=window_start,
            )
        except Exception as exc:
            log.warning("metrics_store_failed", error=type(exc).__name__)
            runs = RunMetrics()
        try:
            cache_hits, cache_misses = await self._cache.cache_counts()
        except Exception:
            cache_hits, cache_misses = 0, 0
        try:
            failures = self._gateway.provider_failure_counts()
        except Exception:
            failures = {}
        try:
            circuit_states = await self._gateway.provider_status()
        except Exception:
            circuit_states = {}
        return MetricsSnapshot(
            runs=runs,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            provider_failures=failures,
            circuit_states=circuit_states,
            daily_budget_limit=self._settings.daily_token_budget,
        )
