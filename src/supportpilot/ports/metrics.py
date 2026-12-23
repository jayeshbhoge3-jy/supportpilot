"""Observability read ports (PRD 11.2)."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from supportpilot.domain.metrics import RunMetrics


class MetricsStore(Protocol):
    async def run_metrics(
        self,
        *,
        primary_provider: str | None,
        day_start: datetime,
        window_start: datetime | None = None,
    ) -> RunMetrics: ...


class CacheCounters(Protocol):
    async def cache_counts(self) -> tuple[int, int]:
        """Return (hits, misses) for FAQ/embedding caches."""
        ...
