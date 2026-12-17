"""Sliding-window request rate limits (PRD 9.1, 9.2).

Phase 6 enforces the limits that protect the new polling and admin-login paths:
``GET /v1/conversations/{id}/updates`` (30/min) and ``POST /v1/admin/login``
(5/min/IP). The in-memory implementation covers unit tests; production uses the
Redis adapter so limits are shared across API workers.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from typing import Protocol


class RateLimiter(Protocol):
    async def hit(self, key: str, *, limit: int, window_s: int = 60) -> bool:
        """Record a request and return False when the limit is exceeded."""
        ...


class InMemoryRateLimiter:
    """Single-process sliding window for tests and offline runs."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._events: dict[str, deque[float]] = {}

    async def hit(self, key: str, *, limit: int, window_s: int = 60) -> bool:
        moment = self._clock()
        events = self._events.setdefault(key, deque())
        cutoff = moment - window_s
        while events and events[0] <= cutoff:
            events.popleft()
        if len(events) >= limit:
            return False
        events.append(moment)
        return True
