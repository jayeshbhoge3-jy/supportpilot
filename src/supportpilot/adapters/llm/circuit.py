"""Circuit breaker for provider calls (PRD 7.3, 5.6).

Contract: three failures within 60 seconds open the circuit for 60 seconds, then
exactly one half-open probe is allowed. A failed probe reopens the circuit; a
successful probe closes it.

Two implementations share the same protocol:
- `InMemoryCircuitBreaker` for tests, offline dev and single-process fallback.
- `RedisCircuitBreaker` for multiple API workers sharing state.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Protocol

from redis.asyncio import Redis

CircuitState = Literal["closed", "open", "half_open"]


@dataclass(frozen=True)
class CircuitStatus:
    provider: str
    state: CircuitState
    failures: int
    opened_at: datetime | None = None


class CircuitBreaker(Protocol):
    async def allow(self, provider: str, *, now: float | None = None) -> bool: ...
    async def record_failure(self, provider: str, *, now: float | None = None) -> None: ...
    async def record_success(self, provider: str) -> None: ...
    async def status(self, provider: str, *, now: float | None = None) -> CircuitStatus: ...
    async def aclose(self) -> None: ...


class InMemoryCircuitBreaker:
    """Single-process breaker with an injectable monotonic clock."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        window_s: float = 60.0,
        open_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.window_s = window_s
        self.open_s = open_s
        self._clock = clock
        self._failures: dict[str, deque[float]] = {}
        self._open_until: dict[str, float] = {}
        self._opened_at: dict[str, float] = {}
        self._probe_started: dict[str, float] = {}

    def _now(self, now: float | None) -> float:
        return self._clock() if now is None else now

    def _state(self, provider: str, now: float) -> CircuitState:
        open_until = self._open_until.get(provider)
        if open_until is None:
            return "closed"
        return "open" if now < open_until else "half_open"

    async def allow(self, provider: str, *, now: float | None = None) -> bool:
        moment = self._now(now)
        state = self._state(provider, moment)
        if state == "closed":
            return True
        if state == "open":
            return False
        opened_at = self._probe_started.get(provider)
        if opened_at is not None and moment - opened_at < self.open_s:
            return False
        self._probe_started[provider] = moment
        return True

    async def record_failure(self, provider: str, *, now: float | None = None) -> None:
        moment = self._now(now)
        was_probe = provider in self._probe_started
        self._probe_started.pop(provider, None)
        failures = self._failures.setdefault(provider, deque())
        failures.append(moment)
        while failures and moment - failures[0] > self.window_s:
            failures.popleft()
        if was_probe or len(failures) >= self.failure_threshold:
            # A failed half-open probe reopens immediately, regardless of the count.
            self._open_until[provider] = moment + self.open_s
            self._opened_at[provider] = moment
            failures.clear()

    async def record_success(self, provider: str) -> None:
        self._failures.pop(provider, None)
        self._open_until.pop(provider, None)
        self._opened_at.pop(provider, None)
        self._probe_started.pop(provider, None)

    async def status(self, provider: str, *, now: float | None = None) -> CircuitStatus:
        moment = self._now(now)
        state = self._state(provider, moment)
        opened = self._opened_at.get(provider)
        return CircuitStatus(
            provider=provider,
            state=state,
            failures=len(self._failures.get(provider, ())),
            opened_at=datetime.fromtimestamp(opened, tz=UTC) if opened is not None else None,
        )

    async def aclose(self) -> None:
        return None


class RedisCircuitBreaker:
    """Breaker shared by all API workers. Failure timestamps live in sorted sets."""

    def __init__(
        self,
        redis: Redis,
        *,
        failure_threshold: int = 3,
        window_s: float = 60.0,
        open_s: float = 60.0,
        key_prefix: str = "sp:circuit:",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.redis = redis
        self.failure_threshold = failure_threshold
        self.window_s = window_s
        self.open_s = open_s
        self.key_prefix = key_prefix
        self._clock = clock

    def _keys(self, provider: str) -> tuple[str, str, str]:
        base = f"{self.key_prefix}{provider}"
        return f"{base}:failures", f"{base}:open_until", f"{base}:probe"

    def _now(self, now: float | None) -> float:
        return self._clock() if now is None else now

    async def allow(self, provider: str, *, now: float | None = None) -> bool:
        moment = self._now(now)
        _, open_key, probe_key = self._keys(provider)
        open_until = await self.redis.get(open_key)
        if open_until is None:
            return True
        if moment < float(open_until):
            return False
        probe = await self.redis.set(probe_key, str(moment), nx=True, ex=int(self.open_s))
        return bool(probe)

    async def record_failure(self, provider: str, *, now: float | None = None) -> None:
        moment = self._now(now)
        failures_key, open_key, probe_key = self._keys(provider)
        was_probe = bool(await self.redis.exists(probe_key))
        pipe = self.redis.pipeline()
        pipe.zadd(failures_key, {f"{moment}:{uuid.uuid4().hex}": moment})
        pipe.zremrangebyscore(failures_key, 0, moment - self.window_s)
        pipe.zcard(failures_key)
        pipe.expire(failures_key, int(self.window_s) + 1)
        results = await pipe.execute()
        count = int(results[2])
        if was_probe or count >= self.failure_threshold:
            pipe = self.redis.pipeline()
            pipe.set(open_key, str(moment + self.open_s), ex=int(self.open_s) + 1)
            pipe.delete(probe_key, failures_key)
            await pipe.execute()

    async def record_success(self, provider: str) -> None:
        failures_key, open_key, probe_key = self._keys(provider)
        await self.redis.delete(failures_key, open_key, probe_key)

    async def status(self, provider: str, *, now: float | None = None) -> CircuitStatus:
        moment = self._now(now)
        failures_key, open_key, _ = self._keys(provider)
        open_until = await self.redis.get(open_key)
        failures = int(await self.redis.zcard(failures_key))
        if open_until is None:
            return CircuitStatus(provider, "closed", failures)
        opened = datetime.fromtimestamp(float(open_until) - self.open_s, tz=UTC)
        state: CircuitState = "open" if moment < float(open_until) else "half_open"
        return CircuitStatus(provider, state, failures, opened_at=opened)

    async def aclose(self) -> None:
        return None
