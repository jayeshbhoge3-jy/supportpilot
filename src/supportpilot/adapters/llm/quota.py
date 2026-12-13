"""Sliding-window provider quotas (PRD 7.3, 12.2).

Free tiers are the binding constraint. The gateway asks for a slot before every
provider attempt. Two windows are tracked: requests per rolling minute and per
rolling day, per provider.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from redis.asyncio import Redis

MINUTE_S = 60.0
DAY_S = 86_400.0


@dataclass(frozen=True)
class QuotaLimits:
    rpm: int
    rpd: int


class QuotaCounter(Protocol):
    async def try_acquire(
        self, provider: str, limits: QuotaLimits, *, now: float | None = None
    ) -> bool: ...
    async def aclose(self) -> None: ...


class InMemoryQuota:
    """Single-process counter for tests and FakeLLM/offline mode."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._events: dict[str, deque[float]] = {}

    async def try_acquire(
        self, provider: str, limits: QuotaLimits, *, now: float | None = None
    ) -> bool:
        moment = self._clock() if now is None else now
        events = self._events.setdefault(provider, deque())
        while events and moment - events[0] > DAY_S:
            events.popleft()
        minute_count = sum(1 for stamp in events if moment - stamp <= MINUTE_S)
        if minute_count >= limits.rpm or len(events) >= limits.rpd:
            return False
        events.append(moment)
        return True

    async def aclose(self) -> None:
        return None


# KEYS: minute window, day window. ARGV: now, rpm, rpd, unique member.
_ACQUIRE_LUA = """
local minute_key = KEYS[1]
local day_key = KEYS[2]
local now = tonumber(ARGV[1])
local rpm = tonumber(ARGV[2])
local rpd = tonumber(ARGV[3])
local member = ARGV[4]

redis.call('ZREMRANGEBYSCORE', minute_key, 0, now - 60)
redis.call('ZREMRANGEBYSCORE', day_key, 0, now - 86400)
if redis.call('ZCARD', minute_key) >= rpm then return 0 end
if redis.call('ZCARD', day_key) >= rpd then return 0 end
redis.call('ZADD', minute_key, now, member)
redis.call('ZADD', day_key, now, member)
redis.call('EXPIRE', minute_key, 120)
redis.call('EXPIRE', day_key, 90000)
return 1
"""


class RedisQuota:
    """Atomic sliding windows shared by all workers."""

    def __init__(
        self,
        redis: Redis,
        *,
        key_prefix: str = "sp:quota:",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.redis = redis
        self.key_prefix = key_prefix
        self._clock = clock

    async def try_acquire(
        self, provider: str, limits: QuotaLimits, *, now: float | None = None
    ) -> bool:
        moment = self._clock() if now is None else now
        base = f"{self.key_prefix}{provider}"
        member = f"{moment}:{uuid.uuid4().hex}"
        allowed = await self.redis.eval(  # type: ignore[misc]
            _ACQUIRE_LUA,
            2,
            f"{base}:minute",
            f"{base}:day",
            str(moment),
            str(limits.rpm),
            str(limits.rpd),
            member,
        )
        return bool(allowed)

    async def aclose(self) -> None:
        return None
