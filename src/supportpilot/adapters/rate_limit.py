"""Redis sliding-window rate limiter (PRD 9.1, 9.2).

Uses one sorted set per key with an atomic Lua script so concurrent workers
cannot exceed the configured limit. Keys expire automatically after the window.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable

from redis.asyncio import Redis

# KEYS: window key. ARGV: now, window seconds, limit, unique member.
_HIT_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]

redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window)
if redis.call('ZCARD', key) >= limit then return 0 end
redis.call('ZADD', key, now, member)
redis.call('EXPIRE', key, window + 5)
return 1
"""


class RedisRateLimiter:
    def __init__(
        self,
        redis: Redis,
        *,
        key_prefix: str = "sp:rl:",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.redis = redis
        self.key_prefix = key_prefix
        self._clock = clock

    async def hit(self, key: str, *, limit: int, window_s: int = 60) -> bool:
        if limit <= 0:
            return True
        moment = self._clock()
        member = f"{moment}:{uuid.uuid4().hex}"
        allowed = await self.redis.eval(  # type: ignore[misc]
            _HIT_LUA,
            1,
            f"{self.key_prefix}{key}",
            str(moment),
            str(window_s),
            str(limit),
            member,
        )
        return bool(allowed)
