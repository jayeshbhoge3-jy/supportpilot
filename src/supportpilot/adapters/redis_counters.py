"""Redis cache counters for /metrics (PRD 11.2).

FAQ and embedding caches are added in the optimisation phase; until then the
counters are absent and the hit ratio reports 0. Counters use the same ``sp:``
namespace as rate limits and quotas.
"""

from __future__ import annotations

from redis.asyncio import Redis

CACHE_HITS_KEY = "sp:cache:hits"
CACHE_MISSES_KEY = "sp:cache:misses"


def _int_or_zero(value: object) -> int:
    try:
        return max(0, int(str(value)))
    except (TypeError, ValueError):
        return 0


class RedisCacheCounters:
    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def cache_counts(self) -> tuple[int, int]:
        try:
            hits, misses = await self._redis.mget(CACHE_HITS_KEY, CACHE_MISSES_KEY)
        except Exception:
            return (0, 0)
        return (_int_or_zero(hits), _int_or_zero(misses))
