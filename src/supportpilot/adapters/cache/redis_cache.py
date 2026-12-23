"""Redis and in-memory cache and daily token budget adapters (PRD FR-33, FR-34)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

from redis.asyncio import Redis

from supportpilot.adapters.redis_counters import CACHE_HITS_KEY, CACHE_MISSES_KEY
from supportpilot.logging import get_logger
from supportpilot.ports.cache import CachedFaqAnswer

log = get_logger(__name__)

KB_VERSION_KEY = "sp:kb:version"
FAQ_KEY_PREFIX = "sp:faq"
EMB_KEY_PREFIX = "sp:emb"
DAILY_BUDGET_KEY_PREFIX = "sp:budget:tokens"


def _budget_key(day: date | None = None) -> str:
    target = day or datetime.now(UTC).date()
    return f"{DAILY_BUDGET_KEY_PREFIX}:{target.isoformat()}"


class RedisCacheBackend:
    """Fail-open Redis FAQ response cache and query embedding cache."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def _kb_version(self) -> int:
        value = await self._redis.get(KB_VERSION_KEY)
        if value is None:
            return 1
        try:
            return max(1, int(str(value)))
        except (TypeError, ValueError):
            return 1

    async def _record_hit(self) -> None:
        try:
            await self._redis.incr(CACHE_HITS_KEY)
        except Exception as exc:
            log.debug("cache_hit_counter_failed", error=type(exc).__name__)

    async def _record_miss(self) -> None:
        try:
            await self._redis.incr(CACHE_MISSES_KEY)
        except Exception as exc:
            log.debug("cache_miss_counter_failed", error=type(exc).__name__)

    async def get_faq(self, query_key: str) -> CachedFaqAnswer | None:
        try:
            version = await self._kb_version()
            raw = await self._redis.get(f"{FAQ_KEY_PREFIX}:v{version}:{query_key}")
            if raw is None:
                await self._record_miss()
                return None
            payload = json.loads(str(raw))
            await self._record_hit()
            return CachedFaqAnswer(
                answer=str(payload["answer"]),
                citations=tuple(dict(item) for item in payload.get("citations") or []),
                chunks=tuple(dict(item) for item in payload.get("chunks") or []),
                confidence=float(payload.get("confidence", 0.0)),
                intent=str(payload.get("intent", "policy_question")),
            )
        except Exception as exc:
            log.warning("faq_cache_get_failed", error=type(exc).__name__)
            return None

    async def set_faq(self, query_key: str, value: CachedFaqAnswer, *, ttl_s: int) -> None:
        if ttl_s <= 0:
            return
        try:
            version = await self._kb_version()
            payload = json.dumps(
                {
                    "answer": value.answer,
                    "citations": list(value.citations),
                    "chunks": list(value.chunks),
                    "confidence": value.confidence,
                    "intent": value.intent,
                }
            )
            await self._redis.set(
                f"{FAQ_KEY_PREFIX}:v{version}:{query_key}",
                payload,
                ex=ttl_s,
            )
        except Exception as exc:
            log.warning("faq_cache_set_failed", error=type(exc).__name__)

    async def invalidate_faq(self) -> None:
        try:
            await self._redis.incr(KB_VERSION_KEY)
        except Exception as exc:
            log.warning("faq_cache_invalidate_failed", error=type(exc).__name__)

    async def get_embedding(self, text_key: str) -> list[float] | None:
        try:
            raw = await self._redis.get(f"{EMB_KEY_PREFIX}:{text_key}")
            if raw is None:
                await self._record_miss()
                return None
            vector = json.loads(str(raw))
            await self._record_hit()
            return [float(item) for item in vector]
        except Exception as exc:
            log.warning("embedding_cache_get_failed", error=type(exc).__name__)
            return None

    async def set_embedding(self, text_key: str, vector: list[float], *, ttl_s: int) -> None:
        if ttl_s <= 0:
            return
        try:
            await self._redis.set(
                f"{EMB_KEY_PREFIX}:{text_key}",
                json.dumps([float(item) for item in vector]),
                ex=ttl_s,
            )
        except Exception as exc:
            log.warning("embedding_cache_set_failed", error=type(exc).__name__)


class RedisDailyBudgetStore:
    """Daily token budget kill-switch backed by Redis counters (PRD FR-34)."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def record_tokens(self, tokens: int, *, day: date | None = None) -> int:
        if tokens <= 0:
            return await self.tokens_used_today(day=day)
        try:
            key = _budget_key(day)
            total = int(await self._redis.incrby(key, int(tokens)))
            await self._redis.expire(key, 172_800)
            return total
        except Exception as exc:
            log.warning("daily_budget_record_failed", error=type(exc).__name__)
            return 0

    async def tokens_used_today(self, *, day: date | None = None) -> int:
        try:
            raw = await self._redis.get(_budget_key(day))
            return max(0, int(str(raw))) if raw is not None else 0
        except Exception:
            return 0

    async def is_budget_exceeded(self, limit: int, *, day: date | None = None) -> bool:
        if limit <= 0:
            return False
        return (await self.tokens_used_today(day=day)) >= limit


class InMemoryCacheBackend:
    """Deterministic in-memory cache for unit tests and offline ablations."""

    def __init__(self) -> None:
        self.kb_version: int = 1
        self.faq: dict[tuple[int, str], CachedFaqAnswer] = {}
        self.embeddings: dict[str, list[float]] = {}
        self.hits: int = 0
        self.misses: int = 0

    async def get_faq(self, query_key: str) -> CachedFaqAnswer | None:
        hit = self.faq.get((self.kb_version, query_key))
        if hit is None:
            self.misses += 1
            return None
        self.hits += 1
        return hit

    async def set_faq(self, query_key: str, value: CachedFaqAnswer, *, ttl_s: int) -> None:
        if ttl_s <= 0:
            return
        self.faq[(self.kb_version, query_key)] = value

    async def invalidate_faq(self) -> None:
        self.kb_version += 1

    async def get_embedding(self, text_key: str) -> list[float] | None:
        hit = self.embeddings.get(text_key)
        if hit is None:
            self.misses += 1
            return None
        self.hits += 1
        return list(hit)

    async def set_embedding(self, text_key: str, vector: list[float], *, ttl_s: int) -> None:
        if ttl_s <= 0:
            return
        self.embeddings[text_key] = list(vector)

    async def cache_counts(self) -> tuple[int, int]:
        return (self.hits, self.misses)


class InMemoryDailyBudgetStore:
    """Deterministic in-memory daily token budget for unit tests."""

    def __init__(self, initial: dict[str, int] | None = None) -> None:
        self._counts: dict[str, int] = dict(initial or {})

    async def record_tokens(self, tokens: int, *, day: date | None = None) -> int:
        key = _budget_key(day)
        if tokens > 0:
            self._counts[key] = self._counts.get(key, 0) + int(tokens)
        return self._counts.get(key, 0)

    async def tokens_used_today(self, *, day: date | None = None) -> int:
        return self._counts.get(_budget_key(day), 0)

    async def is_budget_exceeded(self, limit: int, *, day: date | None = None) -> bool:
        if limit <= 0:
            return False
        return (await self.tokens_used_today(day=day)) >= limit


__all__: tuple[Any, ...] = (
    "InMemoryCacheBackend",
    "InMemoryDailyBudgetStore",
    "RedisCacheBackend",
    "RedisDailyBudgetStore",
)
