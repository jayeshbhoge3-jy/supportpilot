"""Cache and daily token budget ports (PRD FR-33, FR-34)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol


@dataclass(frozen=True)
class CachedFaqAnswer:
    """Cached grounded FAQ response stored under KB + prompt version."""

    answer: str
    citations: tuple[dict[str, Any], ...]
    chunks: tuple[dict[str, Any], ...]
    confidence: float
    intent: str = "policy_question"


class CacheBackend(Protocol):
    async def get_faq(self, query_key: str) -> CachedFaqAnswer | None: ...

    async def set_faq(self, query_key: str, value: CachedFaqAnswer, *, ttl_s: int) -> None: ...

    async def invalidate_faq(self) -> None: ...

    async def get_embedding(self, text_key: str) -> list[float] | None: ...

    async def set_embedding(self, text_key: str, vector: list[float], *, ttl_s: int) -> None: ...


class DailyBudgetStore(Protocol):
    async def record_tokens(self, tokens: int, *, day: date | None = None) -> int: ...

    async def tokens_used_today(self, *, day: date | None = None) -> int: ...

    async def is_budget_exceeded(self, limit: int, *, day: date | None = None) -> bool: ...


class NoopCacheBackend:
    """Default no-op cache for tests or environments without cache wiring."""

    async def get_faq(self, query_key: str) -> CachedFaqAnswer | None:
        del query_key
        return None

    async def set_faq(self, query_key: str, value: CachedFaqAnswer, *, ttl_s: int) -> None:
        del query_key, value, ttl_s

    async def invalidate_faq(self) -> None:
        return None

    async def get_embedding(self, text_key: str) -> list[float] | None:
        del text_key
        return None

    async def set_embedding(self, text_key: str, vector: list[float], *, ttl_s: int) -> None:
        del text_key, vector, ttl_s


class NoopDailyBudgetStore:
    """Default no-op daily budget store when disabled or unconfigured."""

    async def record_tokens(self, tokens: int, *, day: date | None = None) -> int:
        del tokens, day
        return 0

    async def tokens_used_today(self, *, day: date | None = None) -> int:
        del day
        return 0

    async def is_budget_exceeded(self, limit: int, *, day: date | None = None) -> bool:
        del limit, day
        return False
