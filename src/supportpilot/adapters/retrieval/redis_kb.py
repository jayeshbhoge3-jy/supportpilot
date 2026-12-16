"""Redis `kb_changed` notification channel (PRD 5.4).

Ingestion publishes after a document version changes; every API process subscribes
and rebuilds its in-memory BM25 index from active PostgreSQL chunks.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import Any

from redis.asyncio import Redis

from supportpilot.logging import get_logger

log = get_logger(__name__)

KB_CHANGED_CHANNEL = "kb_changed"


class RedisKbNotifier:
    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url

    async def notify(self) -> None:
        redis = Redis.from_url(self._redis_url, decode_responses=True)
        try:
            await redis.publish(KB_CHANGED_CHANNEL, "1")
        finally:
            await redis.aclose()


async def listen_kb_changes(
    redis: Redis,
    on_change: Callable[[], Awaitable[None]],
    *,
    retry_delay_s: float = 1.0,
) -> None:
    """Subscribe forever, rebuilding derived indexes on each `kb_changed` message."""
    while True:
        pubsub: Any = None
        try:
            pubsub = redis.pubsub()
            await pubsub.subscribe(KB_CHANGED_CHANNEL)
            async for message in pubsub.listen():
                if message.get("type") != "message":
                    continue
                try:
                    await on_change()
                except Exception:
                    log.exception("kb_keyword_rebuild_failed")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("kb_listener_reconnecting", error=type(exc).__name__)
            await asyncio.sleep(retry_delay_s)
        finally:
            if pubsub is not None:
                with contextlib.suppress(Exception):
                    await pubsub.aclose()
