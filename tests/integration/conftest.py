"""Shared integration fixtures isolating Redis rate-limit and budget keys between tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from redis import Redis

from supportpilot.config import get_settings


def _clear_ephemeral_redis_state() -> None:
    redis = Redis.from_url(get_settings().redis_url, decode_responses=True)
    try:
        for pattern in ("sp:rl:*", "sp:budget:tokens:*"):
            keys = list(redis.scan_iter(pattern))
            if keys:
                redis.delete(*keys)
    finally:
        redis.close()


@pytest.fixture(autouse=True)
def reset_redis_rate_limits_and_budget() -> Iterator[None]:
    _clear_ephemeral_redis_state()
    yield
    _clear_ephemeral_redis_state()
