"""Redis-backed circuit and quota tests against the local container.

Run with: docker compose up -d && pytest -m integration
"""

from __future__ import annotations

import uuid

import pytest
from redis.asyncio import Redis

from supportpilot.adapters.llm.circuit import RedisCircuitBreaker
from supportpilot.adapters.llm.quota import QuotaLimits, RedisQuota
from supportpilot.config import get_settings

pytestmark = pytest.mark.integration


@pytest.fixture
async def redis() -> Redis:
    client: Redis = Redis.from_url(get_settings().redis_url)
    try:
        yield client
    finally:
        await client.aclose()


async def test_redis_circuit_opens_and_probes(redis: Redis) -> None:
    prefix = f"sp:test:circuit:{uuid.uuid4().hex}:"
    breaker = RedisCircuitBreaker(redis, key_prefix=prefix, open_s=60)
    provider = "groq"
    try:
        for offset in range(3):
            await breaker.record_failure(provider, now=1000.0 + offset)
        status = await breaker.status(provider, now=1002.0)
        assert status.state == "open"
        assert not await breaker.allow(provider, now=1002.0)

        assert await breaker.allow(provider, now=1063.0)
        assert not await breaker.allow(provider, now=1063.0)

        await breaker.record_failure(provider, now=1063.0)
        assert not await breaker.allow(provider, now=1064.0)

        await breaker.record_success(provider)
        assert await breaker.allow(provider, now=1064.0)
    finally:
        await redis.delete(
            f"{prefix}{provider}:failures",
            f"{prefix}{provider}:open_until",
            f"{prefix}{provider}:probe",
        )


async def test_redis_quota_sliding_windows(redis: Redis) -> None:
    prefix = f"sp:test:quota:{uuid.uuid4().hex}:"
    quota = RedisQuota(redis, key_prefix=prefix)
    provider = "groq"
    limits = QuotaLimits(rpm=2, rpd=3)
    try:
        assert await quota.try_acquire(provider, limits, now=1000.0)
        assert await quota.try_acquire(provider, limits, now=1000.5)
        assert not await quota.try_acquire(provider, limits, now=1001.0)

        assert await quota.try_acquire(provider, limits, now=1061.0)
        assert not await quota.try_acquire(provider, limits, now=1061.5)
    finally:
        await redis.delete(f"{prefix}{provider}:minute", f"{prefix}{provider}:day")
