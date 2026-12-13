"""Dependency health probes used by /readyz (PRD FR-30, 11.1)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import redis.asyncio as aioredis
import sqlalchemy
from sqlalchemy.ext.asyncio import create_async_engine

from supportpilot.config import Settings


async def _check_postgres(settings: Settings) -> str:
    engine = create_async_engine(settings.database_url, pool_pre_ping=True, pool_size=1)
    try:
        async with asyncio.timeout(3):
            async with engine.connect() as conn:
                await conn.execute(sqlalchemy.text("SELECT 1"))
        return "ok"
    finally:
        await engine.dispose()


async def _check_redis(settings: Settings) -> str:
    client = aioredis.from_url(  # type: ignore[no-untyped-call]
        settings.redis_url, socket_timeout=3, socket_connect_timeout=3
    )
    try:
        async with asyncio.timeout(3):
            await client.ping()
        return "ok"
    finally:
        await client.aclose()


async def _check_chroma(settings: Settings) -> str:
    base = settings.chroma_url.rstrip("/")
    async with httpx.AsyncClient(timeout=3) as client:
        for path in ("/api/v2/heartbeat", "/api/v1/heartbeat"):
            try:
                resp = await client.get(base + path)
                if resp.status_code < 500:
                    return "ok"
            except httpx.HTTPError:
                continue
    return "unavailable"


async def check_dependencies(settings: Settings) -> dict[str, str]:
    """Return per-dependency status. Never raises."""
    checks = {
        "postgres": _check_postgres(settings),
        "redis": _check_redis(settings),
        "chroma": _check_chroma(settings),
    }
    results: dict[str, str] = {}
    for name, coro in checks.items():
        try:
            results[name] = await coro
        except Exception as exc:
            results[name] = f"unavailable: {type(exc).__name__}"
    return results


def summarise(results: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    ok = all(value == "ok" for value in results.values())
    return ok, results
