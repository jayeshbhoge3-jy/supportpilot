"""Composition for the LLM layer: FakeLLM offline, live gateway in live mode."""

from __future__ import annotations

from redis.asyncio import Redis

from supportpilot.adapters.llm.circuit import RedisCircuitBreaker
from supportpilot.adapters.llm.fake import FakeLLM
from supportpilot.adapters.llm.gateway import Gateway
from supportpilot.adapters.llm.providers import build_chains
from supportpilot.adapters.llm.quota import RedisQuota
from supportpilot.config import Settings
from supportpilot.ports.llm import LLMGateway


def build_llm(settings: Settings, redis: Redis | None = None) -> LLMGateway:
    if settings.llm_mode == "fake":
        return FakeLLM()
    if redis is None:
        raise ValueError("live LLM mode requires a Redis client for circuits and quotas")
    chains = build_chains(settings)
    circuits = RedisCircuitBreaker(
        redis,
        failure_threshold=settings.circuit_failure_threshold,
        window_s=float(settings.circuit_window_s),
        open_s=float(settings.circuit_open_s),
    )
    quota = RedisQuota(redis)
    return Gateway(chains, circuits, quota)
