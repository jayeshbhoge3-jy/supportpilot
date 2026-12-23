"""Provider-chain LLM gateway (PRD 7.3, 5.6, Listing 5.5).

One `chat` call walks the tier chain. Before each attempt it checks the circuit
and the Redis quota window. Retryable failures (429, 5xx, timeout, connection)
are retried with jittered backoff, then the next provider is tried. Every attempt
is logged. Callers only ever see `LLMResult` or a typed `LLMError`.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace
from typing import Any, cast

import openai
from openai import AsyncOpenAI, AsyncStream
from openai.types.chat import ChatCompletionChunk

from supportpilot.adapters.llm.circuit import CircuitBreaker
from supportpilot.adapters.llm.pricing import shadow_cost_from_price
from supportpilot.adapters.llm.providers import (
    ClientFactory,
    ProviderChains,
    ProviderSpec,
    completion_to_result,
    default_client_factory,
    messages_to_openai,
    tools_to_openai,
)
from supportpilot.adapters.llm.quota import QuotaCounter
from supportpilot.domain.llm import (
    AttemptRecord,
    LLMError,
    LLMResult,
    Msg,
    ProviderChainExhausted,
    RunContext,
    Tier,
    ToolCallParseError,
    ToolSpec,
)
from supportpilot.logging import get_logger

log = get_logger(__name__)

TRANSIENT_ERRORS = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)


def _retry_after(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        return max(0.0, float(headers.get("retry-after")))
    except (TypeError, ValueError):
        return None


def _status_code(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    return int(status) if isinstance(status, int) else None


def backoff_seconds(attempt: int, retry_after: float | None, rng: random.Random) -> float:
    """0.5 s then 1.5 s, jittered; honour Retry-After up to 2 s (PRD 5.6)."""
    if retry_after is not None:
        return min(retry_after, 2.0)
    base = 0.5 if attempt <= 1 else 1.5
    return min(2.0, base * rng.uniform(0.8, 1.2))


class Gateway:
    """Live gateway over one or more OpenAI-compatible providers."""

    def __init__(
        self,
        chains: ProviderChains,
        circuits: CircuitBreaker,
        quota: QuotaCounter,
        *,
        client_factory: ClientFactory = default_client_factory,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        self.chains = chains
        self.circuits = circuits
        self.quota = quota
        self._client_factory = client_factory
        self._sleep = sleep
        self._clock = clock
        self._rng = rng or random.Random()  # noqa: S311 - jitter, not cryptography
        self._clients: dict[tuple[str, str], AsyncOpenAI] = {}
        self._failure_counts: dict[str, dict[str, int]] = {
            name: {"rate_limit": 0, "server_error": 0, "timeout": 0}
            for name in chains.provider_names()
        }

    def _client(self, spec: ProviderSpec) -> AsyncOpenAI:
        key = (spec.name, spec.base_url)
        client = self._clients.get(key)
        if client is None:
            client = self._client_factory(spec)
            self._clients[key] = client
        return client

    async def _allow(self, spec: ProviderSpec, attempts: list[AttemptRecord]) -> bool:
        try:
            allowed = await self.circuits.allow(spec.name)
        except Exception as exc:  # Redis outage must not take the API down
            log.warning("circuit_backend_error", provider=spec.name, error=type(exc).__name__)
            return True
        if not allowed:
            attempts.append(
                AttemptRecord(spec.name, spec.model, 0, "skipped", detail="circuit_open")
            )
            log.info(
                "llm_attempt",
                provider=spec.name,
                model=spec.model,
                attempt=0,
                outcome="skipped",
                detail="circuit_open",
            )
        return allowed

    async def _acquire_quota(self, spec: ProviderSpec, attempts: list[AttemptRecord]) -> bool:
        try:
            allowed = await self.quota.try_acquire(spec.name, spec.quota)
        except Exception as exc:
            log.warning("quota_backend_error", provider=spec.name, error=type(exc).__name__)
            return True
        if not allowed:
            attempts.append(
                AttemptRecord(spec.name, spec.model, 0, "skipped", detail="quota_exhausted")
            )
            log.info(
                "llm_attempt",
                provider=spec.name,
                model=spec.model,
                attempt=0,
                outcome="skipped",
                detail="quota_exhausted",
            )
        return allowed

    async def _record_success(self, provider: str) -> None:
        try:
            await self.circuits.record_success(provider)
        except Exception as exc:
            log.warning("circuit_backend_error", provider=provider, error=type(exc).__name__)

    async def _record_failure(self, provider: str) -> None:
        try:
            await self.circuits.record_failure(provider)
        except Exception as exc:
            log.warning("circuit_backend_error", provider=provider, error=type(exc).__name__)

    def _count_provider_failure(self, provider: str, exc: Exception, status: int | None) -> None:
        if status == 429 or isinstance(exc, openai.RateLimitError):
            kind = "rate_limit"
        elif isinstance(exc, (openai.APITimeoutError, TimeoutError)):
            kind = "timeout"
        elif (status is not None and 500 <= status < 600) or isinstance(
            exc, openai.InternalServerError
        ):
            kind = "server_error"
        else:
            return
        counts = self._failure_counts.setdefault(
            provider, {"rate_limit": 0, "server_error": 0, "timeout": 0}
        )
        counts[kind] += 1

    def _log(self, spec: ProviderSpec, attempt: int, outcome: str, **fields: Any) -> None:
        log.info(
            "llm_attempt",
            provider=spec.name,
            model=spec.model,
            attempt=attempt,
            outcome=outcome,
            **fields,
        )

    async def chat(
        self,
        tier: Tier,
        messages: list[Msg],
        tools: list[ToolSpec] | None = None,
        *,
        run: RunContext,
    ) -> LLMResult:
        attempts: list[AttemptRecord] = []
        last_error: Exception | None = None
        request_count = 0
        openai_messages = messages_to_openai(messages)
        openai_tools = tools_to_openai(tools) if tools else None

        for spec in self.chains.get(tier):
            for attempt in range(1, spec.max_attempts + 1):
                if not await self._allow(spec, attempts):
                    break
                if not await self._acquire_quota(spec, attempts):
                    break

                request_count += 1
                started = self._clock()
                try:
                    async with asyncio.timeout(spec.timeout_s):
                        completion = await self._client(spec).chat.completions.create(
                            model=spec.model,
                            messages=openai_messages,  # type: ignore[arg-type]
                            tools=openai_tools,  # type: ignore[arg-type]
                            temperature=0,
                        )
                except ToolCallParseError as exc:
                    latency = int((self._clock() - started) * 1000)
                    attempts.append(
                        AttemptRecord(
                            spec.name,
                            spec.model,
                            attempt,
                            "failed",
                            latency,
                            type(exc).__name__,
                            detail=exc.detail,
                        )
                    )
                    self._log(
                        spec,
                        attempt,
                        "failed",
                        latency_ms=latency,
                        error=type(exc).__name__,
                        detail=exc.detail,
                    )
                    await self._record_failure(spec.name)
                    raise
                except (
                    *TRANSIENT_ERRORS,
                    TimeoutError,
                ) as exc:
                    latency = int((self._clock() - started) * 1000)
                    last_error = exc
                    status = _status_code(exc)
                    attempts.append(
                        AttemptRecord(
                            spec.name,
                            spec.model,
                            attempt,
                            "retry" if attempt < spec.max_attempts else "failed",
                            latency,
                            type(exc).__name__,
                            status_code=status,
                        )
                    )
                    self._log(
                        spec,
                        attempt,
                        "retry" if attempt < spec.max_attempts else "failed",
                        latency_ms=latency,
                        error=type(exc).__name__,
                        status_code=status,
                    )
                    self._count_provider_failure(spec.name, exc, status)
                    await self._record_failure(spec.name)
                    if attempt < spec.max_attempts:
                        await self._sleep(backoff_seconds(attempt, _retry_after(exc), self._rng))
                    # Move on to the next provider after the final attempt.
                    continue
                except openai.OpenAIError as exc:
                    latency = int((self._clock() - started) * 1000)
                    last_error = exc
                    status = _status_code(exc)
                    attempts.append(
                        AttemptRecord(
                            spec.name,
                            spec.model,
                            attempt,
                            "failed",
                            latency,
                            type(exc).__name__,
                            status_code=status,
                        )
                    )
                    self._log(
                        spec,
                        attempt,
                        "failed",
                        latency_ms=latency,
                        error=type(exc).__name__,
                        status_code=status,
                    )
                    self._count_provider_failure(spec.name, exc, status)
                    await self._record_failure(spec.name)
                    break  # non-retryable 4xx: try the next provider

                latency = int((self._clock() - started) * 1000)
                try:
                    result = completion_to_result(
                        completion,
                        spec,
                        latency_ms=latency,
                        attempts=request_count,
                        cost_usd_shadow=shadow_cost_from_price(
                            spec.price,
                            completion.usage.prompt_tokens if completion.usage else 0,
                            completion.usage.completion_tokens if completion.usage else 0,
                        ),
                    )
                except ToolCallParseError as exc:
                    attempts.append(
                        AttemptRecord(
                            spec.name,
                            spec.model,
                            attempt,
                            "failed",
                            latency,
                            type(exc).__name__,
                            detail=exc.detail,
                        )
                    )
                    self._log(
                        spec,
                        attempt,
                        "failed",
                        latency_ms=latency,
                        error=type(exc).__name__,
                        detail=exc.detail,
                    )
                    await self._record_failure(spec.name)
                    raise
                await self._record_success(spec.name)
                attempts.append(AttemptRecord(spec.name, spec.model, attempt, "ok", latency))
                self._log(spec, attempt, "ok", latency_ms=latency)
                return replace(result, attempts=request_count)

        raise ProviderChainExhausted(tier, tuple(attempts), last_error)

    async def stream(
        self,
        tier: Tier,
        messages: list[Msg],
        *,
        run: RunContext,
    ) -> AsyncIterator[str]:
        attempts: list[AttemptRecord] = []
        last_error: Exception | None = None
        openai_messages = messages_to_openai(messages)

        for spec in self.chains.get(tier):
            if not await self._allow(spec, attempts):
                continue
            if not await self._acquire_quota(spec, attempts):
                continue
            emitted = False
            started = self._clock()
            try:
                stream = cast(
                    AsyncStream[ChatCompletionChunk],
                    await asyncio.wait_for(
                        self._client(spec).chat.completions.create(
                            model=spec.model,
                            messages=openai_messages,  # type: ignore[arg-type]
                            temperature=0,
                            stream=True,
                        ),
                        timeout=spec.timeout_s,
                    ),
                )
                async for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        emitted = True
                        yield chunk.choices[0].delta.content
            except (TimeoutError, openai.OpenAIError) as exc:
                latency = int((self._clock() - started) * 1000)
                last_error = exc
                status = _status_code(exc)
                attempts.append(
                    AttemptRecord(
                        spec.name,
                        spec.model,
                        1,
                        "failed",
                        latency,
                        type(exc).__name__,
                        status_code=status,
                    )
                )
                self._count_provider_failure(spec.name, exc, status)
                await self._record_failure(spec.name)
                self._log(
                    spec,
                    1,
                    "failed",
                    latency_ms=latency,
                    error=type(exc).__name__,
                    streaming=True,
                )
                if emitted:
                    # Part of the answer is already on the wire; never restart it.
                    raise ProviderChainExhausted(tier, tuple(attempts), last_error) from exc
                continue

            latency = int((self._clock() - started) * 1000)
            attempts.append(AttemptRecord(spec.name, spec.model, 1, "ok", latency))
            await self._record_success(spec.name)
            self._log(spec, 1, "ok", latency_ms=latency, streaming=True)
            return

        raise ProviderChainExhausted(tier, tuple(attempts), last_error)

    def provider_failure_counts(self) -> dict[str, dict[str, int]]:
        return {provider: dict(counts) for provider, counts in self._failure_counts.items()}

    def primary_provider(self) -> str | None:
        specs = self.chains.get(Tier.AGENT)
        return specs[0].name if specs else None

    async def provider_status(self) -> dict[str, str]:
        statuses: dict[str, str] = {}
        for name in self.chains.provider_names():
            try:
                status = await self.circuits.status(name)
            except Exception as exc:
                statuses[name] = f"unknown:{type(exc).__name__}"
            else:
                statuses[name] = status.state
        return statuses

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.close()
        self._clients.clear()
        await self.circuits.aclose()
        await self.quota.aclose()


__all__ = ["Gateway", "LLMError", "backoff_seconds"]
