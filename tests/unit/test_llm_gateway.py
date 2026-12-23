"""Gateway, circuit, quota and tool-repair tests with a mocked OpenAI transport.

PRD Phase 2 tests: 429, 5xx, timeout, malformed tool JSON, chain exhaustion,
circuit open and half-open. No network is used.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from decimal import Decimal
from typing import Any

import httpx2
import openai
import pytest

from supportpilot.adapters.llm.circuit import InMemoryCircuitBreaker
from supportpilot.adapters.llm.gateway import Gateway
from supportpilot.adapters.llm.pricing import ModelPrice, shadow_cost_usd
from supportpilot.adapters.llm.providers import ProviderChains, ProviderSpec
from supportpilot.adapters.llm.quota import InMemoryQuota, QuotaLimits
from supportpilot.adapters.llm.repair import parse_tool_arguments
from supportpilot.domain.llm import (
    Msg,
    ProviderChainExhausted,
    RunContext,
    Tier,
    ToolCallParseError,
)

RUN = RunContext(run_id=uuid.UUID(int=1))
MESSAGES = [Msg(role="user", content="Where is NL-10042?")]
PRICE = ModelPrice(Decimal("1.00"), Decimal("2.00"))


async def no_sleep(_: float) -> None:
    return None


def make_spec(
    name: str,
    *,
    base_url: str,
    model: str = "test-model",
    max_attempts: int = 1,
    timeout_s: float = 5.0,
) -> ProviderSpec:
    return ProviderSpec(
        name=name,
        model=model,
        base_url=base_url,
        api_key="test-key",
        timeout_s=timeout_s,
        max_attempts=max_attempts,
        quota=QuotaLimits(rpm=100, rpd=1000),
        price=PRICE,
    )


def completion_body(
    content: str = "Hello",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 2,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def error_body(message: str) -> dict[str, Any]:
    return {"error": {"message": message, "type": "test_error", "param": None, "code": None}}


class MockNetwork:
    """One mocked transport shared by every provider client in a test."""

    def __init__(
        self,
        handler: Callable[[httpx2.Request], httpx2.Response | Awaitable[httpx2.Response]],
    ) -> None:
        self.transport = httpx2.MockTransport(handler)

    def __call__(self, spec: ProviderSpec) -> openai.AsyncOpenAI:
        http_client = httpx2.AsyncClient(transport=self.transport)
        return openai.AsyncOpenAI(
            api_key=spec.api_key,
            base_url=spec.base_url,
            max_retries=0,
            timeout=spec.timeout_s,
            http_client=http_client,
        )


@pytest.mark.req("FR-31", "FR-32")
async def test_primary_429_falls_back_to_secondary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen = {"primary": 0, "fallback": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.host == "primary.test":
            seen["primary"] += 1
            return httpx2.Response(
                429,
                json=error_body("rate limited"),
                headers={"retry-after": "0"},
                request=request,
            )
        seen["fallback"] += 1
        return httpx2.Response(
            200, json=completion_body("Order NL-10042 shipped."), request=request
        )

    network = MockNetwork(handler)
    chains = ProviderChains(
        {
            Tier.AGENT: (
                make_spec("primary", base_url="https://primary.test/v1", max_attempts=2),
                make_spec("fallback", base_url="https://fallback.test/v1"),
            )
        }
    )
    gateway = Gateway(
        chains, InMemoryCircuitBreaker(), InMemoryQuota(), client_factory=network, sleep=no_sleep
    )
    try:
        result = await gateway.chat(Tier.AGENT, MESSAGES, run=RUN)
    finally:
        await gateway.aclose()

    assert result.provider == "fallback"
    assert result.content == "Order NL-10042 shipped."
    assert result.attempts == 3
    assert seen == {"primary": 2, "fallback": 1}
    output = capsys.readouterr().out
    assert output.count("llm_attempt") == 3


async def test_primary_500_falls_back() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.host == "primary.test":
            return httpx2.Response(500, json=error_body("boom"), request=request)
        return httpx2.Response(200, json=completion_body("Fallback answer"), request=request)

    network = MockNetwork(handler)
    chains = ProviderChains(
        {
            Tier.AGENT: (
                make_spec("primary", base_url="https://primary.test/v1"),
                make_spec("fallback", base_url="https://fallback.test/v1"),
            )
        }
    )
    gateway = Gateway(
        chains, InMemoryCircuitBreaker(), InMemoryQuota(), client_factory=network, sleep=no_sleep
    )
    try:
        result = await gateway.chat(Tier.AGENT, MESSAGES, run=RUN)
    finally:
        await gateway.aclose()
    assert result.provider == "fallback"


async def test_timeout_falls_back() -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.host == "primary.test":
            await asyncio.sleep(0.2)
            return httpx2.Response(200, json=completion_body("too late"), request=request)
        return httpx2.Response(200, json=completion_body("Fallback after timeout"), request=request)

    network = MockNetwork(handler)
    chains = ProviderChains(
        {
            Tier.AGENT: (
                make_spec("primary", base_url="https://primary.test/v1", timeout_s=0.05),
                make_spec("fallback", base_url="https://fallback.test/v1"),
            )
        }
    )
    gateway = Gateway(
        chains, InMemoryCircuitBreaker(), InMemoryQuota(), client_factory=network, sleep=no_sleep
    )
    try:
        result = await gateway.chat(Tier.AGENT, MESSAGES, run=RUN)
    finally:
        await gateway.aclose()
    assert result.provider == "fallback"
    assert result.content == "Fallback after timeout"


async def test_malformed_tool_json_fails_the_step() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json=completion_body(
                "",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup_order",
                            "arguments": '{"order_number": ',
                        },
                    }
                ],
            ),
            request=request,
        )

    network = MockNetwork(handler)
    chains = ProviderChains(
        {Tier.AGENT: (make_spec("primary", base_url="https://primary.test/v1"),)}
    )
    gateway = Gateway(chains, InMemoryCircuitBreaker(), InMemoryQuota(), client_factory=network)
    try:
        with pytest.raises(ToolCallParseError):
            await gateway.chat(Tier.AGENT, MESSAGES, run=RUN)
    finally:
        await gateway.aclose()


async def test_single_quotes_and_trailing_comma_are_repaired() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json=completion_body(
                "",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup_order",
                            "arguments": "{'order_number': 'NL-10042',}",
                        },
                    }
                ],
            ),
            request=request,
        )

    network = MockNetwork(handler)
    chains = ProviderChains(
        {Tier.AGENT: (make_spec("primary", base_url="https://primary.test/v1"),)}
    )
    gateway = Gateway(chains, InMemoryCircuitBreaker(), InMemoryQuota(), client_factory=network)
    try:
        result = await gateway.chat(Tier.AGENT, MESSAGES, run=RUN)
    finally:
        await gateway.aclose()
    assert result.tool_calls[0].name == "lookup_order"
    assert result.tool_calls[0].arguments == {"order_number": "NL-10042"}


async def test_chain_exhaustion_is_typed() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(500, json=error_body("down"), request=request)

    network = MockNetwork(handler)
    chains = ProviderChains(
        {
            Tier.AGENT: (
                make_spec("one", base_url="https://one.test/v1"),
                make_spec("two", base_url="https://two.test/v1"),
            )
        }
    )
    gateway = Gateway(
        chains, InMemoryCircuitBreaker(), InMemoryQuota(), client_factory=network, sleep=no_sleep
    )
    try:
        with pytest.raises(ProviderChainExhausted) as raised:
            await gateway.chat(Tier.AGENT, MESSAGES, run=RUN)
    finally:
        await gateway.aclose()

    assert raised.value.tier is Tier.AGENT
    assert [attempt.provider for attempt in raised.value.attempts] == ["one", "two"]
    assert raised.value.last_error is not None


async def test_circuit_opens_half_opens_and_closes() -> None:
    now = [1000.0]
    breaker = InMemoryCircuitBreaker(clock=lambda: now[0])

    assert await breaker.allow("groq")
    for _ in range(3):
        await breaker.record_failure("groq")

    status = await breaker.status("groq")
    assert status.state == "open"
    assert not await breaker.allow("groq")

    now[0] += 61
    assert (await breaker.status("groq")).state == "half_open"
    assert await breaker.allow("groq")
    assert not await breaker.allow("groq")  # exactly one probe

    await breaker.record_success("groq")
    assert (await breaker.status("groq")).state == "closed"
    assert await breaker.allow("groq")


async def test_failed_half_open_probe_reopens_immediately() -> None:
    now = [1000.0]
    breaker = InMemoryCircuitBreaker(clock=lambda: now[0])
    for _ in range(3):
        await breaker.record_failure("groq")

    now[0] += 61
    assert await breaker.allow("groq")
    await breaker.record_failure("groq")

    assert (await breaker.status("groq")).state == "open"
    assert not await breaker.allow("groq")


async def test_quota_enforces_minute_and_day_windows() -> None:
    now = [0.0]
    quota = InMemoryQuota(clock=lambda: now[0])
    limits = QuotaLimits(rpm=2, rpd=3)

    assert await quota.try_acquire("groq", limits)
    assert await quota.try_acquire("groq", limits)
    assert not await quota.try_acquire("groq", limits)

    now[0] = 61.0
    assert await quota.try_acquire("groq", limits)
    assert not await quota.try_acquire("groq", limits)


def test_shadow_cost_uses_list_prices() -> None:
    assert shadow_cost_usd("llama-3.3-70b-versatile", 1_000_000, 0) == Decimal("0.590000")
    assert shadow_cost_usd("llama-3.3-70b-versatile", 0, 1_000_000) == Decimal("0.790000")
    assert shadow_cost_usd("gemini-2.0-flash", 500_000, 100_000) == Decimal("0.090000")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"order_number": "NL-10042"}', {"order_number": "NL-10042"}),
        ("{'order_number': 'NL-10042'}", {"order_number": "NL-10042"}),
        ('{"order_number": "NL-10042",}', {"order_number": "NL-10042"}),
        ('```json\n{"order_number": "NL-10042"}\n```', {"order_number": "NL-10042"}),
        ("", {}),
    ],
)
def test_tool_argument_repair(raw: str, expected: dict[str, Any]) -> None:
    assert parse_tool_arguments(raw) == expected


def test_unrepairable_tool_arguments_raise() -> None:
    with pytest.raises(ToolCallParseError):
        parse_tool_arguments('{"order_number": ', tool_name="lookup_order")
