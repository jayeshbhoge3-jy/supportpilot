"""Deterministic scripted LLM for tests and offline development (PRD Phase 2).

FakeLLM implements the same port as the live gateway. It never touches the network,
records every call, and replays queued turns in order. A tool call may be written as
a JSON string (including deliberately malformed JSON, to exercise the repair shim) or
as a dict.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from supportpilot.adapters.llm.repair import parse_tool_arguments
from supportpilot.domain.llm import (
    LLMResult,
    Msg,
    RunContext,
    Tier,
    ToolCallRequest,
    ToolSpec,
    Usage,
)

_WORD = re.compile(r"\S+\s*")
DEFAULT_CONTENT = (
    "I can help with order status, refunds, returns and Northlane Store policies. "
    "What would you like to do?"
)


@dataclass(frozen=True)
class FakeToolCall:
    name: str
    arguments: str | dict[str, Any] = field(default_factory=dict)
    id: str = ""


@dataclass(frozen=True)
class FakeTurn:
    content: str = ""
    tool_calls: tuple[FakeToolCall, ...] = ()
    prompt_tokens: int = 12
    completion_tokens: int = 8
    error: Exception | None = None
    stream_chunks: tuple[str, ...] = ()


@dataclass(frozen=True)
class FakeCall:
    tier: Tier
    messages: tuple[Msg, ...]
    tools: tuple[ToolSpec, ...]
    run: RunContext
    streamed: bool = False


def turn(*, content: str = "", tool_calls: Sequence[FakeToolCall] = ()) -> FakeTurn:
    """Small helper to keep test scripts readable."""
    return FakeTurn(content=content, tool_calls=tuple(tool_calls))


def call_tool(name: str, arguments: str | dict[str, Any], *, id: str = "") -> FakeToolCall:
    return FakeToolCall(name=name, arguments=arguments, id=id)


class FakeLLM:
    def __init__(
        self,
        script: Mapping[Tier | str, Sequence[FakeTurn]] | Sequence[FakeTurn] | None = None,
        *,
        strict: bool = False,
        default_content: str = DEFAULT_CONTENT,
    ) -> None:
        self.strict = strict
        self.default_content = default_content
        self.calls: list[FakeCall] = []
        self._queues: dict[Tier, deque[FakeTurn]] = {tier: deque() for tier in Tier}
        if script is not None:
            if isinstance(script, Mapping):
                for key, turns in script.items():
                    tier = Tier(key)
                    self._queues[tier].extend(turns)
            else:
                # A flat script is the common case: the agent tier.
                self._queues[Tier.AGENT].extend(script)

    def enqueue(self, tier: Tier | str, *turns: FakeTurn) -> FakeLLM:
        self._queues[Tier(tier)].extend(turns)
        return self

    def reset(self) -> None:
        self.calls.clear()
        for queue in self._queues.values():
            queue.clear()

    def _next_turn(self, tier: Tier) -> FakeTurn:
        queue = self._queues[tier]
        if queue:
            return queue.popleft()
        if self.strict:
            raise AssertionError(f"FakeLLM script exhausted for tier {tier.value!r}")
        return FakeTurn(content=self.default_content)

    def _tool_calls(self, selected: FakeTurn) -> tuple[ToolCallRequest, ...]:
        parsed: list[ToolCallRequest] = []
        for index, item in enumerate(selected.tool_calls):
            raw = item.arguments if isinstance(item.arguments, str) else json.dumps(item.arguments)
            parsed.append(
                ToolCallRequest(
                    id=item.id or f"call_{index + 1}",
                    name=item.name,
                    arguments=parse_tool_arguments(raw, tool_name=item.name),
                    raw_arguments=raw,
                )
            )
        return tuple(parsed)

    def _record(
        self,
        tier: Tier,
        messages: list[Msg],
        tools: list[ToolSpec] | None,
        run: RunContext,
        *,
        streamed: bool,
    ) -> tuple[FakeTurn, tuple[ToolCallRequest, ...]]:
        self.calls.append(
            FakeCall(
                tier=tier,
                messages=tuple(messages),
                tools=tuple(tools or ()),
                run=run,
                streamed=streamed,
            )
        )
        selected = self._next_turn(tier)
        if selected.error is not None:
            raise selected.error
        return selected, self._tool_calls(selected)

    async def chat(
        self,
        tier: Tier,
        messages: list[Msg],
        tools: list[ToolSpec] | None = None,
        *,
        run: RunContext,
    ) -> LLMResult:
        selected, tool_calls = self._record(tier, messages, tools, run, streamed=False)
        return LLMResult(
            content=selected.content,
            tool_calls=tool_calls,
            usage=Usage(
                prompt_tokens=selected.prompt_tokens,
                completion_tokens=selected.completion_tokens,
            ),
            provider="fake",
            model=f"fake-{tier.value}",
            latency_ms=0,
            cost_usd_shadow=Decimal("0.000000"),
            attempts=1,
        )

    async def stream(
        self,
        tier: Tier,
        messages: list[Msg],
        *,
        run: RunContext,
    ) -> AsyncIterator[str]:
        selected, _ = self._record(tier, messages, None, run, streamed=True)
        chunks = (
            selected.stream_chunks
            if selected.stream_chunks
            else tuple(_WORD.findall(selected.content))
        )
        for chunk in chunks:
            yield chunk

    async def provider_status(self) -> dict[str, str]:
        return {"fake": "ok"}

    def provider_failure_counts(self) -> dict[str, dict[str, int]]:
        return {"fake": {"rate_limit": 0, "server_error": 0, "timeout": 0}}

    def primary_provider(self) -> str | None:
        return "fake"

    async def aclose(self) -> None:
        return None
