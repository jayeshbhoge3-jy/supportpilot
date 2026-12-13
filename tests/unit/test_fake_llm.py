"""FakeLLM behaviour: deterministic replay, tool scripts, streaming, recording."""

from __future__ import annotations

import uuid

import pytest

from supportpilot.adapters.llm.fake import FakeLLM, FakeTurn, call_tool, turn
from supportpilot.domain.llm import Msg, RunContext, Tier

RUN = RunContext(run_id=uuid.UUID(int=2))
MESSAGES = [Msg(role="user", content="Where is NL-10042?")]


async def test_scripted_tool_turn_then_answer() -> None:
    fake = FakeLLM(
        {
            Tier.AGENT: [
                FakeTurn(tool_calls=(call_tool("lookup_order", '{"order_number": "NL-10042"}'),)),
                turn(content="It shipped and arrives tomorrow."),
            ]
        },
        strict=True,
    )

    first = await fake.chat(Tier.AGENT, MESSAGES, run=RUN)
    assert first.tool_calls[0].name == "lookup_order"
    assert first.tool_calls[0].arguments == {"order_number": "NL-10042"}
    assert first.provider == "fake"
    assert first.cost_usd_shadow == 0

    second = await fake.chat(Tier.AGENT, MESSAGES, run=RUN)
    assert second.content == "It shipped and arrives tomorrow."
    assert len(fake.calls) == 2
    assert fake.calls[0].messages == tuple(MESSAGES)
    await fake.aclose()


async def test_stream_yields_scripted_chunks() -> None:
    fake = FakeLLM({Tier.AGENT: [FakeTurn(stream_chunks=("Hello", " ", "Maya"))]})
    chunks = [chunk async for chunk in fake.stream(Tier.AGENT, MESSAGES, run=RUN)]
    assert chunks == ["Hello", " ", "Maya"]
    assert fake.calls[0].streamed is True


async def test_strict_script_exhaustion_is_explicit() -> None:
    fake = FakeLLM(strict=True)
    with pytest.raises(AssertionError, match="exhausted"):
        await fake.chat(Tier.AGENT, MESSAGES, run=RUN)


async def test_default_answer_keeps_offline_demo_alive() -> None:
    fake = FakeLLM()
    result = await fake.chat(Tier.ROUTER, MESSAGES, run=RUN)
    assert "order status" in result.content
    assert await fake.provider_status() == {"fake": "ok"}
