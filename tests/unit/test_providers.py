"""Provider conversion, chain parsing and quota configuration tests."""

from __future__ import annotations

from decimal import Decimal

import pytest
from openai.types.chat import ChatCompletion

from supportpilot.adapters.llm.pricing import ModelPrice
from supportpilot.adapters.llm.providers import (
    ProviderSpec,
    build_chains,
    completion_to_result,
    message_to_openai,
    parse_chain,
    parse_quotas,
    tool_spec_to_openai,
)
from supportpilot.adapters.llm.quota import QuotaLimits
from supportpilot.config import Settings
from supportpilot.domain.llm import Msg, Tier, ToolCallRequest, ToolSpec

SPEC = ProviderSpec(
    name="groq",
    model="llama-3.3-70b-versatile",
    base_url="https://api.groq.com/openai/v1",
    api_key="test",
    timeout_s=20.0,
    max_attempts=2,
    quota=QuotaLimits(rpm=30, rpd=1000),
    price=ModelPrice(Decimal("0.59"), Decimal("0.79")),
)


def test_chain_parser_keeps_free_model_suffix() -> None:
    parsed = parse_chain(
        "groq:llama-3.3-70b-versatile,openrouter:meta-llama/llama-3.3-70b-instruct:free"
    )
    assert parsed == [
        ("groq", "llama-3.3-70b-versatile"),
        ("openrouter", "meta-llama/llama-3.3-70b-instruct:free"),
    ]


def test_chain_parser_rejects_missing_model() -> None:
    with pytest.raises(ValueError, match="invalid tier chain"):
        parse_chain("groq")


def test_quota_parser_overrides_defaults() -> None:
    quotas = parse_quotas("groq:10:100,gemini:5:50")
    assert quotas["groq"] == QuotaLimits(rpm=10, rpd=100)
    assert quotas["gemini"] == QuotaLimits(rpm=5, rpd=50)
    assert quotas["openrouter"] == QuotaLimits(rpm=20, rpd=50)


def test_quota_parser_rejects_bad_entry() -> None:
    with pytest.raises(ValueError, match="invalid PROVIDER_QUOTAS"):
        parse_quotas("groq:not-a-number:100")


def test_chain_builder_drops_providers_without_keys() -> None:
    settings = Settings(groq_api_key="g", gemini_api_key="m", openrouter_api_key=None)
    chains = build_chains(settings)
    assert [spec.name for spec in chains.get(Tier.ROUTER)] == ["groq", "gemini"]
    assert [spec.name for spec in chains.get(Tier.AGENT)] == ["groq", "gemini"]
    assert [spec.name for spec in chains.get(Tier.JUDGE)] == ["gemini"]


def test_chain_builder_fails_closed_when_no_provider_has_a_key() -> None:
    settings = Settings(groq_api_key="g", gemini_api_key=None, openrouter_api_key=None)
    with pytest.raises(ValueError, match="no usable providers for tier judge"):
        build_chains(settings)


def test_assistant_tool_history_converts_back_to_openai() -> None:
    message = Msg(
        role="assistant",
        content="",
        tool_calls=(
            ToolCallRequest(
                id="call_1",
                name="lookup_order",
                arguments={"order_number": "NL-10042"},
                raw_arguments='{"order_number": "NL-10042"}',
            ),
        ),
    )
    payload = message_to_openai(message)
    assert payload["tool_calls"][0]["function"]["name"] == "lookup_order"
    assert payload["tool_calls"][0]["function"]["arguments"] == '{"order_number": "NL-10042"}'


def test_tool_result_message_keeps_call_id() -> None:
    payload = message_to_openai(
        Msg(role="tool", content="shipped", tool_call_id="call_1", name="lookup_order")
    )
    assert payload == {
        "role": "tool",
        "content": "shipped",
        "tool_call_id": "call_1",
        "name": "lookup_order",
    }


def test_tool_spec_converts_to_function_schema() -> None:
    spec = ToolSpec(
        name="lookup_order",
        description="Look up an order",
        parameters={"type": "object", "properties": {"order_number": {"type": "string"}}},
    )
    payload = tool_spec_to_openai(spec)
    assert payload["type"] == "function"
    assert payload["function"]["name"] == "lookup_order"


def test_completion_normalization_computes_tokens_and_cost() -> None:
    completion = ChatCompletion.model_validate(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "llama-3.3-70b-versatile",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1_000_000,
                "completion_tokens": 0,
                "total_tokens": 1_000_000,
            },
        }
    )
    result = completion_to_result(
        completion,
        SPEC,
        latency_ms=12,
        attempts=1,
        cost_usd_shadow=Decimal("0.590000"),
    )
    assert result.content == "Hello"
    assert result.usage.prompt_tokens == 1_000_000
    assert result.cost_usd_shadow == Decimal("0.590000")
    assert result.provider == "groq"
    assert result.attempts == 1
