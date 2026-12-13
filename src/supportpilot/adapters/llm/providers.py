"""OpenAI-compatible provider adapters (PRD 3.4, 7.3).

One OpenAI SDK client per provider. Groq, Gemini and OpenRouter all expose the
OpenAI chat-completions protocol, so the only per-provider data is the base URL
and API key.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
)

from supportpilot.adapters.llm.pricing import ModelPrice, price_for
from supportpilot.adapters.llm.quota import QuotaLimits
from supportpilot.adapters.llm.repair import parse_tool_arguments
from supportpilot.config import Settings
from supportpilot.domain.llm import LLMResult, Msg, Tier, ToolCallRequest, ToolSpec, Usage

log = logging.getLogger(__name__)

PROVIDER_BASE_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openrouter": "https://openrouter.ai/api/v1",
}

# Conservative free-tier windows; verify in docs/free-tier-snapshot.md.
DEFAULT_QUOTAS: dict[str, QuotaLimits] = {
    "groq": QuotaLimits(rpm=30, rpd=1000),
    "gemini": QuotaLimits(rpm=10, rpd=250),
    "openrouter": QuotaLimits(rpm=20, rpd=50),
}


@dataclass(frozen=True)
class ProviderSpec:
    """One model in a tier chain, including everything needed to call it."""

    name: str
    model: str
    base_url: str
    api_key: str
    timeout_s: float
    max_attempts: int
    quota: QuotaLimits
    price: ModelPrice


@dataclass(frozen=True)
class ProviderChains:
    by_tier: dict[Tier, tuple[ProviderSpec, ...]]

    def get(self, tier: Tier) -> tuple[ProviderSpec, ...]:
        return self.by_tier.get(tier, ())

    def provider_names(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for specs in self.by_tier.values():
            for spec in specs:
                seen.setdefault(spec.name, None)
        return tuple(seen)


def parse_quotas(raw: str) -> dict[str, QuotaLimits]:
    quotas = dict(DEFAULT_QUOTAS)
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            provider, rpm_text, rpd_text = part.split(":")
            quotas[provider.strip()] = QuotaLimits(int(rpm_text), int(rpd_text))
        except ValueError as exc:
            raise ValueError(f"invalid PROVIDER_QUOTAS entry: {part!r}") from exc
    return quotas


def parse_chain(raw: str) -> list[tuple[str, str]]:
    """Parse `provider:model,provider:model` while keeping `:free` model suffixes."""
    entries: list[tuple[str, str]] = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        provider, separator, model = chunk.partition(":")
        if not separator or not provider or not model:
            raise ValueError(f"invalid tier chain entry: {chunk!r}")
        entries.append((provider.strip(), model.strip()))
    return entries


def build_chains(settings: Settings) -> ProviderChains:
    """Resolve tier chains, dropping providers with no key and failing closed if empty."""
    quotas = parse_quotas(settings.provider_quotas)
    by_tier: dict[Tier, tuple[ProviderSpec, ...]] = {}
    for tier, raw in (
        (Tier.ROUTER, settings.tier_router_chain),
        (Tier.AGENT, settings.tier_agent_chain),
        (Tier.JUDGE, settings.tier_judge_chain),
    ):
        specs: list[ProviderSpec] = []
        for provider, model in parse_chain(raw):
            base_url = PROVIDER_BASE_URLS.get(provider)
            if base_url is None:
                raise ValueError(f"unknown provider {provider!r} in tier {tier.value}")
            api_key = settings.provider_key(provider)
            if not api_key:
                log.warning("provider_missing_key provider=%s tier=%s", provider, tier.value)
                continue
            specs.append(
                ProviderSpec(
                    name=provider,
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    timeout_s=float(settings.provider_timeout_s),
                    max_attempts=settings.provider_max_attempts,
                    quota=quotas.get(provider, QuotaLimits(rpm=10, rpd=100)),
                    price=price_for(model),
                )
            )
        if not specs:
            raise ValueError(
                f"no usable providers for tier {tier.value}; set an API key and check "
                f"TIER_{tier.value.upper()}_CHAIN"
            )
        by_tier[tier] = tuple(specs)
    return ProviderChains(by_tier)


ClientFactory = Callable[[ProviderSpec], AsyncOpenAI]


def default_client_factory(spec: ProviderSpec) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=spec.api_key,
        base_url=spec.base_url,
        timeout=spec.timeout_s,
        max_retries=0,  # the gateway owns retries and observes every attempt
    )


def message_to_openai(message: Msg) -> dict[str, Any]:
    payload: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.role == "tool":
        if message.tool_call_id:
            payload["tool_call_id"] = message.tool_call_id
        if message.name:
            payload["name"] = message.name
    if message.role == "assistant" and message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.raw_arguments
                    if call.raw_arguments != "{}"
                    else json.dumps(call.arguments),
                },
            }
            for call in message.tool_calls
        ]
    return payload


def messages_to_openai(messages: list[Msg]) -> list[dict[str, Any]]:
    return [message_to_openai(message) for message in messages]


def tool_spec_to_openai(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def tools_to_openai(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [tool_spec_to_openai(tool) for tool in tools]


def completion_to_result(
    completion: ChatCompletion,
    spec: ProviderSpec,
    *,
    latency_ms: int,
    attempts: int,
    cost_usd_shadow: Decimal,
) -> LLMResult:
    """Normalize an OpenAI-shaped completion. Provider shapes stop here."""
    choice = completion.choices[0]
    message = choice.message
    content = (message.content or "").strip()
    calls: list[ToolCallRequest] = []
    for call in message.tool_calls or []:
        if not isinstance(call, ChatCompletionMessageFunctionToolCall):
            continue
        raw_arguments = call.function.arguments or "{}"
        calls.append(
            ToolCallRequest(
                id=call.id,
                name=call.function.name,
                arguments=parse_tool_arguments(raw_arguments, tool_name=call.function.name),
                raw_arguments=raw_arguments,
            )
        )
    usage = completion.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    cached_tokens = 0
    if usage and usage.prompt_tokens_details is not None:
        cached_tokens = usage.prompt_tokens_details.cached_tokens or 0
    return LLMResult(
        content=content,
        tool_calls=tuple(calls),
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        ),
        provider=spec.name,
        model=spec.model,
        latency_ms=latency_ms,
        cost_usd_shadow=cost_usd_shadow,
        attempts=attempts,
    )
