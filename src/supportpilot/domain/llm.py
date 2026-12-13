"""LLM gateway contracts shared by graph nodes and adapters (PRD 7.3, Phase 2).

The domain owns the normalized shapes. Provider-specific payloads never leave the
adapter layer, so graph nodes only see `Msg`, `ToolSpec` and `LLMResult`.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


class Tier(StrEnum):
    """Task tiers from PRD FR-32. Each tier has its own configured provider chain."""

    ROUTER = "router"
    AGENT = "agent"
    JUDGE = "judge"


@dataclass(frozen=True)
class ToolSpec:
    """JSON-schema description of one callable tool."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCallRequest:
    """A model-requested tool call with arguments parsed and validated as JSON."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = "{}"


@dataclass(frozen=True)
class Msg:
    """One chat message in provider-neutral form."""

    role: Role
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: tuple[ToolCallRequest, ...] = ()


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class LLMResult:
    """Normalized completion. `cost_usd_shadow` uses list prices, never real spend."""

    content: str
    tool_calls: tuple[ToolCallRequest, ...]
    usage: Usage
    provider: str
    model: str
    latency_ms: int
    cost_usd_shadow: Decimal
    attempts: int = 1


@dataclass(frozen=True)
class RunContext:
    """Trace identity passed to the gateway; no PII belongs here."""

    run_id: uuid.UUID
    conversation_id: uuid.UUID | None = None
    customer_id: uuid.UUID | None = None


@dataclass(frozen=True)
class AttemptRecord:
    """One provider/attempt outcome, used in logs and on chain exhaustion."""

    provider: str
    model: str
    attempt: int
    outcome: Literal["ok", "retry", "failed", "skipped"]
    latency_ms: int = 0
    error_type: str | None = None
    status_code: int | None = None
    detail: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class LLMError(Exception):
    """Base class for typed LLM failures. Raw provider exceptions never escape."""


class ProviderChainExhausted(LLMError):
    """Every provider in a tier chain was skipped, failed or out of quota."""

    def __init__(
        self,
        tier: Tier,
        attempts: tuple[AttemptRecord, ...],
        last_error: Exception | None = None,
    ) -> None:
        self.tier = tier
        self.attempts = attempts
        self.last_error = last_error
        super().__init__(f"provider chain exhausted for tier {tier.value}")


class ToolCallParseError(LLMError):
    """A model emitted tool arguments that stayed invalid after one repair pass."""

    def __init__(self, tool_name: str, raw_arguments: str, detail: str) -> None:
        self.tool_name = tool_name
        self.raw_arguments = raw_arguments
        self.detail = detail
        super().__init__(f"invalid tool arguments for {tool_name}: {detail}")
