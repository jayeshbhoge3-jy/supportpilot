"""Conversation-facing value objects.

Framework-free so the chat service, API schemas and adapters share one shape.
Money stays Decimal and timestamps stay timezone-aware.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any

from supportpilot.domain.confirmations import ConfirmationView


@dataclass(frozen=True)
class CustomerSummary:
    id: uuid.UUID
    display_name: str
    tier: str
    persona_key: str | None


@dataclass(frozen=True)
class MessageView:
    id: uuid.UUID
    role: str
    content: str
    citations: tuple[dict[str, Any], ...]
    run_id: uuid.UUID | None
    created_at: datetime


@dataclass(frozen=True)
class ConversationView:
    id: uuid.UUID
    status: str
    summary: str | None
    created_at: datetime
    updated_at: datetime
    messages: tuple[MessageView, ...] = ()
    pending_confirmation: ConfirmationView | None = None


@dataclass(frozen=True)
class TurnStart:
    run_id: uuid.UUID
    user_message_id: uuid.UUID
    history: tuple[MessageView, ...]
    started_at: datetime


@dataclass(frozen=True)
class EscalationRequest:
    reason_code: str
    summary: str


@dataclass(frozen=True)
class EscalationView:
    id: uuid.UUID
    reason_code: str
    status: str
    created_at: datetime


@dataclass(frozen=True)
class RunOutcome:
    """Everything persisted when a turn ends."""

    status: str
    intent: str | None
    confidence: float | None
    sentiment: str | None
    escalated: bool
    prompt_tokens: int
    completion_tokens: int
    cost_usd_shadow: Decimal
    ttft_ms: int | None
    latency_ms: int
    tier_models: dict[str, str] = field(default_factory=dict)
    assistant_text: str = ""
    citations: tuple[dict[str, Any], ...] = ()
    escalation: EscalationRequest | None = None


class ConversationClosedError(Exception):
    """The conversation no longer accepts customer messages."""
