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
    recent_sentiments: tuple[str, ...] = ()
    conversation_summary: str | None = None


@dataclass(frozen=True)
class ConversationUpdates:
    """Messages newer than the poll cursor plus the current conversation status."""

    conversation_id: uuid.UUID
    status: str
    messages: tuple[MessageView, ...]
    next_since: datetime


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
    conversation_id: uuid.UUID | None = None
    run_id: uuid.UUID | None = None
    summary: str = ""
    assigned_admin: uuid.UUID | None = None
    claimed_at: datetime | None = None
    resolved_at: datetime | None = None
    resolution_note: str | None = None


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
    langfuse_trace_id: str | None = None
    conversation_summary: str | None = None


@dataclass(frozen=True)
class RunSummaryView:
    """Admin run-list row (PRD 9.2)."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    status: str
    intent: str | None
    confidence: float | None
    sentiment: str | None
    escalated: bool
    prompt_tokens: int
    completion_tokens: int
    cost_usd_shadow: Decimal
    ttft_ms: int | None
    latency_ms: int | None
    config_hash: str
    langfuse_trace_id: str | None
    error_code: str | None
    started_at: datetime
    ended_at: datetime | None


@dataclass(frozen=True)
class RunStepView:
    ordinal: int
    node: str
    duration_ms: int
    payload: dict[str, Any]


@dataclass(frozen=True)
class RunToolCallView:
    tool_name: str
    outcome: str
    duration_ms: int
    deny_reason: str | None = None
    args_masked: dict[str, Any] = field(default_factory=dict)
    result_masked: dict[str, Any] | None = None


@dataclass(frozen=True)
class RunChunkView:
    chunk_id: str | None
    title: str | None
    heading_path: str | None
    source_path: str | None
    text: str
    score: float | None = None
    fused_score: float | None = None
    dense_score: float | None = None
    keyword_score: float | None = None


@dataclass(frozen=True)
class RunScoresView:
    c_intent: float | None = None
    c_evidence: float | None = None
    c_verify: float | None = None
    combined: float | None = None


@dataclass(frozen=True)
class RunDetailView(RunSummaryView):
    """Admin run detail: steps, tool calls, retrieved chunks and confidence scores."""

    steps: tuple[RunStepView, ...] = ()
    tool_calls: tuple[RunToolCallView, ...] = ()
    chunks: tuple[RunChunkView, ...] = ()
    scores: RunScoresView = field(default_factory=RunScoresView)


class ConversationClosedError(Exception):
    """The conversation no longer accepts customer messages."""


class InvalidCursorError(Exception):
    """A pagination cursor could not be decoded."""
