"""Pydantic API schemas. Request models forbid unknown fields (PRD 9.4)."""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DemoLoginRequest(StrictModel):
    persona_id: str = Field(min_length=1, max_length=40, pattern=r"^[a-z][a-z0-9_-]*$")


class CustomerOut(BaseModel):
    id: uuid.UUID
    display_name: str
    tier: str
    persona_id: str | None


class DemoLoginOut(BaseModel):
    access_token: str
    token_type: str = "bearer"  # noqa: S105 - token scheme, not a secret
    expires_at: datetime
    customer: CustomerOut


class PersonaOut(BaseModel):
    persona_id: str
    display_name: str
    tier: str
    blurb: str
    example_prompts: list[str]


class MessageOut(BaseModel):
    id: uuid.UUID
    role: str
    content: str
    citations: list[dict[str, Any]]
    run_id: uuid.UUID | None
    created_at: datetime


class ConversationListItem(BaseModel):
    id: uuid.UUID
    status: str
    summary: str | None
    created_at: datetime
    updated_at: datetime


class ConfirmationOut(BaseModel):
    id: uuid.UUID
    kind: str
    title: str
    order_number: str | None
    amount: Decimal | None
    expires_at: datetime


class ConversationOut(ConversationListItem):
    messages: list[MessageOut]
    pending_confirmation: ConfirmationOut | None = None


class ConversationListOut(BaseModel):
    items: list[ConversationListItem]
    next_cursor: str | None


class SendMessageRequest(StrictModel):
    text: str = Field(min_length=1, max_length=2_000)


class ConfirmRequest(StrictModel):
    confirmation_id: uuid.UUID
    decision: Literal["approve", "decline"]


class KbChunkOut(BaseModel):
    chunk_id: uuid.UUID
    title: str
    heading_path: str
    source_path: str
    text: str
    doc_version: int


class ConversationUpdatesOut(BaseModel):
    conversation_id: uuid.UUID
    status: str
    messages: list[MessageOut]
    next_since: datetime


class AdminLoginRequest(StrictModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=200)


class AdminOut(BaseModel):
    id: uuid.UUID
    email: str
    display_name: str
    role: str


class AdminLoginOut(BaseModel):
    access_token: str
    token_type: str = "bearer"  # noqa: S105 - token scheme, not a secret
    expires_at: datetime
    admin: AdminOut


class EscalationOut(BaseModel):
    id: uuid.UUID
    conversation_id: uuid.UUID
    run_id: uuid.UUID | None
    reason_code: str
    summary: str
    status: str
    assigned_admin: uuid.UUID | None
    claimed_at: datetime | None
    resolved_at: datetime | None
    resolution_note: str | None
    created_at: datetime


class EscalationListOut(BaseModel):
    items: list[EscalationOut]


class EscalationReplyRequest(StrictModel):
    message: str = Field(min_length=1, max_length=2_000)

    @field_validator("message")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be blank")
        return stripped


class EscalationResolveRequest(StrictModel):
    note: str = Field(min_length=1, max_length=1_000)

    @field_validator("note")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("note must not be blank")
        return stripped


class RunStepOut(BaseModel):
    ordinal: int
    node: str
    duration_ms: int
    payload: dict[str, Any]


class RunToolCallOut(BaseModel):
    tool_name: str
    outcome: str
    duration_ms: int
    deny_reason: str | None = None
    args_masked: dict[str, Any] = Field(default_factory=dict)
    result_masked: dict[str, Any] | None = None


class RunChunkOut(BaseModel):
    chunk_id: str | None = None
    title: str | None = None
    heading_path: str | None = None
    source_path: str | None = None
    text: str
    score: float | None = None
    fused_score: float | None = None
    dense_score: float | None = None
    keyword_score: float | None = None


class RunScoresOut(BaseModel):
    c_intent: float | None = None
    c_evidence: float | None = None
    c_verify: float | None = None
    combined: float | None = None


class RunSummaryOut(BaseModel):
    id: uuid.UUID
    conversation_id: uuid.UUID
    status: str
    intent: str | None
    confidence: float | None
    sentiment: str | None = None
    escalated: bool
    latency_ms: int | None
    ttft_ms: int | None
    prompt_tokens: int
    completion_tokens: int
    cost_usd_shadow: str
    config_hash: str
    langfuse_trace_id: str | None
    error_code: str | None = None
    started_at: datetime
    ended_at: datetime | None


class RunListOut(BaseModel):
    items: list[RunSummaryOut]
    next_cursor: str | None


class RunDetailOut(RunSummaryOut):
    steps: list[RunStepOut]
    tool_calls: list[RunToolCallOut]
    chunks: list[RunChunkOut]
    scores: RunScoresOut


class AdminMessageListOut(BaseModel):
    items: list[MessageOut]


class KbDocumentOut(BaseModel):
    id: uuid.UUID
    source_path: str
    title: str
    version: int
    status: str
    chunk_count: int
    content_hash: str
    created_at: datetime


class KbDocumentListOut(BaseModel):
    items: list[KbDocumentOut]


class KbReindexOut(BaseModel):
    status: str
    chunks: int = 0


class EvalCaseResultOut(BaseModel):
    case_id: str
    metric: str
    score: float | None = None
    passed: bool
    detail: dict[str, Any] = Field(default_factory=dict)


class EvalRunSummaryOut(BaseModel):
    id: uuid.UUID
    suite: str
    dataset_version: str
    config_hash: str
    git_sha: str
    status: str
    summary: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime | None = None
    ended_at: datetime | None = None


class EvalRunListOut(BaseModel):
    items: list[EvalRunSummaryOut]


class EvalRunDetailOut(EvalRunSummaryOut):
    results: list[EvalCaseResultOut]
