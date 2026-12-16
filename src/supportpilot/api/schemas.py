"""Pydantic API schemas. Request models forbid unknown fields (PRD 9.4)."""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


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
