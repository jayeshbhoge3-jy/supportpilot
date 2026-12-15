"""Ticket tools (PRD 5.3, Phase 4).

`create_ticket` is a write and requires the same recorded confirmation as a refund.
The customer, conversation and idempotency key come from trusted context, never from
model arguments.
"""

from __future__ import annotations

import uuid
from datetime import timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from supportpilot.app.tools.base import ToolContext, ToolResult
from supportpilot.domain.refunds import TicketRecord

TICKET_NUMBER_PATTERN = r"^SP-[A-Z0-9]{6,12}$"
TICKET_DEDUPE_WINDOW = timedelta(minutes=10)


class CreateTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal["damaged", "missing", "late", "billing", "other"] = Field(
        description="Short category for routing the ticket."
    )
    subject: str = Field(
        min_length=3,
        max_length=120,
        description="One-line summary shown to the support team.",
    )
    description: str = Field(
        min_length=10,
        max_length=1_000,
        description="What happened, using facts the customer provided.",
    )
    priority: Literal["low", "normal", "high", "urgent"] = Field(
        default="normal", description="Urgency; use high for damaged or delayed orders."
    )


class GetTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_number: str = Field(
        pattern=TICKET_NUMBER_PATTERN,
        description="Ticket number exactly as shown, for example SP-1A2B3C4D.",
    )


def _ticket_payload(ticket: TicketRecord) -> dict[str, object]:
    return {
        "ticket_id": str(ticket.id),
        "ticket_number": ticket.ticket_number,
        "category": ticket.category,
        "subject": ticket.subject,
        "priority": ticket.priority,
        "status": ticket.status,
        "updated_at": ticket.updated_at.isoformat(),
    }


def _new_ticket_number() -> str:
    return f"SP-{uuid.uuid4().hex[:8].upper()}"


async def create_ticket(ctx: ToolContext, args: CreateTicketArgs) -> ToolResult:
    if ctx.tickets is None:
        return ToolResult.error("tool_unavailable")
    confirmation = ctx.confirmation
    if confirmation is None or confirmation.kind != "ticket":
        return ToolResult.deny("confirmation_missing")

    key = f"ticket:{ctx.conversation_id}:{confirmation.id}"
    if existing := await ctx.tickets.get_by_key(key):
        return ToolResult.success({**_ticket_payload(existing), "idempotent": True})

    # FR-09: at most one ticket per conversation and category within ten minutes.
    recent = await ctx.tickets.get_recent_for_conversation_category(
        ctx.conversation_id,
        args.category,
        since=ctx.now - TICKET_DEDUPE_WINDOW,
    )
    if recent is not None:
        return ToolResult.success({**_ticket_payload(recent), "idempotent": True})

    ticket = await ctx.tickets.create(
        ticket_number=_new_ticket_number(),
        conversation_id=ctx.conversation_id,
        customer_id=ctx.customer_id,
        category=args.category,
        subject=args.subject,
        description=args.description,
        priority=args.priority,
        idempotency_key=key,
    )
    return ToolResult.success(_ticket_payload(ticket))


async def get_ticket(ctx: ToolContext, args: GetTicketArgs) -> ToolResult:
    if ctx.tickets is None:
        return ToolResult.error("tool_unavailable")
    ticket = await ctx.tickets.get_for_customer(ctx.customer_id, args.ticket_number.upper())
    if ticket is None:
        return ToolResult.deny("ticket_not_found")
    return ToolResult.success(_ticket_payload(ticket))
