"""Conversation and streaming message endpoints (PRD 9.2, 5.5)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Header, Path, Query, Request, Response, status
from sse_starlette.sse import EventSourceResponse

from supportpilot.api.deps import (
    ChatServiceDep,
    PrincipalDep,
    RateLimiterDep,
    SettingsDep,
    StoreDep,
    enforce_rate_limit,
)
from supportpilot.api.errors import Problem
from supportpilot.api.schemas import (
    ConfirmationOut,
    ConfirmRequest,
    ConversationListItem,
    ConversationListOut,
    ConversationOut,
    ConversationUpdatesOut,
    MessageOut,
    SendMessageRequest,
)
from supportpilot.app.agent.events import as_sse
from supportpilot.app.security.sanitize import SanitizeError
from supportpilot.app.services.chat_service import (
    ConversationClosed,
    ConversationNotFound,
    DailyBudgetExceeded,
)
from supportpilot.domain.chat import ConversationView, InvalidCursorError

router = APIRouter(prefix="/v1/conversations", tags=["conversations"])


def _item(view: ConversationView) -> ConversationListItem:
    return ConversationListItem(
        id=view.id,
        status=view.status,
        summary=view.summary,
        created_at=view.created_at,
        updated_at=view.updated_at,
    )


def _conversation(view: ConversationView) -> ConversationOut:
    pending = view.pending_confirmation
    return ConversationOut(
        **_item(view).model_dump(),
        messages=[
            MessageOut(
                id=message.id,
                role=message.role,
                content=message.content,
                citations=list(message.citations),
                run_id=message.run_id,
                created_at=message.created_at,
            )
            for message in view.messages
        ],
        pending_confirmation=(
            ConfirmationOut(
                id=pending.id,
                kind=pending.kind,
                title=pending.title,
                order_number=pending.order_number,
                amount=pending.amount,
                expires_at=pending.expires_at,
            )
            if pending is not None
            else None
        ),
    )


@router.post("", status_code=status.HTTP_201_CREATED, response_model=ConversationListItem)
async def create_conversation(
    request: Request,
    principal: PrincipalDep,
    store: StoreDep,
    settings: SettingsDep,
    limiter: RateLimiterDep,
    response: Response,
) -> ConversationListItem:
    client_ip = request.client.host if request.client is not None else "unknown"
    await enforce_rate_limit(limiter, f"ip:{client_ip}", limit=settings.rate_limit_ip_per_min)
    await enforce_rate_limit(
        limiter,
        f"customer:{principal.customer_id}",
        limit=settings.rate_limit_customer_per_min,
    )
    view = await store.create_conversation(principal.customer_id)
    response.headers["Location"] = f"/v1/conversations/{view.id}"
    return _item(view)


@router.get("", response_model=ConversationListOut)
async def list_conversations(
    principal: PrincipalDep,
    store: StoreDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    cursor: Annotated[str | None, Query(max_length=512)] = None,
) -> ConversationListOut:
    try:
        items, next_cursor = await store.list_conversations(
            principal.customer_id, limit=limit, cursor=cursor
        )
    except InvalidCursorError as exc:
        raise Problem(
            422,
            "Invalid cursor",
            type_slug="invalid-cursor",
            detail="The pagination cursor is invalid.",
        ) from exc
    return ConversationListOut(
        items=[_item(item) for item in items],
        next_cursor=next_cursor,
    )


@router.get("/{conversation_id}", response_model=ConversationOut)
async def get_conversation(
    conversation_id: Annotated[uuid.UUID, Path()],
    principal: PrincipalDep,
    store: StoreDep,
) -> ConversationOut:
    view = await store.get_conversation(principal.customer_id, conversation_id)
    if view is None:
        raise Problem(404, "Not found", type_slug="conversation-not-found")
    return _conversation(view)


@router.get("/{conversation_id}/updates", response_model=ConversationUpdatesOut)
async def get_conversation_updates(
    conversation_id: Annotated[uuid.UUID, Path()],
    principal: PrincipalDep,
    store: StoreDep,
    settings: SettingsDep,
    limiter: RateLimiterDep,
    since: Annotated[datetime | None, Query()] = None,
) -> ConversationUpdatesOut:
    """Poll for human replies after a handoff (PRD 6.5, 9.2)."""
    await enforce_rate_limit(
        limiter,
        f"updates:{principal.customer_id}",
        limit=settings.updates_rate_limit_per_min,
    )
    updates = await store.get_updates(principal.customer_id, conversation_id, since=since)
    if updates is None:
        raise Problem(404, "Not found", type_slug="conversation-not-found")
    return ConversationUpdatesOut(
        conversation_id=updates.conversation_id,
        status=updates.status,
        messages=[
            MessageOut(
                id=message.id,
                role=message.role,
                content=message.content,
                citations=list(message.citations),
                run_id=message.run_id,
                created_at=message.created_at,
            )
            for message in updates.messages
        ],
        next_since=updates.next_since,
    )


@router.post("/{conversation_id}/messages")
async def send_message(
    conversation_id: Annotated[uuid.UUID, Path()],
    body: SendMessageRequest,
    request: Request,
    principal: PrincipalDep,
    service: ChatServiceDep,
    settings: SettingsDep,
    limiter: RateLimiterDep,
) -> EventSourceResponse:
    client_ip = request.client.host if request.client is not None else "unknown"
    await enforce_rate_limit(limiter, f"ip:{client_ip}", limit=settings.rate_limit_ip_per_min)
    await enforce_rate_limit(
        limiter,
        f"customer:{principal.customer_id}",
        limit=settings.rate_limit_customer_per_min,
    )
    try:
        turn = await service.start_turn(principal.customer_id, conversation_id, body.text)
    except ConversationNotFound as exc:
        raise Problem(404, "Not found", type_slug="conversation-not-found") from exc
    except ConversationClosed as exc:
        raise Problem(409, "Conversation closed", type_slug="conversation-closed") from exc
    except DailyBudgetExceeded as exc:
        raise Problem(
            429,
            "Daily token budget reached",
            type_slug="demo-budget",
            detail="The daily demo token budget has been reached.",
            headers={"Retry-After": "3600"},
        ) from exc
    except SanitizeError as exc:
        raise Problem(
            422,
            "Validation failed",
            type_slug="validation-failed",
            detail="The message contains no usable text.",
        ) from exc

    async def events() -> AsyncIterator[dict[str, str]]:
        async for event in service.stream_turn(turn):
            yield event

    return EventSourceResponse(
        events(),
        ping=15,
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{conversation_id}/confirm")
async def confirm_write(
    conversation_id: Annotated[uuid.UUID, Path()],
    body: ConfirmRequest,
    idempotency_key: Annotated[uuid.UUID, Header(alias="Idempotency-Key")],
    request: Request,
    principal: PrincipalDep,
    service: ChatServiceDep,
    settings: SettingsDep,
    limiter: RateLimiterDep,
) -> EventSourceResponse:
    """Approve or decline a pending write, then resume the interrupted graph (PRD 9.3)."""
    client_ip = request.client.host if request.client is not None else "unknown"
    await enforce_rate_limit(limiter, f"ip:{client_ip}", limit=settings.rate_limit_ip_per_min)
    await enforce_rate_limit(
        limiter,
        f"customer:{principal.customer_id}",
        limit=settings.rate_limit_customer_per_min,
    )
    prepared = await service.prepare_confirmation(
        customer_id=principal.customer_id,
        conversation_id=conversation_id,
        confirmation_id=body.confirmation_id,
        decision=body.decision,
        idempotency_key=idempotency_key,
    )
    if prepared.outcome == "not_found":
        raise Problem(404, "Not found", type_slug="confirmation-not-found")
    if prepared.outcome == "expired":
        raise Problem(
            409,
            "Confirmation expired",
            type_slug="confirmation-expired",
            detail="This request timed out. Please ask again.",
        )
    if prepared.outcome == "mismatch":
        raise Problem(
            422,
            "Validation failed",
            type_slug="idempotency-key-reused",
            detail="This Idempotency-Key was already used with a different request.",
        )
    if prepared.outcome == "in_progress":
        raise Problem(
            409,
            "Confirmation in progress",
            type_slug="confirmation-in-progress",
            detail="The decision is already being processed.",
        )
    if prepared.outcome == "replay":
        return EventSourceResponse(
            (as_sse(event) for event in prepared.events),
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    turn = prepared.turn
    if turn is None:
        raise Problem(500, "Internal server error", type_slug="internal-error")

    async def resumed() -> AsyncIterator[dict[str, str]]:
        async for event in service.stream_confirmation(turn):
            yield event

    return EventSourceResponse(
        resumed(),
        ping=15,
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
