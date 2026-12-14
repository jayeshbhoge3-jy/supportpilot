"""Conversation and streaming message endpoints (PRD 9.2, 5.5)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Path, Query, Response, status
from sse_starlette.sse import EventSourceResponse

from supportpilot.api.deps import ChatServiceDep, PrincipalDep, StoreDep
from supportpilot.api.errors import Problem
from supportpilot.api.schemas import (
    ConversationListItem,
    ConversationListOut,
    ConversationOut,
    MessageOut,
    SendMessageRequest,
)
from supportpilot.app.security.sanitize import SanitizeError
from supportpilot.app.services.chat_service import ConversationClosed, ConversationNotFound
from supportpilot.domain.chat import ConversationView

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
    )


@router.post("", status_code=status.HTTP_201_CREATED, response_model=ConversationListItem)
async def create_conversation(
    principal: PrincipalDep,
    store: StoreDep,
    response: Response,
) -> ConversationListItem:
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
    items, next_cursor = await store.list_conversations(
        principal.customer_id, limit=limit, cursor=cursor
    )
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


@router.post("/{conversation_id}/messages")
async def send_message(
    conversation_id: Annotated[uuid.UUID, Path()],
    body: SendMessageRequest,
    principal: PrincipalDep,
    service: ChatServiceDep,
) -> EventSourceResponse:
    try:
        turn = await service.start_turn(principal.customer_id, conversation_id, body.text)
    except ConversationNotFound as exc:
        raise Problem(404, "Not found", type_slug="conversation-not-found") from exc
    except ConversationClosed as exc:
        raise Problem(409, "Conversation closed", type_slug="conversation-closed") from exc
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
