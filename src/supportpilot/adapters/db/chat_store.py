"""Database-backed chat store and trace observer."""

from __future__ import annotations

import base64
import json
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from supportpilot.adapters.db.models import (
    AgentRun,
    AgentStep,
    Confirmation,
    Conversation,
    Escalation,
    Message,
    ToolCall,
)
from supportpilot.adapters.db.repositories import ConversationsRepo, CustomersRepo
from supportpilot.app.guardrails.pii import mask_data
from supportpilot.app.security.payload import bounded_masked_payload
from supportpilot.domain.chat import (
    ConversationClosedError,
    ConversationUpdates,
    ConversationView,
    CustomerSummary,
    EscalationView,
    InvalidCursorError,
    MessageView,
    RunChunkView,
    RunDetailView,
    RunOutcome,
    RunScoresView,
    RunStepView,
    RunSummaryView,
    RunToolCallView,
    TurnStart,
)
from supportpilot.domain.confirmations import ConfirmationView
from supportpilot.logging import get_logger

log = get_logger(__name__)


def _customer_summary(customer: Any) -> CustomerSummary:
    return CustomerSummary(
        id=customer.id,
        display_name=customer.display_name,
        tier=customer.tier,
        persona_key=customer.persona_key,
    )


def _confirmation_view(row: Confirmation) -> ConfirmationView:
    return ConfirmationView(
        id=row.id,
        kind=row.kind,
        title=row.title,
        status=row.status,
        conversation_id=row.conversation_id,
        run_id=row.run_id,
        customer_id=row.customer_id,
        order_number=row.order_number,
        amount=row.amount,
        payload=dict(row.payload or {}),
        expires_at=row.expires_at,
        created_at=row.created_at,
        decided_at=row.decided_at,
        consumed_at=row.consumed_at,
        result=dict(row.result or {}),
    )


def _message_view(message: Message) -> MessageView:
    return MessageView(
        id=message.id,
        role=message.role,
        content=message.content_masked,
        citations=tuple(message.citations or ()),
        run_id=message.run_id,
        created_at=message.created_at,
    )


def _encode_cursor(updated_at: datetime, conversation_id: uuid.UUID) -> str:
    payload = json.dumps(
        {"updated_at": updated_at.isoformat(), "id": str(conversation_id)},
        separators=(",", ":"),
    )
    return base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")


def _decode_cursor(cursor: str) -> tuple[datetime, uuid.UUID]:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8")
        payload = json.loads(raw)
        return datetime.fromisoformat(str(payload["updated_at"])), uuid.UUID(str(payload["id"]))
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise InvalidCursorError("invalid pagination cursor") from exc


def _encode_run_cursor(started_at: datetime, run_id: uuid.UUID) -> str:
    payload = json.dumps(
        {"started_at": started_at.isoformat(), "id": str(run_id)},
        separators=(",", ":"),
    )
    return base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")


def _decode_run_cursor(cursor: str) -> tuple[datetime, uuid.UUID]:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8")
        payload = json.loads(raw)
        return datetime.fromisoformat(str(payload["started_at"])), uuid.UUID(str(payload["id"]))
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise InvalidCursorError("invalid pagination cursor") from exc


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _masked_dict(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        value = {} if value is None else {"value": mask_data(value)}
    masked = mask_data(dict(value))
    return masked if isinstance(masked, dict) else {"value": masked}


def _float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _str_or_none(value: Any) -> str | None:
    return None if value is None else str(value)


def _run_summary(row: AgentRun) -> RunSummaryView:
    return RunSummaryView(
        id=row.id,
        conversation_id=row.conversation_id,
        status=row.status,
        intent=row.intent,
        confidence=float(row.confidence) if row.confidence is not None else None,
        sentiment=row.sentiment,
        escalated=bool(row.escalated),
        prompt_tokens=int(row.prompt_tokens or 0),
        completion_tokens=int(row.completion_tokens or 0),
        cost_usd_shadow=row.cost_usd_shadow if row.cost_usd_shadow is not None else Decimal("0"),
        ttft_ms=row.ttft_ms,
        latency_ms=row.latency_ms,
        config_hash=row.config_hash or "",
        langfuse_trace_id=row.langfuse_trace_id,
        error_code=row.error_code,
        started_at=row.started_at,
        ended_at=row.ended_at,
    )


def _run_detail(
    row: AgentRun,
    steps: list[AgentStep],
    tool_calls: list[ToolCall],
) -> RunDetailView:
    summary = _run_summary(row)
    step_views: list[RunStepView] = []
    chunk_payloads: list[Any] = []
    verify_payload: dict[str, Any] | None = None
    for step in steps:
        payload = _masked_dict(step.payload)
        step_views.append(
            RunStepView(
                ordinal=step.ordinal,
                node=step.node,
                duration_ms=step.duration_ms,
                payload=payload,
            )
        )
        if step.node == "retrieve" and isinstance(payload.get("chunks"), list):
            chunk_payloads = list(payload["chunks"])
        if step.node == "verify":
            verify_payload = payload

    chunks: list[RunChunkView] = []
    for item in chunk_payloads:
        if not isinstance(item, dict):
            continue
        masked = mask_data(item)
        if not isinstance(masked, dict):
            continue
        chunks.append(
            RunChunkView(
                chunk_id=_str_or_none(masked.get("chunk_id")),
                title=_str_or_none(masked.get("title")),
                heading_path=_str_or_none(masked.get("heading_path")),
                source_path=_str_or_none(masked.get("source_path")),
                text=str(masked.get("text") or ""),
                score=_float_or_none(masked.get("score")),
                fused_score=_float_or_none(masked.get("fused_score")),
                dense_score=_float_or_none(masked.get("dense_score")),
                keyword_score=_float_or_none(masked.get("keyword_score")),
            )
        )

    verify = verify_payload or {}
    scores = RunScoresView(
        c_intent=_float_or_none(verify.get("c_intent")),
        c_evidence=_float_or_none(verify.get("c_evidence")),
        c_verify=_float_or_none(verify.get("c_verify")),
        combined=_float_or_none(verify.get("combined")),
    )
    tools = [
        RunToolCallView(
            tool_name=call.tool_name,
            outcome=call.outcome,
            duration_ms=call.duration_ms,
            deny_reason=call.deny_reason,
            args_masked=_masked_dict(call.args_masked),
            result_masked=(
                _masked_dict(call.result_masked) if call.result_masked is not None else None
            ),
        )
        for call in tool_calls
    ]
    return RunDetailView(
        **summary.__dict__,
        steps=tuple(step_views),
        tool_calls=tuple(tools),
        chunks=tuple(chunks),
        scores=scores,
    )


class DbChatStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._factory = session_factory

    async def get_customer(self, customer_id: uuid.UUID) -> CustomerSummary | None:
        async with self._factory() as session:
            customer = await CustomersRepo(session).get(customer_id)
            return _customer_summary(customer) if customer is not None else None

    async def get_persona(self, persona_key: str) -> CustomerSummary | None:
        async with self._factory() as session:
            customer = await CustomersRepo(session).get_by_persona(persona_key)
            return _customer_summary(customer) if customer is not None else None

    async def list_personas(self) -> list[CustomerSummary]:
        async with self._factory() as session:
            customers = await CustomersRepo(session).list_personas()
            return [_customer_summary(customer) for customer in customers]

    async def create_conversation(self, customer_id: uuid.UUID) -> ConversationView:
        async with self._factory() as session, session.begin():
            conversation = await ConversationsRepo(session).create(customer_id)
            await session.flush()
            return ConversationView(
                id=conversation.id,
                status=conversation.status,
                summary=conversation.summary,
                created_at=conversation.created_at,
                updated_at=conversation.updated_at,
            )

    async def list_conversations(
        self,
        customer_id: uuid.UUID,
        *,
        limit: int = 20,
        cursor: str | None = None,
    ) -> tuple[list[ConversationView], str | None]:
        limit = max(1, min(limit, 100))
        async with self._factory() as session:
            stmt = select(Conversation).where(Conversation.customer_id == customer_id)
            if cursor:
                updated_at, conversation_id = _decode_cursor(cursor)
                stmt = stmt.where(
                    (Conversation.updated_at < updated_at)
                    | (
                        (Conversation.updated_at == updated_at)
                        & (Conversation.id < conversation_id)
                    )
                )
            stmt = stmt.order_by(Conversation.updated_at.desc(), Conversation.id.desc())
            rows = list((await session.execute(stmt.limit(limit + 1))).scalars())
            has_more = len(rows) > limit
            rows = rows[:limit]
            next_cursor = (
                _encode_cursor(rows[-1].updated_at, rows[-1].id) if has_more and rows else None
            )
            return (
                [
                    ConversationView(
                        id=row.id,
                        status=row.status,
                        summary=row.summary,
                        created_at=row.created_at,
                        updated_at=row.updated_at,
                    )
                    for row in rows
                ],
                next_cursor,
            )

    async def get_conversation(
        self, customer_id: uuid.UUID, conversation_id: uuid.UUID
    ) -> ConversationView | None:
        async with self._factory() as session:
            repo = ConversationsRepo(session)
            conversation = await repo.get_owned(conversation_id, customer_id)
            if conversation is None:
                return None
            messages = await repo.list_messages(conversation_id)
            pending = (
                await session.execute(
                    select(Confirmation)
                    .where(
                        Confirmation.conversation_id == conversation_id,
                        Confirmation.customer_id == customer_id,
                        Confirmation.status == "pending",
                        Confirmation.expires_at > datetime.now(UTC),
                    )
                    .order_by(Confirmation.created_at.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            return ConversationView(
                id=conversation.id,
                status=conversation.status,
                summary=conversation.summary,
                created_at=conversation.created_at,
                updated_at=conversation.updated_at,
                messages=tuple(_message_view(message) for message in messages),
                pending_confirmation=_confirmation_view(pending) if pending is not None else None,
            )

    async def get_updates(
        self,
        customer_id: uuid.UUID,
        conversation_id: uuid.UUID,
        *,
        since: datetime | None,
    ) -> ConversationUpdates | None:
        async with self._factory() as session:
            conversation = await ConversationsRepo(session).get_owned(conversation_id, customer_id)
            if conversation is None:
                return None
            cursor = (
                (since if since.tzinfo is not None else since.replace(tzinfo=UTC))
                if since is not None
                else None
            )
            stmt = select(Message).where(Message.conversation_id == conversation_id)
            if cursor is not None:
                stmt = stmt.where(Message.created_at > cursor)
            stmt = stmt.order_by(Message.created_at, Message.id)
            rows = list((await session.execute(stmt)).scalars())
            if rows:
                latest = rows[-1].created_at
                next_since = latest if latest.tzinfo is not None else latest.replace(tzinfo=UTC)
            elif cursor is not None:
                next_since = cursor
            else:
                next_since = datetime.now(UTC)
            return ConversationUpdates(
                conversation_id=conversation_id,
                status=conversation.status,
                messages=tuple(_message_view(message) for message in rows),
                next_since=next_since,
            )

    async def start_turn(
        self,
        customer_id: uuid.UUID,
        conversation_id: uuid.UUID,
        masked_text: str,
        *,
        config_hash: str,
    ) -> TurnStart | None:
        async with self._factory() as session, session.begin():
            stmt = (
                select(Conversation)
                .where(
                    Conversation.id == conversation_id,
                    Conversation.customer_id == customer_id,
                )
                .with_for_update()
            )
            conversation = (await session.execute(stmt)).scalar_one_or_none()
            if conversation is None:
                return None
            if conversation.status == "closed":
                raise ConversationClosedError("conversation is closed")

            history_stmt = (
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at.desc(), Message.id.desc())
                .limit(24)
            )
            history = list((await session.execute(history_stmt)).scalars())
            history.reverse()

            sentiment_stmt = (
                select(AgentRun.sentiment)
                .where(
                    AgentRun.conversation_id == conversation_id,
                    AgentRun.sentiment.is_not(None),
                )
                .order_by(AgentRun.started_at.desc())
                .limit(2)
            )
            recent_sentiments = tuple(
                str(value)
                for value in reversed(list((await session.execute(sentiment_stmt)).scalars()))
            )

            user_message = Message(
                conversation_id=conversation_id,
                role="user",
                content_masked=masked_text,
                citations=[],
            )
            session.add(user_message)
            run = AgentRun(
                conversation_id=conversation_id,
                status="running",
                config_hash=config_hash,
            )
            session.add(run)
            conversation.updated_at = datetime.now(UTC)
            await session.flush()
            return TurnStart(
                run_id=run.id,
                user_message_id=user_message.id,
                history=tuple(_message_view(message) for message in history),
                started_at=run.started_at,
                recent_sentiments=recent_sentiments,
                conversation_summary=conversation.summary,
            )

    async def finish_run(
        self,
        run_id: uuid.UUID,
        conversation_id: uuid.UUID,
        outcome: RunOutcome,
    ) -> EscalationView | None:
        async with self._factory() as session, session.begin():
            run = await session.get(AgentRun, run_id, with_for_update=True)
            conversation = await session.get(Conversation, conversation_id, with_for_update=True)
            now = datetime.now(UTC)
            if run is None or conversation is None:
                log.warning("finish_run_missing", run_id=str(run_id))
                return None

            if outcome.assistant_text:
                session.add(
                    Message(
                        conversation_id=conversation_id,
                        role="assistant",
                        content_masked=outcome.assistant_text,
                        citations=list(outcome.citations),
                        run_id=run_id,
                    )
                )

            run.status = outcome.status
            run.intent = outcome.intent
            run.confidence = (
                Decimal(str(round(outcome.confidence, 3)))
                if outcome.confidence is not None
                else None
            )
            run.sentiment = outcome.sentiment
            run.escalated = outcome.escalated
            run.prompt_tokens = outcome.prompt_tokens
            run.completion_tokens = outcome.completion_tokens
            run.cost_usd_shadow = outcome.cost_usd_shadow
            run.ttft_ms = outcome.ttft_ms
            run.latency_ms = outcome.latency_ms
            run.tier_models = outcome.tier_models
            run.langfuse_trace_id = outcome.langfuse_trace_id
            run.ended_at = now
            conversation.updated_at = now
            if outcome.conversation_summary is not None:
                conversation.summary = outcome.conversation_summary

            escalation_view: EscalationView | None = None
            if outcome.escalation is not None:
                escalation = Escalation(
                    conversation_id=conversation_id,
                    run_id=run_id,
                    reason_code=outcome.escalation.reason_code,
                    summary=outcome.escalation.summary,
                    status="open",
                )
                session.add(escalation)
                conversation.status = "escalated"
                await session.flush()
                escalation_view = EscalationView(
                    id=escalation.id,
                    reason_code=escalation.reason_code,
                    status=escalation.status,
                    created_at=escalation.created_at or now,
                    conversation_id=conversation_id,
                    run_id=run_id,
                    summary=escalation.summary,
                )

            return escalation_view

    async def fail_run(
        self,
        run_id: uuid.UUID,
        *,
        error_code: str,
        latency_ms: int,
        langfuse_trace_id: str | None = None,
    ) -> None:
        async with self._factory() as session, session.begin():
            run = await session.get(AgentRun, run_id)
            if run is None:
                return
            run.status = "failed"
            run.error_code = error_code
            run.latency_ms = latency_ms
            if langfuse_trace_id is not None:
                run.langfuse_trace_id = langfuse_trace_id
            run.ended_at = datetime.now(UTC)

    async def list_runs(
        self,
        *,
        status: str | None = None,
        intent: str | None = None,
        escalated: bool | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[RunSummaryView], str | None]:
        limit = max(1, min(limit, 100))
        async with self._factory() as session:
            stmt = select(AgentRun)
            if status is not None:
                stmt = stmt.where(AgentRun.status == status)
            if intent is not None:
                stmt = stmt.where(AgentRun.intent == intent)
            if escalated is not None:
                stmt = stmt.where(AgentRun.escalated.is_(escalated))
            if since is not None:
                stmt = stmt.where(AgentRun.started_at >= _aware(since))
            if until is not None:
                stmt = stmt.where(AgentRun.started_at <= _aware(until))
            if cursor:
                started_at, run_id = _decode_run_cursor(cursor)
                started_at = _aware(started_at)
                stmt = stmt.where(
                    (AgentRun.started_at < started_at)
                    | ((AgentRun.started_at == started_at) & (AgentRun.id < run_id))
                )
            stmt = stmt.order_by(AgentRun.started_at.desc(), AgentRun.id.desc())
            rows = list((await session.execute(stmt.limit(limit + 1))).scalars())
            has_more = len(rows) > limit
            rows = rows[:limit]
            next_cursor = (
                _encode_run_cursor(rows[-1].started_at, rows[-1].id) if has_more and rows else None
            )
            return ([_run_summary(row) for row in rows], next_cursor)

    async def get_run(self, run_id: uuid.UUID) -> RunDetailView | None:
        async with self._factory() as session:
            row = await session.get(AgentRun, run_id)
            if row is None:
                return None
            steps = list(
                (
                    await session.execute(
                        select(AgentStep)
                        .where(AgentStep.run_id == run_id)
                        .order_by(AgentStep.ordinal)
                    )
                ).scalars()
            )
            tool_calls = list(
                (
                    await session.execute(
                        select(ToolCall)
                        .where(ToolCall.run_id == run_id)
                        .order_by(ToolCall.created_at, ToolCall.id)
                    )
                ).scalars()
            )
            return _run_detail(row, steps, tool_calls)


class DbRunObserver:
    """Persist steps and tool calls. Observability must never break a reply."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._factory = session_factory

    async def record_step(
        self,
        run_id: uuid.UUID,
        node: str,
        duration_ms: int,
        payload: dict[str, Any],
    ) -> None:
        try:
            safe_payload = bounded_masked_payload(payload)
            if not isinstance(safe_payload, dict):
                safe_payload = {"payload": safe_payload}
            async with self._factory() as session, session.begin():
                max_stmt = select(func.coalesce(func.max(AgentStep.ordinal), 0)).where(
                    AgentStep.run_id == run_id
                )
                current = int((await session.execute(max_stmt)).scalar_one())
                session.add(
                    AgentStep(
                        run_id=run_id,
                        ordinal=current + 1,
                        node=node,
                        started_at=datetime.now(UTC),
                        duration_ms=duration_ms,
                        payload=safe_payload,
                    )
                )
        except Exception:
            log.exception("trace_step_failed", run_id=str(run_id), node=node)

    async def record_tool_call(
        self,
        run_id: uuid.UUID,
        tool_name: str,
        args_masked: dict[str, Any],
        result_masked: dict[str, Any] | None,
        outcome: str,
        deny_reason: str | None,
        duration_ms: int,
    ) -> None:
        try:
            safe_args = bounded_masked_payload(args_masked)
            if not isinstance(safe_args, dict):
                safe_args = {"payload": safe_args}
            safe_result: dict[str, Any] | None = None
            if result_masked is not None:
                bounded_result = bounded_masked_payload(result_masked)
                safe_result = (
                    bounded_result
                    if isinstance(bounded_result, dict)
                    else {"payload": bounded_result}
                )
            async with self._factory() as session, session.begin():
                session.add(
                    ToolCall(
                        run_id=run_id,
                        tool_name=tool_name,
                        args_masked=safe_args,
                        result_masked=safe_result,
                        outcome=outcome,
                        deny_reason=deny_reason,
                        duration_ms=duration_ms,
                    )
                )
        except Exception:
            log.exception("trace_tool_call_failed", run_id=str(run_id), tool=tool_name)


__all__ = ["DbChatStore", "DbRunObserver"]
