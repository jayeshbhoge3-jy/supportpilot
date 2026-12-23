"""PostgreSQL escalation queue, admin accounts and audit trail (PRD 6.5, FR-36).

Every state transition runs under a row lock and appends an ``audit_log`` entry in
the same transaction. The status-machine guards live in the domain layer so the
conditions checked here are the same ones unit tests exercise.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from supportpilot.adapters.db.models import (
    AdminUser,
    Conversation,
    Escalation,
    Message,
)
from supportpilot.adapters.db.policy_repo import AuditRepo
from supportpilot.domain.chat import EscalationView, MessageView
from supportpilot.domain.escalation import (
    AdminCredentials,
    AdminIdentity,
    EscalationNotFoundError,
    ensure_assigned,
    next_claim,
    next_resolve,
)


def _view(row: Escalation) -> EscalationView:
    return EscalationView(
        id=row.id,
        reason_code=row.reason_code,
        status=row.status,
        created_at=row.created_at,
        conversation_id=row.conversation_id,
        run_id=row.run_id,
        summary=row.summary,
        assigned_admin=row.assigned_admin,
        claimed_at=row.claimed_at,
        resolved_at=row.resolved_at,
        resolution_note=row.resolution_note,
    )


def _message_view(row: Message) -> MessageView:
    return MessageView(
        id=row.id,
        role=row.role,
        content=row.content_masked,
        citations=tuple(row.citations or ()),
        run_id=row.run_id,
        created_at=row.created_at,
    )


class DbEscalationStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._factory = session_factory

    async def get_admin_by_email(self, email: str) -> AdminCredentials | None:
        async with self._factory() as session:
            row = (
                await session.execute(
                    select(AdminUser).where(AdminUser.email == email.strip().lower())
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            return AdminCredentials(
                id=row.id,
                email=row.email,
                display_name=row.display_name,
                role=row.role,
                password_hash=row.password_hash,
            )

    async def get_admin(self, admin_id: uuid.UUID) -> AdminIdentity | None:
        async with self._factory() as session:
            row = await session.get(AdminUser, admin_id)
            if row is None:
                return None
            return AdminIdentity(
                id=row.id,
                email=row.email,
                display_name=row.display_name,
                role=row.role,
            )

    async def record_admin_login(self, admin_id: uuid.UUID, now: datetime) -> None:
        async with self._factory() as session, session.begin():
            row = await session.get(AdminUser, admin_id)
            if row is not None:
                row.last_login_at = now

    async def list_escalations(
        self, *, status: str | None = None, limit: int = 50
    ) -> list[EscalationView]:
        limit = max(1, min(limit, 100))
        async with self._factory() as session:
            stmt = select(Escalation)
            if status is not None:
                stmt = stmt.where(Escalation.status == status)
            stmt = stmt.order_by(Escalation.created_at.desc(), Escalation.id.desc()).limit(limit)
            rows = list((await session.execute(stmt)).scalars())
            return [_view(row) for row in rows]

    async def get_escalation(self, escalation_id: uuid.UUID) -> EscalationView | None:
        async with self._factory() as session:
            row = await session.get(Escalation, escalation_id)
            return _view(row) if row is not None else None

    async def claim(
        self, escalation_id: uuid.UUID, admin_id: uuid.UUID, now: datetime
    ) -> EscalationView:
        async with self._factory() as session, session.begin():
            row = await session.get(Escalation, escalation_id, with_for_update=True)
            if row is None:
                raise EscalationNotFoundError(str(escalation_id))
            changes = next_claim(_view(row), admin_id, now)
            row.status = str(changes["status"])
            row.assigned_admin = admin_id
            row.claimed_at = now
            await AuditRepo(session).record(
                actor_type="admin",
                actor_id=admin_id,
                action="escalation.claim",
                entity_type="escalation",
                entity_id=escalation_id,
                detail={"status": "claimed", "conversation_id": str(row.conversation_id)},
                now=now,
            )
            await session.flush()
            return _view(row)

    async def reply(
        self, escalation_id: uuid.UUID, admin_id: uuid.UUID, text: str, now: datetime
    ) -> MessageView:
        async with self._factory() as session, session.begin():
            row = await session.get(Escalation, escalation_id, with_for_update=True)
            if row is None:
                raise EscalationNotFoundError(str(escalation_id))
            # Reply has the same ownership preconditions as resolve.
            ensure_assigned(_view(row), admin_id)
            message = Message(
                conversation_id=row.conversation_id,
                role="human_agent",
                content_masked=text,
                citations=[],
                created_at=now,
            )
            session.add(message)
            conversation = await session.get(
                Conversation, row.conversation_id, with_for_update=True
            )
            if conversation is not None:
                conversation.updated_at = now
            await session.flush()
            await AuditRepo(session).record(
                actor_type="admin",
                actor_id=admin_id,
                action="escalation.reply",
                entity_type="escalation",
                entity_id=escalation_id,
                detail={
                    "conversation_id": str(row.conversation_id),
                    "message_id": str(message.id),
                },
                now=now,
            )
            return _message_view(message)

    async def resolve(
        self, escalation_id: uuid.UUID, admin_id: uuid.UUID, note: str, now: datetime
    ) -> EscalationView:
        async with self._factory() as session, session.begin():
            row = await session.get(Escalation, escalation_id, with_for_update=True)
            if row is None:
                raise EscalationNotFoundError(str(escalation_id))
            changes = next_resolve(_view(row), admin_id, note, now)
            row.status = str(changes["status"])
            row.resolved_at = now
            row.resolution_note = str(changes["resolution_note"])
            conversation = await session.get(
                Conversation, row.conversation_id, with_for_update=True
            )
            if conversation is not None:
                # Resolving returns the conversation to the customer/agent flow (PRD 6.5).
                conversation.status = "open"
                conversation.updated_at = now
            await AuditRepo(session).record(
                actor_type="admin",
                actor_id=admin_id,
                action="escalation.resolve",
                entity_type="escalation",
                entity_id=escalation_id,
                detail={
                    "status": "resolved",
                    "conversation_id": str(row.conversation_id),
                },
                now=now,
            )
            await session.flush()
            return _view(row)

    async def list_conversation_messages(
        self, conversation_id: uuid.UUID
    ) -> list[MessageView] | None:
        async with self._factory() as session:
            conversation = await session.get(Conversation, conversation_id)
            if conversation is None:
                return None
            stmt = (
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at.asc(), Message.id.asc())
            )
            rows = list((await session.execute(stmt)).scalars())
            return [_message_view(row) for row in rows]


__all__ = ["DbEscalationStore"]
