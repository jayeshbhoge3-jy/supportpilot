"""PostgreSQL confirmation store with idempotency-key reservation."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from supportpilot.adapters.db.models import Confirmation, IdempotencyKey
from supportpilot.domain.confirmations import ConfirmationView, DecisionResult


def _view(row: Confirmation) -> ConfirmationView:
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


class DbConfirmationsStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._factory = session_factory

    async def create(
        self,
        *,
        conversation_id: uuid.UUID,
        run_id: uuid.UUID,
        customer_id: uuid.UUID,
        kind: str,
        title: str,
        order_number: str | None,
        amount: Decimal | None,
        payload: dict[str, Any],
        proposal_key: str,
        ttl: timedelta,
    ) -> ConfirmationView:
        now = datetime.now(UTC)
        async with self._factory() as session, session.begin():
            existing = (
                await session.execute(
                    select(Confirmation).where(Confirmation.proposal_key == proposal_key)
                )
            ).scalar_one_or_none()
            if existing is not None:
                # The interrupt node re-runs on resume; the proposal must be stable.
                return _view(existing)

            await session.execute(
                update(Confirmation)
                .where(
                    Confirmation.conversation_id == conversation_id,
                    Confirmation.status == "pending",
                )
                .values(status="expired")
            )
            confirmation = Confirmation(
                conversation_id=conversation_id,
                run_id=run_id,
                customer_id=customer_id,
                kind=kind,
                title=title,
                order_number=order_number,
                amount=amount,
                payload=payload,
                status="pending",
                expires_at=now + ttl,
                proposal_key=proposal_key,
                created_at=now,
            )
            session.add(confirmation)
            await session.flush()
            return _view(confirmation)

    async def latest_pending(
        self, customer_id: uuid.UUID, conversation_id: uuid.UUID, now: datetime
    ) -> ConfirmationView | None:
        async with self._factory() as session:
            row = (
                await session.execute(
                    select(Confirmation)
                    .where(
                        Confirmation.customer_id == customer_id,
                        Confirmation.conversation_id == conversation_id,
                        Confirmation.status == "pending",
                        Confirmation.expires_at > now,
                    )
                    .order_by(Confirmation.created_at.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            return _view(row) if row is not None else None

    async def expire_pending(self, conversation_id: uuid.UUID, now: datetime) -> None:
        async with self._factory() as session, session.begin():
            await session.execute(
                update(Confirmation)
                .where(
                    Confirmation.conversation_id == conversation_id,
                    Confirmation.status == "pending",
                )
                .values(status="expired")
            )

    async def decide(
        self,
        *,
        customer_id: uuid.UUID,
        conversation_id: uuid.UUID,
        confirmation_id: uuid.UUID,
        decision: str,
        idempotency_key: str,
        request_hash: str,
        now: datetime,
    ) -> DecisionResult:
        async with self._factory() as session, session.begin():
            reserved = await session.get(IdempotencyKey, idempotency_key)
            if reserved is not None:
                if reserved.request_hash != request_hash:
                    return DecisionResult("mismatch")
                events = list((reserved.response or {}).get("events") or [])
                if not events:
                    return DecisionResult("in_progress")
                return DecisionResult("replay", events=events)

            row = (
                await session.execute(
                    select(Confirmation)
                    .where(
                        Confirmation.id == confirmation_id,
                        Confirmation.customer_id == customer_id,
                        Confirmation.conversation_id == conversation_id,
                    )
                    .with_for_update()
                )
            ).scalar_one_or_none()
            if row is None:
                return DecisionResult("not_found")
            if row.status != "pending":
                return DecisionResult("expired", confirmation=_view(row))
            if row.expires_at <= now:
                row.status = "expired"
                return DecisionResult("expired", confirmation=_view(row))

            row.status = "approved" if decision == "approve" else "declined"
            row.decided_at = now
            row.idempotency_key = idempotency_key
            session.add(
                IdempotencyKey(
                    key=idempotency_key,
                    request_hash=request_hash,
                    status_code=200,
                    response={},
                    created_at=now,
                    expires_at=now + timedelta(hours=24),
                )
            )
            await session.flush()
            return DecisionResult("ok", confirmation=_view(row))

    async def complete(
        self,
        confirmation_id: uuid.UUID,
        *,
        result: dict[str, Any],
        consumed: bool,
        now: datetime,
    ) -> ConfirmationView | None:
        async with self._factory() as session, session.begin():
            row = await session.get(Confirmation, confirmation_id, with_for_update=True)
            if row is None:
                return None
            if consumed and row.status == "approved":
                row.status = "consumed"
                row.consumed_at = now
            row.result = result
            await session.flush()
            return _view(row)

    async def store_events(
        self, idempotency_key: str, events: list[dict[str, Any]], now: datetime
    ) -> None:
        async with self._factory() as session, session.begin():
            row = await session.get(IdempotencyKey, idempotency_key, with_for_update=True)
            if row is None:
                return
            row.response = {"events": events}
            row.expires_at = now + timedelta(hours=24)
