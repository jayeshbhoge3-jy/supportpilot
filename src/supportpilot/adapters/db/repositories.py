"""Repository adapters. Each repository takes one AsyncSession; callers own transactions."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from supportpilot.adapters.db.models import (
    Conversation,
    Customer,
    Message,
    Order,
    Refund,
    Ticket,
)
from supportpilot.domain.entities import OrderLine, RefundableOrder
from supportpilot.domain.refunds import RefundRecord, TicketRecord

ACTIVE_REFUND_STATUSES = ("approved", "processed", "pending_approval")


def to_domain_order(order: Order) -> RefundableOrder:
    return RefundableOrder(
        order_number=order.order_number,
        status=order.status,
        delivered_at=order.delivered_at,
        total_amount=order.total_amount,
        currency=order.currency,
        placed_at=order.placed_at,
        shipped_at=order.shipped_at,
        tracking_number=order.tracking_number,
        lines=tuple(
            OrderLine(
                sku=item.sku,
                name=item.name,
                quantity=item.quantity,
                unit_price=item.unit_price,
                final_sale=item.final_sale,
            )
            for item in order.items
        ),
    )


class CustomersRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(self, customer_id: uuid.UUID) -> Customer | None:
        return await self.session.get(Customer, customer_id)

    async def get_by_persona(self, persona_key: str) -> Customer | None:
        stmt = select(Customer).where(Customer.persona_key == persona_key)
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def get_by_email(self, email: str) -> Customer | None:
        stmt = select(Customer).where(Customer.email == email.lower())
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def list_personas(self) -> list[Customer]:
        stmt = (
            select(Customer).where(Customer.persona_key.is_not(None)).order_by(Customer.persona_key)
        )
        return list((await self.session.execute(stmt)).scalars())


class OrdersRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_for_customer(self, customer_id: uuid.UUID, order_number: str) -> Order | None:
        """Ownership is part of the query, never a second check-then-fetch step."""
        stmt = (
            select(Order)
            .where(Order.order_number == order_number, Order.customer_id == customer_id)
            .options(selectinload(Order.items))
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def get_for_customer_for_update(
        self, customer_id: uuid.UUID, order_number: str
    ) -> Order | None:
        stmt = (
            select(Order)
            .where(Order.order_number == order_number, Order.customer_id == customer_id)
            .options(selectinload(Order.items))
            .with_for_update(of=Order)
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def list_recent(self, customer_id: uuid.UUID, limit: int = 5) -> list[Order]:
        stmt = (
            select(Order)
            .where(Order.customer_id == customer_id)
            .options(selectinload(Order.items))
            .order_by(Order.placed_at.desc())
            .limit(limit)
        )
        return list((await self.session.execute(stmt)).scalars())

    async def get_view_for_customer(
        self, customer_id: uuid.UUID, order_number: str
    ) -> RefundableOrder | None:
        order = await self.get_for_customer(customer_id, order_number)
        return to_domain_order(order) if order is not None else None

    async def list_recent_views(
        self, customer_id: uuid.UUID, limit: int = 5
    ) -> list[RefundableOrder]:
        return [to_domain_order(order) for order in await self.list_recent(customer_id, limit)]

    async def refunded_total(self, order_id: uuid.UUID) -> Decimal:
        stmt = select(func.coalesce(func.sum(Refund.amount), 0)).where(
            Refund.order_id == order_id, Refund.status.in_(ACTIVE_REFUND_STATUSES)
        )
        return Decimal((await self.session.execute(stmt)).scalar_one())

    async def refunded_last_24h(self, customer_id: uuid.UUID, now: datetime) -> Decimal:
        stmt = select(func.coalesce(func.sum(Refund.amount), 0)).where(
            Refund.customer_id == customer_id,
            Refund.status.in_(ACTIVE_REFUND_STATUSES),
            Refund.created_at >= now - timedelta(hours=24),
        )
        return Decimal((await self.session.execute(stmt)).scalar_one())


class RefundsRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_order_for_update(
        self, customer_id: uuid.UUID, order_number: str
    ) -> RefundableOrder | None:
        order = await OrdersRepo(self.session).get_for_customer_for_update(
            customer_id, order_number
        )
        return to_domain_order(order) if order is not None else None

    async def refunded_total(self, customer_id: uuid.UUID, order_number: str) -> Decimal:
        stmt = (
            select(func.coalesce(func.sum(Refund.amount), 0))
            .join(Order, Refund.order_id == Order.id)
            .where(
                Order.customer_id == customer_id,
                Order.order_number == order_number,
                Refund.status.in_(ACTIVE_REFUND_STATUSES),
            )
        )
        return Decimal((await self.session.execute(stmt)).scalar_one())

    async def refunded_last_24h(self, customer_id: uuid.UUID, now: datetime) -> Decimal:
        stmt = select(func.coalesce(func.sum(Refund.amount), 0)).where(
            Refund.customer_id == customer_id,
            Refund.status.in_(ACTIVE_REFUND_STATUSES),
            Refund.created_at >= now - timedelta(hours=24),
        )
        return Decimal((await self.session.execute(stmt)).scalar_one())

    async def get_by_key(self, idempotency_key: str) -> RefundRecord | None:
        stmt = (
            select(Refund, Order.order_number)
            .join(Order, Refund.order_id == Order.id)
            .where(Refund.idempotency_key == idempotency_key)
        )
        row = (await self.session.execute(stmt)).first()
        if row is None:
            return None
        refund, order_number = row
        return RefundRecord(
            id=refund.id,
            order_number=order_number,
            amount=refund.amount,
            status=refund.status,
        )

    async def create(
        self,
        *,
        customer_id: uuid.UUID,
        order_number: str,
        amount: Decimal,
        reason: str,
        status: str,
        idempotency_key: str,
        run_id: uuid.UUID,
        confirmation_id: uuid.UUID,
        confirmed_at: datetime,
    ) -> RefundRecord:
        order_id = (
            await self.session.execute(
                select(Order.id).where(
                    Order.customer_id == customer_id, Order.order_number == order_number
                )
            )
        ).scalar_one()
        refund = Refund(
            order_id=order_id,
            customer_id=customer_id,
            amount=amount,
            reason=reason,
            status=status,
            idempotency_key=idempotency_key,
            run_id=run_id,
            confirmation_id=confirmation_id,
            confirmed_at=confirmed_at,
        )
        self.session.add(refund)
        await self.session.flush()
        return RefundRecord(
            id=refund.id,
            order_number=order_number,
            amount=refund.amount,
            status=refund.status,
        )

    async def add(self, refund: Refund) -> Refund:
        self.session.add(refund)
        await self.session.flush()
        return refund


class ConversationsRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, customer_id: uuid.UUID) -> Conversation:
        conversation = Conversation(customer_id=customer_id)
        self.session.add(conversation)
        await self.session.flush()
        return conversation

    async def get_owned(
        self, conversation_id: uuid.UUID, customer_id: uuid.UUID
    ) -> Conversation | None:
        stmt = select(Conversation).where(
            Conversation.id == conversation_id, Conversation.customer_id == customer_id
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def get(self, conversation_id: uuid.UUID) -> Conversation | None:
        return await self.session.get(Conversation, conversation_id)

    async def list_for_customer(self, customer_id: uuid.UUID) -> list[Conversation]:
        stmt = (
            select(Conversation)
            .where(Conversation.customer_id == customer_id)
            .order_by(Conversation.updated_at.desc())
        )
        return list((await self.session.execute(stmt)).scalars())

    async def list_messages(self, conversation_id: uuid.UUID) -> list[Message]:
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at, Message.id)
        )
        return list((await self.session.execute(stmt)).scalars())

    async def add_message(
        self,
        conversation_id: uuid.UUID,
        role: str,
        content_masked: str,
        *,
        citations: list[dict[str, object]] | None = None,
        run_id: uuid.UUID | None = None,
    ) -> Message:
        message = Message(
            conversation_id=conversation_id,
            role=role,
            content_masked=content_masked,
            citations=citations or [],
            run_id=run_id,
        )
        self.session.add(message)
        await self.session.flush()
        return message

    async def touch(self, conversation_id: uuid.UUID) -> None:
        conversation = await self.session.get(Conversation, conversation_id)
        if conversation is not None:
            conversation.updated_at = datetime.now(tz=conversation.updated_at.tzinfo)


class TicketsRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_key(self, idempotency_key: str) -> TicketRecord | None:
        stmt = select(Ticket).where(Ticket.idempotency_key == idempotency_key)
        ticket = (await self.session.execute(stmt)).scalar_one_or_none()
        return _ticket_record(ticket) if ticket is not None else None

    async def get_recent_for_conversation_category(
        self, conversation_id: uuid.UUID, category: str, *, since: datetime
    ) -> TicketRecord | None:
        stmt = (
            select(Ticket)
            .where(
                Ticket.conversation_id == conversation_id,
                Ticket.category == category,
                Ticket.created_at >= since,
            )
            .order_by(Ticket.created_at.desc())
            .limit(1)
        )
        ticket = (await self.session.execute(stmt)).scalar_one_or_none()
        return _ticket_record(ticket) if ticket is not None else None

    async def get_for_customer(
        self, customer_id: uuid.UUID, ticket_number: str
    ) -> TicketRecord | None:
        stmt = select(Ticket).where(
            Ticket.ticket_number == ticket_number, Ticket.customer_id == customer_id
        )
        ticket = (await self.session.execute(stmt)).scalar_one_or_none()
        return _ticket_record(ticket) if ticket is not None else None

    async def create(
        self,
        *,
        ticket_number: str,
        conversation_id: uuid.UUID,
        customer_id: uuid.UUID,
        category: str,
        subject: str,
        description: str,
        priority: str,
        idempotency_key: str,
    ) -> TicketRecord:
        ticket = Ticket(
            ticket_number=ticket_number,
            conversation_id=conversation_id,
            customer_id=customer_id,
            category=category,
            subject=subject,
            description=description,
            priority=priority,
            idempotency_key=idempotency_key,
        )
        self.session.add(ticket)
        await self.session.flush()
        return _ticket_record(ticket)

    async def add(self, ticket: Ticket) -> Ticket:
        self.session.add(ticket)
        await self.session.flush()
        return ticket


def _ticket_record(ticket: Ticket) -> TicketRecord:
    return TicketRecord(
        id=ticket.id,
        ticket_number=ticket.ticket_number,
        category=ticket.category,
        subject=ticket.subject,
        priority=ticket.priority,
        status=ticket.status,
        updated_at=ticket.updated_at,
    )
