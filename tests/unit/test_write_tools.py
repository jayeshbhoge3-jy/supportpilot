"""Write-tool firewall: no refund or ticket without a matching recorded confirmation."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from supportpilot.app.tools import ToolConfirmation, ToolContext, build_registry
from supportpilot.domain.entities import OrderLine, RefundableOrder
from supportpilot.domain.refunds import RefundRecord, TicketRecord

CUSTOMER_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")


def make_order(number: str = "NL-10042") -> RefundableOrder:
    now = datetime.now(UTC)
    return RefundableOrder(
        order_number=number,
        status="delivered",
        placed_at=now - timedelta(days=3),
        shipped_at=now - timedelta(days=2),
        delivered_at=now - timedelta(days=1),
        total_amount=Decimal("88.00"),
        tracking_number="1ZTEST",
        lines=(
            OrderLine(
                sku="NL-AUD-01",
                name="Northlane Studio Headphones",
                quantity=1,
                unit_price=Decimal("88.00"),
            ),
        ),
    )


@dataclass
class FakeOrders:
    order: RefundableOrder | None = field(default_factory=make_order)

    async def get_view_for_customer(
        self, customer_id: uuid.UUID, order_number: str
    ) -> RefundableOrder | None:
        if customer_id != CUSTOMER_ID or self.order is None:
            return None
        return self.order if self.order.order_number == order_number else None

    async def list_recent_views(
        self, customer_id: uuid.UUID, limit: int = 5
    ) -> list[RefundableOrder]:
        if customer_id != CUSTOMER_ID or self.order is None:
            return []
        return [self.order][:limit]


@dataclass
class FakeRefunds:
    order: RefundableOrder = field(default_factory=make_order)
    refunded: Decimal = Decimal("0.00")
    last_24h: Decimal = Decimal("0.00")
    existing: dict[str, RefundRecord] = field(default_factory=dict)
    created: list[dict[str, Any]] = field(default_factory=list)

    async def get_order_for_update(
        self, customer_id: uuid.UUID, order_number: str
    ) -> RefundableOrder | None:
        if customer_id != CUSTOMER_ID:
            return None
        return self.order if self.order.order_number == order_number else None

    async def refunded_total(self, customer_id: uuid.UUID, order_number: str) -> Decimal:
        return self.refunded

    async def refunded_last_24h(self, customer_id: uuid.UUID, now: datetime) -> Decimal:
        return self.last_24h

    async def get_by_key(self, idempotency_key: str) -> RefundRecord | None:
        return self.existing.get(idempotency_key)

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
        self.created.append(
            {
                "customer_id": customer_id,
                "order_number": order_number,
                "amount": amount,
                "reason": reason,
                "status": status,
                "idempotency_key": idempotency_key,
                "run_id": run_id,
                "confirmation_id": confirmation_id,
                "confirmed_at": confirmed_at,
            }
        )
        return RefundRecord(
            id=uuid.uuid4(),
            order_number=order_number,
            amount=amount,
            status=status,
        )


@dataclass
class FakeTickets:
    existing: dict[str, TicketRecord] = field(default_factory=dict)
    created: list[dict[str, Any]] = field(default_factory=list)
    recent: dict[tuple[uuid.UUID, str], TicketRecord] = field(default_factory=dict)
    recent_queries: list[tuple[uuid.UUID, str, datetime]] = field(default_factory=list)

    async def get_by_key(self, idempotency_key: str) -> TicketRecord | None:
        return self.existing.get(idempotency_key)

    async def get_recent_for_conversation_category(
        self, conversation_id: uuid.UUID, category: str, *, since: datetime
    ) -> TicketRecord | None:
        self.recent_queries.append((conversation_id, category, since))
        return self.recent.get((conversation_id, category))

    async def get_for_customer(
        self, customer_id: uuid.UUID, ticket_number: str
    ) -> TicketRecord | None:
        if customer_id != CUSTOMER_ID:
            return None
        return next(
            (ticket for ticket in self.existing.values() if ticket.ticket_number == ticket_number),
            None,
        )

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
        self.created.append(
            {
                "ticket_number": ticket_number,
                "conversation_id": conversation_id,
                "customer_id": customer_id,
                "category": category,
                "subject": subject,
                "description": description,
                "priority": priority,
                "idempotency_key": idempotency_key,
            }
        )
        record = TicketRecord(
            id=uuid.uuid4(),
            ticket_number=ticket_number,
            category=category,
            subject=subject,
            priority=priority,
            status="open",
            updated_at=datetime.now(UTC),
        )
        self.recent[(conversation_id, category)] = record
        return record


class NullObserver:
    async def record_step(
        self, run_id: uuid.UUID, node: str, duration_ms: int, payload: dict[str, Any]
    ) -> None:
        return None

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
        return None


def make_context(
    *,
    refunds: FakeRefunds | None = None,
    tickets: FakeTickets | None = None,
    confirmation: ToolConfirmation | None = None,
) -> ToolContext:
    return ToolContext(
        customer_id=CUSTOMER_ID,
        conversation_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
        orders=FakeOrders(),
        observer=NullObserver(),
        refunds=refunds,
        tickets=tickets,
        confirmation=confirmation,
    )


@pytest.mark.req("FR-08", "FR-09")
async def test_refund_requires_a_confirmation() -> None:
    refunds = FakeRefunds()
    ctx = make_context(refunds=refunds)
    result = await build_registry().call(
        "request_refund",
        json.dumps({"order_number": "NL-10042", "amount": "88.00", "reason": "damaged"}),
        ctx,
    )
    assert result.ok is False
    assert result.reason == "confirmation_missing"
    assert refunds.created == []


async def test_refund_rejects_a_confirmation_for_other_terms() -> None:
    refunds = FakeRefunds()
    ctx = make_context(
        refunds=refunds,
        confirmation=ToolConfirmation(
            id=uuid.uuid4(),
            kind="refund",
            order_number="NL-10042",
            amount=Decimal("40.00"),
        ),
    )
    result = await build_registry().call(
        "request_refund",
        json.dumps({"order_number": "NL-10042", "amount": "88.00", "reason": "damaged"}),
        ctx,
    )
    assert result.ok is False
    assert result.reason == "confirmation_missing"
    assert refunds.created == []


async def test_approved_refund_is_linked_to_the_confirmation() -> None:
    refunds = FakeRefunds()
    confirmation_id = uuid.uuid4()
    ctx = make_context(
        refunds=refunds,
        confirmation=ToolConfirmation(
            id=confirmation_id,
            kind="refund",
            order_number="NL-10042",
            amount=Decimal("88.00"),
        ),
    )
    result = await build_registry().call(
        "request_refund",
        json.dumps({"order_number": "NL-10042", "amount": "88.00", "reason": "damaged"}),
        ctx,
    )
    assert result.ok is True
    assert result.data["status"] == "approved"
    assert len(refunds.created) == 1
    created = refunds.created[0]
    assert created["confirmation_id"] == confirmation_id
    assert created["idempotency_key"] == (
        f"refund:{ctx.conversation_id}:NL-10042:{confirmation_id}"
    )


async def test_refund_replay_returns_the_existing_row() -> None:
    refunds = FakeRefunds()
    confirmation = ToolConfirmation(
        id=uuid.uuid4(),
        kind="refund",
        order_number="NL-10042",
        amount=Decimal("88.00"),
    )
    ctx = make_context(refunds=refunds, confirmation=confirmation)
    key = f"refund:{ctx.conversation_id}:NL-10042:{confirmation.id}"
    refunds.existing[key] = RefundRecord(
        id=uuid.uuid4(), order_number="NL-10042", amount=Decimal("88.00"), status="approved"
    )
    result = await build_registry().call(
        "request_refund",
        json.dumps({"order_number": "NL-10042", "amount": "88.00", "reason": "damaged"}),
        ctx,
    )
    assert result.ok is True
    assert result.data["idempotent"] is True
    assert refunds.created == []


async def test_ticket_requires_a_ticket_confirmation() -> None:
    tickets = FakeTickets()
    refund_confirmation = ToolConfirmation(
        id=uuid.uuid4(), kind="refund", order_number="NL-10042", amount=Decimal("88.00")
    )
    ctx = make_context(tickets=tickets, confirmation=refund_confirmation)
    result = await build_registry().call(
        "create_ticket",
        json.dumps(
            {
                "category": "damaged",
                "subject": "Damaged headphones",
                "description": "The headphones arrived with a cracked band.",
                "priority": "high",
            }
        ),
        ctx,
    )
    assert result.ok is False
    assert result.reason == "confirmation_missing"
    assert tickets.created == []


@pytest.mark.req("FR-10")
async def test_approved_ticket_is_created_once() -> None:
    tickets = FakeTickets()
    confirmation = ToolConfirmation(id=uuid.uuid4(), kind="ticket")
    ctx = make_context(tickets=tickets, confirmation=confirmation)
    args = json.dumps(
        {
            "category": "damaged",
            "subject": "Damaged headphones",
            "description": "The headphones arrived with a cracked band.",
            "priority": "high",
        }
    )
    result = await build_registry().call("create_ticket", args, ctx)
    assert result.ok is True
    assert result.data["ticket_number"].startswith("SP-")
    assert tickets.created[0]["idempotency_key"] == (
        f"ticket:{ctx.conversation_id}:{confirmation.id}"
    )

    key = tickets.created[0]["idempotency_key"]
    tickets.existing[key] = TicketRecord(
        id=uuid.uuid4(),
        ticket_number="SP-12345678",
        category="damaged",
        subject="Damaged headphones",
        priority="high",
        status="open",
        updated_at=datetime.now(UTC),
    )
    replay = await build_registry().call("create_ticket", args, ctx)
    assert replay.ok is True
    assert replay.data["idempotent"] is True
    assert len(tickets.created) == 1


async def test_ticket_is_deduplicated_per_conversation_and_category() -> None:
    tickets = FakeTickets()
    first_ctx = make_context(
        tickets=tickets, confirmation=ToolConfirmation(id=uuid.uuid4(), kind="ticket")
    )
    args = json.dumps(
        {
            "category": "damaged",
            "subject": "Damaged headphones",
            "description": "The headphones arrived with a cracked band.",
            "priority": "high",
        }
    )
    first = await build_registry().call("create_ticket", args, first_ctx)
    assert first.ok is True
    assert len(tickets.created) == 1
    assert tickets.recent_queries[-1][2] == first_ctx.now - timedelta(minutes=10)

    # A different confirmation in the same conversation and category reuses the ticket.
    second_ctx = replace(first_ctx, confirmation=ToolConfirmation(id=uuid.uuid4(), kind="ticket"))
    second = await build_registry().call("create_ticket", args, second_ctx)
    assert second.ok is True
    assert second.data["ticket_number"] == first.data["ticket_number"]
    assert second.data["idempotent"] is True
    assert len(tickets.created) == 1

    # A different category is a different ticket.
    other = await build_registry().call(
        "create_ticket",
        json.dumps(
            {
                "category": "billing",
                "subject": "Double charge",
                "description": "The card was charged twice for one order.",
                "priority": "normal",
            }
        ),
        replace(first_ctx, confirmation=ToolConfirmation(id=uuid.uuid4(), kind="ticket")),
    )
    assert other.ok is True
    assert other.data["ticket_number"] != first.data["ticket_number"]
    assert len(tickets.created) == 2
