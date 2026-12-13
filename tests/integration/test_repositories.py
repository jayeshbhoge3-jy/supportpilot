"""Integration tests against a real PostgreSQL with seeded demo data.

Run with: docker compose up -d && alembic upgrade head && make seed
         pytest -m integration
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession

from supportpilot.adapters.db.models import Refund
from supportpilot.adapters.db.policy_repo import PolicyRepo
from supportpilot.adapters.db.repositories import (
    CustomersRepo,
    OrdersRepo,
    RefundsRepo,
)
from supportpilot.adapters.db.session import create_engine, create_session_factory
from supportpilot.config import get_settings

pytestmark = pytest.mark.integration


@pytest_asyncio.fixture
async def session() -> AsyncSession:
    settings = get_settings()
    engine = create_engine(settings)
    factory = create_session_factory(engine)
    async with factory() as sess:
        transaction = await sess.begin()
        try:
            yield sess
        finally:
            await transaction.rollback()
    await engine.dispose()


async def test_seeded_personas(session: AsyncSession) -> None:
    repo = CustomersRepo(session)
    personas = await repo.list_personas()
    assert len(personas) == 5
    assert {p.persona_key for p in personas} == {"maya", "daniel", "priya", "tom", "lena"}


async def test_order_lookup_is_scoped_to_customer(session: AsyncSession) -> None:
    customers = CustomersRepo(session)
    orders = OrdersRepo(session)
    maya = await customers.get_by_persona("maya")
    daniel = await customers.get_by_persona("daniel")
    assert maya and daniel

    own = await orders.get_for_customer(maya.id, "NL-10042")
    assert own is not None
    assert own.order_number == "NL-10042"

    foreign = await orders.get_for_customer(daniel.id, "NL-10042")
    assert foreign is None


async def test_order_includes_items(session: AsyncSession) -> None:
    customers = CustomersRepo(session)
    orders = OrdersRepo(session)
    maya = await customers.get_by_persona("maya")
    assert maya
    order = await orders.get_for_customer(maya.id, "NL-10042")
    assert order is not None
    assert len(order.items) == 2
    assert order.total_amount == Decimal("88.00")


async def test_policy_is_loaded_from_database(session: AsyncSession) -> None:
    policy = await PolicyRepo(session).load()
    assert policy.window_days == 30
    assert policy.auto_limit == Decimal("100.00")
    assert policy.human_limit == Decimal("500.00")
    assert policy.daily_cap == Decimal("300.00")


async def test_refunded_total_counts_active_statuses(session: AsyncSession) -> None:
    customers = CustomersRepo(session)
    orders = OrdersRepo(session)
    refunds = RefundsRepo(session)
    maya = await customers.get_by_persona("maya")
    assert maya
    order = await orders.get_for_customer(maya.id, "NL-10042")
    assert order is not None
    assert await orders.refunded_total(order.id) == Decimal("0.00")

    await refunds.add(
        Refund(
            order_id=order.id,
            customer_id=maya.id,
            amount=Decimal("20.00"),
            reason="integration test",
            status="approved",
            idempotency_key=f"test:{uuid.uuid4()}",
            confirmed_at=datetime.now(UTC),
        )
    )
    await session.flush()
    assert await orders.refunded_total(order.id) == Decimal("20.00")


async def test_conversation_ownership_query(session: AsyncSession) -> None:
    from supportpilot.adapters.db.repositories import ConversationsRepo

    customers = CustomersRepo(session)
    conversations = ConversationsRepo(session)
    maya = await customers.get_by_persona("maya")
    daniel = await customers.get_by_persona("daniel")
    assert maya and daniel

    convo = await conversations.create(maya.id)
    assert await conversations.get_owned(convo.id, maya.id) is not None
    assert await conversations.get_owned(convo.id, daniel.id) is None
