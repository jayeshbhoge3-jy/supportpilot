"""Build per-call tool contexts with a short-lived read/write session."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from supportpilot.adapters.db.policy_repo import PolicyRepo
from supportpilot.adapters.db.repositories import OrdersRepo, RefundsRepo, TicketsRepo
from supportpilot.app.agent.deps import ToolContextFactory
from supportpilot.app.tools.base import ToolConfirmation, ToolContext
from supportpilot.ports.chat import RunObserver


def build_tool_context_factory(
    session_factory: async_sessionmaker[AsyncSession],
    observer: RunObserver,
) -> ToolContextFactory:
    @asynccontextmanager
    async def make(
        customer_id: uuid.UUID,
        conversation_id: uuid.UUID,
        run_id: uuid.UUID,
        *,
        confirmation: ToolConfirmation | None = None,
    ) -> AsyncIterator[ToolContext]:
        async with session_factory() as session:
            policy = await PolicyRepo(session).load()
            yield ToolContext(
                customer_id=customer_id,
                conversation_id=conversation_id,
                run_id=run_id,
                orders=OrdersRepo(session),
                observer=observer,
                refunds=RefundsRepo(session),
                tickets=TicketsRepo(session),
                policy=policy,
                now=datetime.now(UTC),
                confirmation=confirmation,
            )
            # The refund/ticket tool flushes inside the session; commit only after a
            # successful call so a failed trace write cannot leave half a write.
            await session.commit()

    return make
