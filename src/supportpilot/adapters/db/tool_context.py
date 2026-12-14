"""Build per-call tool contexts with a short-lived read session."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from supportpilot.adapters.db.repositories import OrdersRepo
from supportpilot.app.agent.deps import ToolContextFactory
from supportpilot.app.tools.base import ToolContext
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
    ) -> AsyncIterator[ToolContext]:
        async with session_factory() as session:
            yield ToolContext(
                customer_id=customer_id,
                conversation_id=conversation_id,
                run_id=run_id,
                orders=OrdersRepo(session),
                observer=observer,
            )

    return make
