"""Ticket read/write port used by the ticket tools."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Protocol

from supportpilot.domain.refunds import TicketRecord


class TicketsStore(Protocol):
    async def get_by_key(self, idempotency_key: str) -> TicketRecord | None: ...

    async def get_recent_for_conversation_category(
        self, conversation_id: uuid.UUID, category: str, *, since: datetime
    ) -> TicketRecord | None: ...

    async def get_for_customer(
        self, customer_id: uuid.UUID, ticket_number: str
    ) -> TicketRecord | None: ...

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
    ) -> TicketRecord: ...
