"""Confirmation and idempotency ports.

Implementations own the transaction that marks a proposal decided and reserves the
Idempotency-Key, so two concurrent confirms cannot both execute the write.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, Protocol

from supportpilot.domain.confirmations import ConfirmationView, DecisionResult


class ConfirmationsStore(Protocol):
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
    ) -> ConfirmationView: ...

    async def latest_pending(
        self, customer_id: uuid.UUID, conversation_id: uuid.UUID, now: datetime
    ) -> ConfirmationView | None: ...

    async def expire_pending(self, conversation_id: uuid.UUID, now: datetime) -> None: ...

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
    ) -> DecisionResult: ...

    async def complete(
        self,
        confirmation_id: uuid.UUID,
        *,
        result: dict[str, Any],
        consumed: bool,
        now: datetime,
    ) -> ConfirmationView | None: ...

    async def store_events(
        self, idempotency_key: str, events: list[dict[str, Any]], now: datetime
    ) -> None: ...
