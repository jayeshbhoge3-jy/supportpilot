"""Refund write/read port used by the refund tools.

The adapter locks the order row, sums active refunds and inserts the refund in the
same transaction. The tool handler re-checks eligibility inside that transaction
(PRD 5.3), so a slow drip of proposals cannot exceed the remaining amount.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Protocol

from supportpilot.domain.entities import RefundableOrder
from supportpilot.domain.refunds import RefundRecord


class RefundsStore(Protocol):
    async def get_order_for_update(
        self, customer_id: uuid.UUID, order_number: str
    ) -> RefundableOrder | None: ...

    async def refunded_total(self, customer_id: uuid.UUID, order_number: str) -> Decimal: ...

    async def refunded_last_24h(self, customer_id: uuid.UUID, now: datetime) -> Decimal: ...

    async def get_by_key(self, idempotency_key: str) -> RefundRecord | None: ...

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
    ) -> RefundRecord: ...
