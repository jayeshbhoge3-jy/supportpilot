"""Read-only order queries used by tools.

Adapters return domain views, so tool handlers never import SQLAlchemy.
"""

from __future__ import annotations

import uuid
from typing import Protocol

from supportpilot.domain.entities import RefundableOrder


class OrdersReader(Protocol):
    async def get_view_for_customer(
        self, customer_id: uuid.UUID, order_number: str
    ) -> RefundableOrder | None: ...

    async def list_recent_views(
        self, customer_id: uuid.UUID, limit: int = 5
    ) -> list[RefundableOrder]: ...
