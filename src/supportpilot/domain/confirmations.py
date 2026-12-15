"""Customer-facing confirmation value objects.

A write proposal is data, not prose: the API renders the exact order and amount that
the customer is approving. The stored record is also the expiry and single-use proof
required by the refund tool.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class ConfirmationView:
    id: uuid.UUID
    kind: str
    title: str
    status: str
    conversation_id: uuid.UUID
    run_id: uuid.UUID
    customer_id: uuid.UUID
    expires_at: datetime
    created_at: datetime
    order_number: str | None = None
    amount: Decimal | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    decided_at: datetime | None = None
    consumed_at: datetime | None = None
    result: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DecisionResult:
    """Outcome of POST /confirm's idempotent decision step."""

    outcome: str
    confirmation: ConfirmationView | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
