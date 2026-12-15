"""Pure refund evaluation (PRD 6.2, FR-20).

The model proposes an amount; this function decides whether code allows it. It has no
I/O and no model dependency, so property tests can generate thousands of cases.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Literal

from supportpilot.domain.entities import RefundableOrder
from supportpilot.domain.policy import Policy

RefundStatus = Literal["pending_approval", "approved", "rejected", "processed"]

# Reason codes from Appendix D.
ReasonCode = Literal[
    "ok",
    "needs_approval",
    "invalid_amount",
    "order_not_delivered",
    "outside_window",
    "already_refunded",
    "amount_exceeds_remaining",
    "daily_cap",
    "over_human_limit",
]


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    reason_code: ReasonCode
    max_amount: Decimal = Decimal("0.00")
    needs_human: bool = False
    initial_status: RefundStatus | None = None


@dataclass(frozen=True)
class RefundRecord:
    """A persisted refund, shaped for tools and traces (no ORM types)."""

    id: uuid.UUID
    order_number: str
    amount: Decimal
    status: str


@dataclass(frozen=True)
class TicketRecord:
    """A persisted ticket, shaped for tools and traces."""

    id: uuid.UUID
    ticket_number: str
    category: str
    subject: str
    priority: str
    status: str
    updated_at: datetime


def evaluate_refund(
    order: RefundableOrder,
    refunded_so_far: Decimal,
    amount: Decimal,
    refunded_last_24h: Decimal,
    policy: Policy,
    now: datetime,
) -> Verdict:
    """Apply refund rules in a fixed, documented order.

    Order matters and is part of the contract:
    1. amount validity
    2. order status
    3. delivery window
    4. remaining refundable amount
    5. per-request human approval limit
    6. per-customer 24h cap
    7. auto-approval limit
    """
    if amount <= 0:
        return Verdict(False, "invalid_amount")

    refundable = order.refundable_total(excluding_final_sale=policy.final_sale_excluded)
    remaining = max(refundable - refunded_so_far, Decimal("0.00"))

    if order.status != policy.required_status:
        return Verdict(False, "order_not_delivered", max_amount=remaining, needs_human=True)

    if order.delivered_at is None or now - order.delivered_at > policy.window:
        return Verdict(False, "outside_window", max_amount=remaining, needs_human=True)

    if remaining <= 0:
        return Verdict(False, "already_refunded", max_amount=remaining)

    if amount > remaining:
        return Verdict(False, "amount_exceeds_remaining", max_amount=remaining)

    if amount > policy.human_limit:
        return Verdict(False, "over_human_limit", max_amount=remaining, needs_human=True)

    if refunded_last_24h + amount > policy.daily_cap:
        return Verdict(False, "daily_cap", max_amount=remaining, needs_human=True)

    if amount > policy.auto_limit:
        return Verdict(
            True,
            "needs_approval",
            max_amount=remaining,
            needs_human=False,
            initial_status="pending_approval",
        )

    return Verdict(
        True,
        "ok",
        max_amount=remaining,
        needs_human=False,
        initial_status="approved",
    )
