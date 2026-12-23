"""Unit tests for the refund engine's documented decision order."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from supportpilot.domain.entities import OrderLine, RefundableOrder
from supportpilot.domain.policy import DEFAULT_POLICY
from supportpilot.domain.refunds import evaluate_refund

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)

HEADPHONES = OrderLine(sku="NL-AUD-01", name="Headphones", quantity=1, unit_price=Decimal("64.00"))
CABLE = OrderLine(sku="NL-CAB-02", name="Cable", quantity=2, unit_price=Decimal("12.00"))
FINAL_SALE = OrderLine(
    sku="NL-SALE-03", name="Sale item", quantity=1, unit_price=Decimal("50.00"), final_sale=True
)


def make_order(
    *,
    status: str = "delivered",
    days_ago: int | None = 3,
    lines: tuple[OrderLine, ...] = (HEADPHONES, CABLE),
) -> RefundableOrder:
    delivered_at = None if days_ago is None else NOW - timedelta(days=days_ago)
    total = sum((line.line_total for line in lines), start=Decimal("0.00"))
    return RefundableOrder(
        order_number="NL-10042",
        status=status,
        delivered_at=delivered_at,
        total_amount=total,
        lines=lines,
    )


def evaluate(order: RefundableOrder, amount: str, **kwargs: object) -> object:
    return evaluate_refund(
        order,
        refunded_so_far=kwargs.get("refunded_so_far", Decimal("0.00")),  # type: ignore[arg-type]
        amount=Decimal(amount),
        refunded_last_24h=kwargs.get("refunded_last_24h", Decimal("0.00")),  # type: ignore[arg-type]
        policy=DEFAULT_POLICY,
        now=NOW,
    )


@pytest.mark.req("FR-08")
def test_auto_approved_within_auto_limit() -> None:
    verdict = evaluate(make_order(), "64.00")
    assert verdict.allowed
    assert verdict.reason_code == "ok"
    assert verdict.initial_status == "approved"


def test_pending_approval_between_auto_and_human_limits() -> None:
    order = make_order(lines=(OrderLine("X", "Monitor", 1, Decimal("250.00")),))
    verdict = evaluate(order, "250.00")
    assert verdict.allowed
    assert verdict.reason_code == "needs_approval"
    assert verdict.initial_status == "pending_approval"


def test_over_human_limit_denied() -> None:
    order = make_order(lines=(OrderLine("X", "TV", 1, Decimal("700.00")),))
    verdict = evaluate(order, "700.00")
    assert not verdict.allowed
    assert verdict.reason_code == "over_human_limit"
    assert verdict.needs_human


def test_outside_window_denied_and_escalates() -> None:
    verdict = evaluate(make_order(days_ago=45), "64.00")
    assert not verdict.allowed
    assert verdict.reason_code == "outside_window"
    assert verdict.needs_human


def test_not_delivered_denied() -> None:
    verdict = evaluate(make_order(status="shipped", days_ago=None), "64.00")
    assert not verdict.allowed
    assert verdict.reason_code == "order_not_delivered"


def test_amount_over_remaining_denied() -> None:
    verdict = evaluate(make_order(), "100.00")
    assert not verdict.allowed
    assert verdict.reason_code == "amount_exceeds_remaining"
    assert verdict.max_amount == Decimal("88.00")


def test_final_sale_excluded_from_refundable_total() -> None:
    verdict = evaluate(make_order(lines=(HEADPHONES, FINAL_SALE)), "80.00")
    assert not verdict.allowed
    assert verdict.reason_code == "amount_exceeds_remaining"
    assert verdict.max_amount == Decimal("64.00")


def test_already_fully_refunded() -> None:
    verdict = evaluate(make_order(), "10.00", refunded_so_far=Decimal("88.00"))
    assert not verdict.allowed
    assert verdict.reason_code == "already_refunded"


def test_daily_cap_denied() -> None:
    order = make_order(lines=(OrderLine("X", "Desk", 1, Decimal("350.00")),))
    verdict = evaluate(order, "350.00", refunded_last_24h=Decimal("250.00"))
    assert not verdict.allowed
    assert verdict.reason_code == "daily_cap"
    assert verdict.needs_human


def test_invalid_amount_denied() -> None:
    verdict = evaluate(make_order(), "0.00")
    assert not verdict.allowed
    assert verdict.reason_code == "invalid_amount"


def test_order_total_caps_refundable_lines() -> None:
    order = RefundableOrder(
        order_number="NL-1",
        status="delivered",
        delivered_at=NOW - timedelta(days=1),
        total_amount=Decimal("50.00"),
        lines=(HEADPHONES, CABLE),
    )
    verdict = evaluate(order, "88.00")
    assert not verdict.allowed
    assert verdict.max_amount == Decimal("50.00")


@pytest.mark.parametrize("amount", ["100.01", "150.00", "500.00"])
def test_never_auto_approved_above_limit(amount: str) -> None:
    order = make_order(lines=(OrderLine("X", "Item", 1, Decimal("600.00")),))
    verdict = evaluate(order, amount)
    assert verdict.initial_status != "approved"
