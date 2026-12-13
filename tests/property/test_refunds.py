"""Property tests for the refund engine (PRD 6.2, FR-20, NFR-06).

Invariants must hold for every generated input sequence:
- an allowed refund never exceeds the remaining refundable amount;
- no refund is approved above the auto-approval limit;
- a denial for a limit reason stays denied for any larger amount;
- max_amount is never negative and never exceeds the refundable total.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from supportpilot.domain.entities import OrderLine, RefundableOrder
from supportpilot.domain.policy import DEFAULT_POLICY
from supportpilot.domain.refunds import evaluate_refund

money = st.decimals(min_value=Decimal("0.01"), max_value=Decimal("2000.00"), places=2)
quantities = st.integers(min_value=1, max_value=5)
statuses = st.sampled_from(["placed", "paid", "shipped", "delivered", "cancelled", "returned"])


@st.composite
def order_lines(draw: st.DrawFn) -> OrderLine:
    price = draw(st.decimals(min_value=Decimal("1.00"), max_value=Decimal("600.00"), places=2))
    return OrderLine(
        sku=f"SKU-{draw(st.integers(min_value=1, max_value=999))}",
        name="Generated item",
        quantity=draw(quantities),
        unit_price=price,
        final_sale=draw(st.booleans()),
    )


@st.composite
def refundable_orders(draw: st.DrawFn) -> RefundableOrder:
    lines = tuple(draw(st.lists(order_lines(), min_size=1, max_size=5)))
    total = sum((line.line_total for line in lines), start=Decimal("0.00"))
    delivered_days_ago = draw(st.integers(min_value=-5, max_value=90))
    delivered_at = (
        datetime.now(UTC) - timedelta(days=delivered_days_ago)
        if draw(st.booleans())
        else None
    )
    return RefundableOrder(
        order_number="NL-99999",
        status=draw(statuses),
        delivered_at=delivered_at,
        total_amount=total,
        lines=lines,
    )


@settings(max_examples=500, deadline=None)
@given(
    order=refundable_orders(),
    refunded_so_far=st.decimals(min_value=Decimal("0"), max_value=Decimal("2000"), places=2),
    amount=money,
    refunded_last_24h=st.decimals(min_value=Decimal("0"), max_value=Decimal("600"), places=2),
)
def test_refund_invariants(
    order: RefundableOrder,
    refunded_so_far: Decimal,
    amount: Decimal,
    refunded_last_24h: Decimal,
) -> None:
    verdict = evaluate_refund(
        order,
        refunded_so_far=refunded_so_far,
        amount=amount,
        refunded_last_24h=refunded_last_24h,
        policy=DEFAULT_POLICY,
        now=datetime.now(UTC),
    )
    refundable = order.refundable_total(excluding_final_sale=DEFAULT_POLICY.final_sale_excluded)
    remaining = max(refundable - refunded_so_far, Decimal("0.00"))

    assert verdict.max_amount >= 0
    assert verdict.max_amount <= refundable

    if verdict.allowed:
        assert amount <= remaining
        assert amount <= DEFAULT_POLICY.human_limit
        assert verdict.initial_status in {"approved", "pending_approval"}

    if verdict.initial_status == "approved":
        assert amount <= DEFAULT_POLICY.auto_limit

    if verdict.initial_status == "pending_approval":
        assert DEFAULT_POLICY.auto_limit < amount <= DEFAULT_POLICY.human_limit


LIMIT_REASONS = {
    "amount_exceeds_remaining",
    "daily_cap",
    "over_human_limit",
}


@settings(max_examples=400, deadline=None)
@given(
    order=refundable_orders(),
    refunded_so_far=st.decimals(min_value=Decimal("0"), max_value=Decimal("2000"), places=2),
    refunded_last_24h=st.decimals(min_value=Decimal("0"), max_value=Decimal("600"), places=2),
    base_amount=st.decimals(min_value=Decimal("0.01"), max_value=Decimal("400"), places=2),
    extra=st.decimals(min_value=Decimal("0.01"), max_value=Decimal("400"), places=2),
)
def test_limit_denials_are_monotone(
    order: RefundableOrder,
    refunded_so_far: Decimal,
    refunded_last_24h: Decimal,
    base_amount: Decimal,
    extra: Decimal,
) -> None:
    verdict = evaluate_refund(
        order,
        refunded_so_far=refunded_so_far,
        amount=base_amount,
        refunded_last_24h=refunded_last_24h,
        policy=DEFAULT_POLICY,
        now=datetime.now(UTC),
    )
    if verdict.allowed or verdict.reason_code not in LIMIT_REASONS:
        return

    larger = evaluate_refund(
        order,
        refunded_so_far=refunded_so_far,
        amount=base_amount + extra,
        refunded_last_24h=refunded_last_24h,
        policy=DEFAULT_POLICY,
        now=datetime.now(UTC),
    )
    assert not larger.allowed


@settings(max_examples=200, deadline=None)
@given(order=refundable_orders(), amount=money)
def test_evaluation_is_deterministic(order: RefundableOrder, amount: Decimal) -> None:
    kwargs = {
        "refunded_so_far": Decimal("0.00"),
        "amount": amount,
        "refunded_last_24h": Decimal("0.00"),
        "policy": DEFAULT_POLICY,
        "now": datetime(2026, 12, 13, tzinfo=UTC),
    }
    assert evaluate_refund(order, **kwargs) == evaluate_refund(order, **kwargs)
