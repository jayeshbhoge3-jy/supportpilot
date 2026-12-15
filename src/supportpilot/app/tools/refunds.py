"""Refund read/write tools (PRD 5.3, 6.2).

`request_refund` is a write tool. It refuses to run without a `ToolConfirmation`
matching the exact order and amount, re-checks eligibility in the same transaction
that inserts the refund, and uses a deterministic idempotency key so a resumed or
replayed confirmation can never create a second row.
"""

from __future__ import annotations

from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from supportpilot.app.tools.base import ToolContext, ToolResult
from supportpilot.domain.entities import RefundableOrder
from supportpilot.domain.refunds import Verdict, evaluate_refund

ORDER_NUMBER_PATTERN = r"(?i)^NL-\d{4,8}$"


class CheckRefundEligibilityArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_number: str = Field(
        pattern=ORDER_NUMBER_PATTERN,
        description="Order number exactly as shown, for example NL-10042.",
    )
    amount: Decimal | None = Field(
        default=None,
        gt=0,
        max_digits=10,
        decimal_places=2,
        description="Optional amount to check; defaults to the full refundable amount.",
    )
    reason: str = Field(
        default="customer request",
        min_length=3,
        max_length=300,
        description="Short reason for the refund.",
    )


class RequestRefundArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_number: str = Field(
        pattern=ORDER_NUMBER_PATTERN,
        description="Order number exactly as shown, for example NL-10042.",
    )
    amount: Decimal = Field(
        gt=0,
        max_digits=10,
        decimal_places=2,
        description="Amount to refund, never more than the refundable remaining amount.",
    )
    reason: str = Field(
        min_length=3,
        max_length=300,
        description="Short reason for the refund.",
    )

    @field_validator("order_number")
    @classmethod
    def _normalise_order_number(cls, value: str) -> str:
        return value.upper()


def _money(value: Decimal) -> str:
    return f"{value:.2f}"


def eligibility_payload(verdict: Verdict, order: RefundableOrder) -> dict[str, object]:
    """Same shape for both tools, so the model cannot confuse the two results."""
    return {
        "order_number": order.order_number,
        "currency": order.currency,
        "eligible": verdict.allowed,
        "reason_code": verdict.reason_code,
        "max_amount": _money(verdict.max_amount),
        "needs_human": verdict.needs_human,
        "initial_status": verdict.initial_status,
    }


async def check_refund_eligibility(
    ctx: ToolContext, args: CheckRefundEligibilityArgs
) -> ToolResult:
    if ctx.refunds is None:
        return ToolResult.error("tool_unavailable")
    order = await ctx.orders.get_view_for_customer(ctx.customer_id, args.order_number.upper())
    if order is None:
        return ToolResult.deny("order_not_found")

    refunded = await ctx.refunds.refunded_total(ctx.customer_id, order.order_number)
    last_24h = await ctx.refunds.refunded_last_24h(ctx.customer_id, ctx.now)
    remaining = max(
        order.refundable_total(excluding_final_sale=ctx.policy.final_sale_excluded) - refunded,
        Decimal("0.00"),
    )
    amount = args.amount if args.amount is not None else remaining
    verdict = evaluate_refund(
        order,
        refunded_so_far=refunded,
        amount=amount,
        refunded_last_24h=last_24h,
        policy=ctx.policy,
        now=ctx.now,
    )
    return ToolResult.success(eligibility_payload(verdict, order))


async def request_refund(ctx: ToolContext, args: RequestRefundArgs) -> ToolResult:
    if ctx.refunds is None:
        return ToolResult.error("tool_unavailable")

    confirmation = ctx.confirmation
    if (
        confirmation is None
        or confirmation.kind != "refund"
        or confirmation.order_number != args.order_number
        or confirmation.amount != args.amount
    ):
        return ToolResult.deny("confirmation_missing")

    key = f"refund:{ctx.conversation_id}:{args.order_number}:{confirmation.id}"
    if existing := await ctx.refunds.get_by_key(key):
        return ToolResult.success(
            {
                "refund_id": str(existing.id),
                "order_number": existing.order_number,
                "amount": _money(existing.amount),
                "status": existing.status,
                "idempotent": True,
            }
        )

    # Ownership and row lock in one query (PRD 5.3).
    order = await ctx.refunds.get_order_for_update(ctx.customer_id, args.order_number)
    if order is None:
        return ToolResult.deny("order_not_found")

    refunded = await ctx.refunds.refunded_total(ctx.customer_id, args.order_number)
    last_24h = await ctx.refunds.refunded_last_24h(ctx.customer_id, ctx.now)
    verdict = evaluate_refund(
        order,
        refunded_so_far=refunded,
        amount=args.amount,
        refunded_last_24h=last_24h,
        policy=ctx.policy,
        now=ctx.now,
    )
    if not verdict.allowed:
        return ToolResult.deny(
            verdict.reason_code,
            order_number=order.order_number,
            max_amount=_money(verdict.max_amount),
            needs_human=verdict.needs_human,
        )

    assert verdict.initial_status is not None
    refund = await ctx.refunds.create(
        customer_id=ctx.customer_id,
        order_number=order.order_number,
        amount=args.amount,
        reason=args.reason,
        status=verdict.initial_status,
        idempotency_key=key,
        run_id=ctx.run_id,
        confirmation_id=confirmation.id,
        confirmed_at=ctx.now,
    )
    return ToolResult.success(
        {
            "refund_id": str(refund.id),
            "order_number": refund.order_number,
            "amount": _money(refund.amount),
            "status": refund.status,
            "reason_code": verdict.reason_code,
            "needs_human": refund.status == "pending_approval",
        }
    )
