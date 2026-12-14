"""Read-only order tools for the order-status slice (Phase 3)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from supportpilot.app.tools.base import ToolContext, ToolResult
from supportpilot.domain.entities import RefundableOrder

ORDER_NUMBER_PATTERN = r"(?i)^NL-\d{4,8}$"


class LookupOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_number: str = Field(
        pattern=ORDER_NUMBER_PATTERN,
        description="Order number exactly as shown, for example NL-10042.",
    )


class ListRecentOrdersArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=3, ge=1, le=5, description="How many recent orders to return.")


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def order_payload(order: RefundableOrder) -> dict[str, Any]:
    """Stable, model-facing order shape. Money is a decimal string."""
    return {
        "order_number": order.order_number,
        "status": order.status,
        "currency": order.currency,
        "total_amount": f"{order.total_amount:.2f}",
        "refundable_amount": f"{order.refundable_total():.2f}",
        "placed_at": _iso(order.placed_at),
        "shipped_at": _iso(order.shipped_at),
        "delivered_at": _iso(order.delivered_at),
        "tracking_number": order.tracking_number,
        "items": [
            {
                "sku": line.sku,
                "name": line.name,
                "quantity": line.quantity,
                "unit_price": f"{line.unit_price:.2f}",
                "final_sale": line.final_sale,
            }
            for line in order.lines
        ],
    }


async def lookup_order(ctx: ToolContext, args: LookupOrderArgs) -> ToolResult:
    order = await ctx.orders.get_view_for_customer(ctx.customer_id, args.order_number.upper())
    if order is None:
        # Same answer for "does not exist" and "belongs to someone else": no enumeration.
        return ToolResult.deny("order_not_found")
    return ToolResult.success(order_payload(order))


async def list_recent_orders(ctx: ToolContext, args: ListRecentOrdersArgs) -> ToolResult:
    orders = await ctx.orders.list_recent_views(ctx.customer_id, args.limit)
    return ToolResult.success(
        {
            "orders": [
                {
                    "order_number": order.order_number,
                    "status": order.status,
                    "placed_at": _iso(order.placed_at),
                    "total_amount": f"{order.total_amount:.2f}",
                    "currency": order.currency,
                }
                for order in orders
            ]
        }
    )
