"""Order and refund entities used by the pure refund engine.

No framework imports: this is testable with Hypothesis and reusable by tools and the
evaluation harness (PRD 7.1, 14.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal


@dataclass(frozen=True)
class OrderLine:
    sku: str
    name: str
    quantity: int
    unit_price: Decimal
    final_sale: bool = False

    @property
    def line_total(self) -> Decimal:
        return self.unit_price * self.quantity


@dataclass(frozen=True)
class RefundableOrder:
    order_number: str
    status: str
    delivered_at: datetime | None
    total_amount: Decimal
    currency: str = "USD"
    lines: tuple[OrderLine, ...] = field(default_factory=tuple)
    placed_at: datetime | None = None
    shipped_at: datetime | None = None
    tracking_number: str | None = None

    def refundable_total(self, *, excluding_final_sale: bool = True) -> Decimal:
        """Sum of non-final-sale line totals, capped at the order total."""
        lines = tuple(line for line in self.lines if not (excluding_final_sale and line.final_sale))
        total = sum((line.line_total for line in lines), start=Decimal("0.00"))
        return min(total, self.total_amount)
