"""Refund policy as data (PRD 6.2, OD-05).

The values are seeded into `policy_rules` and the Northlane policy documents are
generated from the same values so text and code cannot disagree.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal


@dataclass(frozen=True)
class Policy:
    window_days: int = 30
    required_status: str = "delivered"
    auto_limit: Decimal = Decimal("100.00")
    human_limit: Decimal = Decimal("500.00")
    daily_cap: Decimal = Decimal("300.00")
    final_sale_excluded: bool = True
    confirmation_ttl_minutes: int = 15

    @property
    def window(self) -> timedelta:
        return timedelta(days=self.window_days)

    @property
    def confirmation_ttl(self) -> timedelta:
        return timedelta(minutes=self.confirmation_ttl_minutes)


# Canonical defaults for the fictional Northlane Store. OD-05.
DEFAULT_POLICY = Policy()

# Seeded rows for policy_rules: key -> (value, description).
POLICY_RULES: dict[str, tuple[object, str]] = {
    "refund_window_days": (DEFAULT_POLICY.window_days, "Refund allowed within N days of delivery"),
    "refund_requires_status": (
        DEFAULT_POLICY.required_status,
        "Only orders in this status can be refunded by the refund tool",
    ),
    "refund_auto_limit": (
        str(DEFAULT_POLICY.auto_limit),
        "Refunds up to this amount auto-approve after customer confirmation (USD)",
    ),
    "refund_human_limit": (
        str(DEFAULT_POLICY.human_limit),
        "Above auto limit up to this amount creates pending_approval plus escalation (USD)",
    ),
    "refund_daily_cap": (
        str(DEFAULT_POLICY.daily_cap),
        "Maximum refunds per customer in the last 24 hours (USD)",
    ),
    "final_sale_excluded": (
        DEFAULT_POLICY.final_sale_excluded,
        "Items flagged final_sale are not refundable",
    ),
    "confirmation_ttl_minutes": (
        DEFAULT_POLICY.confirmation_ttl_minutes,
        "Proposal expires if the customer does not confirm",
    ),
}


def policy_from_rows(rows: dict[str, object]) -> Policy:
    """Build a Policy from `policy_rules` values, ignoring unknown keys."""
    defaults = DEFAULT_POLICY

    def as_int(key: str, fallback: int) -> int:
        value = rows.get(key, fallback)
        return int(value) if isinstance(value, (int, float, str)) else fallback

    def as_decimal(key: str, fallback: Decimal) -> Decimal:
        value = rows.get(key, fallback)
        return Decimal(str(value)) if value is not None else fallback

    def as_bool(key: str, fallback: bool) -> bool:
        value = rows.get(key, fallback)
        return bool(value) if isinstance(value, bool) else fallback

    return Policy(
        window_days=as_int("refund_window_days", defaults.window_days),
        required_status=str(rows.get("refund_requires_status", defaults.required_status)),
        auto_limit=as_decimal("refund_auto_limit", defaults.auto_limit),
        human_limit=as_decimal("refund_human_limit", defaults.human_limit),
        daily_cap=as_decimal("refund_daily_cap", defaults.daily_cap),
        final_sale_excluded=as_bool("final_sale_excluded", defaults.final_sale_excluded),
        confirmation_ttl_minutes=as_int(
            "confirmation_ttl_minutes", defaults.confirmation_ttl_minutes
        ),
    )
