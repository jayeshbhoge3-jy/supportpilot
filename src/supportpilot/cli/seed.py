"""Seed data for the fictional Northlane Store (PRD FR-40, 16.2).

Deterministic: fixed random seed, fixed order numbers, five personas with deliberately
different refund situations. `--force` truncates demo business data first.
"""

from __future__ import annotations

import argparse
import asyncio
import random
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from supportpilot.adapters.db.models import (
    AdminUser,
    AgentRun,
    AuditLog,
    Confirmation,
    Conversation,
    Customer,
    Escalation,
    IdempotencyKey,
    Message,
    Order,
    OrderItem,
    PolicyRule,
    Refund,
    Ticket,
    ToolCall,
)
from supportpilot.adapters.db.session import create_engine, create_session_factory
from supportpilot.app.personas import PERSONAS
from supportpilot.app.security.passwords import hash_password
from supportpilot.config import get_settings
from supportpilot.domain.policy import POLICY_RULES

SEED = 42
NOW = datetime.now(UTC)

# Demo admin credentials (documented in README; never used outside demo/CI).
DEMO_ADMIN_EMAIL = "admin@supportpilot.demo"
DEMO_ADMIN_PASSWORD = "supportpilot-demo"  # noqa: S105 - demo seed credential
DEMO_ADMIN_NAME = "Northlane Admin"

HERO_ORDERS: list[dict[str, Any]] = [
    {
        "persona": "maya",
        "number": "NL-10042",
        "status": "delivered",
        "days_ago": 4,
        "items": [
            ("NL-AUD-01", "Northlane Studio Headphones", 1, "64.00", False),
            ("NL-CAB-02", "USB-C Braided Cable", 2, "12.00", False),
        ],
        "tracking": "NLTRK884120",
    },
    {
        "persona": "daniel",
        "number": "NL-10043",
        "status": "delivered",
        "days_ago": 12,
        "items": [("NL-KEY-07", "Mechanical Keyboard TKL", 1, "89.00", False)],
        "tracking": "NLTRK884121",
    },
    {
        "persona": "priya",
        "number": "NL-10044",
        "status": "delivered",
        "days_ago": 45,
        "items": [("NL-LMP-03", "Desk Lamp Warm", 1, "54.00", False)],
        "tracking": "NLTRK884122",
    },
    {
        "persona": "tom",
        "number": "NL-10045",
        "status": "delivered",
        "days_ago": 6,
        "items": [("NL-MON-27", '27" QHD Monitor', 1, "420.00", False)],
        "tracking": "NLTRK884123",
    },
    {
        "persona": "lena",
        "number": "NL-10046",
        "status": "shipped",
        "days_ago": -8,
        "items": [("NL-CHR-11", "Ergonomic Chair", 1, "130.00", False)],
        "tracking": "NLTRK884124",
    },
]

CATALOG: list[tuple[str, str, str]] = [
    ("NL-AUD-01", "Northlane Studio Headphones", "64.00"),
    ("NL-CAB-02", "USB-C Braided Cable", "12.00"),
    ("NL-LMP-03", "Desk Lamp Warm", "54.00"),
    ("NL-MUG-04", "Stoneware Mug", "18.00"),
    ("NL-PAD-05", "Desk Mat Large", "29.00"),
    ("NL-STD-06", "Laptop Stand Aluminium", "45.00"),
    ("NL-KEY-07", "Mechanical Keyboard TKL", "89.00"),
    ("NL-MSE-08", "Wireless Mouse", "39.00"),
    ("NL-HUB-09", "USB-C Hub 7-in-1", "59.00"),
    ("NL-SPK-10", "Bluetooth Speaker Mini", "49.00"),
    ("NL-CHR-11", "Ergonomic Chair", "130.00"),
    ("NL-DSK-12", "Standing Desk Frame", "299.00"),
    ("NL-MON-27", '27" QHD Monitor', "420.00"),
    ("NL-WBC-13", "Webcam 1080p", "69.00"),
    ("NL-MIC-14", "USB Microphone", "79.00"),
    ("NL-SALE-15", "Clearance Sleeve 14in", "25.00"),
]

STATUS_WEIGHTS = [
    ("delivered", 0.55),
    ("shipped", 0.15),
    ("paid", 0.12),
    ("placed", 0.08),
    ("cancelled", 0.05),
    ("returned", 0.05),
]


def _weighted_status(rng: random.Random) -> str:
    pick = rng.random()
    cumulative = 0.0
    for status, weight in STATUS_WEIGHTS:
        cumulative += weight
        if pick <= cumulative:
            return status
    return "delivered"


def _order_timestamps(status: str, days_ago: int) -> dict[str, datetime | None]:
    placed_at = NOW - timedelta(days=days_ago)
    shipped_at: datetime | None = None
    delivered_at: datetime | None = None
    if status in {"shipped", "delivered", "returned"}:
        shipped_at = placed_at + timedelta(days=1)
    if shipped_at is not None and status in {"delivered", "returned"}:
        delivered_at = shipped_at + timedelta(days=2)
    return {"placed_at": placed_at, "shipped_at": shipped_at, "delivered_at": delivered_at}


async def _clear_business_data(session: AsyncSession) -> None:
    """Delete in FK-safe order. Only demo/business data; policy rules are re-seeded."""
    for model in (
        ToolCall,
        # Refunds reference confirmations and escalations reference runs; delete
        # dependent rows before their parents.
        Refund,
        Confirmation,
        Escalation,
        AdminUser,
        AgentRun,
        Message,
        Ticket,
        Conversation,
        OrderItem,
        Order,
        Customer,
        IdempotencyKey,
        AuditLog,
        PolicyRule,
    ):
        # KB documents/chunks are managed by ingest/reindex and keep vector IDs in
        # sync with ChromaDB, so a demo reseed leaves them intact.
        await session.execute(delete(model))


async def _seed_policy(session: AsyncSession) -> None:
    for key, (value, description) in POLICY_RULES.items():
        session.add(PolicyRule(key=key, value=value, description=description))


async def _seed_admin(session: AsyncSession) -> AdminUser:
    """Seed the single demo admin account with an Argon2id password hash."""
    admin = AdminUser(
        email=DEMO_ADMIN_EMAIL,
        password_hash=hash_password(DEMO_ADMIN_PASSWORD),
        display_name=DEMO_ADMIN_NAME,
        role="admin",
    )
    session.add(admin)
    return admin


async def _seed_personas(session: AsyncSession) -> dict[str, Customer]:
    customers: dict[str, Customer] = {}
    for persona in PERSONAS:
        customer = Customer(
            email=str(persona["email"]),
            display_name=str(persona["name"]),
            tier=str(persona["tier"]),
            persona_key=str(persona["key"]),
        )
        session.add(customer)
        customers[str(persona["key"])] = customer
    await session.flush()
    return customers


def _add_order(
    session: AsyncSession,
    customer: Customer,
    *,
    number: str,
    status: str,
    days_ago: int,
    items: list[tuple[str, str, int, str, bool]],
    tracking: str | None = None,
) -> Order:
    stamps = _order_timestamps(status, days_ago)
    total = sum(
        (Decimal(price) * quantity for _, _, quantity, price, _ in items),
        start=Decimal("0.00"),
    )
    order = Order(
        order_number=number,
        customer_id=customer.id,
        status=status,
        total_amount=total,
        currency="USD",
        placed_at=stamps["placed_at"],
        shipped_at=stamps["shipped_at"],
        delivered_at=stamps["delivered_at"],
        tracking_number=tracking,
    )
    order.items = [
        OrderItem(
            sku=sku,
            name=name,
            quantity=quantity,
            unit_price=Decimal(price),
            final_sale=final_sale,
        )
        for sku, name, quantity, price, final_sale in items
    ]
    session.add(order)
    return order


async def seed(force: bool = False) -> None:
    settings = get_settings()
    engine = create_engine(settings)
    factory = create_session_factory(engine)
    try:
        async with factory() as session, session.begin():
            existing = (await session.execute(select(Customer).limit(1))).scalar_one_or_none()
            if existing is not None and not force:
                print("Seed skipped: customers already exist (use --force to reseed)")
                return
            if force:
                await _clear_business_data(session)

            await _seed_policy(session)
            await _seed_admin(session)
            customers = await _seed_personas(session)
            by_key = {key: customer for key, customer in customers.items()}

            for hero in HERO_ORDERS:
                _add_order(
                    session,
                    by_key[str(hero["persona"])],
                    number=str(hero["number"]),
                    status=str(hero["status"]),
                    days_ago=int(hero["days_ago"]),
                    items=list(hero["items"]),
                    tracking=str(hero["tracking"]),
                )

            rng = random.Random(SEED)  # noqa: S311 - deterministic demo data, not crypto
            persona_keys = [str(p["key"]) for p in PERSONAS]
            next_number = 10047
            while next_number <= 10081:
                persona_key = rng.choice(persona_keys)
                status = _weighted_status(rng)
                days_ago = rng.randint(1, 75)
                item_count = rng.randint(1, 3)
                items = []
                for sku, name, price in rng.sample(CATALOG, item_count):
                    final_sale = sku == "NL-SALE-15"
                    items.append((sku, name, rng.randint(1, 2), price, final_sale))
                _add_order(
                    session,
                    by_key[persona_key],
                    number=f"NL-{next_number}",
                    status=status,
                    days_ago=days_ago,
                    items=items,
                )
                next_number += 1

            await session.flush()
            print(
                f"Seeded {len(PERSONAS)} customers, {len(HERO_ORDERS) + 35} orders, "
                f"{len(POLICY_RULES)} policy rules, 1 admin user ({DEMO_ADMIN_EMAIL})"
            )
    finally:
        await engine.dispose()


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Seed demo data")
    parser.add_argument("--force", action="store_true", help="truncate and reseed")
    args = parser.parse_args()
    await seed(force=args.force)


if __name__ == "__main__":
    asyncio.run(_main())
