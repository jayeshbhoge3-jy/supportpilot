"""Seed data invariants and deterministic helpers (PRD FR-40, 16.2)."""

from __future__ import annotations

import random
from datetime import timedelta

import pytest

from supportpilot.app.personas import PERSONAS
from supportpilot.cli.seed import (
    CATALOG,
    HERO_ORDERS,
    _order_timestamps,
    _weighted_status,
)


def test_delivered_order_has_placed_shipped_delivered_times() -> None:
    stamps = _order_timestamps("delivered", 4)
    placed = stamps["placed_at"]
    shipped = stamps["shipped_at"]
    delivered = stamps["delivered_at"]
    assert placed is not None
    assert shipped == placed + timedelta(days=1)
    assert delivered == shipped + timedelta(days=2)


def test_shipped_order_has_no_delivery_time() -> None:
    stamps = _order_timestamps("shipped", 2)
    assert stamps["shipped_at"] is not None
    assert stamps["delivered_at"] is None


def test_paid_order_has_no_fulfilment_times() -> None:
    stamps = _order_timestamps("paid", 1)
    assert stamps["shipped_at"] is None
    assert stamps["delivered_at"] is None


def test_weighted_status_is_deterministic_and_valid() -> None:
    first = random.Random(42)  # noqa: S311 - deterministic demo seed, not crypto
    second = random.Random(42)  # noqa: S311 - deterministic demo seed, not crypto
    statuses = [_weighted_status(first) for _ in range(50)]
    assert statuses == [_weighted_status(second) for _ in range(50)]
    assert set(statuses) <= {
        "placed",
        "paid",
        "shipped",
        "delivered",
        "cancelled",
        "returned",
    }


@pytest.mark.req("FR-40")
def test_hero_orders_reference_seeded_personas_and_catalog() -> None:
    persona_keys = {str(persona["key"]) for persona in PERSONAS}
    skus = {sku for sku, _, _ in CATALOG}
    assert [hero["persona"] for hero in HERO_ORDERS] == [
        "maya",
        "daniel",
        "priya",
        "tom",
        "lena",
    ]
    assert {str(hero["persona"]) for hero in HERO_ORDERS} <= persona_keys
    for hero in HERO_ORDERS:
        assert {item[0] for item in hero["items"]} <= skus  # type: ignore[union-attr]


def test_catalog_skus_and_order_numbers_are_unique() -> None:
    assert len({sku for sku, _, _ in CATALOG}) == len(CATALOG)
    numbers = [str(hero["number"]) for hero in HERO_ORDERS]
    assert len(set(numbers)) == len(numbers)
    assert numbers[0] == "NL-10042"
