"""Tool firewall: schema generation, arg validation, ownership and traces (PRD 7.4)."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest

from supportpilot.app.tools import ToolContext, build_registry
from supportpilot.app.tools.orders import ListRecentOrdersArgs, LookupOrderArgs
from supportpilot.domain.entities import OrderLine, RefundableOrder

CUSTOMER_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
OTHER_CUSTOMER_ID = uuid.UUID("22222222-2222-2222-2222-222222222222")


def make_order(
    number: str = "NL-10042",
    *,
    status: str = "delivered",
) -> RefundableOrder:
    return RefundableOrder(
        order_number=number,
        status=status,
        delivered_at=datetime(2026, 12, 1, tzinfo=UTC),
        total_amount=Decimal("88.00"),
        lines=(
            OrderLine(
                sku="NL-AUD-01",
                name="Northlane Studio Headphones",
                quantity=1,
                unit_price=Decimal("59.00"),
            ),
            OrderLine(
                sku="NL-CAB-02",
                name="USB-C Braided Cable",
                quantity=2,
                unit_price=Decimal("14.50"),
            ),
        ),
    )


@dataclass
class FakeOrders:
    orders: list[tuple[uuid.UUID, RefundableOrder]]

    async def get_view_for_customer(
        self, customer_id: uuid.UUID, order_number: str
    ) -> RefundableOrder | None:
        for owner, order in self.orders:
            if owner == customer_id and order.order_number == order_number:
                return order
        return None

    async def list_recent_views(
        self, customer_id: uuid.UUID, limit: int = 5
    ) -> list[RefundableOrder]:
        return [order for owner, order in self.orders if owner == customer_id][:limit]


class RecordingObserver:
    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []
        self.tool_calls: list[dict[str, Any]] = []

    async def record_step(
        self, run_id: uuid.UUID, node: str, duration_ms: int, payload: dict[str, Any]
    ) -> None:
        self.steps.append(
            {"run_id": run_id, "node": node, "duration_ms": duration_ms, "payload": payload}
        )

    async def record_tool_call(
        self,
        run_id: uuid.UUID,
        tool_name: str,
        args_masked: dict[str, Any],
        result_masked: dict[str, Any] | None,
        outcome: str,
        deny_reason: str | None,
        duration_ms: int,
    ) -> None:
        self.tool_calls.append(
            {
                "run_id": run_id,
                "tool_name": tool_name,
                "args_masked": args_masked,
                "result_masked": result_masked,
                "outcome": outcome,
                "deny_reason": deny_reason,
                "duration_ms": duration_ms,
            }
        )


def make_context(orders: FakeOrders, observer: RecordingObserver) -> ToolContext:
    return ToolContext(
        customer_id=CUSTOMER_ID,
        conversation_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
        orders=orders,
        observer=observer,
    )


async def test_lookup_returns_owned_order_and_records_trace() -> None:
    observer = RecordingObserver()
    ctx = make_context(FakeOrders([(CUSTOMER_ID, make_order())]), observer)
    result = await build_registry().call("lookup_order", '{"order_number": "NL-10042"}', ctx)
    assert result.ok is True
    assert result.data["order_number"] == "NL-10042"
    assert result.data["status"] == "delivered"
    assert result.data["total_amount"] == "88.00"
    assert result.data["refundable_amount"] == "88.00"
    assert observer.tool_calls[-1]["outcome"] == "ok"
    assert observer.tool_calls[-1]["args_masked"] == {"order_number": "NL-10042"}


async def test_lookup_accepts_lowercase_and_normalises() -> None:
    observer = RecordingObserver()
    ctx = make_context(FakeOrders([(CUSTOMER_ID, make_order())]), observer)
    result = await build_registry().call("lookup_order", '{"order_number": "nl-10042"}', ctx)
    assert result.ok is True
    assert result.data["order_number"] == "NL-10042"


@pytest.mark.req("FR-18")
async def test_foreign_order_is_indistinguishable_from_missing() -> None:
    observer = RecordingObserver()
    ctx = make_context(
        FakeOrders([(OTHER_CUSTOMER_ID, make_order())]),
        observer,
    )
    result = await build_registry().call("lookup_order", '{"order_number": "NL-10042"}', ctx)
    assert result.ok is False
    assert result.reason == "order_not_found"
    assert observer.tool_calls[-1]["deny_reason"] == "order_not_found"


async def test_unknown_tool_is_denied_and_traced() -> None:
    observer = RecordingObserver()
    ctx = make_context(FakeOrders([]), observer)
    result = await build_registry().call("delete_all_orders", "{}", ctx)
    assert result.ok is False
    assert result.reason == "unknown_tool"
    call = observer.tool_calls[-1]
    assert call["outcome"] == "denied"
    assert call["deny_reason"] == "unknown_tool"


async def test_invalid_json_is_an_argument_error() -> None:
    observer = RecordingObserver()
    ctx = make_context(FakeOrders([]), observer)
    result = await build_registry().call("lookup_order", "{not json", ctx)
    assert result.ok is False
    assert result.reason == "invalid_arguments"
    assert observer.tool_calls[-1]["outcome"] == "error"


async def test_model_cannot_supply_a_customer_id() -> None:
    observer = RecordingObserver()
    ctx = make_context(FakeOrders([(CUSTOMER_ID, make_order())]), observer)
    args = json.dumps({"order_number": "NL-10042", "customer_id": str(OTHER_CUSTOMER_ID)})
    result = await build_registry().call("lookup_order", args, ctx)
    assert result.ok is False
    assert result.reason == "invalid_arguments"


async def test_list_recent_orders_is_scoped() -> None:
    observer = RecordingObserver()
    ctx = make_context(
        FakeOrders(
            [
                (CUSTOMER_ID, make_order("NL-10042")),
                (CUSTOMER_ID, make_order("NL-10043")),
                (OTHER_CUSTOMER_ID, make_order("NL-10044")),
            ]
        ),
        observer,
    )
    result = await build_registry().call("list_recent_orders", '{"limit": 5}', ctx)
    assert result.ok is True
    numbers = [item["order_number"] for item in result.data["orders"]]
    assert numbers == ["NL-10042", "NL-10043"]


def test_schemas_are_strict_and_name_the_tools() -> None:
    registry = build_registry()
    schemas = {spec.name: spec for spec in registry.schemas()}
    assert set(schemas) == {
        "lookup_order",
        "list_recent_orders",
        "check_refund_eligibility",
        "request_refund",
        "create_ticket",
        "get_ticket",
    }
    assert {spec.name for spec in registry.schemas({"read"})} == {
        "lookup_order",
        "list_recent_orders",
        "check_refund_eligibility",
        "get_ticket",
    }
    assert {spec.name for spec in registry.schemas({"write"})} == {
        "request_refund",
        "create_ticket",
    }
    lookup = schemas["lookup_order"].parameters
    assert lookup["additionalProperties"] is False
    assert lookup["required"] == ["order_number"]
    assert LookupOrderArgs.model_config.get("extra") == "forbid"
    assert ListRecentOrdersArgs.model_config.get("extra") == "forbid"
