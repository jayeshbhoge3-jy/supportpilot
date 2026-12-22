"""Tool registry: schema generation, argument validation and the tool firewall.

Every call is validated against a Pydantic model (unknown fields forbidden), executed
with a context built from the authenticated customer, and recorded with masked
arguments. Unknown tools and invalid arguments return typed errors to the model.

Write tools are advertised to the model but are never executed by `tool_agent`; it
validates the arguments, stores a pending proposal and routes through the confirmation
interrupt first.
"""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from supportpilot.app.security.sanitize import mask_data
from supportpilot.app.tools.base import ToolContext, ToolResult
from supportpilot.app.tools.orders import (
    ListRecentOrdersArgs,
    LookupOrderArgs,
    list_recent_orders,
    lookup_order,
)
from supportpilot.app.tools.refunds import (
    CheckRefundEligibilityArgs,
    RequestRefundArgs,
    check_refund_eligibility,
    request_refund,
)
from supportpilot.app.tools.tickets import (
    CreateTicketArgs,
    GetTicketArgs,
    create_ticket,
    get_ticket,
)
from supportpilot.domain.llm import ToolSpec
from supportpilot.logging import get_logger

log = get_logger(__name__)

Handler = Callable[[ToolContext, Any], Awaitable[ToolResult]]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Handler
    kind: str = "read"


class ToolRegistry:
    def __init__(self, definitions: list[ToolDefinition]) -> None:
        self._tools = {definition.name: definition for definition in definitions}

    def definition(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def schemas(self, kinds: set[str] | None = None) -> list[ToolSpec]:
        allowed = kinds or {"read", "write"}
        return [
            ToolSpec(
                name=definition.name,
                description=definition.description,
                parameters=self._parameters(definition),
            )
            for definition in self._tools.values()
            if definition.kind in allowed
        ]

    @staticmethod
    def _parameters(definition: ToolDefinition) -> dict[str, Any]:
        schema = definition.args_model.model_json_schema()
        schema.pop("title", None)
        schema.setdefault("type", "object")
        schema.setdefault("additionalProperties", False)
        return schema

    def validate(self, name: str, raw_args: str) -> tuple[ToolDefinition, BaseModel] | ToolResult:
        """Validate arguments without executing. Used before proposing a write."""
        definition = self._tools.get(name)
        if definition is None:
            return ToolResult.deny("unknown_tool")
        try:
            payload = json.loads(raw_args or "{}")
            if not isinstance(payload, dict):
                raise ValueError("arguments must be an object")
            return definition, definition.args_model.model_validate(payload)
        except (json.JSONDecodeError, ValidationError, ValueError):
            return ToolResult.error("invalid_arguments")

    async def call(self, name: str, raw_args: str, ctx: ToolContext) -> ToolResult:
        started = time.perf_counter()
        prepared = self.validate(name, raw_args)
        if isinstance(prepared, ToolResult):
            await self._record(ctx, name, {"raw": raw_args[:200]}, prepared, started)
            log.info(
                "tool_rejected",
                tool=name,
                run_id=str(ctx.run_id),
                reason=prepared.reason,
            )
            return prepared

        definition, args = prepared
        args_masked = mask_data(args.model_dump(mode="json"))
        try:
            result = await definition.handler(ctx, args)
        except Exception:
            log.exception("tool_failed", tool=name, run_id=str(ctx.run_id))
            result = ToolResult.error("tool_error")
            await self._record(ctx, name, args_masked, result, started)
            return result

        await self._record(ctx, name, args_masked, result, started)
        return result

    async def _record(
        self,
        ctx: ToolContext,
        name: str,
        args_masked: dict[str, Any],
        result: ToolResult,
        started: float,
        *,
        detail: str | None = None,
    ) -> None:
        duration_ms = int((time.perf_counter() - started) * 1000)
        masked_args = mask_data(args_masked)
        result_masked = mask_data(result.to_model())
        if detail:
            result_masked["detail"] = detail
        await ctx.observer.record_tool_call(
            run_id=ctx.run_id,
            tool_name=name,
            args_masked=masked_args,
            result_masked=result_masked,
            outcome=result.outcome,
            deny_reason=result.reason if not result.ok else None,
            duration_ms=duration_ms,
        )


def build_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ToolDefinition(
                name="lookup_order",
                description=(
                    "Look up one order owned by the signed-in customer. Returns status, "
                    "dates, tracking, items and refundable amount."
                ),
                args_model=LookupOrderArgs,
                handler=lookup_order,
            ),
            ToolDefinition(
                name="list_recent_orders",
                description=(
                    "List the signed-in customer's most recent orders when they ask about "
                    "'my order' or 'my last order' without an order number."
                ),
                args_model=ListRecentOrdersArgs,
                handler=list_recent_orders,
            ),
            ToolDefinition(
                name="check_refund_eligibility",
                description=(
                    "Check whether an order can be refunded and the maximum refundable "
                    "amount. Always call this before proposing a refund."
                ),
                args_model=CheckRefundEligibilityArgs,
                handler=check_refund_eligibility,
            ),
            ToolDefinition(
                name="request_refund",
                description=(
                    "Propose a refund for the signed-in customer's delivered order. The "
                    "customer must approve the exact order and amount before it is created."
                ),
                args_model=RequestRefundArgs,
                handler=request_refund,
                kind="write",
            ),
            ToolDefinition(
                name="create_ticket",
                description=(
                    "Propose a support ticket for a damaged, missing or late order. The "
                    "customer must approve before the ticket is created."
                ),
                args_model=CreateTicketArgs,
                handler=create_ticket,
                kind="write",
            ),
            ToolDefinition(
                name="get_ticket",
                description=(
                    "Look up one support ticket owned by the signed-in customer. Returns "
                    "status, priority and the last update."
                ),
                args_model=GetTicketArgs,
                handler=get_ticket,
            ),
        ]
    )
