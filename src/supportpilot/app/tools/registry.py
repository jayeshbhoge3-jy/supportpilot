"""Tool registry: schema generation, argument validation and the tool firewall.

Every call is validated against a Pydantic model (unknown fields forbidden), executed
with a context built from the authenticated customer, and recorded with masked
arguments. Unknown tools and invalid arguments return typed errors to the model.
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

    async def call(self, name: str, raw_args: str, ctx: ToolContext) -> ToolResult:
        started = time.perf_counter()
        definition = self._tools.get(name)
        if definition is None:
            result = ToolResult.deny("unknown_tool")
            await self._record(ctx, name, {"raw": raw_args[:200]}, result, started)
            log.warning("tool_unknown", tool=name, run_id=str(ctx.run_id))
            return result

        try:
            payload = json.loads(raw_args or "{}")
            if not isinstance(payload, dict):
                raise ValueError("arguments must be an object")
            args = definition.args_model.model_validate(payload)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            result = ToolResult.error("invalid_arguments")
            await self._record(
                ctx,
                name,
                {"raw": raw_args[:200]},
                result,
                started,
                detail=str(exc)[:200],
            )
            log.info("tool_invalid_args", tool=name, run_id=str(ctx.run_id))
            return result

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
        result_masked = mask_data(result.to_model())
        if detail:
            result_masked["detail"] = detail
        await ctx.observer.record_tool_call(
            run_id=ctx.run_id,
            tool_name=name,
            args_masked=args_masked,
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
        ]
    )
