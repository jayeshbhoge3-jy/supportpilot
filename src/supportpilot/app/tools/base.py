"""Tool context and result contracts (PRD 7.4).

Tool arguments come from an untrusted model and are validated with Pydantic. The
customer identity comes from the JWT and is injected here; no tool argument can set it.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from supportpilot.domain.policy import DEFAULT_POLICY, Policy
from supportpilot.ports.chat import RunObserver
from supportpilot.ports.orders import OrdersReader
from supportpilot.ports.refunds import RefundsStore
from supportpilot.ports.tickets import TicketsStore


@dataclass(frozen=True)
class ToolConfirmation:
    """Proof that the customer approved this exact write.

    Set by the confirm node after a LangGraph interrupt. The model cannot construct it.
    """

    id: uuid.UUID
    kind: str
    order_number: str | None = None
    amount: Decimal | None = None


@dataclass(frozen=True)
class ToolContext:
    customer_id: uuid.UUID
    conversation_id: uuid.UUID
    run_id: uuid.UUID
    orders: OrdersReader
    observer: RunObserver
    refunds: RefundsStore | None = None
    tickets: TicketsStore | None = None
    policy: Policy = DEFAULT_POLICY
    now: datetime = field(default_factory=lambda: datetime.now(UTC))
    confirmation: ToolConfirmation | None = None


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    outcome: str = "ok"
    reason: str | None = None

    @classmethod
    def success(cls, data: dict[str, Any]) -> ToolResult:
        return cls(ok=True, data=data)

    @classmethod
    def deny(cls, reason: str, **data: Any) -> ToolResult:
        return cls(ok=False, data=data, outcome="denied", reason=reason)

    @classmethod
    def error(cls, reason: str = "tool_error", **data: Any) -> ToolResult:
        return cls(ok=False, data=data, outcome="error", reason=reason)

    def to_model(self) -> dict[str, Any]:
        body: dict[str, Any] = {"ok": self.ok, "data": self.data}
        if self.reason is not None:
            body["reason"] = self.reason
        return body

    def to_json(self) -> str:
        return json.dumps(self.to_model(), separators=(",", ":"), default=str)
