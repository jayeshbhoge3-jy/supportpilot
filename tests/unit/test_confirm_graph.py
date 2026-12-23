"""Graph test across interrupt and resume (PRD Phase 4).

The graph is compiled with LangGraph's in-memory checkpointer so the pause and resume
are exercised without the API or PostgreSQL. The integration suite covers the same
flow over HTTP with the PostgreSQL checkpointer.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from supportpilot.adapters.llm.demo import DemoLLM
from supportpilot.app.agent import GraphDeps, build_graph
from supportpilot.app.agent.state import AgentState
from supportpilot.app.tools import ToolContext, build_registry
from supportpilot.config import Settings
from supportpilot.domain.confirmations import ConfirmationView
from tests.unit.test_agent_graph import RecordingObserver, make_state
from tests.unit.test_write_tools import FakeOrders, FakeRefunds


@dataclass
class FakeConfirmations:
    records: dict[str, ConfirmationView] = field(default_factory=dict)
    keys_by_id: dict[uuid.UUID, str] = field(default_factory=dict)

    async def create(
        self,
        *,
        conversation_id: uuid.UUID,
        run_id: uuid.UUID,
        customer_id: uuid.UUID,
        kind: str,
        title: str,
        order_number: str | None,
        amount: Decimal | None,
        payload: dict[str, Any],
        proposal_key: str,
        ttl: timedelta,
    ) -> ConfirmationView:
        if proposal_key in self.records:
            return self.records[proposal_key]
        now = datetime.now(UTC)
        record = ConfirmationView(
            id=uuid.uuid4(),
            kind=kind,
            title=title,
            status="pending",
            conversation_id=conversation_id,
            run_id=run_id,
            customer_id=customer_id,
            expires_at=now + ttl,
            created_at=now,
            order_number=order_number,
            amount=amount,
            payload=payload,
        )
        self.records[proposal_key] = record
        self.keys_by_id[record.id] = proposal_key
        return record

    def decide(self, confirmation_id: uuid.UUID, status: str) -> None:
        key = self.keys_by_id[confirmation_id]
        self.records[key] = replace(self.records[key], status=status, decided_at=datetime.now(UTC))


@dataclass
class Harness:
    graph: Any
    confirmations: FakeConfirmations
    refunds: FakeRefunds
    observer: RecordingObserver
    state: AgentState
    config: dict[str, Any]


def build_harness() -> Harness:
    confirmations = FakeConfirmations()
    refunds = FakeRefunds()
    observer = RecordingObserver()
    orders = FakeOrders()

    @asynccontextmanager
    async def context_factory(
        customer_id: uuid.UUID,
        conversation_id: uuid.UUID,
        run_id: uuid.UUID,
        *,
        confirmation: Any = None,
    ) -> Any:
        yield ToolContext(
            customer_id=customer_id,
            conversation_id=conversation_id,
            run_id=run_id,
            orders=orders,
            observer=observer,
            refunds=refunds,
            confirmation=confirmation,
        )

    graph = build_graph(
        GraphDeps(
            settings=Settings(env="ci"),
            llm=DemoLLM(),
            tools=build_registry(),
            observer=observer,
            tool_context_factory=context_factory,
            confirmations=confirmations,  # type: ignore[arg-type]
        ),
        checkpointer=InMemorySaver(),
    )
    state = make_state("I want a refund for order NL-10042.")
    config = {"configurable": {"thread_id": state["run_id"]}}
    return Harness(
        graph=graph,
        confirmations=confirmations,
        refunds=refunds,
        observer=observer,
        state=state,
        config=config,
    )


async def stream(
    graph: Any, payload: Any, config: dict[str, Any]
) -> tuple[list[dict[str, Any]], AgentState | None]:
    events: list[dict[str, Any]] = []
    final: AgentState | None = None
    async for mode, chunk in graph.astream(
        payload, config=config, stream_mode=["custom", "values"]
    ):
        if mode == "custom":
            events.append(chunk)
        elif mode == "values":
            final = chunk
    return events, final


def tokens(events: list[dict[str, Any]]) -> str:
    return "".join(
        str(event.get("data", {}).get("text", ""))
        for event in events
        if event.get("event") == "token"
    )


@pytest.mark.req("FR-09")
async def test_graph_interrupts_before_writing_and_resumes_on_approval() -> None:
    harness = build_harness()

    initial_events, _ = await stream(harness.graph, harness.state, harness.config)
    cards = [e for e in initial_events if e.get("event") == "confirm_required"]
    assert len(cards) == 1
    card = cards[0]["data"]
    assert card["kind"] == "refund"
    assert card["order_number"] == "NL-10042"
    assert card["amount"] == "88.00"
    # The write is deferred; only the read tool has run.
    assert harness.refunds.created == []
    assert [call["tool_name"] for call in harness.observer.tool_calls] == [
        "check_refund_eligibility"
    ]

    confirmation_id = uuid.UUID(card["confirmation_id"])
    harness.confirmations.decide(confirmation_id, "approved")
    resumed_events, final = await stream(
        harness.graph,
        Command(resume={"decision": "approve"}),
        harness.config,
    )

    # Resuming the interrupt node must not show the card a second time.
    assert not [e for e in resumed_events if e.get("event") == "confirm_required"]
    assert any(
        e.get("event") == "tool_end"
        and e.get("data", {}).get("name") == "request_refund"
        and e.get("data", {}).get("ok") is True
        for e in resumed_events
    )
    assert final is not None
    assert "has been approved" in tokens(resumed_events)
    assert "has been approved" in final["draft"]

    assert len(harness.refunds.created) == 1
    written = harness.refunds.created[0]
    assert written["order_number"] == "NL-10042"
    assert written["status"] == "approved"
    assert written["confirmation_id"] == confirmation_id
    assert harness.observer.tool_calls[-1]["tool_name"] == "request_refund"
    assert harness.observer.tool_calls[-1]["outcome"] == "ok"


async def test_graph_decline_resumes_without_any_write() -> None:
    harness = build_harness()

    initial_events, _ = await stream(harness.graph, harness.state, harness.config)
    card = next(e["data"] for e in initial_events if e.get("event") == "confirm_required")
    harness.confirmations.decide(uuid.UUID(card["confirmation_id"]), "declined")
    resumed_events, final = await stream(
        harness.graph,
        Command(resume={"decision": "decline"}),
        harness.config,
    )

    assert harness.refunds.created == []
    assert not [
        e
        for e in resumed_events
        if e.get("event") in {"tool_start", "tool_end"}
        and e.get("data", {}).get("name") == "request_refund"
    ]
    assert "haven't issued a refund" in tokens(resumed_events)
    assert final is not None
    assert final["pending_write"] is None
