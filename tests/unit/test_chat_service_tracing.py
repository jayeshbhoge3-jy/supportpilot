"""ChatService trace lifecycle: start, finish, failure paths and tracer isolation."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from supportpilot.app.agent.prompts import PROMPT_VERSION, config_fingerprint
from supportpilot.app.services.chat_service import ChatService, ConfirmationTurn
from supportpilot.config import Settings
from supportpilot.domain.chat import CustomerSummary, RunOutcome, TurnStart
from supportpilot.domain.tracing import TraceContext
from supportpilot.ports.tracing import TraceGeneration, TraceSpan

CUSTOMER_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
CONVERSATION_ID = uuid.UUID("22222222-2222-4222-8222-222222222222")
RUN_ID = uuid.UUID("33333333-3333-4333-8333-333333333333")


class FakeStore:
    def __init__(self) -> None:
        self.finished: list[RunOutcome] = []
        self.failed: list[dict[str, Any]] = []
        self.started_config_hash: str | None = None

    async def get_customer(self, customer_id: uuid.UUID) -> CustomerSummary | None:
        if customer_id != CUSTOMER_ID:
            return None
        return CustomerSummary(
            id=CUSTOMER_ID, display_name="Maya", tier="standard", persona_key="maya"
        )

    async def start_turn(
        self,
        customer_id: uuid.UUID,
        conversation_id: uuid.UUID,
        masked_text: str,
        *,
        config_hash: str,
    ) -> TurnStart | None:
        del customer_id, conversation_id, masked_text
        self.started_config_hash = config_hash
        return TurnStart(
            run_id=RUN_ID,
            user_message_id=uuid.uuid4(),
            history=(),
            started_at=datetime.now(UTC),
        )

    async def finish_run(
        self,
        run_id: uuid.UUID,
        conversation_id: uuid.UUID,
        outcome: RunOutcome,
    ) -> None:
        del run_id, conversation_id
        self.finished.append(outcome)
        return None

    async def fail_run(
        self,
        run_id: uuid.UUID,
        *,
        error_code: str,
        latency_ms: int,
        langfuse_trace_id: str | None = None,
    ) -> None:
        self.failed.append(
            {
                "run_id": run_id,
                "error_code": error_code,
                "latency_ms": latency_ms,
                "langfuse_trace_id": langfuse_trace_id,
            }
        )


class FakeConfirmations:
    async def expire_pending(self, conversation_id: uuid.UUID, now: Any) -> None:
        del conversation_id, now


class FakeGraph:
    def __init__(self, final_state: dict[str, Any] | None = None, *, fail: bool = False) -> None:
        self.final_state = final_state or {
            "intent": "order_status",
            "confidence": 0.9,
            "sentiment": "neutral",
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "cost_usd_shadow": "0.000000",
            "draft": "Your order is on the way.",
            "citations": [],
            "tier_models": {"fake": "fake-agent"},
        }
        self.fail = fail

    async def astream(self, *_: Any, **__: Any) -> Any:
        if self.fail:
            raise RuntimeError("graph crashed")
        yield ("values", self.final_state)


class RecordingTracer:
    def __init__(self, trace_id: str = "trace-abc") -> None:
        self.trace_id = trace_id
        self.started: list[TraceContext] = []
        self.finished: list[dict[str, Any]] = []

    def start_trace(self, context: TraceContext) -> str | None:
        self.started.append(context)
        return self.trace_id

    def span(
        self, run_id: uuid.UUID, name: str, *, metadata: dict[str, Any] | None = None
    ) -> TraceSpan:
        del run_id, name, metadata
        raise AssertionError("unused")

    def generation(
        self,
        run_id: uuid.UUID,
        name: str,
        *,
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TraceGeneration:
        del run_id, name, model, metadata
        raise AssertionError("unused")

    def finish_trace(
        self,
        run_id: uuid.UUID,
        *,
        status: str,
        escalated: bool,
        metadata: dict[str, Any] | None = None,
        output: Any = None,
    ) -> str | None:
        self.finished.append(
            {
                "run_id": run_id,
                "status": status,
                "escalated": escalated,
                "metadata": metadata,
                "output": output,
            }
        )
        return self.trace_id

    async def aflush(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


class ExplodingTracer(RecordingTracer):
    def start_trace(self, context: TraceContext) -> str | None:
        del context
        raise RuntimeError("tracer down")

    def finish_trace(
        self,
        run_id: uuid.UUID,
        *,
        status: str,
        escalated: bool,
        metadata: dict[str, Any] | None = None,
        output: Any = None,
    ) -> str | None:
        del run_id, status, escalated, metadata, output
        raise RuntimeError("tracer down")


async def collect_stream(service: ChatService, turn: Any) -> list[dict[str, Any]]:
    return [chunk async for chunk in service.stream_turn(turn)]


async def test_start_and_finish_trace_are_persisted_with_run_outcome() -> None:
    settings = Settings(env="ci")
    store = FakeStore()
    tracer = RecordingTracer()
    service = ChatService(
        settings,
        FakeGraph(),
        store,
        FakeConfirmations(),
        tracer=tracer,  # type: ignore[arg-type]
    )

    turn = await service.start_turn(CUSTOMER_ID, CONVERSATION_ID, "Where is my order?")
    chunks = await collect_stream(service, turn)

    assert chunks and chunks[-1]["event"] == "done"
    context = tracer.started[0]
    assert context.run_id == RUN_ID
    assert context.conversation_id == CONVERSATION_ID
    assert context.customer_id == CUSTOMER_ID
    assert context.config_hash == config_fingerprint(settings)
    assert context.prompt_version == PROMPT_VERSION
    assert store.started_config_hash == config_fingerprint(settings)

    finished = tracer.finished[0]
    assert finished["status"] == "completed"
    assert finished["escalated"] is False
    assert store.finished[0].langfuse_trace_id == tracer.trace_id
    assert store.finished[0].cost_usd_shadow == Decimal("0")


async def test_tracer_failures_do_not_break_the_turn() -> None:
    settings = Settings(env="ci")
    store = FakeStore()
    service = ChatService(
        settings,
        FakeGraph(),
        store,
        FakeConfirmations(),
        tracer=ExplodingTracer(),  # type: ignore[arg-type]
    )
    turn = await service.start_turn(CUSTOMER_ID, CONVERSATION_ID, "Where is my order?")
    chunks = await collect_stream(service, turn)
    assert chunks[-1]["event"] == "done"
    assert store.finished[0].status == "completed"
    assert store.finished[0].langfuse_trace_id is None


async def test_graph_failure_finishes_trace_as_failed_and_records_trace_id() -> None:
    settings = Settings(env="ci")
    store = FakeStore()
    tracer = RecordingTracer("trace-failed")
    service = ChatService(
        settings,
        FakeGraph(fail=True),
        store,
        FakeConfirmations(),
        tracer=tracer,  # type: ignore[arg-type]
    )
    turn = await service.start_turn(CUSTOMER_ID, CONVERSATION_ID, "Where is my order?")
    chunks = await collect_stream(service, turn)
    assert any(chunk["event"] == "error" for chunk in chunks)
    assert tracer.finished[-1]["status"] == "failed"
    assert store.failed[-1]["langfuse_trace_id"] == "trace-failed"
    assert store.failed[-1]["error_code"] == "internal_error"


class InterruptGraph:
    async def astream(self, *_: Any, **__: Any) -> Any:
        yield (
            "custom",
            {
                "event": "confirm_required",
                "data": {"confirmation_id": str(uuid.uuid4()), "title": "Refund NL-10042"},
            },
        )


class ConfirmStore(FakeStore, FakeConfirmations):
    async def complete(self, *_: Any, **__: Any) -> None:
        return None

    async def store_events(self, *_: Any, **__: Any) -> None:
        return None


async def test_confirmation_interrupt_closes_initial_trace_and_resumes_cleanly() -> None:
    settings = Settings(env="ci")
    store = ConfirmStore()
    tracer = RecordingTracer("trace-confirm")
    service = ChatService(
        settings,
        InterruptGraph(),  # type: ignore[arg-type]
        store,
        store,  # type: ignore[arg-type]
        tracer=tracer,  # type: ignore[arg-type]
    )

    turn = await service.start_turn(CUSTOMER_ID, CONVERSATION_ID, "Refund NL-10042")
    chunks = await collect_stream(service, turn)
    assert chunks[-1]["event"] == "done"
    assert len(tracer.finished) == 1
    assert tracer.finished[0]["status"] == "awaiting_confirmation"
    assert RUN_ID not in service._trace_ids

    service._graph = FakeGraph()  # type: ignore[assignment]
    resumed = [
        chunk
        async for chunk in service.stream_confirmation(
            ConfirmationTurn(
                customer_id=CUSTOMER_ID,
                conversation_id=CONVERSATION_ID,
                run_id=RUN_ID,
                confirmation_id=uuid.uuid4(),
                decision="approve",
                idempotency_key="confirm:key",
            )
        )
    ]
    assert resumed[-1]["event"] == "done"
    assert len(tracer.started) == 2
    assert tracer.finished[-1]["status"] == "completed"
    assert store.finished[-1].langfuse_trace_id == "trace-confirm"
    assert RUN_ID not in service._trace_ids
