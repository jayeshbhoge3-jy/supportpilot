"""Chat orchestration: persist a turn, stream graph events, persist the outcome.

The service owns transaction boundaries around a run but not inside graph nodes. Node
steps and tool calls are written immediately by the observer; the final state is written
once the stream finishes, so a completed answer always has a completed run row.

When the graph stops at a confirmation interrupt the first stream is closed without
finishing the run. `/confirm` resumes the same checkpoint (thread id = run id), and the
resumed stream finishes the run exactly once.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, cast

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from supportpilot.app.agent.events import as_sse
from supportpilot.app.agent.nodes import ESCALATION_MESSAGES
from supportpilot.app.agent.prompts import PROMPT_VERSION, config_fingerprint
from supportpilot.app.agent.state import AgentState
from supportpilot.app.security.sanitize import sanitize_text
from supportpilot.config import Settings
from supportpilot.domain.chat import (
    ConversationClosedError,
    EscalationRequest,
    MessageView,
    RunOutcome,
)
from supportpilot.domain.tracing import TraceContext
from supportpilot.logging import get_logger
from supportpilot.ports.cache import DailyBudgetStore, NoopDailyBudgetStore
from supportpilot.ports.chat import ChatStore
from supportpilot.ports.confirmations import ConfirmationsStore
from supportpilot.ports.tracing import NoopTracer, Tracer

log = get_logger(__name__)

VALID_REASONS = frozenset(ESCALATION_MESSAGES)


class ConversationNotFound(Exception):
    """A conversation id is unknown or belongs to another customer."""


class ConversationClosed(Exception):
    """The conversation no longer accepts messages."""


class DailyBudgetExceeded(Exception):
    """The daily demo token budget has been reached (PRD FR-34)."""


@dataclass(frozen=True)
class StartedTurn:
    customer_id: uuid.UUID
    customer_tier: str
    conversation_id: uuid.UUID
    run_id: uuid.UUID
    started_at: Any
    state: AgentState
    conversation_summary: str | None = None


@dataclass(frozen=True)
class ConfirmationTurn:
    customer_id: uuid.UUID
    conversation_id: uuid.UUID
    run_id: uuid.UUID
    confirmation_id: uuid.UUID
    decision: str
    idempotency_key: str


@dataclass(frozen=True)
class PreparedConfirmation:
    """Result of the idempotent decision transaction, before any graph resume."""

    outcome: str
    turn: ConfirmationTurn | None = None
    events: list[dict[str, Any]] = field(default_factory=list)


def build_rolling_summary(
    history: Sequence[MessageView],
    *,
    existing_summary: str | None = None,
    keep_recent: int = 6,
    max_summary_chars: int = 600,
) -> tuple[str | None, list[dict[str, str]]]:
    """Keep recent turns verbatim and compress older masked turns (PRD FR-04)."""
    messages = list(history)
    if len(messages) <= keep_recent:
        return existing_summary, _history_for_model(tuple(messages))

    older = messages[:-keep_recent]
    recent = messages[-keep_recent:]
    snippets: list[str] = []
    if existing_summary:
        snippets.append(existing_summary.strip())
    for item in older:
        prefix = "U" if item.role == "user" else "A"
        compact = " ".join(item.content.split())
        if len(compact) > 100:
            compact = compact[:97] + "..."
        snippets.append(f"{prefix}: {compact}")

    combined = " | ".join(part for part in snippets if part)
    if len(combined) > max_summary_chars:
        combined = "..." + combined[-(max_summary_chars - 3) :]
    recent_model = _history_for_model(tuple(recent))
    model_history = [
        {"role": "system", "content": f"Conversation summary so far:\n{combined}"},
        *recent_model,
    ]
    return combined, model_history


def _history_for_model(history: tuple[MessageView, ...]) -> list[dict[str, str]]:
    converted: list[dict[str, str]] = []
    for message in history:
        if message.role == "user":
            converted.append({"role": "user", "content": message.content})
        elif message.role in {"assistant", "human_agent"}:
            converted.append({"role": "assistant", "content": message.content})
    return converted


def _summary(state: AgentState, reason: str, run_id: uuid.UUID) -> str:
    """Five-line masked handoff summary (PRD 6.5).

    Generated only from masked state; the raw customer text never reaches the
    escalation table.
    """
    wanted = str(state.get("user_text", ""))[:240]
    results = [item for item in state.get("tool_results") or [] if isinstance(item, dict)]
    tools = sorted({str(item.get("name")) for item in results if item.get("name")})
    orders = sorted({str(item.get("order_number")) for item in results if item.get("order_number")})
    tickets = sorted(
        {str(item.get("ticket_number")) for item in results if item.get("ticket_number")}
    )
    references = [
        *(f"order {order}" for order in orders),
        *(f"ticket {ticket}" for ticket in tickets),
    ]
    return (
        f"Wanted: {wanted}\n"
        f"Agent: classified as {state.get('intent') or 'unknown'}; "
        f"tools used: {', '.join(tools) if tools else 'none'}\n"
        f"Unresolved: {reason.replace('_', ' ')} (run {run_id})\n"
        f"Orders/tickets: {', '.join(references) if references else 'none'}\n"
        f"Reason: {reason}"
    )


def _run_outcome(
    final_state: AgentState,
    run_id: uuid.UUID,
    *,
    ttft_ms: int | None,
    latency_ms: int,
    conversation_summary: str | None = None,
) -> RunOutcome:
    reason = final_state.get("escalation_reason")
    refused = bool(final_state.get("refused"))
    if refused:
        status = "blocked"
    elif reason:
        status = "escalated"
    else:
        status = "completed"
    confidence_value = final_state.get("confidence")
    confidence = float(confidence_value) if confidence_value is not None else None
    escalation = (
        EscalationRequest(
            reason_code=reason if reason in VALID_REASONS else "low_confidence",
            summary=_summary(final_state, reason or "low_confidence", run_id),
        )
        if reason and not refused
        else None
    )
    return RunOutcome(
        status=status,
        intent=final_state.get("intent") or None,
        confidence=confidence,
        sentiment=final_state.get("sentiment") or None,
        escalated=escalation is not None,
        prompt_tokens=int(final_state.get("prompt_tokens", 0)),
        completion_tokens=int(final_state.get("completion_tokens", 0)),
        cost_usd_shadow=Decimal(str(final_state.get("cost_usd_shadow", "0"))),
        ttft_ms=ttft_ms,
        latency_ms=latency_ms,
        tier_models=dict(final_state.get("tier_models") or {}),
        assistant_text=str(final_state.get("draft", "")),
        citations=tuple(
            dict(item) for item in final_state.get("citations") or [] if isinstance(item, dict)
        ),
        escalation=escalation,
        conversation_summary=conversation_summary,
    )


class ChatService:
    def __init__(
        self,
        settings: Settings,
        graph: CompiledStateGraph[AgentState, None, AgentState, AgentState],
        store: ChatStore,
        confirmations: ConfirmationsStore,
        tracer: Tracer | None = None,
        daily_budget: DailyBudgetStore | None = None,
    ) -> None:
        self._settings = settings
        self._graph = graph
        self._store = store
        self._confirmations = confirmations
        self._tracer = tracer or NoopTracer()
        self._daily_budget = daily_budget or NoopDailyBudgetStore()
        self._trace_ids: dict[uuid.UUID, str] = {}

    @staticmethod
    def _config(run_id: uuid.UUID) -> dict[str, Any]:
        return {"configurable": {"thread_id": str(run_id)}}

    async def start_turn(
        self,
        customer_id: uuid.UUID,
        conversation_id: uuid.UUID,
        raw_text: str,
    ) -> StartedTurn:
        sanitized = sanitize_text(
            raw_text,
            max_chars=self._settings.max_message_chars,
            use_presidio=self._settings.pii_use_presidio,
            ner_enabled=self._settings.pii_ner_enabled,
        )
        if self._settings.daily_token_budget > 0 and await self._daily_budget.is_budget_exceeded(
            self._settings.daily_token_budget
        ):
            raise DailyBudgetExceeded("daily token budget reached")
        customer = await self._store.get_customer(customer_id)
        if customer is None:
            raise ConversationNotFound("customer not found")
        config_hash = config_fingerprint(self._settings)
        try:
            started = await self._store.start_turn(
                customer_id,
                conversation_id,
                sanitized.text,
                config_hash=config_hash,
            )
        except ConversationClosedError as exc:
            raise ConversationClosed("conversation is closed") from exc
        if started is None:
            raise ConversationNotFound("conversation not found")
        self._start_trace(
            run_id=started.run_id,
            conversation_id=conversation_id,
            customer_id=customer_id,
            config_hash=config_hash,
        )

        # A new message supersedes any card still waiting for a decision.
        await self._confirmations.expire_pending(conversation_id, datetime.now(UTC))
        rolling_summary, history_messages = build_rolling_summary(
            started.history,
            existing_summary=started.conversation_summary,
        )

        state: AgentState = {
            "customer_id": str(customer_id),
            "customer_tier": customer.tier,
            "conversation_id": str(conversation_id),
            "run_id": str(started.run_id),
            "pre_sanitized": True,
            "user_text": sanitized.text,
            "pii_masked": sanitized.pii_masked,
            "pii_degraded": sanitized.degraded,
            "injection_flags": list(sanitized.injection_flags),
            "injection_score": sanitized.injection_score,
            "injection_risk": sanitized.injection_risk,
            "injection_degraded": sanitized.injection_degraded,
            "history": history_messages,
            "intent": "",
            "confidence": 0.0,
            "sentiment": "",
            "previous_sentiments": list(started.recent_sentiments),
            "messages": [],
            "tool_iterations": 0,
            "tool_results": [],
            "tool_failures": 0,
            "tool_loop": False,
            "chunks": [],
            "retrieval": {},
            "draft": "",
            "draft_pii_leak": False,
            "citations": [],
            "rewrite_count": 0,
            "rewrite_feedback": [],
            "original_output_verify": {},
            "pending_write": None,
            "confirmation": None,
            "escalation_reason": None,
            "escalation_message": None,
            "refused": False,
            "turn_started_at": time.monotonic(),
            "tier_models": {},
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd_shadow": "0",
            "verify": {},
            "budget": {
                "remaining_tokens": self._settings.turn_token_budget,
                "remaining_s": self._settings.turn_time_budget_s,
            },
        }
        return StartedTurn(
            customer_id=customer_id,
            customer_tier=customer.tier,
            conversation_id=conversation_id,
            run_id=started.run_id,
            started_at=started.started_at,
            state=state,
            conversation_summary=rolling_summary,
        )

    async def stream_turn(self, turn: StartedTurn) -> AsyncIterator[dict[str, str]]:
        started = time.perf_counter()
        ttft_ms: int | None = None
        final_state = cast(AgentState, dict(turn.state))
        awaiting_confirmation = False
        yield as_sse({"event": "run_started", "data": {"run_id": str(turn.run_id)}})

        try:
            async for mode, chunk in cast(Any, self._graph).astream(
                turn.state,
                config=self._config(turn.run_id),
                stream_mode=["custom", "values"],
            ):
                if mode == "custom":
                    event = cast(dict[str, Any], chunk)
                    if event.get("event") == "confirm_required":
                        awaiting_confirmation = True
                    if event.get("event") == "token" and ttft_ms is None:
                        ttft_ms = int((time.perf_counter() - started) * 1000)
                    yield as_sse(event)
                elif mode == "values":
                    final_state = cast(AgentState, chunk)
        except Exception:
            log.exception("turn_stream_failed", run_id=str(turn.run_id))
            latency_ms = int((time.perf_counter() - started) * 1000)
            await self._safe_fail(turn.run_id, latency_ms)
            yield as_sse({"event": "error", "data": {"code": "internal_error", "retryable": True}})
            return

        latency_ms = int((time.perf_counter() - started) * 1000)
        if awaiting_confirmation:
            pre_tokens = int(final_state.get("prompt_tokens", 0)) + int(
                final_state.get("completion_tokens", 0)
            )
            if pre_tokens > 0:
                await self._daily_budget.record_tokens(pre_tokens)
            # Close the pre-interrupt trace segment so unconfirmed runs never leak in memory;
            # stream_confirmation restarts a deterministic trace keyed by the same run_id.
            self._finish_trace(
                turn.run_id,
                status="awaiting_confirmation",
                escalated=False,
                metadata={"status": "awaiting_confirmation", "latency_ms": latency_ms},
            )
            self._trace_ids.pop(turn.run_id, None)
            yield as_sse(
                {
                    "event": "done",
                    "data": {"run_id": str(turn.run_id), "latency_ms": latency_ms},
                }
            )
            return

        outcome = _run_outcome(
            final_state,
            turn.run_id,
            ttft_ms=ttft_ms,
            latency_ms=latency_ms,
            conversation_summary=turn.conversation_summary,
        )
        outcome = self._complete_trace(turn.run_id, outcome)
        total_tokens = outcome.prompt_tokens + outcome.completion_tokens
        if total_tokens > 0:
            await self._daily_budget.record_tokens(total_tokens)
        try:
            escalation_view = await self._store.finish_run(
                turn.run_id, turn.conversation_id, outcome
            )
        except Exception:
            log.exception("turn_finish_failed", run_id=str(turn.run_id))
            await self._safe_fail(turn.run_id, latency_ms)
            yield as_sse(
                {"event": "error", "data": {"code": "persistence_error", "retryable": True}}
            )
            return
        self._trace_ids.pop(turn.run_id, None)

        if escalation_view is not None:
            yield as_sse(
                {
                    "event": "handoff",
                    "data": {
                        "escalation_id": str(escalation_view.id),
                        "created_at": escalation_view.created_at.isoformat(),
                        "message": str(final_state.get("escalation_message") or "")
                        or ESCALATION_MESSAGES.get(
                            escalation_view.reason_code,
                            ESCALATION_MESSAGES["low_confidence"],
                        ),
                    },
                }
            )
        yield as_sse(
            {
                "event": "done",
                "data": {"run_id": str(turn.run_id), "latency_ms": latency_ms},
            }
        )

    async def prepare_confirmation(
        self,
        *,
        customer_id: uuid.UUID,
        conversation_id: uuid.UUID,
        confirmation_id: uuid.UUID,
        decision: str,
        idempotency_key: uuid.UUID,
    ) -> PreparedConfirmation:
        scoped_key = f"confirm:{customer_id}:{idempotency_key}"
        request_hash = hashlib.sha256(
            f"{conversation_id}:{confirmation_id}:{decision}".encode()
        ).hexdigest()
        result = await self._confirmations.decide(
            customer_id=customer_id,
            conversation_id=conversation_id,
            confirmation_id=confirmation_id,
            decision=decision,
            idempotency_key=scoped_key,
            request_hash=request_hash,
            now=datetime.now(UTC),
        )
        if result.outcome == "ok" and result.confirmation is not None:
            confirmation = result.confirmation
            return PreparedConfirmation(
                outcome="ok",
                turn=ConfirmationTurn(
                    customer_id=customer_id,
                    conversation_id=conversation_id,
                    run_id=confirmation.run_id,
                    confirmation_id=confirmation.id,
                    decision=decision,
                    idempotency_key=scoped_key,
                ),
            )
        return PreparedConfirmation(outcome=result.outcome, events=list(result.events))

    async def stream_confirmation(self, turn: ConfirmationTurn) -> AsyncIterator[dict[str, str]]:
        started = time.perf_counter()
        ttft_ms: int | None = None
        final_state: AgentState | None = None
        raw_events: list[dict[str, Any]] = []
        self._start_trace(
            run_id=turn.run_id,
            conversation_id=turn.conversation_id,
            customer_id=turn.customer_id,
            config_hash=config_fingerprint(self._settings),
        )
        try:
            async for mode, chunk in cast(Any, self._graph).astream(
                Command(resume={"decision": turn.decision}),
                config=self._config(turn.run_id),
                stream_mode=["custom", "values"],
            ):
                if mode == "custom":
                    event = cast(dict[str, Any], chunk)
                    if event.get("event") == "token" and ttft_ms is None:
                        ttft_ms = int((time.perf_counter() - started) * 1000)
                    raw_events.append(event)
                    yield as_sse(event)
                elif mode == "values":
                    final_state = cast(AgentState, chunk)
        except asyncio.CancelledError:
            latency_ms = int((time.perf_counter() - started) * 1000)
            await self._safe_fail(turn.run_id, latency_ms)
            raw_events.append(
                {"event": "error", "data": {"code": "stream_cancelled", "retryable": True}}
            )
            await self._finish_confirmation(
                turn,
                status="failed",
                reason="stream_cancelled",
                consumed=False,
                events=raw_events,
            )
            await self._confirmations.store_events(
                turn.idempotency_key, raw_events, datetime.now(UTC)
            )
            raise
        except Exception:
            log.exception("confirmation_stream_failed", run_id=str(turn.run_id))
            latency_ms = int((time.perf_counter() - started) * 1000)
            await self._safe_fail(turn.run_id, latency_ms)
            raw_events.append(
                {"event": "error", "data": {"code": "internal_error", "retryable": True}}
            )
            await self._finish_confirmation(
                turn,
                status="failed",
                reason="internal_error",
                consumed=False,
                events=raw_events,
            )
            await self._confirmations.store_events(
                turn.idempotency_key, raw_events, datetime.now(UTC)
            )
            yield as_sse(raw_events[-1])
            return

        latency_ms = int((time.perf_counter() - started) * 1000)
        if final_state is None:
            final_state = AgentState()
        outcome = _run_outcome(
            final_state,
            turn.run_id,
            ttft_ms=ttft_ms,
            latency_ms=latency_ms,
        )
        outcome = self._complete_trace(turn.run_id, outcome)
        total_tokens = outcome.prompt_tokens + outcome.completion_tokens
        if total_tokens > 0:
            await self._daily_budget.record_tokens(total_tokens)
        escalation_view = None
        try:
            escalation_view = await self._store.finish_run(
                turn.run_id, turn.conversation_id, outcome
            )
        except Exception:
            log.exception("turn_finish_failed", run_id=str(turn.run_id))
            await self._safe_fail(turn.run_id, latency_ms)
            raw_events.append(
                {"event": "error", "data": {"code": "persistence_error", "retryable": True}}
            )
            await self._finish_confirmation(
                turn,
                status="failed",
                reason="persistence_error",
                consumed=False,
                events=raw_events,
            )
            await self._confirmations.store_events(
                turn.idempotency_key, raw_events, datetime.now(UTC)
            )
            yield as_sse(raw_events[-1])
            return

        self._trace_ids.pop(turn.run_id, None)
        await self._finish_confirmation(
            turn,
            status=outcome.status,
            reason=outcome.escalation.reason_code if outcome.escalation else None,
            consumed=turn.decision == "approve",
            events=raw_events,
        )

        if escalation_view is not None:
            event = {
                "event": "handoff",
                "data": {
                    "escalation_id": str(escalation_view.id),
                    "created_at": escalation_view.created_at.isoformat(),
                    "message": str(final_state.get("escalation_message") or "")
                    or ESCALATION_MESSAGES.get(
                        escalation_view.reason_code,
                        ESCALATION_MESSAGES["low_confidence"],
                    ),
                },
            }
            raw_events.append(event)
            yield as_sse(event)
        done = {
            "event": "done",
            "data": {"run_id": str(turn.run_id), "latency_ms": latency_ms},
        }
        raw_events.append(done)
        yield as_sse(done)
        # Store after emitting done so an immediate replay sees a complete response.
        await self._confirmations.store_events(turn.idempotency_key, raw_events, datetime.now(UTC))

    async def _finish_confirmation(
        self,
        turn: ConfirmationTurn,
        *,
        status: str,
        reason: str | None,
        consumed: bool,
        events: list[dict[str, Any]],
    ) -> None:
        try:
            await self._confirmations.complete(
                turn.confirmation_id,
                result={
                    "decision": turn.decision,
                    "status": status,
                    "reason": reason,
                    "run_id": str(turn.run_id),
                },
                consumed=consumed,
                now=datetime.now(UTC),
            )
        except Exception:
            log.exception("confirmation_complete_failed", confirmation_id=str(turn.confirmation_id))

    def _start_trace(
        self,
        *,
        run_id: uuid.UUID,
        conversation_id: uuid.UUID,
        customer_id: uuid.UUID,
        config_hash: str,
    ) -> None:
        context = TraceContext(
            run_id=run_id,
            conversation_id=conversation_id,
            customer_id=customer_id,
            config_hash=config_hash,
            prompt_version=PROMPT_VERSION,
            metadata={"env": self._settings.env},
        )
        try:
            trace_id = self._tracer.start_trace(context)
        except Exception:
            log.warning("trace_start_failed", run_id=str(run_id))
            return
        if trace_id:
            self._trace_ids[run_id] = trace_id

    def _finish_trace(
        self,
        run_id: uuid.UUID,
        *,
        status: str,
        escalated: bool,
        metadata: dict[str, Any] | None = None,
        output: Any = None,
    ) -> str | None:
        try:
            trace_id = self._tracer.finish_trace(
                run_id,
                status=status,
                escalated=escalated,
                metadata=metadata,
                output=output,
            )
        except Exception:
            log.warning("trace_finish_failed", run_id=str(run_id))
            return self._trace_ids.get(run_id)
        if trace_id:
            self._trace_ids[run_id] = trace_id
        return self._trace_ids.get(run_id)

    def _complete_trace(self, run_id: uuid.UUID, outcome: RunOutcome) -> RunOutcome:
        metadata: dict[str, Any] = {
            "status": outcome.status,
            "intent": outcome.intent,
            "confidence": outcome.confidence,
            "escalated": outcome.escalated,
            "latency_ms": outcome.latency_ms,
            "ttft_ms": outcome.ttft_ms,
            "prompt_tokens": outcome.prompt_tokens,
            "completion_tokens": outcome.completion_tokens,
            "cost_usd_shadow": str(outcome.cost_usd_shadow),
        }
        output = {
            "status": outcome.status,
            "intent": outcome.intent,
            "confidence": outcome.confidence,
            "escalated": outcome.escalated,
        }
        trace_id = self._finish_trace(
            run_id,
            status=outcome.status,
            escalated=outcome.escalated,
            metadata=metadata,
            output=output,
        )
        return replace(outcome, langfuse_trace_id=trace_id)

    async def _safe_fail(self, run_id: uuid.UUID, latency_ms: int) -> None:
        trace_id = self._finish_trace(
            run_id,
            status="failed",
            escalated=False,
            metadata={"status": "failed", "latency_ms": latency_ms},
        )
        try:
            await self._store.fail_run(
                run_id,
                error_code="internal_error",
                latency_ms=latency_ms,
                langfuse_trace_id=trace_id,
            )
        except Exception:
            log.exception("turn_fail_record_failed", run_id=str(run_id))
        finally:
            self._trace_ids.pop(run_id, None)
