"""Chat orchestration: persist a turn, stream graph events, persist the outcome.

The service owns transaction boundaries around a run but not inside graph nodes. Node
steps and tool calls are written immediately by the observer; the final state is written
once the stream finishes, so a completed answer always has a completed run row.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, cast

from langgraph.graph.state import CompiledStateGraph

from supportpilot.app.agent.events import as_sse
from supportpilot.app.agent.nodes import ESCALATION_MESSAGES
from supportpilot.app.agent.prompts import config_fingerprint
from supportpilot.app.agent.state import AgentState
from supportpilot.app.security.sanitize import sanitize_text
from supportpilot.config import Settings
from supportpilot.domain.chat import (
    ConversationClosedError,
    EscalationRequest,
    MessageView,
    RunOutcome,
)
from supportpilot.logging import get_logger
from supportpilot.ports.chat import ChatStore

log = get_logger(__name__)

VALID_REASONS = frozenset(ESCALATION_MESSAGES)


class ConversationNotFound(Exception):
    """A conversation id is unknown or belongs to another customer."""


class ConversationClosed(Exception):
    """The conversation no longer accepts messages."""


@dataclass(frozen=True)
class StartedTurn:
    customer_id: uuid.UUID
    customer_tier: str
    conversation_id: uuid.UUID
    run_id: uuid.UUID
    started_at: Any
    state: AgentState


def _history_for_model(history: tuple[MessageView, ...]) -> list[dict[str, str]]:
    converted: list[dict[str, str]] = []
    for message in history:
        if message.role == "user":
            converted.append({"role": "user", "content": message.content})
        elif message.role in {"assistant", "human_agent"}:
            converted.append({"role": "assistant", "content": message.content})
    return converted


def _summary(state: AgentState, reason: str, run_id: uuid.UUID) -> str:
    wanted = str(state.get("user_text", ""))[:240]
    tools = sorted(
        {str(item.get("name")) for item in state.get("tool_results") or [] if item.get("name")}
    )
    orders = sorted(
        {
            str(item.get("order_number"))
            for item in state.get("tool_results") or []
            if item.get("order_number")
        }
    )
    return (
        f"Wanted: {wanted}\n"
        f"Agent: classified as {state.get('intent') or 'unknown'}; "
        f"tools used: {', '.join(tools) if tools else 'none'}\n"
        f"Unresolved: {reason.replace('_', ' ')}\n"
        f"Orders: {', '.join(orders) if orders else 'none'}\n"
        f"Run: {run_id}"
    )


class ChatService:
    def __init__(
        self,
        settings: Settings,
        graph: CompiledStateGraph[AgentState, None, AgentState, AgentState],
        store: ChatStore,
    ) -> None:
        self._settings = settings
        self._graph = graph
        self._store = store

    async def start_turn(
        self,
        customer_id: uuid.UUID,
        conversation_id: uuid.UUID,
        raw_text: str,
    ) -> StartedTurn:
        sanitized = sanitize_text(raw_text, max_chars=self._settings.max_message_chars)
        customer = await self._store.get_customer(customer_id)
        if customer is None:
            raise ConversationNotFound("customer not found")
        try:
            started = await self._store.start_turn(
                customer_id,
                conversation_id,
                sanitized.text,
                config_hash=config_fingerprint(self._settings),
            )
        except ConversationClosedError as exc:
            raise ConversationClosed("conversation is closed") from exc
        if started is None:
            raise ConversationNotFound("conversation not found")

        state: AgentState = {
            "customer_id": str(customer_id),
            "customer_tier": customer.tier,
            "conversation_id": str(conversation_id),
            "run_id": str(started.run_id),
            "user_text_raw": raw_text,
            "user_text": sanitized.text,
            "pii_masked": sanitized.pii_masked,
            "injection_flags": list(sanitized.injection_flags),
            "history": _history_for_model(started.history),
            "intent": "",
            "confidence": 0.0,
            "sentiment": "",
            "messages": [],
            "tool_iterations": 0,
            "tool_results": [],
            "tool_failures": 0,
            "tool_loop": False,
            "draft": "",
            "citations": [],
            "escalation_reason": None,
            "refused": False,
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
        )

    async def stream_turn(self, turn: StartedTurn) -> AsyncIterator[dict[str, str]]:
        started = time.perf_counter()
        ttft_ms: int | None = None
        final_state = cast(AgentState, dict(turn.state))
        yield as_sse({"event": "run_started", "data": {"run_id": str(turn.run_id)}})

        try:
            async for mode, chunk in self._graph.astream(
                turn.state, stream_mode=["custom", "values"]
            ):
                if mode == "custom":
                    event = cast(dict[str, Any], chunk)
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
                summary=_summary(final_state, reason or "low_confidence", turn.run_id),
            )
            if reason and not refused
            else None
        )
        outcome = RunOutcome(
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
            escalation=escalation,
        )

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

        if escalation_view is not None:
            yield as_sse(
                {
                    "event": "handoff",
                    "data": {
                        "escalation_id": str(escalation_view.id),
                        "message": ESCALATION_MESSAGES.get(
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

    async def _safe_fail(self, run_id: uuid.UUID, latency_ms: int) -> None:
        try:
            await self._store.fail_run(run_id, error_code="internal_error", latency_ms=latency_ms)
        except Exception:
            log.exception("turn_fail_record_failed", run_id=str(run_id))
