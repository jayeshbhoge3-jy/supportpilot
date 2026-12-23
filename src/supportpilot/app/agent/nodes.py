"""Graph nodes: sanitize, classify, tool_agent, respond, escalate, refuse (PRD 5.1).

Every node returns a partial state update. All failures are converted into a state
field so the graph can still end with exactly one terminal event; raw provider errors
never reach the API layer.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from decimal import Decimal, InvalidOperation
from typing import Any, cast

from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from supportpilot.app.agent.confidence import combine, evidence_confidence
from supportpilot.app.agent.deps import GraphDeps
from supportpilot.app.agent.events import (
    chunk_text,
    citation_event,
    confirm_required_event,
    token_event,
    tool_end_event,
    tool_start_event,
)
from supportpilot.app.agent.prompts import (
    AGENT_PROMPT,
    CLASSIFY_PROMPT,
    PROMPT_VERSION,
    RESPOND_PROMPT,
    load_prompt,
)
from supportpilot.app.agent.state import AgentState
from supportpilot.app.retrieval.citations import validate_citations
from supportpilot.app.security.output_guard import extract_amounts, output_rule_violation
from supportpilot.app.security.payload import bounded_masked_payload
from supportpilot.app.security.sanitize import SanitizeError, sanitize_text
from supportpilot.app.tools.base import ToolConfirmation, ToolResult
from supportpilot.domain.intents import Intent, Sentiment
from supportpilot.domain.llm import (
    LLMError,
    LLMResult,
    Msg,
    ProviderChainExhausted,
    Role,
    RunContext,
    Tier,
    ToolCallRequest,
)
from supportpilot.domain.retrieval import RetrievedChunk, evidence_block
from supportpilot.domain.tracing import GenerationUsage
from supportpilot.logging import get_logger
from supportpilot.ports.cache import CachedFaqAnswer
from supportpilot.ports.tracing import NoopGeneration, NoopSpan, TraceGeneration, TraceSpan

log = get_logger(__name__)

Node = Callable[[AgentState], Awaitable[dict[str, Any]]]

ESCALATION_MESSAGES = {
    "explicit_request": ("I'm connecting you with a teammate. They will see this conversation."),
    "low_confidence": ("I'm not certain about this one, so I'm passing it to a teammate."),
    "tool_failure": "I couldn't complete that. A teammate will take it from here.",
    "negative_sentiment": "I'm sorry about the trouble. Let me bring in a teammate.",
    "refund_over_limit": ("This amount needs a teammate to approve. I have sent them the details."),
    "guardrail": "I can't help with that request here.",
    "budget_exceeded": "I'm having trouble right now. A teammate will follow up.",
    "provider_outage": "I'm having trouble right now. A teammate will follow up.",
}

NOT_FOUND_MESSAGE = (
    "I couldn't find a policy that answers that. I can connect you with a teammate if you'd like."
)


class Classification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Intent
    confidence: float = Field(ge=0.0, le=1.0)
    sentiment: Sentiment


def parse_classification(text: str) -> Classification:
    candidate = text.strip()
    if candidate.startswith("```"):
        lines = [line for line in candidate.splitlines() if not line.strip().startswith("```")]
        candidate = "\n".join(lines).strip()
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("classifier returned no JSON object")
    try:
        payload = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError("classifier returned invalid JSON") from exc
    try:
        return Classification.model_validate(payload)
    except ValidationError as exc:
        raise ValueError("classifier JSON failed schema validation") from exc


def _run_context(state: AgentState) -> RunContext:
    return RunContext(
        run_id=uuid.UUID(state["run_id"]),
        conversation_id=uuid.UUID(state["conversation_id"]),
        customer_id=uuid.UUID(state["customer_id"]),
    )


def _history(state: AgentState) -> list[Msg]:
    messages: list[Msg] = []
    for item in state.get("history", [])[-8:]:
        role = item.get("role", "user")
        if role not in {"user", "assistant"}:
            role = "assistant"
        messages.append(Msg(role=cast(Role, role), content=item.get("content", "")))
    return messages


def _initial_messages(state: AgentState, system_prompt: str) -> list[Msg]:
    return [
        Msg(role="system", content=system_prompt),
        *_history(state),
        Msg(role="user", content=state.get("user_text", "")),
    ]


def _tool_call_to_dict(call: ToolCallRequest) -> dict[str, Any]:
    return {
        "id": call.id,
        "name": call.name,
        "arguments": call.arguments,
        "raw_arguments": call.raw_arguments,
    }


def _message_to_dict(message: Msg) -> dict[str, Any]:
    payload: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.name is not None:
        payload["name"] = message.name
    if message.tool_call_id is not None:
        payload["tool_call_id"] = message.tool_call_id
    if message.tool_calls:
        payload["tool_calls"] = [_tool_call_to_dict(call) for call in message.tool_calls]
    return payload


def _message_from_dict(payload: dict[str, Any]) -> Msg:
    role = str(payload.get("role", "user"))
    if role not in {"system", "user", "assistant", "tool"}:
        role = "user"
    calls = tuple(
        ToolCallRequest(
            id=str(call.get("id", "")),
            name=str(call.get("name", "")),
            arguments=dict(call.get("arguments") or {}),
            raw_arguments=str(call.get("raw_arguments") or "{}"),
        )
        for call in payload.get("tool_calls") or []
    )
    return Msg(
        role=cast(Role, role),
        content=str(payload.get("content", "")),
        name=payload.get("name"),
        tool_call_id=payload.get("tool_call_id"),
        tool_calls=calls,
    )


def _messages_from_state(state: AgentState) -> list[Msg]:
    return [_message_from_dict(item) for item in state.get("messages") or []]


def _messages_to_state(messages: list[Msg]) -> list[dict[str, Any]]:
    return [_message_to_dict(message) for message in messages]


def _accounting(state: AgentState, result: LLMResult) -> dict[str, Any]:
    tier_models = dict(state.get("tier_models") or {})
    tier_models[result.provider] = result.model
    cost = Decimal(state.get("cost_usd_shadow", "0")) + result.cost_usd_shadow
    return {
        "prompt_tokens": int(state.get("prompt_tokens", 0)) + result.usage.prompt_tokens,
        "completion_tokens": int(state.get("completion_tokens", 0))
        + result.usage.completion_tokens,
        "cost_usd_shadow": f"{cost:.6f}",
        "tier_models": tier_models,
    }


def _budget_reason(state: AgentState, deps: GraphDeps) -> str | None:
    """Counters are checked at node boundaries; the graph never loops unbounded."""
    if int(state.get("tool_iterations", 0)) >= deps.settings.max_tool_iterations:
        return "budget_exceeded"
    tokens = int(state.get("prompt_tokens", 0)) + int(state.get("completion_tokens", 0))
    if tokens >= deps.settings.turn_token_budget:
        return "budget_exceeded"
    started = state.get("turn_started_at")
    if (
        isinstance(started, (int, float))
        and time.monotonic() - started > deps.settings.turn_time_budget_s
    ):
        return "budget_exceeded"
    return None


# ---------------------------------------------------------------------------
# sanitize
# ---------------------------------------------------------------------------
async def _sanitize(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    if state.get("pre_sanitized"):
        # The service already ran sanitize_text before building the initial state,
        # so raw user text never enters the checkpointed graph state (PRD 10.9).
        return {
            "user_text": str(state.get("user_text", "")),
            "pii_masked": int(state.get("pii_masked", 0)),
            "pii_degraded": bool(state.get("pii_degraded", False)),
            "injection_flags": list(state.get("injection_flags") or []),
            "injection_score": float(state.get("injection_score", 0.0)),
            "injection_risk": str(state.get("injection_risk") or "none"),
            "injection_degraded": bool(state.get("injection_degraded", False)),
            "refused": False,
        }
    try:
        result = sanitize_text(
            state.get("user_text_raw", ""),
            max_chars=deps.settings.max_message_chars,
            use_presidio=deps.settings.pii_use_presidio,
            ner_enabled=deps.settings.pii_ner_enabled,
        )
    except SanitizeError:
        log.info("sanitize_refused", run_id=state.get("run_id"))
        return {"refused": True, "injection_flags": ["empty_after_masking"]}
    if result.degraded:
        log.info("pii_masking_degraded", run_id=state.get("run_id"))
    return {
        "user_text": result.text,
        "pii_masked": result.pii_masked,
        "pii_degraded": result.degraded,
        "injection_flags": list(result.injection_flags),
        "injection_score": result.injection_score,
        "injection_risk": result.injection_risk,
        "injection_degraded": result.injection_degraded,
        "refused": False,
    }


# ---------------------------------------------------------------------------
# classify
# ---------------------------------------------------------------------------
def _trace_generation(
    state: AgentState,
    deps: GraphDeps,
    name: str,
    *,
    prompt: str,
    tier: Tier,
) -> TraceGeneration:
    try:
        return deps.tracer.generation(
            uuid.UUID(state["run_id"]),
            name,
            metadata={
                "prompt": prompt,
                "prompt_version": PROMPT_VERSION,
                "tier": tier.value,
            },
        )
    except Exception:
        log.warning("trace_generation_start_failed", run_id=state.get("run_id"), name=name)
        return NoopGeneration()


def _finish_generation(
    generation: TraceGeneration,
    result: LLMResult,
    latency_ms: int,
    *,
    level: str = "DEFAULT",
    extra: dict[str, Any] | None = None,
) -> None:
    metadata: dict[str, Any] = {
        "provider": result.provider,
        "model": result.model,
        "latency_ms": latency_ms,
        "attempts": result.attempts,
    }
    if extra:
        metadata.update(extra)
    try:
        generation.update(
            output=result.content,
            usage=GenerationUsage(
                prompt_tokens=result.usage.prompt_tokens,
                completion_tokens=result.usage.completion_tokens,
                cost_usd_shadow=result.cost_usd_shadow,
                provider=result.provider,
                model=result.model,
                latency_ms=latency_ms,
            ),
            metadata=metadata,
            level=level,
        )
        generation.end()
    except Exception:
        log.warning("trace_generation_finish_failed")


def _fail_generation(
    generation: TraceGeneration,
    exc: Exception,
    latency_ms: int,
) -> None:
    try:
        generation.update(
            metadata={
                "error": type(exc).__name__,
                "latency_ms": latency_ms,
            },
            level="ERROR",
        )
        generation.end()
    except Exception:
        log.warning("trace_generation_finish_failed")


def _finish_stream_generation(
    generation: TraceGeneration,
    text: str,
    latency_ms: int,
    *,
    failed: bool,
) -> None:
    try:
        generation.update(
            output=text,
            metadata={
                "streaming": True,
                "latency_ms": latency_ms,
                "error": "LLMError" if failed else None,
            },
            level="ERROR" if failed else "DEFAULT",
        )
        generation.end()
    except Exception:
        log.warning("trace_generation_finish_failed")


def _trace_span(
    state: AgentState,
    deps: GraphDeps,
    name: str,
) -> TraceSpan:
    try:
        return deps.tracer.span(
            uuid.UUID(state["run_id"]),
            f"node.{name}",
            metadata={"node": name},
        )
    except Exception:
        log.warning("trace_span_start_failed", run_id=state.get("run_id"), node=name)
        return NoopSpan()


def _finish_trace_span(
    span: TraceSpan,
    name: str,
    duration_ms: int,
    *,
    payload: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    metadata: dict[str, Any] = {"node": name, "duration_ms": duration_ms}
    if error is not None:
        metadata["error"] = error
    try:
        span.update(
            output=payload if payload is not None else None,
            metadata=metadata,
            level="ERROR" if error is not None else None,
        )
        span.end()
    except Exception:
        log.warning("trace_span_finish_failed", node=name)


async def _classify(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    all_flags = state.get("injection_flags") or []
    flags = [flag for flag in all_flags if flag != "truncated"]
    risk = str(state.get("injection_risk") or ("high" if flags else "none"))
    if risk == "high":
        # Do not send an obviously hostile turn to the model, even for routing.
        return {
            "intent": Intent.UNSAFE.value,
            "confidence": 0.0,
            "sentiment": Sentiment.NEUTRAL.value,
            "escalation_reason": "guardrail",
        }
    if (budget := _budget_reason(state, deps)) is not None:
        return {"escalation_reason": budget}
    system = (
        f"{load_prompt(CLASSIFY_PROMPT)}\n\n"
        f"Injection flags: {', '.join(flags) if flags else 'none'}"
    )
    messages = _initial_messages(state, system)
    classification: Classification | None = None
    update: dict[str, Any] = {}
    failure: Exception | None = None

    for _attempt in range(2):
        generation = _trace_generation(
            state, deps, "llm.classify", prompt=CLASSIFY_PROMPT, tier=Tier.ROUTER
        )
        llm_started = time.perf_counter()
        result: LLMResult | None = None
        try:
            result = await deps.llm.chat(Tier.ROUTER, messages, run=_run_context(state))
            llm_latency = int((time.perf_counter() - llm_started) * 1000)
            update = _accounting(state, result)
            classification = parse_classification(result.content)
        except (LLMError, ValueError) as exc:
            failure = exc
            llm_latency = int((time.perf_counter() - llm_started) * 1000)
            if result is not None:
                _finish_generation(
                    generation,
                    result,
                    llm_latency,
                    level="ERROR",
                    extra={"error": type(exc).__name__},
                )
            else:
                _fail_generation(generation, exc, llm_latency)
            log.info("classify_retry", run_id=state.get("run_id"), error=type(exc).__name__)
        else:
            _finish_generation(generation, result, llm_latency)
            break

    if classification is None:
        failure_reason = (
            "provider_outage" if isinstance(failure, ProviderChainExhausted) else "low_confidence"
        )
        return {
            **update,
            "intent": Intent.OUT_OF_SCOPE.value,
            "confidence": 0.0,
            "sentiment": Sentiment.NEUTRAL.value,
            "escalation_reason": failure_reason,
        }

    intent = classification.intent
    reason: str | None = None
    previous_sentiments = [str(value) for value in state.get("previous_sentiments") or [] if value]
    very_negative_streak = (
        classification.sentiment is Sentiment.VERY_NEGATIVE
        and previous_sentiments[-1:] == [Sentiment.VERY_NEGATIVE.value]
    )
    if intent is Intent.UNSAFE:
        reason = "guardrail"
    elif intent is Intent.HUMAN_REQUEST:
        reason = "explicit_request"
    elif very_negative_streak:
        # PRD 6.5: two consecutive very-negative turns, evaluated before confidence.
        reason = "negative_sentiment"
    elif classification.confidence < (
        deps.settings.t_classify
        + (deps.settings.guardrail_medium_margin if risk == "medium" else 0.0)
    ):
        # L3 medium-score tag: stricter downstream confidence threshold.
        reason = "low_confidence"

    return {
        **update,
        "intent": intent.value,
        "confidence": classification.confidence,
        "sentiment": classification.sentiment.value,
        "escalation_reason": reason,
    }


# ---------------------------------------------------------------------------
# tool agent
# ---------------------------------------------------------------------------
async def _call_tool(
    deps: GraphDeps,
    state: AgentState,
    call: ToolCallRequest,
    *,
    confirmation: ToolConfirmation | None = None,
) -> ToolResult:
    raw_args = call.raw_arguments or json.dumps(call.arguments)
    try:
        async with deps.tool_context_factory(
            uuid.UUID(state["customer_id"]),
            uuid.UUID(state["conversation_id"]),
            uuid.UUID(state["run_id"]),
            confirmation=confirmation,
        ) as ctx:
            return await deps.tools.call(call.name, raw_args, ctx)
    except Exception:
        log.exception("tool_context_failed", run_id=state.get("run_id"), tool=call.name)
        return ToolResult.error("tool_error")


def _pending_write(call: ToolCallRequest, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": call.name,
        "call_id": call.id,
        "arguments": args,
        "raw_arguments": json.dumps(args, separators=(",", ":"), default=str),
    }


async def _tool_agent(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    if (budget := _budget_reason(state, deps)) is not None:
        return {"escalation_reason": budget, "tool_loop": False}

    messages = _messages_from_state(state)
    if not messages:
        messages = _initial_messages(state, load_prompt(AGENT_PROMPT))

    generation = _trace_generation(
        state, deps, "llm.tool_agent", prompt=AGENT_PROMPT, tier=Tier.AGENT
    )
    llm_started = time.perf_counter()
    try:
        result = await deps.llm.chat(
            Tier.AGENT,
            messages,
            tools=deps.tools.schemas({"read", "write"}),
            run=_run_context(state),
        )
    except ProviderChainExhausted as exc:
        _fail_generation(generation, exc, int((time.perf_counter() - llm_started) * 1000))
        return {"escalation_reason": "provider_outage", "tool_loop": False}
    except LLMError as exc:
        _fail_generation(generation, exc, int((time.perf_counter() - llm_started) * 1000))
        return {"escalation_reason": "tool_failure", "tool_loop": False}
    _finish_generation(generation, result, int((time.perf_counter() - llm_started) * 1000))

    update = _accounting(state, result)
    if not result.tool_calls:
        return {
            **update,
            "messages": _messages_to_state(messages),
            "tool_loop": False,
        }

    messages.append(Msg(role="assistant", content=result.content, tool_calls=result.tool_calls))
    tool_results = list(state.get("tool_results") or [])
    failures = int(state.get("tool_failures", 0))
    pending_write: dict[str, Any] | None = None

    for call in result.tool_calls:
        definition = deps.tools.definition(call.name)
        if definition is not None and definition.kind == "write":
            prepared = deps.tools.validate(
                call.name, call.raw_arguments or json.dumps(call.arguments)
            )
            if isinstance(prepared, ToolResult):
                # Invalid write arguments are a normal tool failure: let the model retry.
                tool_start_event(call.name)
                tool_result = await _call_tool(deps, state, call)
                tool_end_event(call.name, tool_result.ok)
                messages.append(
                    Msg(
                        role="tool",
                        content=tool_result.to_json(),
                        tool_call_id=call.id,
                        name=call.name,
                    )
                )
                failures += 1
                continue

            _, args = prepared
            if pending_write is None:
                pending_write = _pending_write(call, dict(args.model_dump(mode="json")))
            else:
                denied = ToolResult.deny("one_write_at_a_time")
                messages.append(
                    Msg(
                        role="tool",
                        content=denied.to_json(),
                        tool_call_id=call.id,
                        name=call.name,
                    )
                )
            continue

        tool_start_event(call.name)
        tool_result = await _call_tool(deps, state, call)
        tool_end_event(call.name, tool_result.ok)
        messages.append(
            Msg(
                role="tool",
                content=tool_result.to_json(),
                tool_call_id=call.id,
                name=call.name,
            )
        )
        tool_results.append(
            {
                "name": call.name,
                "ok": tool_result.ok,
                "outcome": tool_result.outcome,
                "reason": tool_result.reason,
                "needs_human": bool(tool_result.data.get("needs_human")),
                "order_number": call.arguments.get("order_number"),
                "ticket_number": tool_result.data.get("ticket_number")
                or call.arguments.get("ticket_number"),
            }
        )
        if tool_result.outcome == "error" or tool_result.reason in {
            "unknown_tool",
            "invalid_arguments",
        }:
            failures += 1

    next_iteration = int(state.get("tool_iterations", 0)) + 1
    base: dict[str, Any] = {
        **update,
        "messages": _messages_to_state(messages),
        "tool_results": tool_results,
        "tool_failures": failures,
        "tool_iterations": next_iteration,
        "tool_loop": False,
    }
    if pending_write is not None:
        return {**base, "pending_write": pending_write}
    # PRD 6.5: verdict.needs_human (outside window, not delivered, over human
    # limit or daily cap) escalates as refund_over_limit.
    if any(bool(item.get("needs_human")) for item in tool_results):
        return {**base, "escalation_reason": "refund_over_limit"}
    if failures >= 2:
        return {**base, "escalation_reason": "tool_failure"}
    if next_iteration >= deps.settings.max_tool_iterations:
        return {**base, "escalation_reason": "budget_exceeded"}
    return {**base, "tool_loop": True}


# ---------------------------------------------------------------------------
# confirm / execute write / decline
# ---------------------------------------------------------------------------
def _proposal_fields(pending: dict[str, Any]) -> tuple[str, str, str | None, Decimal | None]:
    args = dict(pending.get("arguments") or {})
    name = str(pending.get("name", ""))
    if name == "request_refund":
        order_number = str(args.get("order_number", "")).upper()
        amount = Decimal(str(args.get("amount", "0")))
        return "refund", f"Refund {order_number}", order_number, amount
    return "ticket", str(args.get("subject") or "Support ticket"), None, None


def _confirmation_event_data(record: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "confirmation_id": str(record.id),
        "kind": record.kind,
        "title": record.title,
        "expires_at": record.expires_at.isoformat().replace("+00:00", "Z"),
    }
    if record.order_number is not None:
        data["order_number"] = record.order_number
    if record.amount is not None:
        data["amount"] = f"{record.amount:.2f}"
    return data


async def _confirm(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    pending = state.get("pending_write") or {}
    if not pending or deps.confirmations is None:
        return {"escalation_reason": "tool_failure", "pending_write": None}

    kind, title, order_number, amount = _proposal_fields(pending)
    proposal_key = f"proposal:{state['run_id']}:{pending.get('call_id', '')}"
    record = await deps.confirmations.create(
        conversation_id=uuid.UUID(state["conversation_id"]),
        run_id=uuid.UUID(state["run_id"]),
        customer_id=uuid.UUID(state["customer_id"]),
        kind=kind,
        title=title,
        order_number=order_number,
        amount=amount,
        payload={
            "tool": pending.get("name"),
            "arguments": pending.get("arguments") or {},
            "call_id": pending.get("call_id"),
        },
        proposal_key=proposal_key,
        ttl=deps.policy.confirmation_ttl,
    )

    # On resume this node starts again. The proposal is stable, so only emit the
    # card the first time; then `interrupt` returns the value supplied by /confirm.
    if record.status == "pending":
        event = _confirmation_event_data(record)
        confirm_required_event(
            confirmation_id=event["confirmation_id"],
            kind=event["kind"],
            title=event["title"],
            expires_at=event["expires_at"],
            order_number=event.get("order_number"),
            amount=event.get("amount"),
        )
    resume_value = interrupt(_confirmation_event_data(record))
    decision = (
        "approve"
        if str((resume_value or {}).get("decision", "")).lower() == "approve"
        else "decline"
    )
    return {
        "confirmation": {
            "id": str(record.id),
            "kind": record.kind,
            "decision": decision,
            "order_number": record.order_number,
            "amount": f"{record.amount:.2f}" if record.amount is not None else None,
        },
        "pending_write": pending,
        # Human think-time must not count against the per-turn time budget.
        "turn_started_at": time.monotonic(),
    }


async def _execute_write(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    pending = state.get("pending_write") or {}
    confirmation_state = state.get("confirmation") or {}
    if not pending or confirmation_state.get("decision") != "approve":
        return {"escalation_reason": "tool_failure", "pending_write": None}

    amount_value = confirmation_state.get("amount")
    confirmation = ToolConfirmation(
        id=uuid.UUID(str(confirmation_state["id"])),
        kind=str(confirmation_state.get("kind") or ""),
        order_number=confirmation_state.get("order_number"),
        amount=Decimal(str(amount_value)) if amount_value is not None else None,
    )
    args = dict(pending.get("arguments") or {})
    call = ToolCallRequest(
        id=str(pending.get("call_id") or "call_write"),
        name=str(pending["name"]),
        arguments=args,
        raw_arguments=str(pending.get("raw_arguments") or "{}"),
    )
    tool_start_event(call.name)
    tool_result = await _call_tool(deps, state, call, confirmation=confirmation)
    tool_end_event(call.name, tool_result.ok)

    messages = _messages_from_state(state)
    messages.append(
        Msg(
            role="tool",
            content=tool_result.to_json(),
            tool_call_id=call.id,
            name=call.name,
        )
    )
    tool_results = list(state.get("tool_results") or [])
    tool_results.append(
        {
            "name": call.name,
            "ok": tool_result.ok,
            "outcome": tool_result.outcome,
            "reason": tool_result.reason,
            "order_number": tool_result.data.get("order_number") or args.get("order_number"),
            "ticket_number": tool_result.data.get("ticket_number") or args.get("ticket_number"),
        }
    )

    reason: str | None = None
    if bool(tool_result.data.get("needs_human")):
        reason = "refund_over_limit"
    elif tool_result.outcome == "error":
        reason = "tool_failure"

    return {
        "messages": _messages_to_state(messages),
        "tool_results": tool_results,
        "tool_iterations": int(state.get("tool_iterations", 0)) + 1,
        "tool_loop": False,
        "pending_write": None,
        "escalation_reason": reason,
    }


async def _decline(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    confirmation = state.get("confirmation") or {}
    if confirmation.get("kind") == "ticket":
        message = "No problem. I haven't created a ticket."
    else:
        message = "No problem. I haven't issued a refund."
    for chunk in chunk_text(message):
        token_event(chunk)
    return {"draft": message, "pending_write": None}


# ---------------------------------------------------------------------------
# retrieve / respond / verify
# ---------------------------------------------------------------------------
def _chunk_to_state(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "chunk_id": str(chunk.chunk_id),
        "document_id": str(chunk.document_id),
        "title": chunk.title,
        "heading_path": chunk.heading_path,
        "source_path": chunk.source_path,
        "ordinal": chunk.ordinal,
        "text": chunk.text,
        "score": chunk.score,
        "fused_score": chunk.fused_score,
        "dense_score": chunk.dense_score,
        "keyword_score": chunk.keyword_score,
        "doc_version": chunk.doc_version,
    }


def _chunk_from_state(payload: dict[str, Any]) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.UUID(str(payload["chunk_id"])),
        document_id=uuid.UUID(str(payload["document_id"])),
        title=str(payload.get("title", "")),
        heading_path=str(payload.get("heading_path", "")),
        source_path=str(payload.get("source_path", "")),
        ordinal=int(payload.get("ordinal", 0)),
        text=str(payload.get("text", "")),
        score=float(payload.get("score", 0.0)),
        fused_score=float(payload.get("fused_score", 0.0)),
        dense_score=payload.get("dense_score"),
        keyword_score=payload.get("keyword_score"),
        doc_version=int(payload.get("doc_version", 1)),
    )


def _chunks_from_state(state: AgentState) -> list[RetrievedChunk]:
    return [_chunk_from_state(item) for item in state.get("chunks") or []]


def _faq_cache_eligible(state: AgentState, deps: GraphDeps) -> bool:
    return (
        deps.cache is not None
        and deps.settings.cache_ttl_faq_s > 0
        and state.get("intent") == Intent.POLICY_QUESTION.value
        and not (state.get("history") or [])
        and state.get("injection_risk", "none") == "none"
        and int(state.get("pii_masked", 0)) == 0
        and float(state.get("confidence", 0.0)) >= deps.settings.t_conf
    )


def _faq_cache_key(query: str) -> str:
    normalized = " ".join(query.lower().strip().split())
    return hashlib.sha256(f"{PROMPT_VERSION}|{normalized}".encode()).hexdigest()[:32]


async def _retrieve(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    if (budget := _budget_reason(state, deps)) is not None:
        return {"escalation_reason": budget, "chunks": [], "draft": ""}
    query = str(state.get("user_text", ""))
    if _faq_cache_eligible(state, deps) and deps.cache is not None:
        cached = await deps.cache.get_faq(_faq_cache_key(query))
        if cached is not None and cached.chunks:
            return {
                "chunks": [dict(item) for item in cached.chunks],
                "retrieval": {
                    "query": query,
                    "used_query": query,
                    "rewritten": False,
                    "not_found": False,
                    "degraded": False,
                    "best_score": cached.confidence,
                    "dense_count": len(cached.chunks),
                    "keyword_count": len(cached.chunks),
                    "candidate_count": len(cached.chunks),
                    "rewrite_skipped": True,
                    "reranked": False,
                    "rerank_ms": None,
                    "ground_threshold": deps.settings.t_ground,
                    "cache_hit": True,
                    "cached_answer": cached.answer,
                    "sources": [str(item.get("source_path", "")) for item in cached.chunks],
                },
            }
    history = [
        str(item.get("content", ""))
        for item in state.get("history") or []
        if item.get("role") == "user" and item.get("content")
    ]
    if deps.retriever is None:
        return {
            "chunks": [],
            "retrieval": {
                "query": query,
                "used_query": query,
                "rewritten": False,
                "not_found": True,
                "degraded": False,
                "best_score": 0.0,
                "dense_count": 0,
                "keyword_count": 0,
                "candidate_count": 0,
                "rewrite_skipped": True,
                "reranked": False,
                "rerank_ms": None,
                "ground_threshold": deps.settings.t_ground,
            },
        }
    try:
        outcome = await deps.retriever.search(query, history=history)
    except Exception:
        log.exception("retrieval_failed", run_id=state.get("run_id"))
        return {
            "chunks": [],
            "retrieval": {
                "query": query,
                "used_query": query,
                "rewritten": False,
                "not_found": True,
                "degraded": True,
                "best_score": 0.0,
                "dense_count": 0,
                "keyword_count": 0,
                "candidate_count": 0,
                "rewrite_skipped": True,
                "error": "retrieval_error",
                "reranked": False,
                "rerank_ms": None,
                "ground_threshold": deps.settings.t_ground,
            },
        }
    chunks = [_chunk_to_state(chunk) for chunk in outcome.hits]
    retrieval = {
        "query": outcome.query,
        "used_query": outcome.used_query,
        "rewritten": outcome.rewritten,
        "not_found": outcome.not_found,
        "degraded": outcome.degraded,
        "best_score": outcome.best_score,
        "dense_count": outcome.dense_count,
        "keyword_count": outcome.keyword_count,
        "candidate_count": outcome.candidate_count,
        "rewrite_skipped": outcome.rewrite_skipped,
        "reranked": outcome.reranked,
        "rerank_ms": outcome.rerank_ms,
        "ground_threshold": outcome.ground_threshold,
        "sources": [chunk.source_path for chunk in outcome.hits],
    }
    return {"chunks": chunks, "retrieval": retrieval}


def _fallback_answer(state: AgentState, *, outage: bool) -> str:
    if outage:
        return "I'm having trouble reaching the assistant right now. A teammate will follow up."
    intent = state.get("intent")
    if intent == Intent.ORDER_STATUS.value:
        return "I can check that for you. What is your order number?"
    if intent == Intent.POLICY_QUESTION.value:
        return NOT_FOUND_MESSAGE
    return "I couldn't complete that. Please try again or ask for a teammate."


async def _respond(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    intent = state.get("intent")
    policy_flow = intent == Intent.POLICY_QUESTION.value or bool(state.get("retrieval"))
    chunks = _chunks_from_state(state)
    retrieval = state.get("retrieval") or {}
    not_found = policy_flow and (bool(retrieval.get("not_found")) or not chunks)

    if (budget := _budget_reason(state, deps)) is not None:
        # Verify refuses to send the draft; the escalate node emits the message.
        return {"draft": "", "escalation_reason": budget}

    if not_found:
        # The canonical not-found reply is emitted by verify after its guard passes.
        return {"draft": NOT_FOUND_MESSAGE, "citations": []}

    if (
        policy_flow
        and bool(retrieval.get("cache_hit"))
        and retrieval.get("cached_answer")
        and int(state.get("rewrite_count", 0)) == 0
    ):
        return {"draft": str(retrieval["cached_answer"])}

    prompt = load_prompt(RESPOND_PROMPT)
    if policy_flow:
        prompt = f"{prompt}\n\n{evidence_block(chunks)}"
    feedback = [str(item) for item in state.get("rewrite_feedback") or [] if item]
    if int(state.get("rewrite_count", 0)) > 0 and feedback:
        citation_hint = ""
        if any(
            item in {"missing_citations", "unknown_citation", "no_evidence"} for item in feedback
        ):
            citation_hint = (
                " Include a valid [n] citation marker for each policy fact, using only "
                "passage numbers from the EVIDENCE block."
            )
        prompt = (
            f"{prompt}\n\nOUTPUT GUARD REWRITE: Your previous draft was blocked by the "
            f"output guard ({', '.join(feedback)}). Rewrite the reply completely using "
            "only facts supported by the tool results and evidence, and omit the "
            f"blocked claim, amount, markup, leaked text or private detail.{citation_hint}"
        )

    existing = _messages_from_state(state)
    if existing:
        messages = [Msg(role="system", content=prompt)] + [
            message for message in existing if message.role != "system"
        ]
    else:
        messages = _initial_messages(state, prompt)

    pieces: list[str] = []
    failed = False
    generation = _trace_generation(
        state, deps, "llm.respond", prompt=RESPOND_PROMPT, tier=Tier.AGENT
    )
    stream_started = time.perf_counter()
    try:
        async for delta in deps.llm.stream(Tier.AGENT, messages, run=_run_context(state)):
            if delta:
                pieces.append(delta)
    except LLMError:
        failed = True
        log.info("respond_stream_failed", run_id=state.get("run_id"))
    _finish_stream_generation(
        generation,
        "".join(pieces),
        int((time.perf_counter() - stream_started) * 1000),
        failed=failed,
    )

    if not pieces:
        if policy_flow:
            update: dict[str, Any] = {"draft": ""}
            if failed:
                update["escalation_reason"] = "provider_outage"
            return update
        fallback = _fallback_answer(state, outage=failed)
        update = {"draft": fallback}
        if failed:
            update["escalation_reason"] = "provider_outage"
        return update

    update = {"draft": "".join(pieces)}
    if failed:
        update["escalation_reason"] = "provider_outage"
    return update


_AMOUNT_KEYS = frozenset(
    {
        "amount",
        "max_amount",
        "total_amount",
        "refundable_amount",
        "unit_price",
        "price",
        "subtotal",
        "shipping",
        "total",
    }
)


def _collect_amounts(value: Any, found: set[Decimal], *, key: str | None = None) -> None:
    """Collect money amounts from tool payloads (structured fields + text)."""
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, (int, float, Decimal)):
        if key in _AMOUNT_KEYS:
            with contextlib.suppress(InvalidOperation):
                found.add(Decimal(str(value)))
        return
    if isinstance(value, str):
        found.update(extract_amounts(value))
        if key in _AMOUNT_KEYS:
            with contextlib.suppress(InvalidOperation):
                found.add(Decimal(value.replace(",", "")))
        return
    if isinstance(value, dict):
        for child_key, child in value.items():
            _collect_amounts(child, found, key=str(child_key))
        return
    if isinstance(value, (list, tuple)):
        for child in value:
            _collect_amounts(child, found)


def _allowed_amounts(state: AgentState) -> set[Decimal]:
    """Amounts supported by this turn's tool results and retrieved evidence."""
    found: set[Decimal] = set()
    for message in _messages_from_state(state):
        if message.role != "tool":
            continue
        found.update(extract_amounts(message.content))
        try:
            payload = json.loads(message.content)
        except (json.JSONDecodeError, TypeError):
            payload = None
        if isinstance(payload, dict):
            _collect_amounts(payload, found)
    for chunk in state.get("chunks") or []:
        if isinstance(chunk, dict):
            found.update(extract_amounts(str(chunk.get("text", ""))))
    return found


async def _verify(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    """Gate the draft on the combined confidence before any token is sent.

    Hard triggers already carry an escalation reason and never reach the gate.
    Policy answers with valid citations and action answers are scored with
    `0.4*c_intent + 0.4*c_evidence + 0.2*c_verify`; a score below `T_conf`
    escalates instead of sending the draft (PRD 6.5).
    """
    draft = str(state.get("draft", ""))
    if state.get("escalation_reason"):
        return {
            "verify": {
                "passed": False,
                "confidence": 0.0,
                "reasons": [str(state.get("escalation_reason"))],
            }
        }

    intent = state.get("intent")
    policy_flow = intent == Intent.POLICY_QUESTION.value or bool(state.get("retrieval"))
    retrieval = state.get("retrieval") or {}
    chunks = _chunks_from_state(state)
    intent_confidence = float(state.get("confidence", 0.0))
    tool_results = list(state.get("tool_results") or [])

    if policy_flow and (bool(retrieval.get("not_found")) or not chunks):
        # PRD 6.5: no evidence for a policy question is a low-confidence trigger.
        # The deterministic not-found message is kept because FR-16 requires it.
        message = NOT_FOUND_MESSAGE
        breakdown = combine(
            intent=intent_confidence,
            evidence=0.0,
            verify=1.0,
            threshold=deps.settings.t_conf,
        )
        for piece in chunk_text(message):
            token_event(piece)
        return {
            "draft": message,
            "citations": [],
            "escalation_reason": "low_confidence",
            "escalation_message": message,
            "verify": {
                "passed": False,
                "confidence": breakdown.combined,
                "reasons": ["not_found"],
                "citations": [],
                "components": breakdown.as_dict(),
            },
        }

    citations: list[dict[str, Any]] = []
    cited_numbers: list[int] = []
    check: Any = None
    if policy_flow:
        check = validate_citations(draft, chunks)
        if not check.valid:
            log.info(
                "citation_check_failed",
                run_id=state.get("run_id"),
                reason=check.reason,
                invalid=check.invalid_numbers,
            )
            citation_verify: dict[str, Any] = {
                "passed": False,
                "confidence": 0.0,
                "reasons": [check.reason or "invalid_citation"],
                "invalid_numbers": list(check.invalid_numbers),
            }
            rewrites = int(state.get("rewrite_count", 0))
            original = state.get("original_output_verify")
            if rewrites >= deps.settings.output_guard_max_rewrites:
                if rewrites > 0 and isinstance(original, dict) and original:
                    # The rewrite attempt failed too; report the original blocking rule.
                    return {"verify": dict(original), "escalation_reason": "low_confidence"}
                return {"verify": citation_verify, "escalation_reason": "low_confidence"}
            log.info(
                "output_guard_rewrite",
                run_id=state.get("run_id"),
                reason=check.reason or "invalid_citation",
                attempt=rewrites + 1,
            )
            return {
                "verify": {**citation_verify, "rewrite": True},
                "rewrite_count": rewrites + 1,
                "rewrite_feedback": [check.reason or "invalid_citation"],
                "original_output_verify": (
                    dict(original) if isinstance(original, dict) and original else citation_verify
                ),
            }
        citations = [citation.as_dict() for citation in check.citations]
        cited_numbers = list(check.cited_numbers)

    verify_component = 1.0
    reasons: list[str] = []
    violation = output_rule_violation(draft, allowed_amounts=_allowed_amounts(state))
    if violation is not None:
        verify_component = 0.0
        reasons.append(violation)

    evidence = evidence_confidence(
        retrieval,
        policy_flow=policy_flow,
        tool_results=tool_results,
        rerank_ground=deps.settings.t_ground_rerank,
    )
    threshold = deps.settings.t_conf + (
        deps.settings.guardrail_medium_margin if state.get("injection_risk") == "medium" else 0.0
    )
    breakdown = combine(
        intent=intent_confidence,
        evidence=evidence,
        verify=verify_component,
        threshold=threshold,
    )
    verify_payload: dict[str, Any] = {
        "passed": breakdown.passed,
        "confidence": breakdown.combined,
        "reasons": reasons,
        "components": breakdown.as_dict(),
        "classifier_confidence": intent_confidence,
    }
    if policy_flow:
        verify_payload["citations"] = cited_numbers

    if violation is not None:
        # L6 output guard: never send a violating draft, even if the combined
        # score would pass; rewrite once, then escalate (PRD 10.3).
        verify_payload["passed"] = False
        components = dict(verify_payload["components"])
        components["passed"] = False
        verify_payload["components"] = components
        rewrites = int(state.get("rewrite_count", 0))
        if rewrites < deps.settings.output_guard_max_rewrites:
            log.info(
                "output_guard_rewrite",
                run_id=state.get("run_id"),
                reason=violation,
                attempt=rewrites + 1,
            )
            return {
                "verify": {**verify_payload, "rewrite": True},
                "rewrite_count": rewrites + 1,
                "rewrite_feedback": [violation],
                "original_output_verify": verify_payload,
                "draft_pii_leak": violation == "pii_in_output",
            }
        log.warning(
            "output_guard_blocked",
            run_id=state.get("run_id"),
            reason=violation,
            rewrites=rewrites,
        )
        original = state.get("original_output_verify")
        final_verify = (
            dict(original)
            if rewrites > 0 and isinstance(original, dict) and original
            else verify_payload
        )
        return {
            "verify": final_verify,
            "escalation_reason": "low_confidence",
            "draft_pii_leak": violation == "pii_in_output",
        }

    if not breakdown.passed:
        log.info(
            "confidence_gate_failed",
            run_id=state.get("run_id"),
            combined=breakdown.combined,
            threshold=breakdown.threshold,
        )
        return {
            "verify": verify_payload,
            "escalation_reason": "low_confidence",
        }

    for piece in chunk_text(draft):
        token_event(piece)
    if policy_flow and check is not None:
        for citation in check.citations:
            citation_event(
                n=citation.n,
                chunk_id=str(citation.chunk_id),
                title=citation.title,
                heading_path=citation.heading_path,
            )
    if (
        policy_flow
        and not retrieval.get("cache_hit")
        and _faq_cache_eligible(state, deps)
        and chunks
        and check is not None
        and deps.cache is not None
    ):
        await deps.cache.set_faq(
            _faq_cache_key(str(state.get("user_text", ""))),
            CachedFaqAnswer(
                answer=draft,
                citations=tuple(citations),
                chunks=tuple(dict(item) for item in state.get("chunks") or []),
                confidence=float(breakdown.combined),
                intent=str(intent or Intent.POLICY_QUESTION.value),
            ),
            ttl_s=deps.settings.cache_ttl_faq_s,
        )
    return {
        "citations": citations,
        "verify": verify_payload,
    }


# ---------------------------------------------------------------------------
# escalate / refuse
# ---------------------------------------------------------------------------
async def _escalate(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    reason = state.get("escalation_reason") or "low_confidence"
    message = str(state.get("escalation_message") or "") or ESCALATION_MESSAGES.get(
        reason, ESCALATION_MESSAGES["low_confidence"]
    )
    if state.get("draft") != message:
        for chunk in chunk_text(message):
            token_event(chunk)
    return {
        "draft": message,
        "escalation_reason": reason,
        "escalation_message": message,
    }


async def _refuse(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    message = (
        "I can't process that message. Please remove any private details "
        "and try again, or ask for a teammate."
    )
    for chunk in chunk_text(message):
        token_event(chunk)
    return {"draft": message, "refused": True}


# ---------------------------------------------------------------------------
# observed wrapper
# ---------------------------------------------------------------------------
def _step_payload(name: str, state: AgentState, update: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {**state, **update}
    if name == "sanitize":
        payload: dict[str, Any] = {
            "pii_masked": merged.get("pii_masked", 0),
            "pii_degraded": bool(merged.get("pii_degraded", False)),
            "injection_flags": merged.get("injection_flags") or [],
            "injection_score": merged.get("injection_score", 0.0),
            "injection_risk": merged.get("injection_risk", "none"),
            "injection_degraded": bool(merged.get("injection_degraded", False)),
            "text_chars": len(str(merged.get("user_text", ""))),
            "refused": merged.get("refused", False),
        }
    elif name == "classify":
        payload = {
            "intent": merged.get("intent"),
            "confidence": merged.get("confidence"),
            "sentiment": merged.get("sentiment"),
            "injection_risk": merged.get("injection_risk", "none"),
            "escalation_reason": merged.get("escalation_reason"),
        }
    elif name == "tool_agent":
        payload = {
            "iteration": merged.get("tool_iterations", 0),
            "tools": [
                {"name": item.get("name"), "ok": item.get("ok")}
                for item in merged.get("tool_results") or []
            ],
            "tool_failures": merged.get("tool_failures", 0),
            "escalation_reason": merged.get("escalation_reason"),
        }
    elif name == "retrieve":
        retrieval = merged.get("retrieval") or {}
        payload = {
            "query": str(retrieval.get("query", ""))[:200],
            "used_query": str(retrieval.get("used_query", ""))[:240],
            "rewritten": retrieval.get("rewritten", False),
            "not_found": retrieval.get("not_found", False),
            "degraded": retrieval.get("degraded", False),
            "best_score": retrieval.get("best_score", 0.0),
            "dense_count": retrieval.get("dense_count", 0),
            "keyword_count": retrieval.get("keyword_count", 0),
            "candidate_count": retrieval.get("candidate_count", 0),
            "reranked": retrieval.get("reranked", False),
            "rerank_ms": retrieval.get("rerank_ms"),
            "ground_threshold": retrieval.get("ground_threshold"),
            "chunks": [
                {
                    "chunk_id": item.get("chunk_id"),
                    "title": item.get("title"),
                    "heading_path": item.get("heading_path"),
                    "source_path": item.get("source_path"),
                    "text": item.get("text", ""),
                    "score": item.get("score"),
                    "fused_score": item.get("fused_score"),
                    "dense_score": item.get("dense_score"),
                    "keyword_score": item.get("keyword_score"),
                }
                for item in merged.get("chunks") or []
            ],
        }
    elif name == "respond":
        payload = {
            "chars": len(str(merged.get("draft", ""))),
            "rewrite_count": int(merged.get("rewrite_count", 0)),
            "escalation_reason": merged.get("escalation_reason"),
        }
    elif name == "verify":
        verify = merged.get("verify") or {}
        components = verify.get("components") or {}
        payload = {
            "passed": verify.get("passed"),
            "confidence": verify.get("confidence", 0.0),
            "c_intent": components.get("c_intent"),
            "c_evidence": components.get("c_evidence"),
            "c_verify": components.get("c_verify"),
            "combined": components.get("combined"),
            "reasons": list(verify.get("reasons") or []),
            "citations": [
                item.get("n") for item in merged.get("citations") or [] if isinstance(item, dict)
            ],
            "escalation_reason": merged.get("escalation_reason"),
        }
    elif name == "confirm":
        confirmation = merged.get("confirmation") or {}
        payload = {
            "confirmation_id": confirmation.get("id"),
            "kind": confirmation.get("kind"),
            "decision": confirmation.get("decision"),
        }
    elif name == "execute_write":
        tools = merged.get("tool_results") or []
        last = tools[-1] if tools else {}
        payload = {
            "tool": last.get("name"),
            "ok": last.get("ok"),
            "escalation_reason": merged.get("escalation_reason"),
        }
    elif name == "decline":
        payload = {"kind": (merged.get("confirmation") or {}).get("kind")}
    elif name == "escalate":
        payload = {"reason": merged.get("escalation_reason")}
    else:
        payload = {"refused": merged.get("refused", False)}
    return cast(dict[str, Any], bounded_masked_payload(payload))


def observed(
    name: str,
    deps: GraphDeps,
    fn: Callable[[AgentState, GraphDeps], Awaitable[dict[str, Any]]],
) -> Node:
    async def wrapped(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        trace_span = _trace_span(state, deps, name)
        try:
            update = await fn(state, deps)
        except Exception as exc:
            duration_ms = int((time.perf_counter() - started) * 1000)
            _finish_trace_span(
                trace_span,
                name,
                duration_ms,
                error=type(exc).__name__,
            )
            raise
        duration_ms = int((time.perf_counter() - started) * 1000)
        try:
            payload = _step_payload(name, state, update)
        except Exception:
            log.exception("step_payload_failed", run_id=state.get("run_id"), node=name)
            payload = {"error": "payload_failed"}
        _finish_trace_span(
            trace_span,
            name,
            duration_ms,
            payload=payload,
        )
        try:
            await deps.observer.record_step(
                uuid.UUID(state["run_id"]),
                name,
                duration_ms,
                payload,
            )
        except Exception:
            log.exception("step_record_failed", run_id=state.get("run_id"), node=name)
        return update

    return wrapped
