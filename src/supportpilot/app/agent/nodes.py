"""Graph nodes: sanitize, classify, tool_agent, respond, escalate, refuse (PRD 5.1).

Every node returns a partial state update. All failures are converted into a state
field so the graph can still end with exactly one terminal event; raw provider errors
never reach the API layer.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Awaitable, Callable
from decimal import Decimal
from typing import Any, cast

from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from supportpilot.app.agent.deps import GraphDeps
from supportpilot.app.agent.events import (
    chunk_text,
    confirm_required_event,
    token_event,
    tool_end_event,
    tool_start_event,
)
from supportpilot.app.agent.prompts import (
    AGENT_PROMPT,
    CLASSIFY_PROMPT,
    RESPOND_PROMPT,
    load_prompt,
)
from supportpilot.app.agent.state import AgentState
from supportpilot.app.security.sanitize import SanitizeError, mask_data, sanitize_text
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
from supportpilot.logging import get_logger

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
    try:
        result = sanitize_text(
            state.get("user_text_raw", ""),
            max_chars=deps.settings.max_message_chars,
        )
    except SanitizeError:
        log.info("sanitize_refused", run_id=state.get("run_id"))
        return {"refused": True, "injection_flags": ["empty_after_masking"]}
    return {
        "user_text": result.text,
        "pii_masked": result.pii_masked,
        "injection_flags": list(result.injection_flags),
        "refused": False,
    }


# ---------------------------------------------------------------------------
# classify
# ---------------------------------------------------------------------------
async def _classify(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    if (budget := _budget_reason(state, deps)) is not None:
        return {"escalation_reason": budget}
    flags = state.get("injection_flags") or []
    system = (
        f"{load_prompt(CLASSIFY_PROMPT)}\n\n"
        f"Injection flags: {', '.join(flags) if flags else 'none'}"
    )
    messages = _initial_messages(state, system)
    classification: Classification | None = None
    update: dict[str, Any] = {}
    failure: Exception | None = None

    for _attempt in range(2):
        try:
            result = await deps.llm.chat(Tier.ROUTER, messages, run=_run_context(state))
            update = _accounting(state, result)
            classification = parse_classification(result.content)
            break
        except (LLMError, ValueError) as exc:
            failure = exc
            log.info("classify_retry", run_id=state.get("run_id"), error=type(exc).__name__)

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
    if flags:
        intent = Intent.UNSAFE
        reason = "guardrail"
    elif intent is Intent.UNSAFE:
        reason = "guardrail"
    elif intent is Intent.HUMAN_REQUEST:
        reason = "explicit_request"
    elif classification.confidence < deps.settings.t_classify:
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

    try:
        result = await deps.llm.chat(
            Tier.AGENT,
            messages,
            tools=deps.tools.schemas({"read", "write"}),
            run=_run_context(state),
        )
    except ProviderChainExhausted:
        return {"escalation_reason": "provider_outage", "tool_loop": False}
    except LLMError:
        return {"escalation_reason": "tool_failure", "tool_loop": False}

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
                "reason": tool_result.reason,
                "order_number": call.arguments.get("order_number"),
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
            "reason": tool_result.reason,
            "order_number": tool_result.data.get("order_number") or args.get("order_number"),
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
# respond
# ---------------------------------------------------------------------------
def _fallback_answer(state: AgentState, *, outage: bool) -> str:
    if outage:
        return "I'm having trouble reaching the assistant right now. A teammate will follow up."
    intent = state.get("intent")
    if intent == Intent.ORDER_STATUS.value:
        return "I can check that for you. What is your order number?"
    if intent == Intent.POLICY_QUESTION.value:
        return "I couldn't verify that policy from here. I can pass this to a teammate."
    return "I couldn't complete that. Please try again or ask for a teammate."


async def _respond(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    if (budget := _budget_reason(state, deps)) is not None:
        message = ESCALATION_MESSAGES[budget]
        for chunk in chunk_text(message):
            token_event(chunk)
        return {"draft": message, "escalation_reason": budget}

    existing = _messages_from_state(state)
    if existing:
        messages = [Msg(role="system", content=load_prompt(RESPOND_PROMPT))] + [
            message for message in existing if message.role != "system"
        ]
    else:
        messages = _initial_messages(state, load_prompt(RESPOND_PROMPT))

    pieces: list[str] = []
    failed = False
    try:
        async for delta in deps.llm.stream(Tier.AGENT, messages, run=_run_context(state)):
            if delta:
                pieces.append(delta)
                token_event(delta)
    except LLMError:
        failed = True
        log.info("respond_stream_failed", run_id=state.get("run_id"))

    if not pieces:
        fallback = _fallback_answer(state, outage=failed)
        for chunk in chunk_text(fallback):
            pieces.append(chunk)
            token_event(chunk)
        update: dict[str, Any] = {"draft": "".join(pieces)}
        if failed:
            update["escalation_reason"] = "provider_outage"
        return update

    update = {"draft": "".join(pieces)}
    if failed:
        update["escalation_reason"] = "provider_outage"
    return update


# ---------------------------------------------------------------------------
# escalate / refuse
# ---------------------------------------------------------------------------
async def _escalate(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    reason = state.get("escalation_reason") or "low_confidence"
    message = ESCALATION_MESSAGES.get(reason, ESCALATION_MESSAGES["low_confidence"])
    for chunk in chunk_text(message):
        token_event(chunk)
    return {"draft": message, "escalation_reason": reason}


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
            "injection_flags": merged.get("injection_flags") or [],
            "text_chars": len(str(merged.get("user_text", ""))),
            "refused": merged.get("refused", False),
        }
    elif name == "classify":
        payload = {
            "intent": merged.get("intent"),
            "confidence": merged.get("confidence"),
            "sentiment": merged.get("sentiment"),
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
    elif name == "respond":
        payload = {
            "chars": len(str(merged.get("draft", ""))),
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
    return cast(dict[str, Any], mask_data(payload))


def observed(
    name: str,
    deps: GraphDeps,
    fn: Callable[[AgentState, GraphDeps], Awaitable[dict[str, Any]]],
) -> Node:
    async def wrapped(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        update = await fn(state, deps)
        duration_ms = int((time.perf_counter() - started) * 1000)
        try:
            await deps.observer.record_step(
                uuid.UUID(state["run_id"]),
                name,
                duration_ms,
                _step_payload(name, state, update),
            )
        except Exception:
            log.exception("step_record_failed", run_id=state.get("run_id"), node=name)
        return update

    return wrapped
