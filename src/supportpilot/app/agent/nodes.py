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

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from supportpilot.app.agent.deps import GraphDeps
from supportpilot.app.agent.events import (
    chunk_text,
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
from supportpilot.app.tools.base import ToolResult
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
) -> ToolResult:
    raw_args = call.raw_arguments or json.dumps(call.arguments)
    try:
        async with deps.tool_context_factory(
            uuid.UUID(state["customer_id"]),
            uuid.UUID(state["conversation_id"]),
            uuid.UUID(state["run_id"]),
        ) as ctx:
            return await deps.tools.call(call.name, raw_args, ctx)
    except Exception:
        log.exception("tool_context_failed", run_id=state.get("run_id"), tool=call.name)
        return ToolResult.error("tool_error")


async def _tool_agent(state: AgentState, deps: GraphDeps) -> dict[str, Any]:
    iteration = int(state.get("tool_iterations", 0))
    if iteration >= deps.settings.max_tool_iterations:
        return {"escalation_reason": "budget_exceeded", "tool_loop": False}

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

    for call in result.tool_calls:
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

    if failures >= 2:
        return {
            **update,
            "messages": _messages_to_state(messages),
            "tool_results": tool_results,
            "tool_failures": failures,
            "tool_iterations": iteration + 1,
            "tool_loop": False,
            "escalation_reason": "tool_failure",
        }

    next_iteration = iteration + 1
    if next_iteration >= deps.settings.max_tool_iterations:
        return {
            **update,
            "messages": _messages_to_state(messages),
            "tool_results": tool_results,
            "tool_failures": failures,
            "tool_iterations": next_iteration,
            "tool_loop": False,
            "escalation_reason": "budget_exceeded",
        }

    return {
        **update,
        "messages": _messages_to_state(messages),
        "tool_results": tool_results,
        "tool_failures": failures,
        "tool_iterations": next_iteration,
        "tool_loop": True,
    }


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
