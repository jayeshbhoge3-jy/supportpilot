"""Pure routing functions. No model, no I/O; unit-tested directly (PRD 5.1)."""

from __future__ import annotations

from supportpilot.app.agent.state import AgentState

ACTION_INTENTS = {"order_status", "refund_request", "ticket_request"}


def route_after_sanitize(state: AgentState) -> str:
    if state.get("refused"):
        return "refuse"
    return "classify"


def route_after_classify(state: AgentState, *, threshold: float = 0.60) -> str:
    if state.get("escalation_reason"):
        return "escalate"
    if state.get("confidence", 0.0) < threshold:
        return "escalate"
    intent = state.get("intent", "")
    if intent == "human_request":
        return "escalate"
    if intent == "unsafe":
        return "escalate"
    if intent in ACTION_INTENTS:
        return "tool_agent"
    if intent == "policy_question":
        return "retrieve"
    return "respond"


def route_after_tool_agent(state: AgentState) -> str:
    if state.get("escalation_reason"):
        return "escalate"
    if state.get("pending_write"):
        return "confirm"
    if state.get("tool_loop"):
        return "tool_agent"
    return "respond"


def route_after_confirm(state: AgentState) -> str:
    confirmation = state.get("confirmation") or {}
    if confirmation.get("decision") == "approve":
        return "execute_write"
    return "decline"


def route_after_execute(state: AgentState) -> str:
    if state.get("escalation_reason"):
        return "escalate"
    return "respond"


def route_after_verify(state: AgentState) -> str:
    verify = state.get("verify") or {}
    if state.get("escalation_reason"):
        return "escalate"
    if verify.get("rewrite") is True:
        return "respond"
    if verify.get("passed") is False:
        return "escalate"
    return "end"
