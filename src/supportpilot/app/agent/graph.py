"""Assemble the LangGraph, including the confirmation interrupt.

The graph is compiled with a checkpointer in production (PostgreSQL) and in unit tests
that exercise interrupts (in-memory). Phase 3 flows do not depend on checkpointing.
"""

from __future__ import annotations

from functools import partial
from typing import Any, cast

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from supportpilot.app.agent import nodes
from supportpilot.app.agent.deps import GraphDeps
from supportpilot.app.agent.routing import (
    route_after_classify,
    route_after_confirm,
    route_after_execute,
    route_after_sanitize,
    route_after_tool_agent,
    route_after_verify,
)
from supportpilot.app.agent.state import AgentState


def build_graph(
    deps: GraphDeps,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    graph: StateGraph[AgentState, None, AgentState, AgentState] = StateGraph(AgentState)

    handlers = {
        "sanitize": nodes._sanitize,
        "classify": nodes._classify,
        "tool_agent": nodes._tool_agent,
        "confirm": nodes._confirm,
        "execute_write": nodes._execute_write,
        "decline": nodes._decline,
        "retrieve": nodes._retrieve,
        "respond": nodes._respond,
        "verify": nodes._verify,
        "escalate": nodes._escalate,
        "refuse": nodes._refuse,
    }
    for name, handler in handlers.items():
        # LangGraph's node protocol is generic over a TypedDict union that mypy cannot
        # infer through our factory; the runtime contract is the same callable.
        graph.add_node(name, cast(Any, nodes.observed(name, deps, handler)))

    graph.add_edge(START, "sanitize")
    graph.add_conditional_edges(
        "sanitize",
        route_after_sanitize,
        {"classify": "classify", "refuse": "refuse"},
    )
    classify_router = partial(route_after_classify, threshold=deps.settings.t_classify)
    graph.add_conditional_edges(
        "classify",
        classify_router,
        {
            "tool_agent": "tool_agent",
            "retrieve": "retrieve",
            "respond": "respond",
            "escalate": "escalate",
        },
    )
    graph.add_conditional_edges(
        "tool_agent",
        route_after_tool_agent,
        {
            "tool_agent": "tool_agent",
            "confirm": "confirm",
            "respond": "respond",
            "escalate": "escalate",
        },
    )
    graph.add_conditional_edges(
        "confirm",
        route_after_confirm,
        {
            "execute_write": "execute_write",
            "decline": "decline",
        },
    )
    graph.add_conditional_edges(
        "execute_write",
        route_after_execute,
        {
            "respond": "respond",
            "escalate": "escalate",
        },
    )
    graph.add_edge("retrieve", "respond")
    graph.add_edge("respond", "verify")
    graph.add_conditional_edges(
        "verify",
        route_after_verify,
        {
            "end": END,
            "escalate": "escalate",
            # L6 output guard: bounded rewrite once, then escalate.
            "respond": "respond",
        },
    )
    graph.add_edge("escalate", END)
    graph.add_edge("decline", END)
    graph.add_edge("refuse", END)

    return graph.compile(checkpointer=checkpointer)
