"""Assemble the Phase 3 LangGraph.

No checkpointer yet: Phase 4 introduces interrupts and the PostgreSQL saver when the
confirmation node lands. Node dependencies are injected through GraphDeps so unit tests
can run the graph with fakes and no database.
"""

from __future__ import annotations

from functools import partial
from typing import Any, cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from supportpilot.app.agent import nodes
from supportpilot.app.agent.deps import GraphDeps
from supportpilot.app.agent.routing import (
    route_after_classify,
    route_after_sanitize,
    route_after_tool_agent,
)
from supportpilot.app.agent.state import AgentState


def build_graph(
    deps: GraphDeps,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    graph: StateGraph[AgentState, None, AgentState, AgentState] = StateGraph(AgentState)

    handlers = {
        "sanitize": nodes._sanitize,
        "classify": nodes._classify,
        "tool_agent": nodes._tool_agent,
        "respond": nodes._respond,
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
            "respond": "respond",
            "escalate": "escalate",
        },
    )
    graph.add_conditional_edges(
        "tool_agent",
        route_after_tool_agent,
        {
            "tool_agent": "tool_agent",
            "respond": "respond",
            "escalate": "escalate",
        },
    )
    graph.add_edge("respond", END)
    graph.add_edge("escalate", END)
    graph.add_edge("refuse", END)

    return graph.compile()
