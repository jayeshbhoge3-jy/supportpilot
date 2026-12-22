"""LangGraph state for one turn (PRD listing 5.1).

Trusted fields (identity, run id) are written by the API/service layer. Model output
is confined to classification, tool calls and draft prose. Raw text exists only for the
duration of the graph and is never persisted.
"""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    # identity and context, set by trusted code
    customer_id: str
    customer_tier: str
    conversation_id: str
    run_id: str
    config_hash: str

    # input
    user_text_raw: str
    user_text: str
    pre_sanitized: bool
    pii_masked: int
    pii_degraded: bool
    injection_flags: list[str]
    injection_score: float
    injection_risk: str
    injection_degraded: bool
    history: list[dict[str, str]]

    # classification
    intent: str
    confidence: float
    sentiment: str
    previous_sentiments: list[str]

    # work
    messages: list[dict[str, Any]]
    tool_iterations: int
    tool_results: list[dict[str, Any]]
    tool_loop: bool
    tool_failures: int
    chunks: list[dict[str, Any]]
    retrieval: dict[str, Any]
    draft: str
    draft_pii_leak: bool
    citations: list[dict[str, Any]]
    rewrite_count: int
    rewrite_feedback: list[str]
    original_output_verify: dict[str, Any]

    # human-in-the-loop writes
    pending_write: dict[str, Any] | None
    confirmation: dict[str, Any] | None

    # outcome and accounting
    escalation_reason: str | None
    escalation_message: str | None
    refused: bool
    turn_started_at: float
    tier_models: dict[str, str]
    prompt_tokens: int
    completion_tokens: int
    cost_usd_shadow: str
    verify: dict[str, Any]
    budget: dict[str, Any]
