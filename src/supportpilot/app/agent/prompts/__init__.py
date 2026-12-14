"""Versioned prompts plus a fingerprint of the configuration that produced a run."""

from __future__ import annotations

import hashlib
from functools import cache
from importlib import resources

from supportpilot.config import Settings

CLASSIFY_PROMPT = "classify.v1.txt"
AGENT_PROMPT = "agent.v1.txt"
RESPOND_PROMPT = "respond.v1.txt"


@cache
def load_prompt(name: str) -> str:
    return (
        resources.files("supportpilot.app.agent.prompts")
        .joinpath(name)
        .read_text(encoding="utf-8")
        .strip()
    )


def config_fingerprint(settings: Settings) -> str:
    parts = [
        load_prompt(CLASSIFY_PROMPT),
        load_prompt(AGENT_PROMPT),
        load_prompt(RESPOND_PROMPT),
        settings.tier_router_chain,
        settings.tier_agent_chain,
        settings.tier_judge_chain,
        f"t_classify={settings.t_classify}",
        f"max_tool_iterations={settings.max_tool_iterations}",
        f"turn_time_budget_s={settings.turn_time_budget_s}",
    ]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]
