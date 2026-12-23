"""Versioned prompts plus a fingerprint of the configuration that produced a run."""

from __future__ import annotations

import hashlib
from functools import cache
from importlib import resources

from supportpilot.config import Settings

CLASSIFY_PROMPT = "classify.v2.txt"
AGENT_PROMPT = "agent.v2.txt"
RESPOND_PROMPT = "respond.v3.txt"
PROMPT_VERSION = f"{CLASSIFY_PROMPT},{AGENT_PROMPT},{RESPOND_PROMPT}"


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
        f"t_conf={settings.t_conf}",
        f"max_tool_iterations={settings.max_tool_iterations}",
        f"turn_time_budget_s={settings.turn_time_budget_s}",
        f"pii_use_presidio={settings.pii_use_presidio}",
        f"pii_ner_enabled={settings.pii_ner_enabled}",
        f"output_guard_max_rewrites={settings.output_guard_max_rewrites}",
        f"guardrail_medium_margin={settings.guardrail_medium_margin}",
        f"t_ground={settings.t_ground}",
        f"t_rrf_k={settings.t_rrf_k}",
        f"dense_n={settings.dense_n}",
        f"bm25_n={settings.bm25_n}",
        f"final_k={settings.final_k}",
        f"rerank_enabled={settings.rerank_enabled}",
        f"rerank_model={settings.rerank_model}",
        f"embed_model={settings.embed_model}",
    ]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]
