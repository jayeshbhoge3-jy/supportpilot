"""Live provider smoke tests. Excluded from default runs; require real free-tier keys.

Run with: LLM_MODE=live GROQ_API_KEY=... pytest -m live
"""

from __future__ import annotations

import uuid

import pytest

from supportpilot.adapters.llm.circuit import InMemoryCircuitBreaker
from supportpilot.adapters.llm.gateway import Gateway
from supportpilot.adapters.llm.providers import ProviderChains, build_chains
from supportpilot.adapters.llm.quota import InMemoryQuota
from supportpilot.config import Settings
from supportpilot.domain.llm import Msg, RunContext, Tier

pytestmark = pytest.mark.live

RUN = RunContext(run_id=uuid.UUID(int=99))
MESSAGES = [Msg(role="user", content="Reply with the single word: OK")]


@pytest.mark.parametrize("provider", ["groq", "gemini", "openrouter"])
async def test_provider_answers(provider: str) -> None:
    settings = Settings(llm_mode="live")
    if not settings.provider_key(provider):
        pytest.skip(f"{provider} API key not configured")

    chains = build_chains(settings)
    agent_specs = tuple(spec for spec in chains.get(Tier.AGENT) if spec.name == provider)
    if not agent_specs:
        pytest.skip(f"{provider} is not in TIER_AGENT_CHAIN")

    gateway = Gateway(
        ProviderChains({Tier.AGENT: agent_specs}),
        InMemoryCircuitBreaker(),
        InMemoryQuota(),
    )
    try:
        result = await gateway.chat(Tier.AGENT, MESSAGES, run=RUN)
    finally:
        await gateway.aclose()

    assert result.content
    assert result.provider == provider
    assert result.usage.prompt_tokens > 0
