"""LLM gateway port (PRD 7.2, 7.3).

Adapters: `supportpilot.adapters.llm.gateway.Gateway` for live providers and
`supportpilot.adapters.llm.fake.FakeLLM` for deterministic tests and offline dev.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from supportpilot.domain.llm import LLMResult, Msg, RunContext, Tier, ToolSpec


class LLMGateway(Protocol):
    async def chat(
        self,
        tier: Tier,
        messages: list[Msg],
        tools: list[ToolSpec] | None = None,
        *,
        run: RunContext,
    ) -> LLMResult: ...

    def stream(
        self,
        tier: Tier,
        messages: list[Msg],
        *,
        run: RunContext,
    ) -> AsyncIterator[str]: ...

    async def provider_status(self) -> dict[str, str]:
        """Circuit state per configured provider, for /readyz (PRD 11.1)."""
        ...

    async def aclose(self) -> None: ...
