"""Graph dependency container and tool-context factory contract."""

from __future__ import annotations

import uuid
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import Protocol

from supportpilot.app.tools.base import ToolConfirmation, ToolContext
from supportpilot.app.tools.registry import ToolRegistry
from supportpilot.config import Settings
from supportpilot.domain.policy import DEFAULT_POLICY, Policy
from supportpilot.ports.cache import CacheBackend
from supportpilot.ports.chat import RunObserver
from supportpilot.ports.confirmations import ConfirmationsStore
from supportpilot.ports.llm import LLMGateway
from supportpilot.ports.retrieval import Retriever
from supportpilot.ports.tracing import NoopTracer, Tracer


class ToolContextFactory(Protocol):
    def __call__(
        self,
        customer_id: uuid.UUID,
        conversation_id: uuid.UUID,
        run_id: uuid.UUID,
        *,
        confirmation: ToolConfirmation | None = None,
    ) -> AbstractAsyncContextManager[ToolContext]: ...


@dataclass(frozen=True)
class GraphDeps:
    settings: Settings
    llm: LLMGateway
    tools: ToolRegistry
    observer: RunObserver
    tool_context_factory: ToolContextFactory
    confirmations: ConfirmationsStore | None = None
    policy: Policy = DEFAULT_POLICY
    retriever: Retriever | None = None
    tracer: Tracer = field(default_factory=NoopTracer)
    cache: CacheBackend | None = None
