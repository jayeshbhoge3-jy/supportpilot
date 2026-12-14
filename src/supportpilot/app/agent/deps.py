"""Graph dependency container and tool-context factory contract."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass

from supportpilot.app.tools.base import ToolContext
from supportpilot.app.tools.registry import ToolRegistry
from supportpilot.config import Settings
from supportpilot.ports.chat import RunObserver
from supportpilot.ports.llm import LLMGateway

ToolContextFactory = Callable[
    [uuid.UUID, uuid.UUID, uuid.UUID], AbstractAsyncContextManager[ToolContext]
]


@dataclass(frozen=True)
class GraphDeps:
    settings: Settings
    llm: LLMGateway
    tools: ToolRegistry
    observer: RunObserver
    tool_context_factory: ToolContextFactory
