"""Tracing port and null implementation (PRD 11.1, FR-28, ADR-06).

Calls are deliberately synchronous and must never raise or touch the network on
the request path. The Langfuse adapter batches locally and exports in the
background; every SDK call is isolated.
"""

from __future__ import annotations

import uuid
from typing import Any, Protocol

from supportpilot.domain.tracing import GenerationUsage, TraceContext


class TraceSpan(Protocol):
    def update(
        self,
        *,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        level: str | None = None,
    ) -> None: ...

    def end(self) -> None: ...


class TraceGeneration(Protocol):
    def update(
        self,
        *,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        usage: GenerationUsage | None = None,
        level: str | None = None,
    ) -> None: ...

    def end(self) -> None: ...


class Tracer(Protocol):
    def start_trace(self, context: TraceContext) -> str | None:
        """Open a trace for a sampled run and return its id, or None when deferred."""
        ...

    def span(
        self,
        run_id: uuid.UUID,
        name: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> TraceSpan: ...

    def generation(
        self,
        run_id: uuid.UUID,
        name: str,
        *,
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TraceGeneration: ...

    def finish_trace(
        self,
        run_id: uuid.UUID,
        *,
        status: str,
        escalated: bool,
        metadata: dict[str, Any] | None = None,
        output: Any = None,
    ) -> str | None:
        """Finish a run, replaying buffered spans when it must always be traced."""
        ...

    async def aflush(self) -> None: ...

    async def aclose(self) -> None: ...


class NoopSpan:
    def update(
        self,
        *,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        level: str | None = None,
    ) -> None:
        del output, metadata, level

    def end(self) -> None:
        return None


class NoopGeneration:
    def update(
        self,
        *,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        usage: GenerationUsage | None = None,
        level: str | None = None,
    ) -> None:
        del output, metadata, usage, level

    def end(self) -> None:
        return None


_NOOP_SPAN = NoopSpan()
_NOOP_GENERATION = NoopGeneration()


class NoopTracer:
    """Used when Langfuse credentials are absent, sampling is off or in tests."""

    def start_trace(self, context: TraceContext) -> str | None:
        del context
        return None

    def span(
        self,
        run_id: uuid.UUID,
        name: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> TraceSpan:
        del run_id, name, metadata
        return _NOOP_SPAN

    def generation(
        self,
        run_id: uuid.UUID,
        name: str,
        *,
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TraceGeneration:
        del run_id, name, model, metadata
        return _NOOP_GENERATION

    def finish_trace(
        self,
        run_id: uuid.UUID,
        *,
        status: str,
        escalated: bool,
        metadata: dict[str, Any] | None = None,
        output: Any = None,
    ) -> str | None:
        del run_id, status, escalated, metadata, output
        return None

    async def aflush(self) -> None:
        return None

    async def aclose(self) -> None:
        return None
