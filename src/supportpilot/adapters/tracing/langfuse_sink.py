"""Langfuse trace sink with sampling, replay buffers and failure isolation.

Design constraints (PRD 11.1, FR-28, ADR-06):
- SDK calls are local and synchronous; the SDK exports in the background. No
  network call is awaited on the request path.
- Every SDK call is wrapped: a Langfuse bug or outage can never fail a request.
- Payloads are PII-masked and capped before they reach the SDK.
- Unsampled runs buffer their span tree; escalated, failed and blocked runs are
  replayed to Langfuse even when they lost the sampling dice.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal

from langfuse import Langfuse, propagate_attributes

from supportpilot.app.security.payload import bounded_masked_payload
from supportpilot.config import Settings
from supportpilot.domain.tracing import GenerationUsage, TraceContext
from supportpilot.logging import get_logger
from supportpilot.ports.tracing import (
    NoopGeneration,
    NoopSpan,
    NoopTracer,
    TraceGeneration,
    Tracer,
    TraceSpan,
)

log = get_logger(__name__)

ROOT_NAME = "supportpilot.turn"
ALWAYS_TRACE_STATUSES = frozenset({"escalated", "failed", "blocked"})
TAGS = ["supportpilot"]


def _clean_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    if not metadata:
        return {}
    masked = bounded_masked_payload(metadata)
    if isinstance(masked, dict):
        return masked
    return {"payload": masked}


def _clean_output(output: Any) -> Any:
    if output is None:
        return None
    return bounded_masked_payload(output)


def _customer_hash(customer_id: uuid.UUID) -> str:
    return hashlib.sha256(f"customer:{customer_id}".encode()).hexdigest()[:32]


@dataclass
class _BufferedEntry:
    index: int
    kind: Literal["span", "generation"]
    name: str
    parent_index: int | None
    metadata: dict[str, Any] = field(default_factory=dict)
    output: Any = None
    usage: GenerationUsage | None = None
    level: str | None = None


@dataclass
class _RunState:
    context: TraceContext
    trace_id: str
    sampled: bool
    root: Any | None = None
    stack: list[Any] = field(default_factory=list)
    entries: list[_BufferedEntry] = field(default_factory=list)


class _LiveSpan:
    def __init__(
        self,
        sink: LangfuseSink,
        state: _RunState,
        observation: Any | None,
        metadata: dict[str, Any],
    ) -> None:
        self._sink = sink
        self._state = state
        self._observation = observation
        self._metadata = metadata

    def update(
        self,
        *,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        level: str | None = None,
    ) -> None:
        observation = self._observation
        if observation is None:
            return
        if metadata:
            cleaned = _clean_metadata(metadata)
            self._metadata.update(cleaned)
        else:
            cleaned = None
        kwargs: dict[str, Any] = {}
        if output is not None:
            kwargs["output"] = _clean_output(output)
        if cleaned is not None:
            kwargs["metadata"] = cleaned
        if level is not None:
            kwargs["level"] = level
        if kwargs:
            self._sink._call("span.update", partial(observation.update, **kwargs))

    def end(self) -> None:
        if self._observation is not None:
            self._sink._call("span.end", self._observation.end)
        if self._state.stack and self._state.stack[-1] is self:
            self._state.stack.pop()


class _LiveGeneration:
    def __init__(
        self,
        sink: LangfuseSink,
        observation: Any | None,
        metadata: dict[str, Any],
    ) -> None:
        self._sink = sink
        self._observation = observation
        self._metadata = metadata

    def update(
        self,
        *,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        usage: GenerationUsage | None = None,
        level: str | None = None,
    ) -> None:
        observation = self._observation
        if observation is None:
            return
        if metadata:
            cleaned = _clean_metadata(metadata)
            self._metadata.update(cleaned)
        else:
            cleaned = None
        kwargs: dict[str, Any] = {}
        if output is not None:
            kwargs["output"] = _clean_output(output)
        if cleaned is not None:
            kwargs["metadata"] = cleaned
        if usage is not None:
            kwargs["usage_details"] = {
                "input": usage.prompt_tokens,
                "output": usage.completion_tokens,
                "total": usage.prompt_tokens + usage.completion_tokens,
            }
            kwargs["cost_details"] = {"total": float(usage.cost_usd_shadow)}
        if level is not None:
            kwargs["level"] = level
        if kwargs:
            self._sink._call(
                "generation.update",
                partial(observation.update, **kwargs),
            )

    def end(self) -> None:
        if self._observation is not None:
            self._sink._call("generation.end", self._observation.end)


class _BufferedSpan:
    def __init__(
        self,
        state: _RunState,
        entry: _BufferedEntry,
    ) -> None:
        self._state = state
        self._entry = entry

    def update(
        self,
        *,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        level: str | None = None,
    ) -> None:
        if metadata:
            self._entry.metadata.update(_clean_metadata(metadata))
        if output is not None:
            self._entry.output = _clean_output(output)
        if level is not None:
            self._entry.level = level

    def end(self) -> None:
        if self._state.stack and self._state.stack[-1] is self:
            self._state.stack.pop()


class _BufferedGeneration:
    def __init__(self, entry: _BufferedEntry) -> None:
        self._entry = entry

    def update(
        self,
        *,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        usage: GenerationUsage | None = None,
        level: str | None = None,
    ) -> None:
        if metadata:
            self._entry.metadata.update(_clean_metadata(metadata))
        if output is not None:
            self._entry.output = _clean_output(output)
        if usage is not None:
            self._entry.usage = usage
        if level is not None:
            self._entry.level = level

    def end(self) -> None:
        return None


class LangfuseSink:
    """Per-run trace handles over an injected Langfuse client."""

    def __init__(
        self,
        client: Any,
        *,
        sample_rate: float = 1.0,
        rng: random.Random | None = None,
    ) -> None:
        self._client = client
        self._sample_rate = max(0.0, min(1.0, float(sample_rate)))
        self._rng = rng or random.Random()  # noqa: S311 - sampling, not crypto
        self._runs: dict[uuid.UUID, _RunState] = {}

    def _call(self, operation: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:
            log.warning(
                "langfuse_call_failed",
                extra={"operation": operation, "error": type(exc).__name__},
            )
            return None

    def _root_metadata(self, context: TraceContext) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "run_id": str(context.run_id),
            "config_hash": context.config_hash,
            "prompt_version": context.prompt_version,
            "customer_id_hash": _customer_hash(context.customer_id),
            **context.metadata,
        }
        return _clean_metadata(metadata)

    def _create_root(self, state: _RunState) -> Any | None:
        context = state.context
        root_metadata = self._root_metadata(context)
        trace_metadata = {
            "config_hash": context.config_hash,
            "prompt_version": context.prompt_version,
            "run_id": str(context.run_id),
        }

        def create() -> Any | None:
            with propagate_attributes(
                user_id=_customer_hash(context.customer_id),
                session_id=str(context.conversation_id),
                metadata=trace_metadata,
                trace_name=ROOT_NAME,
                tags=TAGS,
            ):
                return self._client.start_observation(
                    trace_context={"trace_id": state.trace_id},
                    name=ROOT_NAME,
                    as_type="span",
                    metadata=root_metadata,
                )

        observation = self._call("root.start", create)
        if observation is None:
            return None
        state.root = observation
        return observation

    def start_trace(self, context: TraceContext) -> str | None:
        trace_id = self._call(
            "trace.create_id",
            partial(self._client.create_trace_id, seed=str(context.run_id)),
        )
        if not isinstance(trace_id, str) or not trace_id:
            trace_id = uuid.uuid4().hex
        if self._sample_rate <= 0.0:
            sampled = False
        elif self._sample_rate >= 1.0:
            sampled = True
        else:
            sampled = self._rng.random() < self._sample_rate
        state = _RunState(
            context=context,
            trace_id=trace_id,
            sampled=sampled,
        )
        self._runs[context.run_id] = state
        if not sampled:
            return None
        root = self._create_root(state)
        return trace_id if root is not None else None

    def span(
        self,
        run_id: uuid.UUID,
        name: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> TraceSpan:
        state = self._runs.get(run_id)
        if state is None:
            return NoopSpan()
        clean = _clean_metadata(metadata)
        if state.sampled:
            if state.root is None:
                return NoopSpan()
            parent = state.stack[-1]._observation if state.stack else state.root
            if parent is None:
                return NoopSpan()
            observation = self._call(
                "span.start",
                partial(
                    parent.start_observation,
                    name=name,
                    as_type="span",
                    metadata=clean or None,
                ),
            )
            handle = _LiveSpan(self, state, observation, clean)
            state.stack.append(handle)
            return handle
        parent_index = state.stack[-1]._entry.index if state.stack else None
        entry = _BufferedEntry(
            index=len(state.entries),
            kind="span",
            name=name,
            parent_index=parent_index,
            metadata=dict(clean),
        )
        state.entries.append(entry)
        buffered = _BufferedSpan(state, entry)
        state.stack.append(buffered)
        return buffered

    def generation(
        self,
        run_id: uuid.UUID,
        name: str,
        *,
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TraceGeneration:
        state = self._runs.get(run_id)
        if state is None:
            return NoopGeneration()
        clean = _clean_metadata(metadata)
        if state.sampled:
            if state.root is None:
                return NoopGeneration()
            parent = state.stack[-1]._observation if state.stack else state.root
            if parent is None:
                return NoopGeneration()
            kwargs: dict[str, Any] = {
                "name": name,
                "as_type": "generation",
            }
            if clean:
                kwargs["metadata"] = clean
            if model:
                kwargs["model"] = model
            observation = self._call(
                "generation.start",
                partial(parent.start_observation, **kwargs),
            )
            return _LiveGeneration(self, observation, clean)
        parent_index = state.stack[-1]._entry.index if state.stack else None
        entry = _BufferedEntry(
            index=len(state.entries),
            kind="generation",
            name=name,
            parent_index=parent_index,
            metadata=dict(clean),
        )
        state.entries.append(entry)
        return _BufferedGeneration(entry)

    def _apply_buffered_generation(
        self,
        observation: Any,
        entry: _BufferedEntry,
    ) -> None:
        kwargs: dict[str, Any] = {}
        if entry.output is not None:
            kwargs["output"] = entry.output
        if entry.metadata:
            kwargs["metadata"] = entry.metadata
        if entry.usage is not None:
            usage = entry.usage
            kwargs["usage_details"] = {
                "input": usage.prompt_tokens,
                "output": usage.completion_tokens,
                "total": usage.prompt_tokens + usage.completion_tokens,
            }
            kwargs["cost_details"] = {"total": float(usage.cost_usd_shadow)}
        if entry.level is not None:
            kwargs["level"] = entry.level
        if kwargs:
            self._call(
                "replay.generation.update",
                partial(observation.update, **kwargs),
            )

    def _replay(self, state: _RunState) -> None:
        if state.root is None:
            return
        observations: dict[int, Any] = {}
        created: list[tuple[_BufferedEntry, Any]] = []
        for entry in state.entries:
            parent = (
                observations.get(entry.parent_index)
                if entry.parent_index is not None
                else state.root
            )
            if parent is None:
                parent = state.root
            if entry.kind == "span":
                kwargs: dict[str, Any] = {"name": entry.name, "as_type": "span"}
                if entry.metadata:
                    kwargs["metadata"] = entry.metadata
                observation = self._call(
                    "replay.span.start",
                    partial(parent.start_observation, **kwargs),
                )
                if observation is None:
                    continue
                observations[entry.index] = observation
                created.append((entry, observation))
                update_kwargs: dict[str, Any] = {}
                if entry.output is not None:
                    update_kwargs["output"] = entry.output
                if entry.level is not None:
                    update_kwargs["level"] = entry.level
                if update_kwargs:
                    self._call(
                        "replay.span.update",
                        partial(observation.update, **update_kwargs),
                    )
            else:
                kwargs = {"name": entry.name, "as_type": "generation"}
                if entry.metadata:
                    kwargs["metadata"] = entry.metadata
                observation = self._call(
                    "replay.generation.start",
                    partial(parent.start_observation, **kwargs),
                )
                if observation is None:
                    continue
                observations[entry.index] = observation
                created.append((entry, observation))
                self._apply_buffered_generation(observation, entry)
        for entry, observation in reversed(created):
            operation = "replay.span.end" if entry.kind == "span" else "replay.generation.end"
            self._call(operation, observation.end)

    def _finish_root(
        self,
        state: _RunState,
        *,
        status: str,
        escalated: bool,
        metadata: dict[str, Any] | None,
        output: Any,
    ) -> None:
        root = state.root
        if root is None:
            return
        final_metadata = {
            **_clean_metadata(metadata),
            "status": status,
            "escalated": escalated,
        }
        kwargs: dict[str, Any] = {"metadata": final_metadata}
        if output is not None:
            kwargs["output"] = _clean_output(output)
        self._call("root.update", partial(root.update, **kwargs))
        self._call("root.end", root.end)

    def finish_trace(
        self,
        run_id: uuid.UUID,
        *,
        status: str,
        escalated: bool,
        metadata: dict[str, Any] | None = None,
        output: Any = None,
    ) -> str | None:
        state = self._runs.pop(run_id, None)
        if state is None:
            return None
        always_trace = escalated or status in ALWAYS_TRACE_STATUSES
        if state.sampled:
            if state.root is None:
                return None
            self._finish_root(
                state,
                status=status,
                escalated=escalated,
                metadata=metadata,
                output=output,
            )
            return state.trace_id
        if not always_trace:
            return None
        root = self._create_root(state)
        if root is None:
            return None
        self._replay(state)
        self._finish_root(
            state,
            status=status,
            escalated=escalated,
            metadata=metadata,
            output=output,
        )
        return state.trace_id

    async def aflush(self) -> None:
        flush = getattr(self._client, "flush", None)
        if flush is None:
            return
        try:
            await asyncio.to_thread(flush)
        except Exception as exc:
            log.warning(
                "langfuse_call_failed",
                extra={"operation": "flush", "error": type(exc).__name__},
            )

    async def aclose(self) -> None:
        shutdown = getattr(self._client, "shutdown", None)
        if shutdown is None:
            return
        try:
            await asyncio.to_thread(shutdown)
        except Exception as exc:
            log.warning(
                "langfuse_call_failed",
                extra={"operation": "shutdown", "error": type(exc).__name__},
            )


def build_tracer(settings: Settings) -> Tracer:
    """Create a Langfuse sink when credentials exist, otherwise a no-op tracer."""
    public_key = (settings.langfuse_public_key or "").strip()
    secret = settings.langfuse_secret_key
    secret_key = secret.get_secret_value().strip() if secret is not None else ""
    if not public_key or not secret_key:
        return NoopTracer()
    try:
        client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            host=settings.langfuse_host,
        )
    except Exception as exc:
        log.warning(
            "langfuse_disabled",
            extra={"error": type(exc).__name__},
        )
        return NoopTracer()
    return LangfuseSink(client, sample_rate=settings.trace_sample_rate)


__all__ = ["ALWAYS_TRACE_STATUSES", "ROOT_NAME", "LangfuseSink", "build_tracer"]
