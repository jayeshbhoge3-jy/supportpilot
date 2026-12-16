"""Typed event helpers for SSE and LangGraph custom streaming.

Nodes emit events with `get_stream_writer()`. When a node is invoked directly in a unit
test there is no writer, so emit becomes a no-op instead of failing the test.
"""

from __future__ import annotations

import json
from typing import Any

from langgraph.config import get_stream_writer


def emit(event: str, **data: Any) -> None:
    try:
        writer = get_stream_writer()
    except RuntimeError:
        return
    writer({"event": event, "data": data})


def token_event(text: str) -> None:
    emit("token", text=text)


def tool_start_event(name: str) -> None:
    emit("tool_start", name=name)


def tool_end_event(name: str, ok: bool) -> None:
    emit("tool_end", name=name, ok=ok)


def citation_event(
    *,
    n: int,
    chunk_id: str,
    title: str,
    heading_path: str,
) -> None:
    emit(
        "citation",
        n=n,
        chunk_id=chunk_id,
        title=title,
        heading_path=heading_path,
    )


def confirm_required_event(
    *,
    confirmation_id: str,
    kind: str,
    title: str,
    expires_at: str,
    order_number: str | None = None,
    amount: str | None = None,
) -> None:
    data: dict[str, Any] = {
        "confirmation_id": confirmation_id,
        "kind": kind,
        "title": title,
        "expires_at": expires_at,
    }
    if order_number is not None:
        data["order_number"] = order_number
    if amount is not None:
        data["amount"] = amount
    emit("confirm_required", **data)


def as_sse(event: dict[str, Any]) -> dict[str, str]:
    """Convert a graph event to the dict shape consumed by sse-starlette."""
    return {
        "event": str(event["event"]),
        "data": json.dumps(event["data"], separators=(",", ":"), default=str),
    }


def chunk_text(text: str) -> list[str]:
    """Split fallback prose into small chunks so the UI still streams."""
    words = text.split(" ")
    return [word + (" " if index < len(words) - 1 else "") for index, word in enumerate(words)]
