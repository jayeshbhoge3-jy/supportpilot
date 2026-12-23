"""Bounded, PII-masked payloads for traces, steps and tool calls (PRD 10.5, 11.1).

The same helper is used by the PostgreSQL step sink and the Langfuse sink so a
payload cannot reach observability storage raw or unbounded.
"""

from __future__ import annotations

import json
from typing import Any

from supportpilot.app.guardrails.pii import mask_data

MAX_TRACE_PAYLOAD_BYTES = 8 * 1024


def bounded_masked_payload(
    value: Any,
    *,
    max_bytes: int = MAX_TRACE_PAYLOAD_BYTES,
) -> Any:
    """Mask PII recursively and guarantee the compact JSON form fits ``max_bytes``."""
    masked = mask_data(value)
    try:
        encoded = json.dumps(masked, ensure_ascii=False, separators=(",", ":"), default=str).encode(
            "utf-8"
        )
    except (TypeError, ValueError):
        masked = mask_data(str(masked))
        encoded = json.dumps(masked, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) <= max_bytes:
        return masked

    preview = encoded[: max(1, max_bytes - 64)].decode("utf-8", errors="ignore")
    while True:
        candidate: dict[str, Any] = {"truncated": True, "preview": preview}
        raw = json.dumps(candidate, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(raw) <= max_bytes or not preview:
            return candidate
        overflow = len(raw) - max_bytes
        step = max(overflow, max(1, len(preview) // 10))
        preview = preview[: max(0, len(preview) - step)]
