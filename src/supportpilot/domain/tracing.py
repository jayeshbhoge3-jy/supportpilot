"""Framework-free trace value objects (PRD 11.1, FR-28)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class TraceContext:
    """Identity attached to the root trace before a graph run starts."""

    run_id: uuid.UUID
    conversation_id: uuid.UUID
    customer_id: uuid.UUID
    config_hash: str
    prompt_version: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GenerationUsage:
    """Token and shadow-cost accounting for one model call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd_shadow: Decimal = Decimal("0")
    provider: str = ""
    model: str = ""
    latency_ms: int = 0
