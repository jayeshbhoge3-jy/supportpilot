"""Guardrail layers L2 (PII masking), L3 (injection screen) and L6 (output rules).

The package is deliberately independent of FastAPI, LangGraph and the adapters so
the unit tests can exercise every rule directly and the graph can compose them
(PRD 10.3).
"""

from __future__ import annotations

from supportpilot.app.guardrails.injection import (
    InjectionVerdict,
    screen_injection,
)
from supportpilot.app.guardrails.pii import (
    MaskOutcome,
    PIISpan,
    contains_pii,
    luhn_valid,
    mask_data,
    mask_for_logs,
    mask_pii,
)

__all__ = [
    "InjectionVerdict",
    "MaskOutcome",
    "PIISpan",
    "contains_pii",
    "luhn_valid",
    "mask_data",
    "mask_for_logs",
    "mask_pii",
    "screen_injection",
]
