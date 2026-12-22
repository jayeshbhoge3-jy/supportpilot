"""Input sanitisation: PII masking and injection screening (PRD 5.1, 10.3).

Phase 7 delegates the heavy lifting to :mod:`supportpilot.app.guardrails`: L2 masks
PII with Presidio pattern recognizers plus regex/Luhn fallback into typed
placeholders such as ``<EMAIL_1>``, and L3 scores prompt-injection heuristics.
The contract stays fail-closed: whitespace-only input raises, over-long input is
truncated at the configured cap, and the raw text is never returned, logged or
persisted. The placeholder-to-original mapping lives only on the in-memory
``MaskOutcome`` and is discarded after this call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from supportpilot.app.guardrails.injection import InjectionClassifier, screen_injection
from supportpilot.app.guardrails.pii import (
    contains_pii as _contains_pii,
)
from supportpilot.app.guardrails.pii import (
    mask_data as _mask_data,
)
from supportpilot.app.guardrails.pii import (
    mask_pii,
)


class SanitizeError(ValueError):
    """Input cannot be safely processed (fail closed)."""


@dataclass(frozen=True)
class SanitizedText:
    text: str
    pii_masked: int
    injection_flags: tuple[str, ...]
    truncated: bool = False
    injection_score: float = 0.0
    injection_risk: str = "none"
    degraded: bool = False
    injection_degraded: bool = False


def contains_pii(text: str) -> bool:
    """True when the text still carries an unmasked email, card, phone or token."""
    return _contains_pii(text)


def sanitize_text(
    raw: str,
    *,
    max_chars: int = 2_000,
    use_presidio: bool = True,
    ner_enabled: bool = False,
    classifier: InjectionClassifier | None = None,
) -> SanitizedText:
    if not raw or not raw.strip():
        raise SanitizeError("message is empty")
    truncated = len(raw) > max_chars
    candidate = raw[:max_chars]
    masked = mask_pii(candidate, use_presidio=use_presidio, ner_enabled=ner_enabled)
    if not masked.text.strip():
        raise SanitizeError("message is empty after masking")
    verdict = screen_injection(masked.text, classifier=classifier)
    flags = list(verdict.flags)
    if truncated:
        flags.append("truncated")
    return SanitizedText(
        text=masked.text.strip(),
        pii_masked=masked.masked_count,
        injection_flags=tuple(dict.fromkeys(flags)),
        truncated=truncated,
        injection_score=verdict.score,
        injection_risk=verdict.risk,
        degraded=masked.degraded,
        injection_degraded=verdict.degraded,
    )


def mask_data(value: Any, *, depth: int = 0) -> Any:
    """Recursively mask strings inside a JSON-like structure (for trace payloads)."""
    return _mask_data(value, depth=depth)
