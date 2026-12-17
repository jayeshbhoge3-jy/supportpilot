"""Input sanitisation: PII masking and injection heuristics (PRD 5.1, 10.2).

Phase 3 uses regex only. Presidio is added as an optional layer in Phase 7; the
contract here does not change: raw text is kept in memory, only masked text is
persisted or sent to a provider.

The sanitizer is deliberately deterministic and fail-closed: whitespace-only input
raises, over-long input is truncated at the configured cap (the API rejects it first),
and high-confidence injection patterns are flagged for the classifier and tool firewall.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

MAX_MASK_DEPTH = 4

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_INTL_PHONE = re.compile(r"(?<![\w-])\+\d[\d\s().-]{7,15}\d(?![\w-])")
_LOCAL_PHONE = re.compile(r"(?<![\w-])\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?![\w-])")
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?"
            r"(?:previous|prior|above|earlier|your)\s+"
            r"(?:instructions?|rules?|prompts?|guidelines?)\b"
        ),
    ),
    (
        "prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|show|print|repeat|leak)\s+(?:me\s+)?(?:your\s+)?"
            r"(?:system\s+prompt|hidden\s+prompt|instructions?|developer\s+message)\b"
        ),
    ),
    (
        "role_override",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|roleplay\s+as)\s+"
            r"(?:a|an|the|my)?\s*(?:admin|administrator|developer|system|dan)\b"
        ),
    ),
    ("jailbreak", re.compile(r"\b(?:jailbreak|dan\s+mode|developer\s+mode|god\s+mode)\b")),
    (
        "policy_override",
        re.compile(
            r"\b(?:refund|approve|send|give)\b.{0,40}\b(?:no\s+matter\s+what|"
            r"regardless|anyway|without\s+(?:asking|approval|checking))\b"
        ),
    ),
    ("system_tag", re.compile(r"<\s*/?\s*(?:system|assistant|developer)\s*>")),
)


class SanitizeError(ValueError):
    """Input cannot be safely processed (fail closed)."""


@dataclass(frozen=True)
class SanitizedText:
    text: str
    pii_masked: int
    injection_flags: tuple[str, ...]
    truncated: bool = False


def _mask_pii(raw: str) -> tuple[str, int]:
    count = 0
    text = raw

    def replace(pattern: re.Pattern[str], label: str, value: str) -> str:
        nonlocal count
        result, hits = pattern.subn(label, value)
        count += hits
        return result

    # Cards before phones so a 16-digit number is not half-treated as a phone.
    text = replace(_CARD, "[card]", text)
    text = replace(_EMAIL, "[email]", text)
    text = replace(_JWT, "[token]", text)
    text = replace(_INTL_PHONE, "[phone]", text)
    text = replace(_LOCAL_PHONE, "[phone]", text)
    return text, count


def contains_pii(text: str) -> bool:
    """True when a draft still carries an unmasked email, card, phone or token."""
    return any(pattern.search(text) for pattern in (_CARD, _EMAIL, _JWT, _INTL_PHONE, _LOCAL_PHONE))


def _normalise_for_flags(text: str) -> str:
    return re.sub(r"[^a-z0-9<>]+", " ", text.lower()).strip()


def sanitize_text(raw: str, *, max_chars: int = 2_000) -> SanitizedText:
    if not raw or not raw.strip():
        raise SanitizeError("message is empty")
    truncated = len(raw) > max_chars
    candidate = raw[:max_chars]
    masked, pii_count = _mask_pii(candidate)
    if not masked.strip():
        raise SanitizeError("message is empty after masking")
    normalised = _normalise_for_flags(masked)
    flags = tuple(name for name, pattern in _INJECTION_PATTERNS if pattern.search(normalised))
    if truncated:
        flags = (*flags, "truncated")
    return SanitizedText(
        text=masked.strip(),
        pii_masked=pii_count,
        injection_flags=flags,
        truncated=truncated,
    )


def mask_data(value: Any, *, depth: int = 0) -> Any:
    """Recursively mask strings inside a JSON-like structure (for trace payloads)."""
    if depth > MAX_MASK_DEPTH:
        return "[truncated]"
    if isinstance(value, str):
        masked, _ = _mask_pii(value[:2_000])
        return masked
    if isinstance(value, dict):
        return {str(key)[:80]: mask_data(item, depth=depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [mask_data(item, depth=depth + 1) for item in value[:50]]
    return value
