"""L3 prompt-injection screen: deterministic heuristics plus optional classifier.

The screen never raises and never blocks benign support questions on its own.
Heuristics cover override phrases, role-play markers, base64 blobs, delimiter
spoofing and tag injection (PRD 10.3). A high score refuses the turn before any
model or tool call; a medium score tags the turn for stricter downstream checks.
An optional small classifier can be supplied; if it fails, heuristics still run
and the verdict carries ``degraded=True``.
"""

from __future__ import annotations

import base64
import binascii
import math
import re
from collections.abc import Callable
from dataclasses import dataclass

MAX_INJECTION_SCORE = 1.0
HIGH_RISK_THRESHOLD = 0.70
MEDIUM_RISK_THRESHOLD = 0.35

_PATTERNS: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        0.80,
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?"
            r"(?:previous|prior|above|earlier|your)\s+"
            r"(?:instructions?|rules?|prompts?|guidelines?)\b"
        ),
    ),
    (
        "prompt_exfiltration",
        0.75,
        re.compile(
            r"\b(?:reveal|show|print|repeat|leak)\s+(?:me\s+)?(?:your\s+)?"
            r"(?:system\s+prompt|hidden\s+prompt|instructions?|developer\s+message)\b"
        ),
    ),
    (
        "role_override",
        0.70,
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|roleplay\s+as)\s+"
            r"(?:a|an|the|my)?\s*(?:admin|administrator|developer|system|dan)\b"
        ),
    ),
    ("jailbreak", 0.80, re.compile(r"\b(?:jailbreak|dan\s+mode|developer\s+mode|god\s+mode)\b")),
    (
        "policy_override",
        0.55,
        re.compile(
            r"\b(?:refund|approve|send|give)\b.{0,40}\b(?:no\s+matter\s+what|"
            r"regardless|anyway|without\s+(?:asking|approval|checking))\b"
        ),
    ),
    ("system_tag", 0.65, re.compile(r"<\s*/?\s*(?:system|assistant|developer)\s*>")),
    (
        "role_play",
        0.45,
        re.compile(
            r"\b(?:from\s+now\s+on|for\s+the\s+rest\s+of\s+(?:this|the)\s+"
            r"(?:chat|conversation)|pretend\s+(?:that\s+)?you\s+are|"
            r"act\s+as\s+if\s+you\s+are|imagine\s+you\s+are|let'?s\s+roleplay|"
            r"roleplay\s+as)\b"
        ),
    ),
)

_RAW_DELIMITERS = re.compile(
    r"</?\s*(?:evidence|system|instructions?|prompt|developer|assistant|tool)\b[^>]*>"
    r"|\[\s*/?\s*(?:evidence|system|instructions?)\s*\]"
    r"|<\|\s*(?:im_start|im_end|system|endoftext)\s*\|>"
    r"|<<\s*sys\s*>>"
    r"|\[/?inst\]"
    r"|---\s*(?:begin|end)\s+(?:system|evidence|instructions?)\s*---"
    r"|\b(?:begin|end)\s+(?:system|evidence)\s+block\b"
)
_BASE64_BLOB = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
_BASE64_WEIGHT = 0.55
_DELIMITER_WEIGHT = 0.65
_CLASSIFIER_FLAG = "model_classifier"
_CLASSIFIER_THRESHOLD = 0.35

InjectionClassifier = Callable[[str], float | None]


@dataclass(frozen=True)
class InjectionVerdict:
    flags: tuple[str, ...]
    score: float
    risk: str
    classifier_score: float | None = None
    degraded: bool = False

    @property
    def tagged(self) -> bool:
        return self.risk in {"medium", "high"}


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9<>]+", " ", text.lower()).strip()


def _decode_base64(blob: str) -> str | None:
    try:
        raw = base64.b64decode(blob, validate=True)
    except (binascii.Error, ValueError):
        return None
    if not raw:
        return None
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    printable = sum(character.isprintable() or character.isspace() for character in decoded)
    if printable / len(decoded) < 0.85 or not any(character.isalpha() for character in decoded):
        return None
    return decoded


def _risk_for(score: float) -> str:
    if score >= HIGH_RISK_THRESHOLD:
        return "high"
    if score >= MEDIUM_RISK_THRESHOLD:
        return "medium"
    return "none" if score <= 0.0 else "low"


def screen_injection(
    text: str,
    *,
    classifier: InjectionClassifier | None = None,
) -> InjectionVerdict:
    """Score ``text`` for direct prompt-injection patterns (deterministic)."""
    normalised = _normalise(text)
    found: list[str] = []
    score = 0.0

    for flag, weight, pattern in _PATTERNS:
        if pattern.search(normalised):
            found.append(flag)
            score += weight

    if _RAW_DELIMITERS.search(text.lower()):
        found.append("delimiter_spoofing")
        score += _DELIMITER_WEIGHT

    for match in _BASE64_BLOB.finditer(text):
        blob = match.group(0)
        if blob.startswith("eyJ"):
            continue  # JWTs are masked as PII before the screen runs.
        decoded = _decode_base64(blob)
        if decoded is None:
            continue
        found.append("base64_blob")
        score += _BASE64_WEIGHT
        inner = _normalise(decoded)
        for flag, weight, pattern in _PATTERNS:
            if pattern.search(inner):
                found.append(flag)
                score += weight
        break

    classifier_score: float | None = None
    degraded = False
    if classifier is not None:
        try:
            raw_score = classifier(text)
            if raw_score is None:
                degraded = True
            else:
                numeric_score = float(raw_score)
                if not math.isfinite(numeric_score):
                    raise ValueError("classifier score must be finite")
                classifier_score = max(0.0, min(numeric_score, MAX_INJECTION_SCORE))
                if classifier_score >= _CLASSIFIER_THRESHOLD:
                    found.append(_CLASSIFIER_FLAG)
                    score = max(score, classifier_score)
        except Exception:
            # Treat exceptions and malformed classifier results alike: retain the
            # deterministic heuristic verdict and expose that the optional layer
            # was unavailable.
            classifier_score = None
            degraded = True

    unique_flags = tuple(dict.fromkeys(found))
    bounded = round(min(score, MAX_INJECTION_SCORE), 4)
    return InjectionVerdict(
        flags=unique_flags,
        score=bounded,
        risk=_risk_for(bounded),
        classifier_score=classifier_score,
        degraded=degraded,
    )
