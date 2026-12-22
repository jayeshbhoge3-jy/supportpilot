"""L2 PII masking: Presidio pattern recognizers plus regex/Luhn fallback (PRD 10.3).

Presidio's default `AnalyzerEngine()` downloads a large spaCy model at first use.
That is unacceptable for tests and CI, so the primary engine is explicitly
model-free: a `NoOpNlpEngine` with Presidio's pattern recognizers (email, phone,
credit card, IBAN, SSN, IP). Regex detectors always run as well and cover
JWTs/tokens and common phone/card formats with Luhn validation.

When Presidio (or an optional spaCy NER model for PERSON/LOCATION) is not
available, masking still runs in regex-only mode and reports `degraded=True`.
Raw values are replaced by typed placeholders such as `<EMAIL_1>`; the
placeholder-to-original mapping exists only on the in-memory `MaskOutcome` for
this turn and is never returned by `sanitize_text`, logged, or persisted.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

MAX_MASK_DEPTH = 4
MAX_MASK_CHARS = 2_000
MAX_LOG_CHARS = 500
MAX_LOG_INPUT_CHARS = 10_000

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_INTL_PHONE = re.compile(r"(?<![\w-])\+\d[\d\s().-]{7,15}\d(?![\w-])")
_LOCAL_PHONE = re.compile(r"(?<![\w-])\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?![\w-])")
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")

_REGEX_DETECTORS: tuple[tuple[str, re.Pattern[str], int], ...] = (
    ("TOKEN", _JWT, 100),
    ("EMAIL", _EMAIL, 90),
    ("CREDIT_CARD", _CARD, 80),
    ("SSN", _SSN, 70),
    ("PHONE", _INTL_PHONE, 60),
    ("PHONE", _LOCAL_PHONE, 60),
)

_PRESIDIO_ENTITY_MAP: dict[str, tuple[str, int]] = {
    "EMAIL_ADDRESS": ("EMAIL", 90),
    "PHONE_NUMBER": ("PHONE", 60),
    "CREDIT_CARD": ("CREDIT_CARD", 80),
    "IBAN_CODE": ("IBAN", 55),
    "US_SSN": ("SSN", 70),
    "IP_ADDRESS": ("IP", 50),
    "PERSON": ("PERSON", 30),
    "LOCATION": ("LOCATION", 20),
}
_PATTERN_ENTITIES = (
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "IBAN_CODE",
    "US_SSN",
    "IP_ADDRESS",
)
_NER_ENTITIES = ("PERSON", "LOCATION")

_ANALYZER_LOCK = threading.Lock()


@dataclass(frozen=True)
class PIISpan:
    entity_type: str
    start: int
    end: int
    score: float
    priority: int


@dataclass(frozen=True)
class MaskOutcome:
    """Result of masking one string. `mapping` stays in memory for this call only."""

    text: str
    masked_count: int
    placeholders: tuple[str, ...]
    entity_types: tuple[str, ...]
    degraded: bool
    mapping: dict[str, str] = field(default_factory=dict)


def luhn_valid(digits: str) -> bool:
    """True when a digit string passes the Luhn check (cards, some IDs)."""
    if not digits or not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    total = 0
    parity = len(digits) % 2
    for index, char in enumerate(digits):
        value = int(char)
        if index % 2 == parity:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _valid_ssn(value: str) -> bool:
    area, group, serial = value.split("-")
    return (
        area not in {"000", "666"}
        and not area.startswith("9")
        and group != "00"
        and serial != "0000"
    )


@lru_cache(maxsize=1)
def _pattern_analyzer() -> Any | None:
    """Build the model-free Presidio analyzer once; None when unavailable."""
    with _ANALYZER_LOCK:
        try:
            from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
            from presidio_analyzer.nlp_engine import NoOpNlpEngine
            from presidio_analyzer.predefined_recognizers import (
                CreditCardRecognizer,
                EmailRecognizer,
                IbanRecognizer,
                IpRecognizer,
                PhoneRecognizer,
                UsSsnRecognizer,
            )

            recognizers = [
                EmailRecognizer(),
                PhoneRecognizer(),
                CreditCardRecognizer(),
                IbanRecognizer(),
                UsSsnRecognizer(),
                IpRecognizer(),
            ]
            registry = RecognizerRegistry(recognizers=recognizers, supported_languages=["en"])
            nlp_engine = NoOpNlpEngine(models=[{"lang_code": "en", "model_name": "no_op"}])
            return AnalyzerEngine(
                registry=registry,
                nlp_engine=nlp_engine,
                supported_languages=["en"],
            )
        except Exception:
            return None


@lru_cache(maxsize=1)
def _ner_analyzer() -> Any | None:
    """Optional spaCy NER engine for PERSON/LOCATION when a model is installed."""
    with _ANALYZER_LOCK:
        try:
            import spacy
            from presidio_analyzer import AnalyzerEngine
            from presidio_analyzer.nlp_engine import SpacyNlpEngine

            model = next(
                (
                    name
                    for name in ("en_core_web_sm", "en_core_web_lg")
                    if spacy.util.is_package(name)
                ),
                None,
            )
            if model is None:
                return None
            nlp_engine = SpacyNlpEngine(models=[{"lang_code": "en", "model_name": model}])
            return AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
        except Exception:
            return None


def _presidio_spans(
    text: str, *, use_presidio: bool, ner_enabled: bool
) -> tuple[list[PIISpan], bool]:
    """Return Presidio spans and whether masking is running in degraded mode."""
    if not use_presidio:
        return [], True
    analyzer = _pattern_analyzer()
    if analyzer is None:
        return [], True

    spans: list[PIISpan] = []
    try:
        results = analyzer.analyze(
            text=text,
            language="en",
            entities=list(_PATTERN_ENTITIES),
            score_threshold=0.5,
        )
        for result in results:
            mapped = _PRESIDIO_ENTITY_MAP.get(str(result.entity_type))
            if mapped is None:
                continue
            entity_type, priority = mapped
            value = text[int(result.start) : int(result.end)]
            if entity_type == "SSN" and not _valid_ssn(value):
                continue
            if entity_type == "CREDIT_CARD" and not luhn_valid(re.sub(r"\D", "", value)):
                continue
            spans.append(
                PIISpan(
                    entity_type=entity_type,
                    start=int(result.start),
                    end=int(result.end),
                    score=float(result.score),
                    priority=priority,
                )
            )
    except Exception:
        return [], True

    degraded = not ner_enabled
    if ner_enabled:
        ner = _ner_analyzer()
        if ner is None:
            degraded = True
        else:
            try:
                results = ner.analyze(
                    text=text,
                    language="en",
                    entities=list(_NER_ENTITIES),
                    score_threshold=0.5,
                )
                for result in results:
                    mapped = _PRESIDIO_ENTITY_MAP.get(str(result.entity_type))
                    if mapped is None:
                        continue
                    entity_type, priority = mapped
                    spans.append(
                        PIISpan(
                            entity_type=entity_type,
                            start=int(result.start),
                            end=int(result.end),
                            score=float(result.score),
                            priority=priority,
                        )
                    )
            except Exception:
                degraded = True
    return spans, degraded


def _dedupe_spans(spans: list[PIISpan]) -> list[PIISpan]:
    ordered = sorted(
        spans,
        key=lambda span: (-span.priority, -(span.end - span.start), -span.score, span.start),
    )
    selected: list[PIISpan] = []
    for span in ordered:
        if any(span.start < other.end and other.start < span.end for other in selected):
            continue
        selected.append(span)
    return sorted(selected, key=lambda span: span.start)


def _detect(text: str, *, use_presidio: bool, ner_enabled: bool) -> tuple[list[PIISpan], bool]:
    spans: list[PIISpan] = []
    for entity_type, pattern, priority in _REGEX_DETECTORS:
        for match in pattern.finditer(text):
            value = match.group(0)
            if entity_type == "CREDIT_CARD":
                digits = re.sub(r"\D", "", value)
                if not luhn_valid(digits):
                    continue
            if entity_type == "SSN" and not _valid_ssn(value):
                continue
            spans.append(
                PIISpan(
                    entity_type=entity_type,
                    start=match.start(),
                    end=match.end(),
                    score=1.0,
                    priority=priority,
                )
            )
    presidio_spans, degraded = _presidio_spans(
        text, use_presidio=use_presidio, ner_enabled=ner_enabled
    )
    spans.extend(presidio_spans)
    return _dedupe_spans(spans), degraded


def mask_pii(
    text: str,
    *,
    use_presidio: bool = True,
    ner_enabled: bool = False,
) -> MaskOutcome:
    """Replace detected PII with typed placeholders such as `<EMAIL_1>`."""
    spans, degraded = _detect(text, use_presidio=use_presidio, ner_enabled=ner_enabled)
    if not spans:
        return MaskOutcome(
            text=text,
            masked_count=0,
            placeholders=(),
            entity_types=(),
            degraded=degraded,
        )

    counters: dict[str, int] = {}
    placeholders: list[str] = []
    mapping: dict[str, str] = {}
    pieces: list[str] = []
    cursor = 0
    for span in spans:
        pieces.append(text[cursor : span.start])
        counters[span.entity_type] = counters.get(span.entity_type, 0) + 1
        placeholder = f"<{span.entity_type}_{counters[span.entity_type]}>"
        mapping[placeholder] = text[span.start : span.end]
        placeholders.append(placeholder)
        pieces.append(placeholder)
        cursor = span.end
    pieces.append(text[cursor:])
    return MaskOutcome(
        text="".join(pieces),
        masked_count=len(spans),
        placeholders=tuple(placeholders),
        entity_types=tuple(dict.fromkeys(span.entity_type for span in spans)),
        degraded=degraded,
        mapping=mapping,
    )


def contains_pii(text: str) -> bool:
    """True when the text still carries an unmasked email, phone, card, token, etc."""
    spans, _ = _detect(text, use_presidio=True, ner_enabled=False)
    return bool(spans)


def mask_data(value: Any, *, depth: int = 0) -> Any:
    """Recursively mask strings inside a JSON-like structure (traces, tool results)."""
    if depth > MAX_MASK_DEPTH:
        return "[truncated]"
    if isinstance(value, str):
        masked = mask_pii(value[:MAX_MASK_CHARS])
        return masked.text
    if isinstance(value, dict):
        return {
            mask_pii(str(key)[:80]).text: mask_data(item, depth=depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [mask_data(item, depth=depth + 1) for item in value[:50]]
    return value


def mask_for_logs(value: Any, *, depth: int = 0) -> Any:
    """Mask and truncate a log payload (PRD 10.5: masked text, max 500 chars)."""
    if depth > MAX_MASK_DEPTH:
        return "[truncated]"
    if isinstance(value, str):
        candidate = value[:MAX_LOG_INPUT_CHARS]
        masked = mask_pii(candidate)
        return masked.text[:MAX_LOG_CHARS]
    if isinstance(value, dict):
        return {
            mask_pii(str(key)[:80]).text: mask_for_logs(item, depth=depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [mask_for_logs(item, depth=depth + 1) for item in value[:50]]
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    return mask_for_logs(str(value), depth=depth + 1)
