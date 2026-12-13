"""Tool-call JSON parsing and the one-repair-pass shim (PRD 7.3, 5.6).

Free models sometimes emit near-JSON: code fences, single quotes, trailing commas.
Strict parse first, then exactly one local repair attempt, then a typed failure.
Repair is deterministic and offline; no extra model call is spent.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

from supportpilot.domain.llm import ToolCallParseError

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_SMART_QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})


def _repair_once(raw: str) -> str:
    text = raw.translate(_SMART_QUOTES).strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    return _TRAILING_COMMA.sub(r"\1", text)


def parse_tool_arguments(raw: str, *, tool_name: str = "unknown") -> dict[str, Any]:
    """Parse tool arguments, attempting one repair pass before failing the step."""
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as first_error:
        repaired = _repair_once(raw)
        try:
            parsed = json.loads(repaired)
        except json.JSONDecodeError:
            # Python dict literals are a common model mistake and are safe to evaluate.
            try:
                literal = ast.literal_eval(repaired)
            except (ValueError, SyntaxError):
                raise ToolCallParseError(tool_name, raw, first_error.msg) from first_error
            if not isinstance(literal, dict):
                raise ToolCallParseError(
                    tool_name, raw, "tool arguments must be a JSON object"
                ) from first_error
            parsed = literal
    if not isinstance(parsed, dict):
        raise ToolCallParseError(tool_name, raw, "tool arguments must be a JSON object")
    return parsed
