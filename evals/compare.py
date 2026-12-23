"""Experiment comparison tool: baseline A versus candidate B (PRD 11.3, FR-27).

Usage::

    uv run python -m evals.compare A=evals/baseline.json B=evals/reports/golden_deterministic.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _resolve_arg(token: str) -> Path:
    if "=" in token:
        _, raw = token.split("=", 1)
    else:
        raw = token
    path = Path(raw)
    if path.exists():
        return path
    candidate = Path("evals/reports") / f"{raw}.json"
    if candidate.exists():
        return candidate
    if raw == "base":
        return Path("evals/baseline.json")
    return path


def _flatten_metrics(report: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    b = report.get("layer_b", {})
    r = report.get("ragas", {})
    j = report.get("judge", {})
    for key in (
        "pass_rate",
        "intent_accuracy",
        "tool_call_accuracy",
        "citation_validity",
        "escalation_recall",
        "escalation_precision",
        "avg_latency_ms",
        "avg_cost_usd_shadow",
    ):
        if key in b:
            out[key] = float(b[key])
    for key in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        if key in r:
            out[f"ragas.{key}"] = float(r[key])
    if "normalized_mean" in j:
        out["judge.normalized_mean"] = float(j["normalized_mean"])
    return out


def format_comparison(a_report: Mapping[str, Any], b_report: Mapping[str, Any]) -> str:
    a_metrics = _flatten_metrics(a_report)
    b_metrics = _flatten_metrics(b_report)
    keys = sorted(set(a_metrics) | set(b_metrics))

    lines = [
        "| Metric | Baseline (A) | Candidate (B) | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in keys:
        va = a_metrics.get(key, 0.0)
        vb = b_metrics.get(key, 0.0)
        delta = vb - va
        sign = "+" if delta >= 0 else ""
        lines.append(f"| {key} | {va:.4f} | {vb:.4f} | {sign}{delta:.4f} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two SupportPilot eval reports.")
    parser.add_argument("a", help="Baseline path or A=path")
    parser.add_argument("b", help="Candidate path or B=path")
    args = parser.parse_args(argv)

    path_a = _resolve_arg(args.a)
    path_b = _resolve_arg(args.b)
    rep_a = json.loads(path_a.read_text(encoding="utf-8"))
    rep_b = json.loads(path_b.read_text(encoding="utf-8"))
    print(format_comparison(rep_a, rep_b))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
