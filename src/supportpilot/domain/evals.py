"""Domain value objects for evaluation runs and per-case results (PRD 11.3, FR-38)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class EvalRunSummaryView:
    id: uuid.UUID
    suite: str
    dataset_version: str
    config_hash: str
    git_sha: str
    status: str
    summary: dict[str, Any] = field(default_factory=dict)
    started_at: datetime | None = None
    ended_at: datetime | None = None


@dataclass(frozen=True)
class EvalCaseResultView:
    case_id: str
    metric: str
    score: float | None
    passed: bool
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalRunDetailView(EvalRunSummaryView):
    results: tuple[EvalCaseResultView, ...] = ()
