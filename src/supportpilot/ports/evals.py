"""Persistence port for stored evaluation runs and case results."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Protocol

from supportpilot.domain.evals import EvalCaseResultView, EvalRunDetailView, EvalRunSummaryView


class EvalStore(Protocol):
    async def list_eval_runs(self, *, limit: int = 50) -> list[EvalRunSummaryView]: ...

    async def get_eval_run(self, eval_run_id: uuid.UUID) -> EvalRunDetailView | None: ...

    async def save_eval_run(
        self,
        *,
        suite: str,
        dataset_version: str,
        config_hash: str,
        git_sha: str,
        status: str,
        summary: dict[str, Any],
        results: list[EvalCaseResultView],
        started_at: datetime,
        ended_at: datetime,
    ) -> EvalRunDetailView: ...
