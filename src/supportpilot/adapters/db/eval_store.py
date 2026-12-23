"""PostgreSQL repository for evaluation runs and case results (PRD 4.3, FR-38)."""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from supportpilot.adapters.db.models import EvalResult, EvalRun
from supportpilot.domain.evals import EvalCaseResultView, EvalRunDetailView, EvalRunSummaryView


def _summary_view(row: EvalRun) -> EvalRunSummaryView:
    return EvalRunSummaryView(
        id=row.id,
        suite=row.suite,
        dataset_version=row.dataset_version,
        config_hash=row.config_hash,
        git_sha=row.git_sha or "",
        status=row.status,
        summary=dict(row.summary or {}),
        started_at=row.started_at,
        ended_at=row.ended_at,
    )


def _case_view(row: EvalResult) -> EvalCaseResultView:
    return EvalCaseResultView(
        case_id=row.case_id,
        metric=row.metric,
        score=float(row.score) if row.score is not None else None,
        passed=bool(row.passed) if row.passed is not None else False,
        detail=dict(row.detail or {}),
    )


class DbEvalStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._factory = session_factory

    async def list_eval_runs(self, *, limit: int = 50) -> list[EvalRunSummaryView]:
        limit = max(1, min(limit, 100))
        async with self._factory() as session:
            stmt = (
                select(EvalRun).order_by(EvalRun.started_at.desc(), EvalRun.id.desc()).limit(limit)
            )
            rows = list((await session.execute(stmt)).scalars())
            return [_summary_view(row) for row in rows]

    async def get_eval_run(self, eval_run_id: uuid.UUID) -> EvalRunDetailView | None:
        async with self._factory() as session:
            row = await session.get(EvalRun, eval_run_id)
            if row is None:
                return None
            res_stmt = (
                select(EvalResult)
                .where(EvalResult.eval_run_id == eval_run_id)
                .order_by(EvalResult.case_id.asc(), EvalResult.metric.asc())
            )
            results = list((await session.execute(res_stmt)).scalars())
            summary = _summary_view(row)
            return EvalRunDetailView(
                **summary.__dict__,
                results=tuple(_case_view(item) for item in results),
            )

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
    ) -> EvalRunDetailView:
        async with self._factory() as session, session.begin():
            run = EvalRun(
                suite=suite,
                dataset_version=dataset_version,
                config_hash=config_hash,
                git_sha=git_sha,
                status=status,
                summary=dict(summary),
                started_at=started_at,
                ended_at=ended_at,
            )
            session.add(run)
            await session.flush()
            stored_cases: list[EvalResult] = []
            for item in results:
                case_row = EvalResult(
                    eval_run_id=run.id,
                    case_id=item.case_id,
                    metric=item.metric,
                    score=(Decimal(str(round(item.score, 4))) if item.score is not None else None),
                    passed=item.passed,
                    detail=dict(item.detail),
                )
                session.add(case_row)
                stored_cases.append(case_row)
            await session.flush()
            summary_view = _summary_view(run)
            return EvalRunDetailView(
                **summary_view.__dict__,
                results=tuple(_case_view(item) for item in stored_cases),
            )


__all__ = ["DbEvalStore"]
