"""PostgreSQL aggregates for the Prometheus /metrics endpoint (PRD 11.2)."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from sqlalchemy import case, cast, func, literal, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from supportpilot.adapters.db.models import AgentRun, Escalation, ToolCall
from supportpilot.domain.metrics import RunMetrics


class DbMetricsStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._factory = session_factory

    async def run_metrics(
        self,
        *,
        primary_provider: str | None,
        day_start: datetime,
        window_start: datetime | None = None,
    ) -> RunMetrics:
        async with self._factory() as session:
            run_window = [AgentRun.started_at >= window_start] if window_start is not None else []
            tool_window = [ToolCall.created_at >= window_start] if window_start is not None else []
            esc_window = [Escalation.created_at >= window_start] if window_start is not None else []

            totals = (
                await session.execute(
                    select(
                        func.count(AgentRun.id),
                        func.coalesce(
                            func.sum(case((AgentRun.escalated.is_(True), 1), else_=0)), 0
                        ),
                        func.coalesce(func.sum(AgentRun.ttft_ms), 0),
                        func.count(AgentRun.ttft_ms),
                        func.coalesce(func.sum(AgentRun.latency_ms), 0),
                        func.count(AgentRun.latency_ms),
                        func.coalesce(func.sum(AgentRun.prompt_tokens), 0),
                        func.coalesce(func.sum(AgentRun.completion_tokens), 0),
                        func.coalesce(func.sum(AgentRun.cost_usd_shadow), 0),
                    ).where(*run_window)
                )
            ).one()
            runs_total = int(totals[0] or 0)
            escalated_runs = int(totals[1] or 0)
            ttft_sum = int(totals[2] or 0)
            ttft_count = int(totals[3] or 0)
            latency_sum = int(totals[4] or 0)
            latency_count = int(totals[5] or 0)
            prompt_tokens = int(totals[6] or 0)
            completion_tokens = int(totals[7] or 0)
            cost = Decimal(totals[8] or 0)

            status_rows = (
                await session.execute(
                    select(AgentRun.status, func.count(AgentRun.id))
                    .where(*run_window)
                    .group_by(AgentRun.status)
                )
            ).all()
            runs_by_status = {str(status): int(count) for status, count in status_rows}

            fallback_runs = 0
            if primary_provider:
                empty_object = cast(literal("{}"), JSONB)
                fallback_runs = int(
                    (
                        await session.execute(
                            select(func.count(AgentRun.id)).where(
                                *run_window,
                                AgentRun.tier_models != empty_object,
                                ~AgentRun.tier_models.has_key(primary_provider),
                            )
                        )
                    ).scalar_one()
                    or 0
                )

            daily_tokens = int(
                (
                    await session.execute(
                        select(
                            func.coalesce(
                                func.sum(AgentRun.prompt_tokens + AgentRun.completion_tokens), 0
                            )
                        ).where(AgentRun.started_at >= day_start)
                    )
                ).scalar_one()
                or 0
            )

            outcome_rows = (
                await session.execute(
                    select(ToolCall.outcome, func.count(ToolCall.id))
                    .where(*tool_window)
                    .group_by(ToolCall.outcome)
                )
            ).all()
            tool_calls_by_outcome = {str(outcome): int(count) for outcome, count in outcome_rows}

            denied_rows = (
                await session.execute(
                    select(
                        func.coalesce(ToolCall.deny_reason, "unknown"),
                        func.count(ToolCall.id),
                    )
                    .where(*tool_window, ToolCall.outcome == "denied")
                    .group_by(func.coalesce(ToolCall.deny_reason, "unknown"))
                )
            ).all()
            denied_by_reason = {str(reason): int(count) for reason, count in denied_rows}

            escalation_rows = (
                await session.execute(
                    select(Escalation.reason_code, func.count(Escalation.id))
                    .where(*esc_window)
                    .group_by(Escalation.reason_code)
                )
            ).all()
            escalations_by_reason = {str(reason): int(count) for reason, count in escalation_rows}

            return RunMetrics(
                runs_total=runs_total,
                runs_by_status=runs_by_status,
                escalated_runs=escalated_runs,
                fallback_runs=fallback_runs,
                ttft_ms_sum=ttft_sum,
                ttft_ms_count=ttft_count,
                latency_ms_sum=latency_sum,
                latency_ms_count=latency_count,
                prompt_tokens_total=prompt_tokens,
                completion_tokens_total=completion_tokens,
                cost_usd_shadow_total=cost,
                tool_calls_by_outcome=tool_calls_by_outcome,
                denied_by_reason=denied_by_reason,
                escalations_by_reason=escalations_by_reason,
                daily_tokens_used=daily_tokens,
            )
