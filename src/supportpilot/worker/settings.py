"""arq worker configuration and scheduled maintenance jobs (PRD 8.3, 11.4)."""

from __future__ import annotations

from typing import Any, ClassVar

from arq import cron
from arq.connections import RedisSettings

from supportpilot.config import get_settings
from supportpilot.worker.jobs import (
    consistency_check,
    ingest_document,
    reindex_all,
    reseed_demo,
    retention_sweep,
    run_eval,
)


def _redis_settings() -> RedisSettings:
    settings = get_settings()
    return RedisSettings.from_dsn(settings.redis_url)


class WorkerSettings:
    functions: ClassVar[list[Any]] = [
        ingest_document,
        reindex_all,
        run_eval,
        retention_sweep,
        reseed_demo,
        consistency_check,
    ]
    cron_jobs: ClassVar[list[Any]] = [
        cron(retention_sweep, hour=2, minute=30),
        *(
            [cron(reseed_demo, hour=3, minute=0)]
            if get_settings().env != "prod" and get_settings().demo_mode
            else []
        ),
        cron(consistency_check, hour=3, minute=30),
    ]
    redis_settings = _redis_settings()
    max_jobs = 4
    job_timeout = 300
