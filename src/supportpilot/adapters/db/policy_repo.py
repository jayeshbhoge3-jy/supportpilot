"""Policy and audit repositories."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from supportpilot.adapters.db.models import AuditLog, PolicyRule
from supportpilot.domain.policy import Policy, policy_from_rows


class PolicyRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def rows(self) -> dict[str, Any]:
        result = await self.session.execute(select(PolicyRule))
        return {row.key: row.value for row in result.scalars()}

    async def load(self) -> Policy:
        return policy_from_rows(await self.rows())


class AuditRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def record(
        self,
        *,
        actor_type: str,
        action: str,
        entity_type: str,
        entity_id: str | uuid.UUID,
        actor_id: str | uuid.UUID | None = None,
        detail: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> None:
        self.session.add(
            AuditLog(
                actor_type=actor_type,
                actor_id=str(actor_id) if actor_id is not None else None,
                action=action,
                entity_type=entity_type,
                entity_id=str(entity_id),
                detail=detail or {},
                **({"created_at": now} if now is not None else {}),
            )
        )
