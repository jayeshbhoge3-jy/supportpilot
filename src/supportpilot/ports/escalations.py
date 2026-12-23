"""Persistence port for the admin escalation queue (PRD 6.5, FR-36)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Protocol

from supportpilot.domain.chat import EscalationView, MessageView
from supportpilot.domain.escalation import AdminCredentials, AdminIdentity


class EscalationStore(Protocol):
    async def get_admin_by_email(self, email: str) -> AdminCredentials | None: ...

    async def get_admin(self, admin_id: uuid.UUID) -> AdminIdentity | None: ...

    async def record_admin_login(self, admin_id: uuid.UUID, now: datetime) -> None: ...

    async def list_escalations(
        self, *, status: str | None = None, limit: int = 50
    ) -> list[EscalationView]: ...

    async def get_escalation(self, escalation_id: uuid.UUID) -> EscalationView | None: ...

    async def claim(
        self, escalation_id: uuid.UUID, admin_id: uuid.UUID, now: datetime
    ) -> EscalationView: ...

    async def reply(
        self, escalation_id: uuid.UUID, admin_id: uuid.UUID, text: str, now: datetime
    ) -> MessageView: ...

    async def resolve(
        self, escalation_id: uuid.UUID, admin_id: uuid.UUID, note: str, now: datetime
    ) -> EscalationView: ...

    async def list_conversation_messages(
        self, conversation_id: uuid.UUID
    ) -> list[MessageView] | None: ...
