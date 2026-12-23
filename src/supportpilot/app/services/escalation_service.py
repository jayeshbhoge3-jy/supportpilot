"""Escalation queue orchestration and admin authentication (PRD 6.5, FR-36)."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime

from supportpilot.app.security.passwords import verify_password
from supportpilot.app.security.sanitize import sanitize_text
from supportpilot.config import Settings
from supportpilot.domain.chat import EscalationView, MessageView
from supportpilot.domain.escalation import AdminIdentity
from supportpilot.ports.escalations import EscalationStore


class EscalationService:
    def __init__(self, store: EscalationStore, settings: Settings) -> None:
        self._store = store
        self._settings = settings

    async def authenticate(self, email: str, password: str) -> AdminIdentity | None:
        credentials = await self._store.get_admin_by_email(email)
        if credentials is None:
            return None
        valid = await asyncio.to_thread(verify_password, credentials.password_hash, password)
        if not valid:
            return None
        now = datetime.now(UTC)
        await self._store.record_admin_login(credentials.id, now)
        return AdminIdentity(
            id=credentials.id,
            email=credentials.email,
            display_name=credentials.display_name,
            role=credentials.role,
        )

    async def list_escalations(
        self, *, status: str | None = None, limit: int = 50
    ) -> list[EscalationView]:
        return await self._store.list_escalations(status=status, limit=limit)

    async def claim(self, escalation_id: uuid.UUID, admin_id: uuid.UUID) -> EscalationView:
        return await self._store.claim(escalation_id, admin_id, datetime.now(UTC))

    async def reply(
        self, escalation_id: uuid.UUID, admin_id: uuid.UUID, message: str
    ) -> MessageView:
        sanitized = sanitize_text(message, max_chars=self._settings.max_message_chars)
        return await self._store.reply(escalation_id, admin_id, sanitized.text, datetime.now(UTC))

    async def resolve(
        self, escalation_id: uuid.UUID, admin_id: uuid.UUID, note: str
    ) -> EscalationView:
        sanitized = sanitize_text(note, max_chars=1_000)
        return await self._store.resolve(escalation_id, admin_id, sanitized.text, datetime.now(UTC))

    async def list_conversation_messages(
        self, conversation_id: uuid.UUID
    ) -> list[MessageView] | None:
        return await self._store.list_conversation_messages(conversation_id)
