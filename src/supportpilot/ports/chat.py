"""Persistence ports for conversation turns and node/tool traces."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Protocol

from supportpilot.domain.chat import (
    ConversationUpdates,
    ConversationView,
    CustomerSummary,
    EscalationView,
    RunOutcome,
    TurnStart,
)


class ChatStore(Protocol):
    async def get_customer(self, customer_id: uuid.UUID) -> CustomerSummary | None: ...

    async def get_persona(self, persona_key: str) -> CustomerSummary | None: ...

    async def list_personas(self) -> list[CustomerSummary]: ...

    async def create_conversation(self, customer_id: uuid.UUID) -> ConversationView: ...

    async def list_conversations(
        self,
        customer_id: uuid.UUID,
        *,
        limit: int = 20,
        cursor: str | None = None,
    ) -> tuple[list[ConversationView], str | None]: ...

    async def get_conversation(
        self, customer_id: uuid.UUID, conversation_id: uuid.UUID
    ) -> ConversationView | None: ...

    async def get_updates(
        self,
        customer_id: uuid.UUID,
        conversation_id: uuid.UUID,
        *,
        since: datetime | None,
    ) -> ConversationUpdates | None:
        """Messages created after `since` for a conversation owned by the customer."""
        ...

    async def start_turn(
        self,
        customer_id: uuid.UUID,
        conversation_id: uuid.UUID,
        masked_text: str,
        *,
        config_hash: str,
    ) -> TurnStart | None:
        """Persist the user message and a running AgentRun, returning recent history.

        Returns None when the conversation is not owned by the customer.
        Raises ConversationClosedError for a closed conversation.
        """
        ...

    async def finish_run(
        self,
        run_id: uuid.UUID,
        conversation_id: uuid.UUID,
        outcome: RunOutcome,
    ) -> EscalationView | None: ...

    async def fail_run(self, run_id: uuid.UUID, *, error_code: str, latency_ms: int) -> None: ...


class RunObserver(Protocol):
    async def record_step(
        self,
        run_id: uuid.UUID,
        node: str,
        duration_ms: int,
        payload: dict[str, Any],
    ) -> None: ...

    async def record_tool_call(
        self,
        run_id: uuid.UUID,
        tool_name: str,
        args_masked: dict[str, Any],
        result_masked: dict[str, Any] | None,
        outcome: str,
        deny_reason: str | None,
        duration_ms: int,
    ) -> None: ...
