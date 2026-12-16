"""Optional KB change notification port (Redis `kb_changed` signal, PRD 5.4)."""

from __future__ import annotations

from typing import Protocol


class KbChangeNotifier(Protocol):
    async def notify(self) -> None: ...
