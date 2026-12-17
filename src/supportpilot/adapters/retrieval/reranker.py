"""FastEmbed cross-encoder reranker (PRD 6.3, FR-15).

The model is lazy-loaded on first use so startup, health checks and the
`RERANK_ENABLED=false` ablation do not pay the load cost. Inference runs in a
worker thread; the retrieval service catches failures and falls back to the
baseline scorer.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from typing import Any


class FastEmbedReranker:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any = None
        self._lock = threading.Lock()

    def _ensure_model(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder

                    self._model = TextCrossEncoder(
                        model_name=self.model_name,
                        lazy_load=True,
                    )
        return self._model

    def _score_sync(self, query: str, texts: list[str]) -> list[float]:
        model = self._ensure_model()
        return [float(score) for score in model.rerank(query, texts)]

    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        return await asyncio.to_thread(self._score_sync, query, list(texts))
