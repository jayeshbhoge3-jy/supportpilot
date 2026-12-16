"""FastEmbed local embedder (`BAAI/bge-small-en-v1.5`, 384 dimensions, PRD 4.4).

The model runs on CPU. It is loaded lazily on first use so API startup and health
checks do not require the optional `rag` extra or a model cache; if loading or
embedding fails the retrieval service degrades to BM25-only. Calls run in a worker
thread so the API event loop stays responsive; ingestion batches requests (32 texts)
in the application layer.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from typing import Any


class FastEmbedEmbedder:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.dimension = 384
        self._model: Any = None
        self._lock = threading.Lock()

    def _ensure_model(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    model = TextEmbedding(model_name=self.model_name)
                    self.dimension = int(
                        getattr(model, "embedding_size", self.dimension) or self.dimension
                    )
                    self._model = model
        return self._model

    def _embed_passages_sync(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure_model()
        return [[float(value) for value in vector] for vector in model.passage_embed(texts)]

    def _embed_query_sync(self, text: str) -> list[float]:
        model = self._ensure_model()
        vectors = [[float(value) for value in vector] for vector in model.query_embed(text)]
        if not vectors:
            raise RuntimeError("embedding model returned no vector for query")
        return vectors[0]

    async def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._embed_passages_sync, list(texts))

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_query_sync, text)
