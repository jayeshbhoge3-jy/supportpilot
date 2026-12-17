"""Retrieval adapters: FastEmbed, ChromaDB, BM25, PostgreSQL KB store and Redis signals."""

from supportpilot.adapters.retrieval.bm25 import InMemoryKeywordIndex
from supportpilot.adapters.retrieval.chroma import ChromaVectorIndex
from supportpilot.adapters.retrieval.embedder import FastEmbedEmbedder
from supportpilot.adapters.retrieval.kb_store import DbKbStore
from supportpilot.adapters.retrieval.redis_kb import (
    KB_CHANGED_CHANNEL,
    RedisKbNotifier,
    listen_kb_changes,
)
from supportpilot.adapters.retrieval.reranker import FastEmbedReranker

__all__ = [
    "KB_CHANGED_CHANNEL",
    "ChromaVectorIndex",
    "DbKbStore",
    "FastEmbedEmbedder",
    "FastEmbedReranker",
    "InMemoryKeywordIndex",
    "RedisKbNotifier",
    "listen_kb_changes",
]
