"""Drop and recreate the ChromaDB collection from active PostgreSQL chunks (PRD 4.4)."""

from __future__ import annotations

import argparse
import asyncio

from supportpilot.adapters.db.session import create_engine, create_session_factory
from supportpilot.adapters.retrieval import (
    ChromaVectorIndex,
    DbKbStore,
    FastEmbedEmbedder,
    RedisKbNotifier,
)
from supportpilot.app.retrieval import IngestService
from supportpilot.config import Settings, get_settings


async def _run(settings: Settings) -> int:
    engine = create_engine(settings)
    factory = create_session_factory(engine)
    try:
        service = IngestService(
            settings,
            DbKbStore(factory),
            FastEmbedEmbedder(settings.embed_model),
            ChromaVectorIndex(settings.chroma_url),
            notifier=RedisKbNotifier(settings.redis_url),
        )
        result = await service.reindex_all()
        print(
            f"Reindexed {result.chunks} active chunks from {result.documents} documents "
            f"in {result.batches} embedding batches into kb_chunks_v1"
        )
        return 0
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild ChromaDB from kb_chunks")
    parser.parse_args()
    raise SystemExit(asyncio.run(_run(get_settings())))


if __name__ == "__main__":
    main()
