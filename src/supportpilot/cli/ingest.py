"""Ingest the Northlane knowledge base into PostgreSQL and ChromaDB (PRD 5.4).

Usage:
    uv run python -m supportpilot.cli.ingest
    uv run python -m supportpilot.cli.ingest kb/returns.md
    uv run python -m supportpilot.cli.ingest --delete kb/legacy.md
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from supportpilot.adapters.db.session import create_engine, create_session_factory
from supportpilot.adapters.retrieval import (
    ChromaVectorIndex,
    DbKbStore,
    FastEmbedEmbedder,
    RedisKbNotifier,
)
from supportpilot.app.retrieval import IngestResult, IngestService
from supportpilot.config import PROJECT_ROOT, Settings, get_settings


def _format(result: IngestResult) -> str:
    parts = [f"{result.action:<8}", result.source_path]
    if result.version is not None:
        parts.append(f"v{result.version}")
    parts.append(f"chunks={result.chunks}")
    if result.reason:
        parts.append(f"({result.reason})")
    return " ".join(parts)


async def _run(args: argparse.Namespace, settings: Settings) -> int:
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
        results: list[IngestResult] = []
        paths: list[Path] = (
            [Path(item) for item in args.paths] if args.paths else [PROJECT_ROOT / "kb"]
        )
        for raw_path in paths:
            path = raw_path if raw_path.is_absolute() else PROJECT_ROOT / raw_path
            if path.is_dir():
                try:
                    prefix = path.resolve().relative_to(PROJECT_ROOT).as_posix()
                except ValueError:
                    prefix = path.name
                results.extend(
                    await service.ingest_directory(path, prefix=prefix, skip_private=True)
                )
            elif path.is_file():
                try:
                    source_path = path.resolve().relative_to(PROJECT_ROOT).as_posix()
                except ValueError:
                    source_path = path.as_posix()
                results.append(await service.ingest_path(path, source_path=source_path))
            else:
                results.append(
                    IngestResult(source_path=str(raw_path), action="rejected", reason="missing")
                )
        for source in args.delete:
            results.append(await service.delete_source(source))

        for result in results:
            print(_format(result))
        counts: dict[str, int] = {}
        for result in results:
            counts[result.action] = counts.get(result.action, 0) + 1
        summary = ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
        print(f"Done: {summary or 'nothing to do'}")
        return 1 if counts.get("rejected") else 0
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest KB documents")
    parser.add_argument("paths", nargs="*", help="files or directories (default: kb/)")
    parser.add_argument(
        "--delete",
        action="append",
        default=[],
        metavar="SOURCE_PATH",
        help="delete a previously ingested source path from both indexes",
    )
    args = parser.parse_args()
    code = asyncio.run(_run(args, get_settings()))
    sys.exit(code)


if __name__ == "__main__":
    main()
