"""Cross-platform API entrypoint.

Uvicorn picks a Proactor event loop on Windows unless asked otherwise, and psycopg's
async connections (used by the LangGraph PostgreSQL checkpointer) cannot run on it.
This entrypoint supplies a selector loop factory so local Windows development uses
the same code path as Linux CI and production.
"""

from __future__ import annotations

import argparse
import asyncio
import sys


def selector_loop_factory(use_subprocess: bool = False) -> asyncio.AbstractEventLoop:
    return asyncio.SelectorEventLoop()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the SupportPilot API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    uvicorn.run(
        "supportpilot.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        loop=(
            "supportpilot.cli.serve:selector_loop_factory" if sys.platform == "win32" else "auto"
        ),
    )


if __name__ == "__main__":
    main()
