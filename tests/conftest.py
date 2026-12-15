"""Test bootstrap.

psycopg's async connections cannot run on Windows' default Proactor event loop,
which the LangGraph PostgreSQL checkpointer uses. Selecting the selector loop keeps
the same code path as Linux CI and production.
"""

from __future__ import annotations

import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
