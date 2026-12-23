"""Production admin bootstrap CLI (PRD 10.9 item 13, Phase 12).

Creates or rotates an ``AdminUser`` record with an Argon2id password hash.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence

from sqlalchemy import select

from supportpilot.adapters.db.models import AdminUser
from supportpilot.adapters.db.session import create_engine, create_session_factory
from supportpilot.app.security.passwords import hash_password
from supportpilot.config import Settings, get_settings


def validate_admin_password(password: str, *, min_length: int = 12) -> None:
    if len(password) < min_length:
        raise ValueError(f"Admin password must be at least {min_length} characters long.")
    if password == "supportpilot-demo":  # noqa: S105 - explicit placeholder blocklist
        raise ValueError("Refusing to create admin with demo placeholder password.")


async def upsert_admin(
    *,
    email: str,
    password: str,
    display_name: str,
    role: str = "admin",
    update_password: bool = False,
    settings: Settings | None = None,
) -> str:
    validate_admin_password(password)
    if role not in {"admin", "read_only"}:
        raise ValueError("Role must be 'admin' or 'read_only'.")

    cfg = settings or get_settings()
    engine = create_engine(cfg)
    factory = create_session_factory(engine)
    normalized_email = email.strip().lower()
    hashed = hash_password(password)
    try:
        async with factory() as session, session.begin():
            existing = (
                await session.execute(select(AdminUser).where(AdminUser.email == normalized_email))
            ).scalar_one_or_none()
            if existing is not None:
                if not update_password:
                    raise ValueError(
                        f"Admin {normalized_email} already exists; pass --update-password."
                    )
                existing.password_hash = hashed
                existing.display_name = display_name.strip()
                existing.role = role
                return "updated"

            session.add(
                AdminUser(
                    email=normalized_email,
                    password_hash=hashed,
                    display_name=display_name.strip(),
                    role=role,
                )
            )
            return "created"
    finally:
        await engine.dispose()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create or rotate a SupportPilot admin user.")
    parser.add_argument("--email", required=True, help="Admin login email")
    parser.add_argument("--password", required=True, help="Strong password (>= 12 chars)")
    parser.add_argument("--name", default="Platform Admin", help="Admin display name")
    parser.add_argument("--role", choices=("admin", "read_only"), default="admin")
    parser.add_argument(
        "--update-password",
        action="store_true",
        help="Update password, name and role if email already exists",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    action = asyncio.run(
        upsert_admin(
            email=args.email,
            password=args.password,
            display_name=args.name,
            role=args.role,
            update_password=args.update_password,
        )
    )
    print(f"Admin {action}: {args.email.strip().lower()} (role={args.role})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
