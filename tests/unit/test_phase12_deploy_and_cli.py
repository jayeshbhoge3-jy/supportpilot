"""Phase 12 tests for deploy manifests, scripts, non-root Dockerfiles, and admin CLI."""

from __future__ import annotations

from pathlib import Path

import pytest

from supportpilot.cli.create_admin import build_parser, validate_admin_password

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.req("FR-39")
def test_deploy_scripts_compose_and_create_admin_cli_exist_and_validate() -> None:
    expected_files = (
        REPO_ROOT / "deploy" / "docker-compose.prod.yml",
        REPO_ROOT / "deploy" / "Caddyfile",
        REPO_ROOT / "deploy" / "scripts" / "wait_ready.sh",
        REPO_ROOT / "deploy" / "scripts" / "migrate.sh",
        REPO_ROOT / "deploy" / "scripts" / "backup.sh",
        REPO_ROOT / "deploy" / "scripts" / "restore.sh",
        REPO_ROOT / "scripts" / "smoke.py",
        REPO_ROOT / ".github" / "workflows" / "deploy.yml",
    )
    for path in expected_files:
        assert path.exists(), f"missing Phase 12 artifact: {path}"

    backup_text = (REPO_ROOT / "deploy" / "scripts" / "backup.sh").read_text(encoding="utf-8")
    restore_text = (REPO_ROOT / "deploy" / "scripts" / "restore.sh").read_text(encoding="utf-8")
    assert "pg_dump" in backup_text
    assert "sha256sum" in backup_text
    assert "pg_restore" in restore_text
    assert "supportpilot.cli.reindex" in restore_text

    args = build_parser().parse_args(
        ["--email", "ops@example.com", "--password", "strong-password-123", "--role", "admin"]
    )
    assert args.email == "ops@example.com"
    assert args.role == "admin"

    validate_admin_password("strong-password-123")
    with pytest.raises(ValueError, match="12"):
        validate_admin_password("short")
    with pytest.raises(ValueError, match="placeholder"):
        validate_admin_password("supportpilot-demo")


@pytest.mark.req("NFR-04")
def test_dockerfiles_use_non_root_users_and_compose_isolates_internal_stores() -> None:
    api_docker = (REPO_ROOT / "api" / "Dockerfile").read_text(encoding="utf-8")
    web_docker = (REPO_ROOT / "web" / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    compose = (REPO_ROOT / "deploy" / "docker-compose.prod.yml").read_text(encoding="utf-8")
    caddy = (REPO_ROOT / "deploy" / "Caddyfile").read_text(encoding="utf-8")

    assert "USER supportpilot" in api_docker
    assert "HEALTHCHECK" in api_docker
    assert "USER nextjs" in web_docker
    assert ".env" in dockerignore
    assert ".git" in dockerignore

    assert "internal: true" in compose
    assert "flush_interval -1" in caddy
    assert "Strict-Transport-Security" in caddy
