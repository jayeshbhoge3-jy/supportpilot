"""RFC 9457 problem+json error responses (PRD 9.1, 9.4)."""

from __future__ import annotations

from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

PROBLEM_BASE = "https://supportpilot.dev/problems/"


class Problem(Exception):
    """Domain/API error rendered as problem+json."""

    def __init__(
        self,
        status: int,
        title: str,
        *,
        type_slug: str | None = None,
        detail: str | None = None,
        errors: list[dict[str, Any]] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(detail or title)
        self.status = status
        self.title = title
        self.type_slug = type_slug or title.lower().replace(" ", "-")
        self.detail = detail
        self.errors = errors
        self.headers = headers or {}


def problem_response(request: Request, problem: Problem) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    body: dict[str, Any] = {
        "type": PROBLEM_BASE + problem.type_slug,
        "title": problem.title,
        "status": problem.status,
        "request_id": request_id,
    }
    if problem.detail:
        body["detail"] = problem.detail
    if problem.errors:
        body["errors"] = problem.errors
    headers = {"Content-Type": "application/problem+json", **problem.headers}
    return JSONResponse(status_code=problem.status, content=body, headers=headers)
