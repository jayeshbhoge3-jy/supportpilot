"""Locust load test for SupportPilot customer chat and read endpoints (PRD 11.4, NFR-01).

Usage::

    locust -f perf/locustfile.py --host http://localhost:8000 --users 25 --run-time 2m
"""

from __future__ import annotations

import os
import random

try:
    from locust import HttpUser, between, task
except ImportError:  # pragma: no cover - optional loadgen extra

    class HttpUser:  # type: ignore[no-redef]
        pass

    def between(a: float, b: float):  # type: ignore[no-untyped-def]
        return (a, b)

    def task(weight: int = 1):  # type: ignore[no-untyped-def]
        def deco(fn):  # type: ignore[no-untyped-def]
            return fn

        return deco


PERSONAS = ("maya", "daniel", "priya", "tom", "lena")
PROMPTS = (
    "Where is order NL-10042?",
    "What is your return window?",
    "Are gift cards refundable?",
    "What is your warranty policy?",
    "Can I cancel my order before it ships?",
)


class SupportCustomerUser(HttpUser):
    wait_time = between(0.5, 2.0)

    def on_start(self) -> None:
        persona = random.choice(PERSONAS)  # noqa: S311 - load generator persona choice
        resp = self.client.post("/v1/auth/demo-login", json={"persona": persona})
        if resp.status_code != 200:
            self.token = ""
            self.conversation_id = ""
            return
        self.token = resp.json()["access_token"]
        conv = self.client.post(
            "/v1/conversations",
            headers={"Authorization": f"Bearer {self.token}"},
        )
        self.conversation_id = conv.json()["id"] if conv.status_code == 201 else ""

    @task(1)
    def health_check(self) -> None:
        self.client.get("/healthz")

    @task(4)
    def send_chat_turn(self) -> None:
        if not self.token or not self.conversation_id:
            return
        text = random.choice(PROMPTS)  # noqa: S311 - load generator prompt choice
        with self.client.post(
            f"/v1/conversations/{self.conversation_id}/messages",
            headers={"Authorization": f"Bearer {self.token}"},
            json={"text": text},
            stream=True,
            catch_response=True,
        ) as resp:
            if resp.status_code in (200, 429):
                resp.success()
            else:
                resp.failure(f"unexpected status {resp.status_code}")


if __name__ == "__main__":  # pragma: no cover
    target = os.environ.get("TARGET_URL", "http://localhost:8000")
    print(f"Locust target: {target}. Run: locust -f perf/locustfile.py --host {target}")
