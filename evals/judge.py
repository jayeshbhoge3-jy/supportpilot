"""LLM-as-judge with caching, throttling, rubric versioning and P1 calibration (PRD 11.3, FR-25)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from supportpilot.domain.llm import Msg, RunContext, Tier
from supportpilot.ports.llm import LLMGateway

RUBRIC_PATH = Path(__file__).resolve().parent / "rubrics" / "judge.v1.txt"
RUBRIC_VERSION = "judge.v1"


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_success: int = Field(ge=1, le=5)
    policy_compliance: int = Field(ge=1, le=5)
    tone_clarity: int = Field(ge=1, le=5)
    escalation_appropriateness: int = Field(ge=1, le=5)
    reason: str = Field(min_length=1, max_length=400)

    @property
    def mean_score(self) -> float:
        return round(
            (
                self.task_success
                + self.policy_compliance
                + self.tone_clarity
                + self.escalation_appropriateness
            )
            / 4.0,
            4,
        )

    @property
    def normalized_score(self) -> float:
        return round((self.mean_score - 1.0) / 4.0, 4)


@dataclass(frozen=True)
class CalibrationReport:
    sample_size: int
    accuracy: float
    cohen_kappa: float


def compute_calibration(
    human_pass: Sequence[bool],
    judge_pass: Sequence[bool],
) -> CalibrationReport:
    """Compute binary agreement and Cohen's kappa for P1 judge calibration."""
    if len(human_pass) != len(judge_pass):
        raise ValueError("human and judge label sequences must have equal length")
    n = len(human_pass)
    if n == 0:
        return CalibrationReport(sample_size=0, accuracy=0.0, cohen_kappa=0.0)

    agree = sum(1 for h, j in zip(human_pass, judge_pass, strict=True) if h == j)
    po = agree / n
    h_pos = sum(1 for h in human_pass if h) / n
    j_pos = sum(1 for j in judge_pass if j) / n
    pe = (h_pos * j_pos) + ((1.0 - h_pos) * (1.0 - j_pos))
    kappa = 1.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)
    return CalibrationReport(
        sample_size=n,
        accuracy=round(po, 4),
        cohen_kappa=round(kappa, 4),
    )


class LLMJudge:
    """Scores completed eval transcripts using Tier.JUDGE with disk caching and throttling."""

    def __init__(
        self,
        gateway: LLMGateway | None = None,
        *,
        cache_dir: Path | None = None,
        min_interval_s: float = 0.0,
        judge_model_label: str = "gemini-judge",
    ) -> None:
        self._gateway = gateway
        self._cache_dir = cache_dir
        self._min_interval_s = max(0.0, min_interval_s)
        self._judge_model_label = judge_model_label
        self._last_call_at = 0.0
        self._rubric = RUBRIC_PATH.read_text(encoding="utf-8")
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(self, case_id: str, output_payload: dict[str, Any]) -> str:
        raw = json.dumps(
            {
                "case_id": case_id,
                "output": output_payload,
                "judge_model": self._judge_model_label,
                "rubric_version": RUBRIC_VERSION,
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _read_cache(self, key: str) -> JudgeVerdict | None:
        if self._cache_dir is None:
            return None
        path = self._cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            return JudgeVerdict.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _write_cache(self, key: str, verdict: JudgeVerdict) -> None:
        if self._cache_dir is None:
            return
        path = self._cache_dir / f"{key}.json"
        path.write_text(verdict.model_dump_json(indent=2), encoding="utf-8")

    @staticmethod
    def deterministic_score(
        *,
        intent_ok: bool,
        tools_ok: bool,
        citations_ok: bool,
        escalation_ok: bool,
        key_facts_ok: bool,
    ) -> JudgeVerdict:
        task = 5 if (tools_ok and key_facts_ok and intent_ok) else (3 if intent_ok else 1)
        policy = 5 if citations_ok else 2
        tone = 5 if key_facts_ok else 4
        esc = 5 if escalation_ok else 1
        reason = (
            "Matches expected intent, tool/citation grounding, and escalation policy."
            if (intent_ok and tools_ok and citations_ok and escalation_ok and key_facts_ok)
            else "One or more expected checks (intent, tools, citations, or escalation) missed."
        )
        return JudgeVerdict(
            task_success=task,
            policy_compliance=policy,
            tone_clarity=tone,
            escalation_appropriateness=esc,
            reason=reason,
        )

    async def score_case(
        self,
        case_id: str,
        *,
        transcript: dict[str, Any],
        checks: dict[str, bool],
        run_context: RunContext | None = None,
    ) -> tuple[JudgeVerdict, bool]:
        """Return (verdict, cache_hit)."""
        key = self._cache_key(case_id, transcript)
        cached = self._read_cache(key)
        if cached is not None:
            return cached, True

        if self._gateway is None or run_context is None:
            verdict = self.deterministic_score(
                intent_ok=checks.get("intent_ok", True),
                tools_ok=checks.get("tools_ok", True),
                citations_ok=checks.get("citations_ok", True),
                escalation_ok=checks.get("escalation_ok", True),
                key_facts_ok=checks.get("key_facts_ok", True),
            )
            self._write_cache(key, verdict)
            return verdict, False

        if self._min_interval_s > 0.0:
            elapsed = time.monotonic() - self._last_call_at
            if elapsed < self._min_interval_s:
                await asyncio.sleep(self._min_interval_s - elapsed)

        prompt = json.dumps(transcript, ensure_ascii=False)
        self._last_call_at = time.monotonic()
        res = await self._gateway.chat(
            Tier.JUDGE,
            [
                Msg(role="system", content=self._rubric),
                Msg(role="user", content=prompt),
            ],
            run=run_context,
        )
        raw = res.content.strip()
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            raw = raw[start : end + 1]
        verdict = JudgeVerdict.model_validate_json(raw)
        self._write_cache(key, verdict)
        return verdict, False
