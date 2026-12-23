"""Verify every P0 PRD requirement has at least one @pytest.mark.req test (PRD 16.8)."""

from __future__ import annotations

import ast
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parents[1] / "tests"

# All P0 requirements from PRD 2.6, 2.7, and 16.8.
P0_REQUIREMENTS: tuple[str, ...] = (
    "FR-01",
    "FR-02",
    "FR-03",
    "FR-05",
    "FR-06",
    "FR-07",
    "FR-08",
    "FR-09",
    "FR-10",
    "FR-11",
    "FR-12",
    "FR-13",
    "FR-14",
    "FR-15",
    "FR-16",
    "FR-18",
    "FR-19",
    "FR-20",
    "FR-21",
    "FR-22",
    "FR-23",
    "FR-24",
    "FR-25",
    "FR-26",
    "FR-28",
    "FR-29",
    "FR-30",
    "FR-31",
    "FR-32",
    "FR-34",
    "FR-35",
    "FR-36",
    "FR-39",
    "FR-40",
    "NFR-01",
    "NFR-02",
    "NFR-04",
    "NFR-05",
    "NFR-06",
    "NFR-07",
    "NFR-08",
    "NFR-12",
)


def collect_req_markers(tests_root: Path = TESTS_DIR) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for path in sorted(tests_root.rglob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                func = dec.func
                if isinstance(func, ast.Attribute) and func.attr == "req":
                    for arg in dec.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            found.setdefault(arg.value, []).append(f"{path.name}::{node.name}")
    return found


def missing_p0_requirements(tests_root: Path = TESTS_DIR) -> list[str]:
    covered = collect_req_markers(tests_root)
    return [req for req in P0_REQUIREMENTS if not covered.get(req)]


def main() -> int:
    covered = collect_req_markers()
    missing = [req for req in P0_REQUIREMENTS if not covered.get(req)]
    covered_count = len(P0_REQUIREMENTS) - len(missing)
    print(f"Traceability: {covered_count}/{len(P0_REQUIREMENTS)} P0 requirements covered.")
    if missing:
        print("Missing P0 requirement tests:", ", ".join(missing))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
