"""
Read-only view of the saved evaluation results, for the scorecard page.

It serves what is already on disk (the latest `run_eval` report and the
retrieval comparison) and never runs anything, so it costs no LLM calls.
Answers are left out: the page needs scores, not document content.
"""

import json
from pathlib import Path

from fastapi import APIRouter

router = APIRouter(prefix="/evaluation", tags=["evaluation"])

REPORTS_DIR = Path(__file__).resolve().parents[1] / "services" / "evaluation" / "reports"

_CASE_FIELDS = (
    "id", "question", "passed", "retrieval_recall", "keyword_coverage",
    "llm_judge_correct", "num_retrieval_attempts", "latency_seconds",
)


def summarize_report(report: dict) -> dict:
    cases = []
    for result in report.get("results", []):
        case = {field: result.get(field) for field in _CASE_FIELDS}
        case["failed_to_run"] = "error" in result
        cases.append(case)
    ran = [c for c in cases if not c["failed_to_run"]]
    return {
        "timestamp": report.get("timestamp"),
        "total": len(cases),
        "completed": len(ran),
        "passed": sum(1 for c in ran if c["passed"]),
        "config": report.get("config"),
        "rescored": report.get("rescored"),
        "cases": cases,
    }


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@router.get("")
async def evaluation_results():
    reports = sorted(REPORTS_DIR.glob("eval_run_*.json"))
    latest = _load(reports[-1]) if reports else None
    return {
        "latest_run": summarize_report(latest) if latest else None,
        "retrieval_comparison": _load(REPORTS_DIR / "retrieval_comparison.json"),
    }
