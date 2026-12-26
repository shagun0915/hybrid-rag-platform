"""
Re-apply the non-LLM scoring rules to a saved eval report, keeping the
saved answers and judge verdicts. Used when a scoring rule turns out to be
wrong: it costs no API calls and leaves the original report in place.

    python -m app.services.evaluation.rescore reports/eval_run_X.json "why"
"""

import json
import sys
from pathlib import Path

from app.services.evaluation.golden_dataset import GOLDEN_DATASET
from app.services.evaluation.run_eval import score_answer


def rescore(report: dict, reason: str) -> dict:
    cases = {c["id"]: c for c in GOLDEN_DATASET}
    results, before = [], sum(1 for r in report["results"] if r.get("passed"))
    for result in report["results"]:
        if "error" not in result and result["id"] in cases:
            result = {**result, **score_answer(cases[result["id"]], result["answer"], result["retrieved_filenames"])}
        results.append(result)
    return {**report, "results": results, "rescored": {"reason": reason, "passed_before": before}}


if __name__ == "__main__":
    source = Path(sys.argv[1])
    out = source.with_name(source.stem + "_rescored.json")
    updated = rescore(json.loads(source.read_text(encoding="utf-8")), sys.argv[2])
    out.write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"passed before {updated['rescored']['passed_before']}, after {sum(1 for r in updated['results'] if r.get('passed'))} -> {out.name}")
