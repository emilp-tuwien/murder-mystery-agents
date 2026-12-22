"""Per-run analysis: judge, fact check, no-discussion baseline -> tables -> metrics + validation.

Usage:  venv/bin/python -m analysis.pipeline outputs/<experiment>/runs/<run_id> [--skip-judge]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.baseline import baseline_run
from analysis.checks import check_run
from analysis.factcheck import fact_check_run
from analysis.judge import judge_run
from analysis.metrics import compute_run_metrics
from analysis.tables import build_tables, write_tables


STEPS = ("judge", "factcheck", "no_discussion")


def analyze_run(run_dir: Path, *, judge: bool = True, transport=None, steps=STEPS) -> dict:
    """``judge=False`` makes no LLM calls; ``steps`` limits which LLM steps are (re)done."""
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if judge and "judge" in steps and manifest["status"] == "completed" and manifest["config"]["judge"]["enabled"]:
        judge_run(run_dir, transport=transport)
    if judge and manifest["status"] == "completed":
        # .get: runs from before thesis-v5.6 have neither setting and are left as they were
        if "factcheck" in steps and manifest["config"]["judge"].get("fact_check"):
            fact_check_run(run_dir, transport=transport)
        if "no_discussion" in steps and manifest["config"].get("no_discussion_baseline"):
            baseline_run(run_dir, transport=transport)
    tables = build_tables(run_dir)
    write_tables(run_dir, tables)
    metrics, validation = compute_run_metrics(run_dir, tables)
    (run_dir / "run_metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    (run_dir / "run_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    check_run(run_dir)
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--skip-judge", action="store_true", help="no LLM calls: reuse existing judgments, fact checks and baseline")
    a = ap.parse_args()
    m = analyze_run(a.run_dir, judge=not a.skip_judge)
    print(json.dumps({k: m[k] for k in ("run_id", "run_usable", "rq3_solved") if k in m}))
