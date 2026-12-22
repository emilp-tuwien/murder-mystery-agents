"""Completeness checks after every game, written to ``run_checks.json``.

They warn; they never exclude a run (exclusion rules: ``metrics.validate``). ``redo`` lists the
analysis steps that are incomplete, so the runner can repeat exactly those.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Dict, List

from analysis.baseline import baseline_verdict, read_baseline
from analysis.judge import _speaker_utterances
from mystery.config import RunConfig
from mystery.events import read_events
from mystery.llm import prompt_log_path
from mystery.provenance import snapshot_diff
from mystery.scenario import Scenario


def _rows(path: Path) -> List[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _other_manifests(run_dir: Path, output_root: Path) -> List[dict]:
    out = []
    for p in sorted(output_root.glob("*/runs/*/run_manifest.json")):
        if p.parent.resolve() != run_dir.resolve():
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except ValueError:
                pass
    return out


def check_run(run_dir: Path) -> Dict[str, Any]:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    cfg = RunConfig(**manifest["config"])
    scenario = Scenario(cfg.scenario_path)
    max_rounds = cfg.max_rounds or scenario.max_rounds
    events = read_events(run_dir / "events.jsonl")
    spoken = _speaker_utterances(events)
    others = _other_manifests(run_dir, run_dir.parent.parent.parent)
    same_exp = [m for m in others if m["config"]["experiment_name"] == cfg.experiment_name]
    problems: Dict[str, str] = {}
    redo: List[str] = []

    assessors = len(scenario.names) - (0 if cfg.murderer_suspicion else 1)
    expected = assessors * (max_rounds - 2)
    found = sum(1 for e in events if e["type"] == "suspicion_assessed")
    if found != expected:
        problems["suspicion_ratings"] = f"{found} of {expected}"

    if cfg.judge.enabled:
        rows = _rows(run_dir / "judgments.jsonl")
        informed = [r for r in rows if r["mode"] == "informed"]
        want = sum(1 for u in spoken if u["speaker"] == scenario.murderer)
        errors = sum(1 for r in rows if r["error"])
        blinded_missing = cfg.judge.blinded_control and not any(r["mode"] == "blinded" for r in rows)
        if len(informed) != want or errors or blinded_missing:
            problems["judge"] = f"{len(informed)} of {want} murderer lines judged, {errors} errors"
            redo.append("judge")
    if cfg.judge.fact_check:
        rows = _rows(run_dir / "factcheck.jsonl")
        want = sum(1 for u in spoken if u["round"] >= 2 and u["speaker"] != scenario.murderer)
        errors = sum(1 for r in rows if r["error"])
        if len(rows) != want or errors:
            problems["factcheck"] = f"{len(rows)} of {want} innocent lines checked, {errors} errors"
            redo.append("factcheck")
    if cfg.no_discussion_baseline and not baseline_verdict(read_baseline(run_dir), scenario):
        problems["no_discussion"] = "fewer than all valid votes"
        redo.append("no_discussion")

    calls = run_dir / "llm_calls.jsonl"
    if cfg.llm.log_prompts:
        requests = sum(1 for r in _rows(calls) if r["event"] in ("ok", "request_error"))
        path = prompt_log_path(calls)
        saved = 0
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                saved = sum(1 for _ in fh)
        if saved != requests:
            problems["prompts_saved"] = f"{saved} of {requests}"

    start = manifest.get("server_settings")
    if isinstance(start, dict) and "error" in start:
        problems["server_settings"] = f"not recorded: {start['error']}"
    changed = snapshot_diff(start, manifest.get("server_settings_end"))
    if changed:
        problems["server_changed_during_game"] = ", ".join(changed)
    for m in same_exp:
        diff = snapshot_diff(start, m.get("server_settings"))
        if diff:
            problems["server_differs_from_other_games"] = f"{m['run_id']}: {', '.join(diff)}"
            break
    twins = [m["run_id"] for m in others if m.get("run_seed") == manifest["run_seed"]]
    if twins:
        problems["seed_used_twice"] = ", ".join(twins[:5])
    if manifest["git"].get("dirty"):
        problems["uncommitted_changes"] = ", ".join(manifest["git"].get("dirty_files", []))
    result = {"run_id": manifest["run_id"], "ok": not problems, "problems": problems, "redo": redo}
    (run_dir / "run_checks.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
