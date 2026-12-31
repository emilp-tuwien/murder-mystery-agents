"""Run an experiment: every (condition, replicate), then the analysis.

    venv/bin/python -m experiments.runner --config configs/pilot.yaml            # run + analyse
    venv/bin/python -m experiments.runner --config configs/pilot.yaml --plan-only
    venv/bin/python -m experiments.runner --config configs/pilot.yaml --analyze-only

* Resumable: a run whose manifest says ``completed`` is skipped (use --rerun to force).
  If a completed run was made with different game settings, the batch stops before running
  anything: use a new experiment_name, or --rerun to overwrite.
  Runs left ``running`` by a crash, or ``interrupted``/``failed``, are run again.
* ``--max-workers N`` runs N games at once (useful only if the LLM server has
  >= N slots). Replicates of both conditions are interleaved, so a partial
  batch stays balanced across conditions.
* After every game it checks that all data is there (``run_checks.json``) and prints a warning if
  not; incomplete analysis steps are repeated once at the end of the batch.
* ``--backup-dir`` (or MMA_BACKUP_DIR) copies every finished game to a second place.
* Writes ``experiment_plan.json`` and, at the end, the dataset + stats report.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List

from experiments.backup import backup_run
from experiments.window import CLOSED_EXIT, may_start_game, now_local
from mystery.config import RunConfig, expand_experiment, load_experiment
from mystery.prompts import template_hashes
from mystery.scenario import Scenario


def _status(cfg: RunConfig) -> str:
    path = cfg.run_dir() / "run_manifest.json"
    if not path.exists():
        return "pending"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    status = manifest.get("status", "unknown")
    if status == "completed" and _config_drift(cfg, manifest):
        return "config_changed"
    return status


# Fields that do not change what happens in a game. The judge runs afterwards and can be repeated alone.
_NOT_GAME_SETTINGS = {"notes", "output_root", "judge", "no_discussion_baseline"}


def _config_drift(cfg: RunConfig, manifest: dict) -> List[str]:
    """Game settings that differ between a finished run and the current config."""
    if "config" not in manifest:
        return ["config missing in manifest"]
    try:
        # Re-validating fills in fields added after the run with their defaults.
        old = RunConfig.model_validate(manifest["config"]).model_dump()
    except ValueError:
        return ["stored config is not valid any more"]
    new = cfg.model_dump()
    drift = sorted(k for k in new if k not in _NOT_GAME_SETTINGS and old[k] != new[k])
    # A prompt or scenario edit without a version bump is a different game too.
    if manifest.get("prompt_template_hashes", hashes := template_hashes()) != hashes:
        drift.append("prompt files")
    if manifest.get("scenario", {}).get("hash", current := Scenario(cfg.scenario_path).content_hash()) != current:
        drift.append("scenario files")
    return drift


def _interleave(runs: List[RunConfig]) -> List[RunConfig]:
    return sorted(runs, key=lambda r: (r.replicate, r.condition_name))


def _backup(run_dir: Path, backup_dir: str | None) -> str:
    """Never raises: a failed backup must not stop an overnight batch, but it must be seen."""
    if not backup_dir:
        return ""
    try:
        backup_run(run_dir, Path(backup_dir))
        return "; backed up"
    except Exception as exc:
        return f"; WARNING BACKUP FAILED: {exc!r}"


def _check_note(run_dir: Path) -> str:
    path = run_dir / "run_checks.json"
    checks = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if checks is None or checks["ok"]:
        return ""
    return "; WARNING " + "; ".join(f"{k}: {v}" for k, v in checks["problems"].items())


def _run_one(cfg_json: str, judge: bool, console: bool = False, backup_dir: str | None = None) -> tuple[str, str]:
    from analysis.pipeline import analyze_run
    from mystery.run import run_game

    cfg = RunConfig.model_validate_json(cfg_json)
    run_dir = run_game(cfg, console=console)
    status = json.loads((run_dir / "run_manifest.json").read_text())["status"]
    if status == "completed":
        try:
            analyze_run(run_dir, judge=judge)
        except Exception as exc:  # the game is done; analysis is retried at the end of the batch
            status = f"completed, analysis failed: {exc!r}"
        status += _check_note(run_dir) + _backup(run_dir, backup_dir)
    return cfg.run_id, status


def _safe_run_one(cfg: RunConfig, judge: bool, console: bool, backup_dir: str | None = None) -> str:
    """Sequential path: one crashing run must not stop an overnight batch."""
    try:
        return _run_one(cfg.model_dump_json(), judge, console=console, backup_dir=backup_dir)[1]
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        return f"crashed: {exc!r}"


def _analyze_missing(runs: List[RunConfig], judge: bool, backup_dir: str | None = None) -> None:
    """Finish the analysis of completed runs: all of it if there are no metrics yet, otherwise
    only the steps that ``run_checks.json`` lists as incomplete. One attempt per batch."""
    from analysis.pipeline import STEPS, analyze_run

    for r in runs:
        if _status(r) != "completed":
            continue
        run_dir = r.run_dir()
        checks = run_dir / "run_checks.json"
        if not (run_dir / "run_metrics.json").exists():
            steps = STEPS
        else:
            steps = tuple(json.loads(checks.read_text(encoding="utf-8"))["redo"]) if checks.exists() else ()
        if not steps:
            continue
        try:
            analyze_run(run_dir, judge=judge, steps=steps)
            print(f"analysed {r.run_id} again ({', '.join(steps)}){_check_note(run_dir)}"
                  f"{_backup(run_dir, backup_dir)}", flush=True)
        except Exception as exc:
            print(f"analysis failed again for {r.run_id}: {exc!r}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true", help="re-run per-run analysis + report, no games")
    ap.add_argument("--skip-judge", action="store_true", help="with --analyze-only: no LLM calls, reuse existing judge output")
    ap.add_argument("--only-condition")
    ap.add_argument("--max-workers", type=int, default=1)
    ap.add_argument("--rerun", action="store_true", help="also re-run completed runs")
    ap.add_argument("--quiet", action="store_true", help="don't print games live (always quiet with --max-workers > 1)")
    ap.add_argument("--backup-dir", default=os.environ.get("MMA_BACKUP_DIR"),
                    help="existing folder that gets a copy of every finished game (default: $MMA_BACKUP_DIR)")
    ap.add_argument("--respect-window", action="store_true",
                    help="start no game outside the allowed hours (set by experiments.window)")
    args = ap.parse_args(argv)
    if args.respect_window and args.max_workers > 1:
        ap.error("--respect-window works only with --max-workers 1")

    from analysis.pipeline import analyze_run
    from analysis.report import build_report

    runs = expand_experiment(load_experiment(args.config))
    if args.only_condition:
        runs = [r for r in runs if r.condition_name == args.only_condition]
    if not runs:
        print("no runs in plan", file=sys.stderr)
        return 2
    exp_dir = runs[0].experiment_dir()
    exp_dir.mkdir(parents=True, exist_ok=True)
    plan = [{"run_id": r.run_id, "condition": r.condition_name, "replicate": r.replicate,
             "seed": r.run_seed, "status": _status(r)} for r in _interleave(runs)]
    (exp_dir / "experiment_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    pending = [r for r in _interleave(runs) if args.rerun or _status(r) != "completed"]
    print(f"{exp_dir}: {len(runs)} planned, {len(runs) - len(pending)} completed, {len(pending)} to run")
    drifted = [r for r in runs if _status(r) == "config_changed"]
    for r in drifted:
        manifest = json.loads((r.run_dir() / "run_manifest.json").read_text(encoding="utf-8"))
        print(f"config changed since {r.run_id} was run: {', '.join(_config_drift(r, manifest))}", file=sys.stderr)
    if args.plan_only:
        return 0
    if drifted and not args.rerun and not args.analyze_only:
        print("nothing was run: use a new experiment_name, or --rerun to overwrite these runs", file=sys.stderr)
        return 2

    if args.backup_dir and not Path(args.backup_dir).expanduser().is_dir():
        print(f"nothing was run: backup folder does not exist: {args.backup_dir}", file=sys.stderr)
        return 2
    if not args.backup_dir:
        print("WARNING: no backup folder set (--backup-dir or MMA_BACKUP_DIR); games are stored only here",
              file=sys.stderr)

    if args.analyze_only:
        for r in runs:
            if _status(r) == "completed":
                try:
                    analyze_run(r.run_dir(), judge=not args.skip_judge)
                    print(f"analysed {r.run_id}{_check_note(r.run_dir())}{_backup(r.run_dir(), args.backup_dir)}")
                except Exception as exc:
                    print(f"analysis failed for {r.run_id}: {exc!r}", flush=True)
    elif args.max_workers <= 1:
        for r in pending:
            if args.respect_window and not may_start_game(now_local()):
                print("no more games may start now", flush=True)
                return CLOSED_EXIT
            print(f"-> {r.run_id}", flush=True)
            print(f"   {_safe_run_one(r, True, console=not args.quiet, backup_dir=args.backup_dir)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.max_workers) as pool:
            futures = {pool.submit(_run_one, r.model_dump_json(), True, False, args.backup_dir): r.run_id for r in pending}
            for fut in as_completed(futures):
                try:
                    run_id, status = fut.result()
                except Exception as exc:  # a crash in one run must not stop the batch
                    run_id, status = futures[fut], f"crashed: {exc!r}"
                print(f"{run_id}: {status}", flush=True)

    if not args.analyze_only:
        _analyze_missing(runs, judge=True, backup_dir=args.backup_dir)
    res = build_report(exp_dir)
    print(f"report: {exp_dir / 'stats_report.md'} ({res.get('n_runs_usable', 0)} usable runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
