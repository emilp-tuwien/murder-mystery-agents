"""Run one game and write its artifacts.

    run_dir/
      run_manifest.json   config, versions, provenance, status, timing, token totals
      events.jsonl        everything that happened (source of truth)
      llm_calls.jsonl     every LLM request: tokens, latency, content, reasoning
      transcript.md       human-readable transcript

Usage:  .venv/bin/python -m mystery.run --config configs/smoke.yaml [--condition NAME] [--replicate 1] [--quiet]
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import traceback
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from mystery import prompts
from mystery.console import Console
from mystery.config import RunConfig, expand_experiment, load_experiment
from mystery.events import EventLog, read_events
from mystery.game import Game
from mystery.graph import build_graph, step_budget
from mystery.llm import LLMClient
from mystery.scenario import Scenario

REPO_ROOT = Path(__file__).resolve().parent.parent


def git_state() -> Dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    dirty = git("status", "--porcelain", "--", "mystery", "experiments", "analysis", "scenarios", "configs")
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(dirty), "dirty_files": dirty.splitlines()[:50]}


def server_info(base_url: str) -> Any:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=10) as resp:
            data = json.load(resp)
        return data.get("data", data)
    except Exception as exc:  # informational only
        return {"error": repr(exc)}


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def write_transcript(run_dir: Path) -> None:
    lines = []
    for e in read_events(run_dir / "events.jsonl"):
        if e["type"] == "round_started":
            lines.append(f"\n## Round {e['round']} ({e['phase']})\n")
        elif e["type"] == "utterance":
            tag = "" if e["speaker"] == "Game Master" else f" _[{e.get('selection_rule')}]_"
            lines.append(f"**{e['speaker']}**{tag}: {e['text']}\n")
        elif e["type"] == "accusation":
            lines.append(f"- **{e['agent']}** accuses **{e['accused']}** ({e['confidence']}): {e['reasoning']}")
        elif e["type"] == "verdict":
            lines.append(f"\n**Verdict:** votes {e['votes']} -> group choice {e['group_choice']} "
                         f"({'SOLVED' if e['solved'] else 'not solved'}; murderer {e['murderer']})")
    (run_dir / "transcript.md").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def llm_totals(path: Path) -> Dict[str, Any]:
    totals = {"calls": 0, "failed_requests": 0, "invalid_outputs": 0, "prompt_tokens": 0,
              "completion_tokens": 0, "latency_s": 0.0}
    if not path.exists():
        return totals
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["event"] == "ok":
            totals["calls"] += 1
            totals["prompt_tokens"] += rec["prompt_tokens"]
            totals["completion_tokens"] += rec["completion_tokens"]
            totals["latency_s"] += rec["latency_s"]
        elif rec["event"] == "request_error":
            totals["failed_requests"] += 1
        elif rec["event"] == "validation_error":
            totals["invalid_outputs"] += 1
    totals["latency_s"] = round(totals["latency_s"], 1)
    return totals


def run_game(cfg: RunConfig, transport=None, console: bool = False) -> Path:
    """Run one game. ``transport`` replaces the HTTP client (tests use a fake).

    ``console=True`` prints the game live to stdout (turns, bids, clues, votes).
    """
    scenario = Scenario(cfg.scenario_path)  # before the cleanup: a broken path must not delete earlier results
    run_dir = cfg.run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    # A (re-)run starts clean: game logs and any analysis of an earlier attempt are
    # removed, so a failed re-run can never leave old metrics in the report.
    for stale in ("events.jsonl", "llm_calls.jsonl", "transcript.md", "run_metrics.json", "run_validation.json",
                  "judgments.jsonl", "judge_calls.jsonl", "factcheck.jsonl", "factcheck_calls.jsonl",
                  "no_discussion.jsonl", "no_discussion_calls.jsonl"):
        (run_dir / stale).unlink(missing_ok=True)
    for table in run_dir.glob("*.csv"):
        table.unlink()
    manifest: Dict[str, Any] = {
        "run_id": cfg.run_id, "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "config": cfg.model_dump(), "run_seed": cfg.run_seed,
        "scenario": {"id": scenario.scenario_id, "hash": scenario.content_hash(), "murderer": scenario.murderer},
        "prompt_template_hashes": prompts.template_hashes(),
        "git": git_state(), "server": server_info(cfg.llm.base_url) if transport is None else "fake",
        "python": platform.python_version(),
    }
    _write_json(run_dir / "run_manifest.json", manifest)
    events = EventLog(run_dir / "events.jsonl", cfg.run_id)
    llm = LLMClient(cfg.llm, seed=cfg.run_seed, call_log_path=run_dir / "llm_calls.jsonl", transport=transport)
    if console:
        view = Console()
        events.listeners.append(view.on_event)
        llm.listeners.append(view.on_llm_call)
    game = None
    start = time.monotonic()
    try:
        game = Game(cfg, scenario, llm, events)
        events.emit("run_started", condition=cfg.condition_name, murderer_behavior_mode=cfg.murderer_behavior_mode,
                    murderer=scenario.murderer, suspects=scenario.names, title=scenario.data.get("title"),
                    max_rounds=game.max_rounds, conversations_per_round=cfg.conversations_per_round, seed=cfg.run_seed)
        build_graph(game).invoke({"steps": 0}, {"recursion_limit": step_budget(game)})
        manifest["status"] = "completed"
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        raise
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = "".join(traceback.format_exception(exc))[-4000:]
        if game is None:  # broken setup, not a failed game: record it, then let the caller see it
            raise
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["wallclock_s"] = round(time.monotonic() - start, 1)
        manifest["verdict"] = game.verdict if game else None
        manifest["llm"] = llm_totals(run_dir / "llm_calls.jsonl")
        events.emit("run_finished", status=manifest["status"], wallclock_s=manifest["wallclock_s"])
        _write_json(run_dir / "run_manifest.json", manifest)
        write_transcript(run_dir)
    return run_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run a single game.")
    ap.add_argument("--config", required=True, help="experiment YAML")
    ap.add_argument("--condition", help="condition name (default: first)")
    ap.add_argument("--replicate", type=int, default=1)
    ap.add_argument("--quiet", action="store_true", help="don't print the game live")
    args = ap.parse_args(argv)
    runs = expand_experiment(load_experiment(args.config))
    cond = args.condition or runs[0].condition_name
    match = [r for r in runs if r.condition_name == cond and r.replicate == args.replicate]
    if not match:
        print(f"no run for condition={cond} replicate={args.replicate}", file=sys.stderr)
        return 2
    run_dir = run_game(match[0], console=not args.quiet)
    status = json.loads((run_dir / "run_manifest.json").read_text())["status"]
    print(f"{run_dir}: {status}")
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
