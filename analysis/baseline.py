"""No-discussion baseline (RQ3): the same seven agents accuse from briefings and clues alone.

Same model, prompts, briefings and voting rule as the game's accusation round, but nobody has
said anything: no conversation, no private notes, no suspicion history. The difference between
this and the game's verdict is what the discussion adds. Written to ``no_discussion.jsonl``
(one line per voter). An existing complete file is kept: it is data, not a re-analysis.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from analysis.versions import start_step
from mystery.agent import Agent
from mystery.config import RunConfig
from mystery.game import tally
from mystery.llm import LLMClient, system
from mystery.record import PublicRecord
from mystery.scenario import Scenario

FILE = "no_discussion.jsonl"
NO_DISCUSSION = ("In this game there was no discussion: nobody has said anything aloud since the body was found. "
                 "Each person decides alone, from the clues and their own knowledge.")
DISCUSSED, KNOWN = "All four clues are now known and have been discussed.", "All four clues are now known."


def read_baseline(run_dir: Path) -> List[Dict[str, Any]]:
    path = run_dir / FILE
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def baseline_verdict(rows: List[Dict[str, Any]], scenario: Scenario) -> Optional[Dict[str, Any]]:
    """Verdict of the no-discussion vote, or None unless all suspects cast a valid vote."""
    votes = Counter(r["accused"] for r in rows if not r["error"])
    return tally(votes, scenario.murderer) if sum(votes.values()) == len(scenario.names) else None


def baseline_run(run_dir: Path, *, transport=None) -> Path:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    cfg = RunConfig(**manifest["config"])
    scenario = Scenario(cfg.scenario_path)
    out_path = run_dir / FILE
    if baseline_verdict(read_baseline(run_dir), scenario):
        return out_path
    max_rounds = cfg.max_rounds or scenario.max_rounds
    record = PublicRecord()
    for r in range(2, max_rounds):
        for clue in scenario.clues_for_round(r, max_rounds):
            record.reveal_clue(0, r, clue)
    record.announce(0, max_rounds, NO_DISCUSSION)
    text = record.render(max_rounds, cfg.transcript_window_turns)
    # The innocents' prompts are identical in both conditions, so the seed must differ by
    # condition or both conditions would sample the same votes twice.
    offset = 3_000_000 if cfg.murderer_behavior_mode == "passive_concealment" else 4_000_000
    start_step(run_dir, "no_discussion", [FILE, "no_discussion_calls.jsonl", "no_discussion_prompts.jsonl.gz"], cfg,
               transport=transport)
    llm = LLMClient(cfg.llm, seed=cfg.run_seed + offset, call_log_path=run_dir / "no_discussion_calls.jsonl",
                    transport=transport)
    rows = []
    for name in scenario.names:
        agent = Agent(name=name, scenario=scenario, config=cfg, llm=llm, is_murderer=name == scenario.murderer)
        agent.enter_round(max_rounds)
        agent._system = system(agent.system_message["content"].replace(DISCUSSED, KNOWN))
        result = agent.accuse(record_text=text)
        rows.append({"agent": name, "agent_is_murderer": agent.is_murderer, "error": result is None,
                     "accused": result and result["accused"], "confidence": result and result["confidence"],
                     "correct": None if result is None else result["accused"] == scenario.murderer,
                     "reasoning": result and result["reasoning"]})
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return out_path
