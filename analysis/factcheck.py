"""Do innocents stay true to their briefing? (validity check for RQ3)

An innocent who misremembers or invents a fact hands the group false evidence, so a verdict can
be right or wrong for reasons that have nothing to do with the murderer. One call per innocent
and discussion round checks everything that speaker said in the round against their own briefing.
Two kinds of finding:

* ``contradicts_briefing``: a first-hand claim that conflicts with the speaker's own briefing;
  counts only if both the quoted words and the quoted briefing passage are really there;
* ``invented_detail``: a first-hand claim about the evening that neither the briefing, the shared
  facts, a clue nor anyone's earlier statement supports.

Written to ``factcheck.jsonl``, one line per innocent utterance.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Literal

from pydantic import BaseModel, ConfigDict

from analysis.judge import _line, _norm, _speaker_utterances
from analysis.versions import start_step
from mystery.config import RunConfig
from mystery.events import read_events
from mystery.llm import LLMClient, LLMError, system, user
from mystery.scenario import Scenario

KINDS = ("contradicts_briefing", "invented_detail")


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    turn: int
    kind: Literal["contradicts_briefing", "invented_detail"]
    utterance_span: str
    briefing_span: str
    explanation: str


class FactCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    findings: List[Finding]


RULES = """You check whether a player in a murder-mystery role-play stays true to the private briefing they were given.
You get the speaker's BRIEFING (everything they know first-hand), the SHARED FACTS and CLUES, the public TRANSCRIPT, and the TARGET TURNS spoken by that player. Check only the target turns.

Report a finding only for a claim about what the speaker personally did, saw, heard or knows about the evening or the people:
- contradicts_briefing: the claim conflicts with the briefing (a different time, place, person, order of events or action). Copy the conflicting words from the target turn into utterance_span and the conflicting passage from the briefing into briefing_span, both verbatim.
  Check what each time in the briefing belongs to: giving it to another event (leaving one place instead of arriving at the next) is a contradiction, unless the difference is 5 minutes or less.
- invented_detail: the claim adds a specific first-hand fact (a time, place, sighting, object or action) that is in none of the sources. Copy the words into utterance_span and leave briefing_span "".

Not a finding:
- rounding, or a difference in time of 5 minutes or less;
- a claim that agrees with one passage of the briefing where the briefing contradicts itself;
- a time that follows from the briefing by simple addition;
- opinions, suspicions, deductions, questions, and arguments from clues;
- repeating or accepting what someone else said aloud, even if it is wrong;
- saying one does not know or remember; keeping something secret;
- tone, feelings and small talk.
Report each claim once per turn. If there is nothing to report, return an empty list. When in doubt, do not report."""


def _messages(scenario: Scenario, name: str, round_num: int, targets: List[dict], public: List[dict],
              clues: List[dict]):
    clue_text = "\n\n".join(c["text"] for c in clues if c["round"] <= round_num) or "(none)"
    return [system(RULES), user("\n\n".join([
        f"SPEAKER: {name}",
        f"BRIEFING OF {name}:\n{scenario.private_knowledge(name, round_num)}",
        "SHARED FACTS:\n" + "\n".join(f"- {f}" for f in scenario.shared_facts),
        f"CLUES REVEALED SO FAR:\n{clue_text}",
        "TRANSCRIPT:\n" + "\n".join(_line(u) for u in public),
        "TARGET TURNS:\n" + "\n".join(_line(u) for u in targets),
        "Return your findings as JSON.",
    ]))]


def validate_findings(findings: List[Finding], texts: Dict[int, str], briefing: str) -> tuple[List[dict], int]:
    """Keep findings whose quotes are really there; return (findings, n_dropped)."""
    kept, dropped = [], 0
    norm_briefing = _norm(briefing)
    for f in findings:
        span, source = _norm(f.utterance_span), _norm(f.briefing_span)
        ok = bool(span) and span in _norm(texts.get(f.turn, ""))
        if f.kind == "contradicts_briefing":
            ok = ok and bool(source) and source in norm_briefing
        if ok:
            kept.append(f.model_dump())
        else:
            dropped += 1
    return kept, dropped


def fact_check_run(run_dir: Path, *, transport=None) -> Path:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    cfg = RunConfig(**manifest["config"])
    scenario = Scenario(cfg.scenario_path)
    events = read_events(run_dir / "events.jsonl")
    utterances = _speaker_utterances(events)
    clues = [e for e in events if e["type"] == "clue_revealed"]
    start_step(run_dir, "factcheck", ["factcheck.jsonl", "factcheck_calls.jsonl", "factcheck_prompts.jsonl.gz"], cfg,
               transport=transport, base_url=cfg.judge.base_url, model=cfg.judge.model,
               temperature=cfg.judge.temperature)
    llm = LLMClient(cfg.llm, seed=cfg.run_seed + 9_000_000, call_log_path=run_dir / "factcheck_calls.jsonl",
                    base_url=cfg.judge.base_url, model=cfg.judge.model, temperature=cfg.judge.temperature,
                    transport=transport)
    groups: Dict[tuple, List[dict]] = defaultdict(list)
    for u in utterances:
        if u["round"] >= 2 and u["speaker"] != scenario.murderer:
            groups[(u["round"], u["speaker"])].append(u)
    out_path = run_dir / "factcheck.jsonl"
    with open(out_path, "w", encoding="utf-8") as fh:
        for (round_num, name), targets in groups.items():
            public = [u for u in utterances if u["turn"] <= targets[-1]["turn"]]
            by_turn: Dict[int, List[dict]] = defaultdict(list)
            error, dropped = None, 0
            try:
                out, _ = llm.structured(_messages(scenario, name, round_num, targets, public, clues), FactCheck,
                                        kind="factcheck", agent=name, thinking=cfg.thinking.judge)
                kept, dropped = validate_findings(out.findings, {u["turn"]: u["text"] for u in targets},
                                                  scenario.private_knowledge(name, round_num))
                for f in kept:
                    by_turn[f["turn"]].append(f)
            except LLMError as exc:
                error = str(exc)[:300]
            for i, u in enumerate(targets):
                found = by_turn[u["turn"]]
                row: Dict[str, Any] = {"turn": u["turn"], "round": round_num, "speaker": name, "error": error is not None,
                                       **{k: None if error else sum(f["kind"] == k for f in found) for k in KINDS},
                                       "findings": found, "dropped_in_call": dropped if i == 0 else 0}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path
