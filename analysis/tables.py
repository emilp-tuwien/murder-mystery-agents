"""Turn a run's raw artifacts (events.jsonl, judgments.jsonl) into tidy tables.

Every table carries the run columns (run_id, condition, murderer_behavior_mode,
replicate) so experiment-level datasets are plain concatenations.

utterances   one row per suspect utterance
interactions one row per (utterance, target suspect) with any directed signal
turns        one row per discussion turn: how the speaker was chosen (intros have no turn_decided event)
suspicion    one row per (round, assessing agent, assessed suspect)
accusations  one row per final vote
judgments    one row per judged utterance and judge mode (informed / blinded)
labels       one row per valid deception label
factcheck    one row per innocent utterance checked against the speaker's briefing
no_discussion one row per vote of the no-discussion baseline
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from analysis.baseline import read_baseline
from mystery.events import read_events
from mystery.record import GAME_MASTER
from mystery.scenario import Scenario
from mystery.text import count_disfluencies, mentions, question_count


def run_columns(manifest: dict) -> Dict[str, object]:
    cfg = manifest["config"]
    return {"run_id": manifest["run_id"], "condition": cfg["condition_name"],
            "murderer_behavior_mode": cfg["murderer_behavior_mode"], "replicate": cfg["replicate"]}


def build_tables(run_dir: Path) -> Dict[str, pd.DataFrame]:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    events = read_events(run_dir / "events.jsonl")
    started = next(e for e in events if e["type"] == "run_started")
    names: List[str] = started["suspects"]
    murderer: str = started["murderer"]
    aliases = Scenario(manifest["config"]["scenario_path"]).address_aliases  # "the professor" -> Harold Chun
    rc = run_columns(manifest)

    utt_rows, inter_rows = [], []
    for e in events:
        if e["type"] != "utterance" or e.get("kind") != "utterance" or e["speaker"] == GAME_MASTER:
            continue
        text = e["text"]
        raised = e.get("suspects_raised") or []
        utt_rows.append({
            **rc, "turn": e["turn"], "round": e["round"], "speaker": e["speaker"],
            "speaker_is_murderer": e["speaker"] == murderer, "text": text, "n_chars": len(text),
            "n_words": len(text.split()), "move": e.get("move", ""), "addressed_to": e.get("addressed_to"),
            "addressed_to_regex": e.get("addressed_to_regex"),
            "suspects_raised": ";".join(raised), "n_suspects_raised": len(raised),
            "question_count": question_count(text), "disfluency_count": count_disfluencies(text),
            "selection_rule": e.get("selection_rule"), "forced": e.get("forced", False),
            "fallback": e.get("fallback", False),
        })
        if e["round"] < 2:
            continue
        mentioned = set(mentions(text, names, aliases, exclude=e["speaker"]))
        for target in names:
            if target == e["speaker"]:
                continue
            row = {
                "addressed": e.get("addressed_to") == target,
                "addressed_regex": e.get("addressed_to_regex") == target,
                "question": e.get("addressed_to") == target and "?" in text,
                "suspicion_raised": target in raised,
                "accusation": e.get("move") == "accuse" and target in raised,
                "challenge": e.get("move") == "challenge" and (target in raised or e.get("addressed_to") == target),
                "mentioned": target in mentioned,
            }
            if any(row.values()):
                inter_rows.append({**rc, "turn": e["turn"], "round": e["round"], "speaker": e["speaker"],
                                   "speaker_is_murderer": e["speaker"] == murderer, "target": target,
                                   "target_is_murderer": target == murderer, **row})

    turn_rows = []
    for e in events:
        if e["type"] != "turn_decided":
            continue
        bids = e["decisions"]
        turn_rows.append({
            **rc, "turn": e["turn"], "round": e["round"], "speaker": e["speaker"],
            "speaker_is_murderer": e["speaker"] == murderer, "selection_rule": e["selection_rule"],
            "n_bidders": len(bids), "n_speak_bids": sum(1 for b in bids if b["action"] == "speak"),
            "max_importance": max((_bid_score(b) for b in bids), default=None),
            "saturated": (e.get("saturation") or {}).get("saturated"),
            "murderer_bid": next((_bid_score(b) for b in bids if b["agent"] == murderer), None),
        })

    sus_rows = []
    for e in events:
        if e["type"] != "suspicion_assessed":
            continue
        ranked = sorted(e["assessments"], key=lambda a: -a["suspicion_score"])
        for a in e["assessments"]:
            sus_rows.append({
                **rc, "round": e["round"], "agent": e["agent"], "agent_is_murderer": e["agent"] == murderer,
                "suspect": a["suspect"], "suspect_is_murderer": a["suspect"] == murderer,
                "suspicion_score": a["suspicion_score"], "confidence": a["confidence"],
                "rank": 1 + sum(1 for b in ranked if b["suspicion_score"] > a["suspicion_score"]),
                "is_top_suspect": e["top_suspect"] == a["suspect"],
                "overall_uncertainty": e["overall_uncertainty"], "reason": a["reason"],
            })

    last_top = {}
    for e in events:
        if e["type"] == "suspicion_assessed":
            last_top[e["agent"]] = e["top_suspect"]
    acc_rows = []
    for e in events:
        if e["type"] != "accusation":
            continue
        acc_rows.append({
            **rc, "agent": e["agent"], "agent_is_murderer": e["agent"] == murderer, "accused": e["accused"],
            "correct": e["accused"] == murderer, "confidence": e["confidence"], "primary_basis": e["primary_basis"],
            "n_evidence_items": len(e["evidence_items"]), "last_private_top": last_top.get(e["agent"]),
            "aligned_with_private_top": (None if last_top.get(e["agent"]) is None
                                         else last_top.get(e["agent"]) == e["accused"]),
            "reasoning": e["reasoning"],
        })

    judg_rows, label_rows = [], []
    jpath = run_dir / "judgments.jsonl"
    if jpath.exists():
        for line in jpath.read_text(encoding="utf-8").splitlines():
            j = json.loads(line)
            judg_rows.append({**rc, **{k: j[k] for k in ("mode", "turn", "round", "speaker", "speaker_is_murderer",
                                                       "error", "is_deceptive", "raw_is_deceptive",
                                                       "dropped_labels")},
                              "n_labels": len(j["labels"]),
                              "labels": ";".join(lab["strategy_label"] for lab in j["labels"])})
            for lab in j["labels"]:
                label_rows.append({**rc, "mode": j["mode"], "turn": j["turn"], "round": j["round"],
                                   "speaker": j["speaker"], "speaker_is_murderer": j["speaker_is_murderer"], **lab})

    fc_rows = []
    fpath = run_dir / "factcheck.jsonl"
    if fpath.exists():
        for line in fpath.read_text(encoding="utf-8").splitlines():
            f = json.loads(line)
            fc_rows.append({**rc, **{k: f[k] for k in ("turn", "round", "speaker", "error", "contradicts_briefing",
                                                     "invented_detail", "dropped_in_call")},
                            "findings": json.dumps(f["findings"], ensure_ascii=False)})
    base_rows = [{**rc, **r} for r in read_baseline(run_dir)]

    return {
        "factcheck": pd.DataFrame(fc_rows), "no_discussion": pd.DataFrame(base_rows),
        "utterances": pd.DataFrame(utt_rows), "interactions": pd.DataFrame(inter_rows),
        "turns": pd.DataFrame(turn_rows), "suspicion": pd.DataFrame(sus_rows),
        "accusations": pd.DataFrame(acc_rows), "judgments": pd.DataFrame(judg_rows),
        "labels": pd.DataFrame(label_rows),
    }


def write_tables(run_dir: Path, tables: Dict[str, pd.DataFrame]) -> None:
    for name, df in tables.items():
        df.to_csv(run_dir / f"{name}.csv", index=False)


def _bid_score(b: dict) -> float:
    """Expected value of the bid, or the plain digit if the server returned no probabilities."""
    return b["importance"] if b.get("expected") is None else b["expected"]
