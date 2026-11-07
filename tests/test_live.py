"""Checks against the real LLM server. Skipped unless MMA_LIVE=1.

    MMA_LIVE=1 .venv/bin/python -m pytest -q tests/test_live.py -s

* context budget: worst-case end-game prompts, counted with the server's own
  tokenizer, must leave room for the completion (reasoning + answer).
"""
import json
import os
import urllib.request

import pytest

from mystery import prompts
from mystery.agent import Agent
from mystery.config import RunConfig
from mystery.llm import LLMClient
from mystery.record import Entry, PublicRecord

pytestmark = pytest.mark.skipif(os.environ.get("MMA_LIVE") != "1", reason="set MMA_LIVE=1 to run live tests")
BASE = RunConfig().llm.base_url.rsplit("/v1", 1)[0]


def _post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def _tokens(messages) -> int:
    prompt = _post("/apply-template", {"messages": messages})["prompt"]
    return len(_post("/tokenize", {"content": prompt})["tokens"])


def _n_ctx() -> int:
    with urllib.request.urlopen(BASE + "/props", timeout=10) as resp:
        return json.load(resp)["default_generation_settings"]["n_ctx"]


def worst_case_record(scenario) -> PublicRecord:
    rec = PublicRecord()
    long = ("I need everyone to hear my whole account, because the timing matters more than anything else here. " * 14)[:1500]
    turn = 0
    for r in range(2, 6):
        for c in scenario.clues_for_round(r, 6):
            rec.reveal_clue(turn, r, c)
        for i in range(20):
            turn += 1
            rec.say(Entry(turn=turn, round=r, speaker=scenario.names[i % 7], text=long))
        rec.set_summary(r, ["Someone claimed something specific about the timeline and the office key."] * 15)
    return rec


def test_context_budget(scenario):
    cfg = RunConfig(murderer_behavior_mode="active_deception")
    n_ctx = _n_ctx()
    rec = worst_case_record(scenario)
    text = rec.render(5, cfg.transcript_window_turns)
    llm = LLMClient(cfg.llm, seed=0)
    worst = {}
    for name in scenario.names:
        a = Agent(name=name, scenario=scenario, config=cfg, llm=llm, is_murderer=name == scenario.murderer)
        a.enter_round(5)
        a.notes = ["A long private note about my reasoning so far, two sentences at most."] * 3
        a.suspicion_history = [{"round": r, "top_suspect": a.others[0], "overall_uncertainty": 5,
                                "assessments": [{"suspect": o, "suspicion_score": 5} for o in a.others]}
                               for r in range(2, 6)]
        turn = prompts.turn_messages(a.system_message, record_text=text, notes=a.notes, round_num=5, max_rounds=6,
                                     turn_in_round=20, turns_per_round=20, people=scenario.names,
                                     spoke_this_round=3, spoke_recently=True, forced_by=None)
        acc = prompts.accusation_messages(a.system_message, scenario=scenario, record_text=text,
                                          prior=a.suspicion_history, others=a.others)
        worst[name] = (_tokens(turn), _tokens(acc))
    print("\nworst-case prompt tokens (turn, accusation):", worst, "n_ctx:", n_ctx)
    biggest = max(max(v) for v in worst.values())
    assert biggest + cfg.llm.max_tokens <= n_ctx
