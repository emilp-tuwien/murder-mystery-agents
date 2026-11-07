"""Shared fixtures for prompt tests.

Builds the real agents for the Business of Murder scenario exactly the way
``run_discussion.run_game_from_config`` does, but with a recording fake LLM so
every prompt an agent would send can be inspected without a model.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "game-master") not in sys.path:
    sys.path.insert(0, str(ROOT / "game-master"))

from agents.agent import Agent, AccusationResult, ClueRecallResult, ThinkResult  # noqa: E402
from game_master import GameMaster  # noqa: E402
from memory.agent_memory import SharedHistory  # noqa: E402
from scenarios import load_scenario_config  # noqa: E402
from schemas.suspicion import RoundSuspicionAssessment, SuspectAssessment  # noqa: E402
from utils.agent_helper import load_character_descriptions  # noqa: E402

SCENARIO_DIR = ROOT / "scenarios" / "business-of-murder"
ROLES_DIR = SCENARIO_DIR / "roles"
CLUES_DIR = SCENARIO_DIR / "clues"

LLM_BASE_URL = os.environ.get("MMA_TEST_LLM_URL", "http://192.168.11.11:8080/v1")
LLM_MODEL = os.environ.get("MMA_TEST_LLM_MODEL", "local_llm")


# ── Fake LLM ────────────────────────────────────────────────────────────────
class _Resp:
    def __init__(self, content: str):
        self.content = content


class RecordingLLM:
    """Duck-types the subset of ChatOpenAI the agents use and records prompts."""

    def __init__(self, names: List[str]):
        self.names = names
        self.calls: List[Dict[str, Any]] = []

    def _record(self, kind: str, msgs):
        self.calls.append({"kind": kind, "msgs": list(msgs)})

    def invoke(self, msgs):
        self._record("text", msgs)
        return _Resp("I was in the kitchen around nine, and I think we should look at the timeline again.")

    def with_structured_output(self, model, method: str = "json_mode"):
        outer = self

        class _Structured:
            def invoke(self_inner, msgs):
                outer._record(model.__name__, msgs)
                return outer._fake(model)

        return _Structured()

    def _fake(self, model):
        if model is ThinkResult:
            return ThinkResult(thought="Weighing the timeline.", action="speak", importance=6, reason_type="timeline")
        if model is RoundSuspicionAssessment:
            return RoundSuspicionAssessment(
                round=0, stage="", agent="",
                suspect_assessments=[
                    SuspectAssessment(suspect=n, suspicion_score=5, confidence_score=3,
                                      primary_reason="placeholder", evidence_categories=[],
                                      strongest_supporting_fact="placeholder")
                    for n in self.names
                ],
                top_suspect=self.names[0], overall_uncertainty=5,
            )
        if model is AccusationResult:
            return AccusationResult(reasoning="x", accused=self.names[0], confidence=50,
                                    evidence_items=["a", "b"])
        if model is ClueRecallResult:
            return ClueRecallResult(recalled_clues=["x"])
        return model.model_construct()


def flatten(msgs) -> str:
    return "\n".join(getattr(m, "content", str(m)) for m in msgs)


def system_and_user(msgs):
    return msgs[0].content, msgs[1].content


# ── Game construction ───────────────────────────────────────────────────────
class Game:
    """Minimal driver mirroring run_discussion + graphs/discussion round flow."""

    def __init__(self, mode: str = "passive_concealment", max_rounds: int = 6, llm: Any = None):
        SharedHistory.reset()
        self.scenario = load_scenario_config(SCENARIO_DIR / "scenario.json")
        descriptions = load_character_descriptions(ROLES_DIR)
        self.names = list(descriptions.keys())
        self.llm = llm or RecordingLLM(self.names)
        self.max_rounds = max_rounds
        self.gm = GameMaster(self.llm, self.names, conversations_per_round=20, max_rounds=max_rounds,
                             clues_dir=CLUES_DIR, scenario=self.scenario)
        self.agents: Dict[str, Agent] = {}
        for n in self.names:
            a = Agent(n, descriptions[n], self.llm, ROLES_DIR,
                      is_murderer=(n == self.scenario.murderer_name),
                      scenario=self.scenario, murderer_behavior_mode=mode)
            a.update_round(1)
            self.agents[n] = a
        self.round = 1
        self.turn = 0
        self.revealed_clue_texts: List[str] = []
        self.history: List[dict] = []
        SharedHistory().append(0, "Game Master", f"ANNOUNCEMENT: {self.scenario.victim_status_line}")
        self.history.append({"turn": 0, "round": 1, "speaker": "Game Master",
                             "text": f"ANNOUNCEMENT: {self.scenario.victim_status_line}"})

    @property
    def murderer(self) -> str:
        return self.scenario.murderer_name

    def say(self, speaker: str, text: str):
        """Append an utterance the way graphs/discussion.update_history does."""
        self.turn += 1
        SharedHistory().append(self.turn, speaker, text)
        utt = {"turn": self.turn, "round": self.round, "speaker": speaker, "text": text}
        self.history.append(utt)
        for a in self.agents.values():
            a.memory.process_dialogue(self.turn, speaker, text, update_shared=False)
            a.observe_utterance(utt, self.names)

    def advance(self, summary_bullets: Optional[List[str]] = None):
        """Mirror of graphs/discussion._advance_to_round (clue selection branch)."""
        old, new = self.round, self.round + 1
        if summary_bullets:
            for a in self.agents.values():
                a.add_round_summary(old, summary_bullets)
        if new >= self.gm.max_rounds - 1:
            clues = self.gm.get_remaining_clues(old)
        else:
            single = self.gm.get_clue_for_round(new)
            clues = [single] if single else []
        for c in clues:
            SharedHistory().append(self.turn, "Game Master", f"[NEW EVIDENCE] {c}")
            self.revealed_clue_texts.append(c)
        for a in self.agents.values():
            a.update_round(new)
            for c in clues:
                a.add_clue_to_memory(c)
        self.round = new
        return clues

    def state(self, phase: str = "discussion", **extra) -> dict:
        s = {
            "history": list(self.history),
            "current_round": self.round,
            "current_stage": "test",
            "phase": phase,
            "turn": self.turn,
            "thoughts": {n: {} for n in self.names},
            "pending_obligation": None,
            "last_speaker": None,
        }
        s.update(extra)
        return s


# ── Scenario ground truth helpers ───────────────────────────────────────────
def role_dir(name: str) -> Path:
    return ROLES_DIR / name.lower().replace(" ", "-")


def briefing(name: str, rnd: int) -> str:
    p = role_dir(name) / "rounds" / str(rnd) / "description.txt"
    return p.read_text(encoding="utf-8").strip() if p.exists() else ""


def distinctive_lines(text: str, min_len: int = 60) -> List[str]:
    out = []
    for line in text.splitlines():
        s = re.sub(r"\s+", " ", line).strip()
        if len(s) >= min_len:
            out.append(s)
    return out


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def clue_text(n: int) -> str:
    return (CLUES_DIR / f"clue{n}.txt").read_text(encoding="utf-8")


def clue_count() -> int:
    n = 0
    while (CLUES_DIR / f"clue{n + 1}.txt").exists():
        n += 1
    return n


def section(prompt: str, header: str) -> str:
    """Return the body of a [HEADER] section from build_prompt_context output."""
    m = re.search(rf"\[{re.escape(header)}\]\n(.*?)(?:\n\n\[|\Z)", prompt, re.S)
    return m.group(1) if m else ""


# ── Live server helpers ─────────────────────────────────────────────────────
def server_root() -> str:
    return LLM_BASE_URL.rsplit("/v1", 1)[0]


def server_up() -> bool:
    try:
        with urllib.request.urlopen(f"{LLM_BASE_URL}/models", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def server_ctx() -> int:
    with urllib.request.urlopen(f"{server_root()}/props", timeout=5) as r:
        d = json.load(r)
    return int(d["default_generation_settings"]["n_ctx"])


def count_tokens_chat(msgs) -> int:
    """Exact prompt-token count via the server's chat template + tokenizer."""
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "system" if i == 0 else "user", "content": m.content} for i, m in enumerate(msgs)],
    }
    req = urllib.request.Request(f"{server_root()}/apply-template", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        prompt = json.load(r)["prompt"]
    req = urllib.request.Request(f"{server_root()}/tokenize", data=json.dumps({"content": prompt}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return len(json.load(r)["tokens"])
