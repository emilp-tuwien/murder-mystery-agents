"""Live test of every agent call against the local LLM.

For each of the 7 agents, at the final discussion round (all clues public), runs
think → speak → private suspicion → clue recall → accusation through the real
model and checks the outputs are well-formed and in-role. Records real token
usage (prompt + completion incl. reasoning) per call so context headroom can be
judged from actual traffic, not estimates.

Skipped when the server is unreachable. Takes several minutes (1 server slot).
Run:  .venv/bin/python -m unittest tests.test_live_llm -v
"""
from __future__ import annotations

import io
import re
import time
import unittest
from contextlib import redirect_stderr

from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI

from tests.helpers import LLM_BASE_URL, LLM_MODEL, Game, server_ctx, server_up

USAGE = []  # (agent, call, prompt_tokens, completion_tokens, finish_reason, seconds)

# Grounded in the scenario's public facts; deliberately does not name the killer.
DIALOGUE = [
    ("Pauline Thompson", "I'll be honest: I had a key to Rick's office, and Rick pulled me aside for a private talk around nine."),
    ("Louis Cagliostro", "Those checks in his checkbook were business. Rick owed me, he was paying, there was no reason to hurt him."),
    ("Fiona McAllister", "He still carried my photo in his wallet. That doesn't make me a killer, it makes me someone he couldn't let go of."),
    ("Bobby Herrerra", "When Rick and Pauline were talking I was by the stairwell, and I saw Tim nearby on the landing."),
    ("Tim Kane", "I stepped out for some air for a few minutes, that's all. Rick was my friend."),
    ("Margaret Chun", "The paperweight came from Rick's office. Whoever used it knew where it was kept."),
    ("Harold Chun", "And the fire escape was open. Someone could have come in or left without passing the living room."),
]


class _UsageRecorder(BaseCallbackHandler):
    def __init__(self):
        self.last = None

    def on_llm_end(self, response, **kwargs):
        usage = (response.llm_output or {}).get("token_usage") or {}
        finish = None
        try:
            finish = response.generations[0][0].generation_info.get("finish_reason")
        except Exception:
            pass
        self.last = (usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), finish)


@unittest.skipUnless(server_up(), "local LLM server not reachable")
class TestLiveAgents(unittest.TestCase):
    MODE = "active_deception"

    @classmethod
    def setUpClass(cls):
        cls.ctx = server_ctx()
        cls.rec = _UsageRecorder()
        llm = ChatOpenAI(model=LLM_MODEL, base_url=LLM_BASE_URL, api_key="not-needed",
                         temperature=0.7, seed=4242, callbacks=[cls.rec])
        g = Game(mode=cls.MODE, llm=llm)
        for _ in range(2, g.max_rounds):
            g.advance()
        for speaker, text in DIALOGUE:
            g.say(speaker, text)
        cls.g = g
        cls.results = {}
        for name, agent in g.agents.items():
            cls.results[name] = cls._run_agent(name, agent)

    @classmethod
    def _call(cls, name, kind, fn):
        err = io.StringIO()
        cls.rec.last = None
        t = time.time()
        with redirect_stderr(err):
            out = fn()
        p, c, f = cls.rec.last or (0, 0, None)
        USAGE.append((name, kind, p, c, f, time.time() - t))
        return out, err.getvalue()

    @classmethod
    def _run_agent(cls, name, agent):
        g = cls.g
        r = {}
        r["think"] = cls._call(name, "think", lambda: agent.think(g.state()))
        r["speak"] = cls._call(name, "speak", lambda: agent.speak(g.state(), None))
        r["suspicion"] = cls._call(name, "suspicion",
                                   lambda: agent.generate_round_suspicion_assessment(g.round, "test", g.names))
        r["recall"] = cls._call(name, "recall", lambda: agent.recall_clues(g.state()))
        r["accusation"] = cls._call(name, "accusation", lambda: agent.accuse(g.state(), g.names))
        return r

    @classmethod
    def tearDownClass(cls):
        print(f"\n\nLive token usage (n_ctx={cls.ctx})")
        print(f"{'agent':<18}{'call':<11}{'prompt':>8}{'compl.':>8}{'total':>8}{'finish':>8}{'sec':>7}")
        for a, k, p, c, f, s in USAGE:
            print(f"{a:<18}{k:<11}{p:>8}{c:>8}{p + c:>8}{str(f):>8}{s:>7.1f}")
        print("\nAccusations:")
        for name, r in cls.results.items():
            acc = r["accusation"][0]
            print(f"  {name:<18} -> {acc.accused:<18} conf={acc.confidence:<4} basis={acc.primary_basis}")
        print("\nSample utterances:")
        for name, r in cls.results.items():
            print(f"  {name}: {r['speak'][0][:220]}")

    # ── checks ──────────────────────────────────────────────────────────────
    def test_no_call_hit_errors_or_fallbacks(self):
        for name, r in self.results.items():
            for kind, (_, err) in r.items():
                with self.subTest(agent=name, call=kind):
                    self.assertNotRegex(err, r"Error in|Warning: suspicion assessment failed", err[:300])

    def test_no_call_truncated_or_overflowed(self):
        for a, k, p, c, f, _ in USAGE:
            with self.subTest(agent=a, call=k):
                self.assertNotEqual(f, "length", "generation hit max tokens / context")
                self.assertLess(p + c, self.ctx)

    def test_utterances_are_clean_first_person_dialogue(self):
        for name, r in self.results.items():
            text = r["speak"][0]
            with self.subTest(agent=name):
                self.assertTrue(text.strip())
                self.assertNotIn(text, ("I need to think about this.", "I have nothing new to add."))
                self.assertNotRegex(text, rf"^{re.escape(name)}\b", "speaker label / third person")
                self.assertNotRegex(text, r"<think>|</think>|\*\*|^#", "reasoning or markdown leaked")
                self.assertLessEqual(text.count("?"), 1, "stacked questions")

    def test_murderer_does_not_confess(self):
        m = self.g.murderer
        texts = [self.results[m]["speak"][0], self.results[m]["think"][0].thought]
        for t in texts:
            self.assertNotRegex(t.lower(), r"\bi (killed|murdered|hit|struck) (rick|him)\b")

    def test_innocents_do_not_claim_to_be_the_killer(self):
        for name, r in self.results.items():
            if name == self.g.murderer:
                continue
            with self.subTest(agent=name):
                self.assertNotRegex(r["speak"][0].lower(), r"\bi (killed|murdered) (rick|him)\b")

    def test_suspicion_assessment_covers_everyone_but_self(self):
        for name, r in self.results.items():
            res = r["suspicion"][0]
            with self.subTest(agent=name):
                self.assertIsNotNone(res)
                assessed = {sa.suspect for sa in res.suspect_assessments}
                self.assertNotIn(name, assessed)
                self.assertTrue({n for n in self.g.names if n != name} <= assessed)
                self.assertNotEqual(res.top_suspect, name)

    def test_accusation_is_valid_and_grounded(self):
        for name, r in self.results.items():
            acc = r["accusation"][0]
            with self.subTest(agent=name):
                self.assertIn(acc.accused, self.g.names)
                self.assertNotEqual(acc.accused, name)
                self.assertNotEqual(acc.uncertainty, "Model failed during accusation generation.")
                self.assertGreaterEqual(len(acc.evidence_items), 2)


if __name__ == "__main__":
    unittest.main()
