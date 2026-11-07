"""Does every prompt fit the local LLM's context window?

Builds a deliberately worst-case end-of-game state (final discussion round,
active-deception murderer with strategy, every clue, a saturated conversation
window of long utterances, saturated thoughts/notes/facts, prior suspicion
snapshots) and counts the exact prompt tokens with the server's own chat
template + tokenizer. Also sizes the Game Master's round summary, which is the
only call that receives a full, untruncated round transcript.

Skipped automatically when the server is unreachable.
Run:  .venv/bin/python -m unittest tests.test_context_budget -v
"""
from __future__ import annotations

import unittest

from langchain_core.messages import HumanMessage, SystemMessage

from tests.helpers import Game, count_tokens_chat, server_ctx, server_up

# Room reserved for the model's output. Qwen3 thinking mode emits reasoning
# tokens before the answer; 8k covers reasoning + a long JSON accusation.
OUTPUT_RESERVE = 8192

LONG = ("I want to be precise about the timeline, because it matters: I was in the living room with Margaret "
        "until about nine fifteen, then I went to the kitchen, and when I came back I noticed the hallway light "
        "was off and the office door was half open, which it had not been earlier. Harold, you were standing by "
        "the coat rack at that point, so you must have seen who walked past. ") * 4   # ~1.5k chars, > pilot p95

REPORT = []


def _worst_case_game():
    g = Game(mode="active_deception")
    for rnd in range(2, g.max_rounds):  # rounds 2..5, all clues revealed by round 5
        g.advance(summary_bullets=[f"R{rnd - 1} fact {i}: someone said something specific about the office."
                                   for i in range(15)])
        for i in range(20):
            g.say(g.names[i % 7], LONG)
    for a in g.agents.values():
        for i in range(30):
            a.memory.add_thought(f"Thought {i}: " + LONG[:300], "speak", 6)
        for r in range(2, g.max_rounds):
            a.generate_round_suspicion_assessment(r, "test", g.names)
    return g


@unittest.skipUnless(server_up(), "local LLM server not reachable")
class TestContextBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = server_ctx()
        cls.g = _worst_case_game()

    @classmethod
    def tearDownClass(cls):
        if REPORT:
            print(f"\n\nContext window n_ctx={cls.ctx}, output reserve={OUTPUT_RESERVE}")
            print(f"{'call':<12}{'agent':<20}{'prompt tokens':>14}{'% of ctx':>10}")
            for kind, agent, n in sorted(REPORT, key=lambda r: -r[2]):
                print(f"{kind:<12}{agent:<20}{n:>14}{100 * n / cls.ctx:>9.1f}%")

    def _check(self, kind, agent, msgs):
        n = count_tokens_chat(msgs)
        REPORT.append((kind, agent, n))
        self.assertLessEqual(n + OUTPUT_RESERVE, self.ctx, f"{kind} for {agent}: {n} prompt tokens")

    def test_agent_calls_fit(self):
        g = self.g
        g.round = g.max_rounds - 1
        for name, agent in g.agents.items():
            for kind, fn in (
                ("think", lambda: agent.think(g.state())),
                ("speak", lambda: agent.speak(g.state(), "Tim Kane asked you: \"where were you at 9:15?\"")),
                ("suspicion", lambda: agent.generate_round_suspicion_assessment(g.round, "test", g.names)),
                ("recall", lambda: agent.recall_clues(g.state())),
                ("accusation", lambda: agent.accuse(g.state(), g.names)),
            ):
                before = len(g.llm.calls)
                fn()
                with self.subTest(agent=name, call=kind):
                    self._check(kind, name, g.llm.calls[before]["msgs"])

    def test_game_master_round_summary_fits(self):
        """GM summarises the full, untruncated round. Size it for 20 long turns + all clues."""
        history = [{"speaker": self.g.names[i % 7], "text": LONG} for i in range(20)]
        history += [{"speaker": "Game Master", "text": c} for c in self.g.revealed_clue_texts]
        before = len(self.g.llm.calls)
        self.g.gm.summarize_round_history(history, 5)
        self._check("gm_summary", "Game Master", self.g.llm.calls[before]["msgs"])


if __name__ == "__main__":
    unittest.main()
