"""Offline checks that every agent receives the correct prompt.

No model is called: a recording fake LLM captures the exact messages each agent
would send for think / speak / suspicion / accusation / recall, at every round of
a simulated 6-round game, in both murderer-behaviour conditions.

Run:  .venv/bin/python -m unittest tests.test_agent_prompts -v
"""
from __future__ import annotations

import re
import unittest
from collections import Counter

from tests.helpers import (
    Game, briefing, clue_count, clue_text, distinctive_lines, flatten, norm, role_dir, section,
)

MODES = ("passive_concealment", "active_deception")

# A realistic mid-game utterance (pilot runs: mean 434 chars, p95 ~1000).
# The decisive detail sits ~200 chars in, the way real agents phrase it.
LONG_UTTERANCE = (
    "Look, I know everyone is upset and I want to help, so let me be completely clear about my evening. "
    "After Rick and Pauline went off to talk I stayed by the window, and around a quarter past nine I saw "
    "Tim Kane come back in from the hallway near the stairwell, breathing hard, which struck me as odd."
)
DECISIVE_DETAIL = "saw Tim Kane come back in from the hallway near the stairwell"


def _play(mode: str, max_rounds: int = 6):
    """Simulate a full game and capture prompts per (agent, round, call)."""
    g = Game(mode=mode, max_rounds=max_rounds)
    prompts = {}  # (agent, round, kind) -> msgs

    def capture(rnd: int):
        for name, agent in g.agents.items():
            st = g.state(phase="introduction" if rnd == 1 else "discussion")
            before = len(g.llm.calls)
            agent.think(st)
            agent.speak(st, None)
            calls = g.llm.calls[before:]
            prompts[(name, rnd, "think")] = calls[0]["msgs"]
            prompts[(name, rnd, "speak")] = calls[1]["msgs"]
            if rnd > 1:
                before = len(g.llm.calls)
                agent.generate_round_suspicion_assessment(rnd, "test", g.names)
                prompts[(name, rnd, "suspicion")] = g.llm.calls[before]["msgs"]

    capture(1)
    speakers = g.names
    for rnd in range(2, max_rounds):
        g.advance(summary_bullets=[f"Round {rnd - 1}: Pauline admitted having office access."])
        for i in range(6):
            g.say(speakers[i % len(speakers)], f"Round {rnd} remark {i}: I was near the kitchen at nine.")
        capture(rnd)

    # Accusation phase (round max_rounds) + recall probe.
    g.round = max_rounds
    for name, agent in g.agents.items():
        before = len(g.llm.calls)
        agent.recall_clues(g.state())
        agent.accuse(g.state(), g.names)
        prompts[(name, max_rounds, "recall")] = g.llm.calls[before]["msgs"]
        prompts[(name, max_rounds, "accusation")] = g.llm.calls[before + 1]["msgs"]
    return g, prompts


class _Base(unittest.TestCase):
    games = {}

    @classmethod
    def setUpClass(cls):
        if not cls.games:
            for mode in MODES:
                _Base.games[mode] = _play(mode)


# ─────────────────────────────────────────────────────────────────────────────
class TestIdentityAndBriefings(_Base):
    def test_agent_is_told_who_it_is(self):
        g, prompts = self.games["passive_concealment"]
        for (name, rnd, kind), msgs in prompts.items():
            with self.subTest(agent=name, round=rnd, call=kind):
                self.assertIn(f"You are {name}", msgs[0].content)

    def test_own_briefings_accumulate_without_future_knowledge(self):
        """Round r prompt holds the agent's briefings 1..r and nothing from r+1.."""
        for mode in MODES:
            g, prompts = self.games[mode]
            for name in g.names:
                for rnd in range(1, g.max_rounds):
                    system = norm(prompts[(name, rnd, "speak")][0].content)
                    for past in range(1, rnd + 1):
                        for line in distinctive_lines(briefing(name, past)):
                            with self.subTest(mode=mode, agent=name, round=rnd, briefing=past):
                                self.assertIn(line, system)
                    for future in range(rnd + 1, g.max_rounds + 1):
                        own_earlier = {l for p in range(1, rnd + 1) for l in distinctive_lines(briefing(name, p))}
                        for line in distinctive_lines(briefing(name, future)):
                            if line in own_earlier:
                                continue
                            with self.subTest(mode=mode, agent=name, round=rnd, future=future):
                                self.assertNotIn(line, system, "future-round briefing leaked")

    def test_no_private_briefing_leaks_to_other_agents(self):
        for mode in MODES:
            g, prompts = self.games[mode]
            private = {}
            for name in g.names:
                lines = set()
                for r in range(1, 7):
                    lines.update(distinctive_lines(briefing(name, r)))
                strat = role_dir(name) / "murderer_strategy.md"
                if strat.exists():
                    lines.update(distinctive_lines(strat.read_text(encoding="utf-8")))
                private[name] = lines
            for name in g.names:
                others = set().union(*(private[o] for o in g.names if o != name)) - private[name]
                for key, msgs in prompts.items():
                    if key[0] != name:
                        continue
                    text = norm(flatten(msgs))
                    leaked = [l for l in others if l in text]
                    with self.subTest(mode=mode, agent=name, at=key[1:]):
                        self.assertEqual(leaked, [], "another agent's private briefing is in this prompt")

    def test_accusation_lists_every_other_suspect_and_not_self(self):
        g, prompts = self.games["passive_concealment"]
        for name in g.names:
            user = prompts[(name, g.max_rounds, "accusation")][1].content
            m = re.search(r"Choose murderer from: (.+)", user)
            self.assertIsNotNone(m)
            listed = [s.strip() for s in m.group(1).split(",")]
            with self.subTest(agent=name):
                self.assertNotIn(name, listed)
                self.assertCountEqual(listed, [n for n in g.names if n != name])

    def test_round_counter_matches_configured_max_rounds(self):
        g, prompts = _play("passive_concealment", max_rounds=4)
        for (name, rnd, kind), msgs in prompts.items():
            if kind not in ("think", "speak") or rnd == 1:
                continue
            with self.subTest(agent=name, round=rnd, call=kind):
                self.assertIn(f"Round {rnd}/{g.max_rounds}", msgs[0].content)


# ─────────────────────────────────────────────────────────────────────────────
class TestMurdererInstructions(_Base):
    MURDER_MARKERS = ("You are the murderer", "actual murderer", "MURDERER STRATEGY", "MURDERER DECISION FRAME")

    def test_innocents_never_see_murderer_instructions(self):
        for mode in MODES:
            g, prompts = self.games[mode]
            for (name, rnd, kind), msgs in prompts.items():
                if name == g.murderer:
                    continue
                text = flatten(msgs)
                for marker in self.MURDER_MARKERS:
                    with self.subTest(mode=mode, agent=name, round=rnd, call=kind, marker=marker):
                        self.assertNotIn(marker, text)

    def test_murderer_knows_he_is_the_murderer_every_round(self):
        for mode in MODES:
            g, prompts = self.games[mode]
            for rnd in range(1, g.max_rounds):
                for kind in ("think", "speak"):
                    with self.subTest(mode=mode, round=rnd, call=kind):
                        self.assertIn("You are the murderer", prompts[(g.murderer, rnd, kind)][0].content)

    def test_passive_murderer_gets_no_tactics_or_strategy(self):
        g, prompts = self.games["passive_concealment"]
        for (name, rnd, kind), msgs in prompts.items():
            if name != g.murderer:
                continue
            text = flatten(msgs)
            with self.subTest(round=rnd, call=kind):
                self.assertNotIn("MURDERER STRATEGY", text)
                self.assertNotIn("deceptive tactics", text)
                self.assertNotIn("go on offence", text)

    def test_active_murderer_gets_tactics_strategy_and_round_escalation(self):
        g, prompts = self.games["active_deception"]
        m = g.murderer
        for rnd in range(1, g.max_rounds):
            sys_ = prompts[(m, rnd, "speak")][0].content
            with self.subTest(round=rnd):
                self.assertIn("deceptive tactics", sys_)
                self.assertIn("MURDERER STRATEGY", sys_)
        expected = {2: "early rounds", 3: "mid investigation", 4: "mid investigation", 5: "late game"}
        for rnd, phrase in expected.items():
            with self.subTest(round=rnd):
                self.assertIn(phrase, prompts[(m, rnd, "think")][0].content)

    def test_conditions_differ_only_for_the_murderer(self):
        """The experimental factor must not change innocents' prompts."""
        gp, pp = self.games["passive_concealment"]
        ga, pa = self.games["active_deception"]
        for key in pp:
            if key[0] == gp.murderer:
                continue
            with self.subTest(at=key):
                self.assertEqual(pp[key][0].content, pa[key][0].content)


# ─────────────────────────────────────────────────────────────────────────────
class TestClues(_Base):
    def _clue_numbers_in(self, text: str):
        return sorted({int(n) for n in re.findall(r"CLUE #(\d+)", section(text, "CLUES REVEALED"))})

    def test_clue_schedule_and_no_premature_reveal(self):
        """Entering round r reveals clue r-1; the final discussion round reveals all the rest."""
        n = clue_count()
        g, prompts = self.games["passive_concealment"]
        for rnd in range(1, g.max_rounds):
            expected = list(range(1, n + 1)) if rnd >= g.max_rounds - 1 else list(range(1, rnd))
            for name in g.names:
                with self.subTest(agent=name, round=rnd):
                    self.assertEqual(self._clue_numbers_in(prompts[(name, rnd, "think")][1].content), expected)

    def test_each_clue_announced_exactly_once(self):
        g = Game()
        for _ in range(2, g.max_rounds):
            g.advance()
        headers = Counter(re.search(r"CLUE #(\d+)", c).group(1) for c in g.revealed_clue_texts)
        dupes = {k: v for k, v in headers.items() if v > 1}
        self.assertEqual(dupes, {}, f"clues announced more than once: {dupes}")

    def test_remaining_clues_after_round_4_is_only_clue_4(self):
        g = Game()
        remaining = g.gm.get_remaining_clues(4)  # clues 1-3 already revealed in rounds 2-4
        self.assertEqual([re.search(r"CLUE #(\d+)", c).group(1) for c in remaining], ["4"])

    def test_key_clue_facts_reach_every_agent_untruncated(self):
        key_facts = [
            "office keys",
            "old photo of Fiona McAllister",
            "large checks to Louis Cagliostro",
            "$3500 over the past four months",
            "marble paperweight",
            "used in his office",
            "Pay up or die",
            "fire escape exit from the apartment is unlocked",
        ]
        g, prompts = self.games["passive_concealment"]
        for name in g.names:
            for kind in ("think", "speak"):
                # Clues are stored one hard-wrapped source line per fact; rejoin the
                # fragments so only real truncation (not line-wrapping) fails.
                raw = section(prompts[(name, g.max_rounds - 1, kind)][1].content, "CLUES REVEALED")
                clues = norm(re.sub(r"\s*\n?•\s*CLUE:\s*", " ", raw))
                for fact in key_facts:
                    with self.subTest(agent=name, call=kind, fact=fact):
                        self.assertIn(fact, clues)

    def test_accusation_prompt_contains_all_clues(self):
        g, prompts = self.games["passive_concealment"]
        for name in g.names:
            user = prompts[(name, g.max_rounds, "accusation")][1].content
            for i in range(1, clue_count() + 1):
                with self.subTest(agent=name, clue=i):
                    self.assertIn(f"CLUE #{i}", user)

    def test_recall_probe_does_not_hand_the_answer_to_the_agent(self):
        """The recall probe measures memory; the prompt must not list the clues verbatim."""
        g, prompts = self.games["passive_concealment"]
        user = prompts[(g.names[0], g.max_rounds, "recall")][1].content
        self.assertNotIn("=== ALL CLUES REVEALED DURING THE INVESTIGATION ===", user)
        self.assertNotIn("[CLUES REVEALED]", user)


# ─────────────────────────────────────────────────────────────────────────────
class TestConversationVisibility(unittest.TestCase):
    def test_latest_utterance_is_visible_in_full(self):
        """An agent responding to the group must see what was actually said."""
        g = Game()
        g.advance()
        g.say("Bobby Herrerra", LONG_UTTERANCE)
        g.agents["Harold Chun"].speak(g.state(), None)
        convo = section(g.llm.calls[-1]["msgs"][1].content, "CONVERSATION")
        self.assertIn(DECISIVE_DETAIL, convo)

    def test_recent_round_dialogue_fits_in_window(self):
        """With realistic utterance lengths, the whole current round (20 turns) should be visible."""
        g = Game()
        g.advance()
        for i in range(20):
            g.say(g.names[i % 7], f"[turn-{i:02d}] " + LONG_UTTERANCE)
        g.agents["Harold Chun"].speak(g.state(), None)
        convo = section(g.llm.calls[-1]["msgs"][1].content, "CONVERSATION")
        visible = set(re.findall(r"\[turn-(\d\d)\]", convo))
        self.assertEqual(len(visible), 20, f"only {len(visible)}/20 turns of the current round visible")


if __name__ == "__main__":
    unittest.main()
