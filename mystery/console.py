"""Live terminal view of a running game, in the layout of the pre-rebuild game.

The console only listens: it receives every event from ``EventLog`` and every
finished LLM call from ``LLMClient`` and prints them. It never changes the game,
and an error while printing is swallowed so it can't break a run.

Layout (as in the old ``run_discussion.py`` / ``graphs/discussion.py``):
round banners, a "NEW CLUE DISCOVERED!" box, a header box per turn, every
agent's bid as a bar ("Agent Thoughts"), "Game Master selects: X" with the
reason, the utterance in a speech bubble, a round summary and dialogue-health
line, the private suspicion matrix after each discussion round, and at the end
the accusations, vote tally, belief alignment, verdict banners and the
convergence of suspicion on the murderer over the rounds.
"""
from __future__ import annotations

import sys
import textwrap
from collections import Counter
from typing import Any, Dict, List, Optional, TextIO

from mystery.record import GAME_MASTER

WIDTH = 70

RULE_REASON = {
    "highest_bid": "Highest bid",
    "highest_bid+tiebreak": "Highest bid (tie broken: fewer turns this round, then seeded draw)",
    "saturation_breaker": "Dialogue is repeating itself: only the quietest bidders compete",
    "saturation_breaker+tiebreak": "Dialogue is repeating itself: quietest bidders compete (tie broken)",
    "no_bid_lowest_participation": "Nobody wanted to speak: the quietest agent gets the floor",
    "forced_reply": "Was asked a direct question and must answer",
}


def boxed(lines, style: str = "double", width: int = WIDTH) -> str:
    tl, tr, bl, br, h, v = {"double": "╔╗╚╝═║", "single": "┌┐└┘─│"}[style]
    inner = width - 2
    lines = lines if isinstance(lines, list) else [lines]
    return "\n".join([tl + h * inner + tr, *(v + str(x).center(inner) + v for x in lines), bl + h * inner + br])


class Console:
    def __init__(self, stream: Optional[TextIO] = None, show_calls: bool = False):
        self.out = stream or sys.stdout
        self.show_calls = show_calls  # one line per successful LLM call (failures are always shown)
        self.max_rounds: Any = "?"
        self.names: List[str] = []
        self.murderer: Optional[str] = None
        self.round = 0
        self.phase = ""
        self.last_speaker: Optional[str] = None
        self.round_utts: List[Dict[str, Any]] = []
        self.round_rules: Counter = Counter()
        self.pending_suspicion: Dict[str, Dict[str, Any]] = {}
        self.suspicion_by_round: Dict[int, Dict[str, Dict[str, Any]]] = {}
        self.accusations: List[Dict[str, Any]] = []

    # ── output helpers ───────────────────────────────────────────────────
    def _p(self, text: str = "") -> None:
        print(text, file=self.out, flush=True)

    def _wrapped(self, text: str, indent: str = "  ") -> None:
        for para in (text or "").splitlines() or [""]:
            for line in textwrap.wrap(para, WIDTH - len(indent)) or [""]:
                self._p(indent + line)

    def _banner(self, title: str, char: str = "=") -> None:
        self._p()
        self._p(char * WIDTH)
        self._p(title.center(WIDTH))
        self._p(char * WIDTH)

    def _section(self, title: str) -> None:
        self._p()
        self._p("-" * 50)
        self._p(title.upper())
        self._p("-" * 50)

    def _speech(self, speaker: str, text: str, tags: str = "") -> None:
        self._p()
        self._p(f" {speaker}:{tags}")
        self._p("  ╭" + "─" * 64 + "╮")
        for line in textwrap.wrap(text or "", 60) or [""]:
            self._p(f"  │  {line:<62}│")
        self._p("  ╰" + "─" * 64 + "╯")

    def _turn_header(self, turn: int) -> None:
        label = f"  TURN {turn:<3} │ Round {self.round}/{self.max_rounds} │ Phase: {self.phase.upper()}"
        self._p()
        self._p("┌" + "─" * 68 + "┐")
        self._p(f"│{label:<68}│")
        self._p("└" + "─" * 68 + "┘")

    def _first(self, name: str) -> str:
        return name.split()[0] + ("*" if name == self.murderer else "")

    # ── listeners ────────────────────────────────────────────────────────
    def on_event(self, e: Dict[str, Any]) -> None:
        try:
            if e["type"] != "suspicion_assessed":
                self._flush_suspicion()
            handler = getattr(self, "_ev_" + e["type"], None)
            if handler:
                handler(e)
        except Exception:  # never let the display break a game
            pass

    def on_llm_call(self, rec: Dict[str, Any]) -> None:
        try:
            if rec.get("event") == "ok":
                if self.show_calls:
                    self._p(f"     · {rec.get('agent')}: {rec.get('kind')} ({rec.get('latency_s', 0):.0f}s)")
            else:
                self._p(f"     ! {rec.get('agent')}: {rec.get('kind')} {rec.get('event')} {str(rec.get('error', ''))[:120]}")
        except Exception:
            pass

    # ── game start, rounds, clues ────────────────────────────────────────
    def _ev_run_started(self, e):
        self.max_rounds = e.get("max_rounds", "?")
        self.names = list(e.get("suspects") or [])
        self.murderer = e.get("murderer")
        self._p(boxed([e.get("title") or "MURDER MYSTERY", e["run_id"]]))
        if e.get("title"):
            self._p(f"Scenario loaded: {e['title']}")
        self._p(f"Loaded agents: {self.names} ({len(self.names)} agents)")
        self._p(f"  [Murderer: {self.murderer}]  The murderer knows they did it from Round 1.")
        self._p(f"Condition: {e.get('condition')} ({e.get('murderer_behavior_mode')})  ·  seed {e.get('seed')}")
        self._p(f"Game will have {self.max_rounds} rounds with {e.get('conversations_per_round')} "
                f"conversations per discussion round.")

    def _ev_round_started(self, e):
        self.round, self.phase = e["round"], e["phase"]
        self.max_rounds = e.get("max_rounds", self.max_rounds)
        self.round_utts, self.round_rules, self.last_speaker = [], Counter(), None
        self._p()
        if self.phase == "introduction":
            self._p(boxed(f"ROUND {self.round}/{self.max_rounds}: INTRODUCTIONS"))
            self._p("\n   Introduction round - agents will introduce themselves in order")
        elif self.phase == "accusation":
            self._p(boxed(f"ROUND {self.round}/{self.max_rounds}: FINAL ROUND - TIME TO ACCUSE"))
            self._p("\nThe investigation is complete. Each player must now accuse someone of being the murderer.")
            self._p("Remember: players CANNOT accuse themselves!\n")
        elif self.round == 2:
            self._p(boxed(f"ROUND {self.round}/{self.max_rounds}: THE INVESTIGATION BEGINS"))
        else:
            self._p(boxed(f"ROUND {self.round}/{self.max_rounds}"))

    def _ev_clue_revealed(self, e):
        title = e.get("title") or f"CLUE #{e['clue_number']}"
        text = (e.get("text") or "").strip()
        if text.splitlines()[:1] == [title.strip()]:
            text = text.split("\n", 1)[1].strip() if "\n" in text else ""
        self._p()
        self._p(boxed(["NEW CLUE DISCOVERED!", title], style="single"))
        self._p()
        self._wrapped(text)
        self._p("═" * WIDTH)

    # ── turns ────────────────────────────────────────────────────────────
    def _ev_turn_decided(self, e):
        self._turn_header(e["turn"])
        decisions = e.get("decisions") or []
        effective = e.get("effective") or {}
        self.round_rules[e.get("selection_rule", "")] += 1
        if decisions:
            self._p("\n  Agent Thoughts (bids for the floor):")
            for d in decisions:
                if d.get("failed"):
                    self._p(f"     {d['agent']:<20} (bid failed)")
                    continue
                score = d.get("expected")
                score = float(d.get("importance", 0)) if score is None else float(score)
                bar = max(0, min(9, round(score)))
                act = " SPEAK " if d.get("action") == "speak" else " listen"
                eff = effective.get(d["agent"])
                eff_s = f"  (−penalty → {eff:.1f})" if eff is not None and abs(eff - score) > 1e-6 else ""
                self._p(f"     {d['agent']:<20}{act} [{'█' * bar}{'░' * (9 - bar)}] {score:.1f}/9{eff_s}")
            if self.last_speaker:
                self._p(f"     {self.last_speaker:<20}  (just spoke - excluded)")
        rule = e.get("selection_rule", "")
        reason = RULE_REASON.get(rule, rule)
        win = next((d for d in decisions if d.get("agent") == e["speaker"]), None)
        if win and win.get("expected") is not None and rule.startswith("highest_bid"):
            reason += f" ({effective.get(e['speaker'], win['expected']):.1f}/9)"
        self._p(f"\n   Game Master selects: {e['speaker']}")
        self._p(f"     └─ {reason}")
        if rule == "forced_reply":
            self._p("     ⚡ (Direct address - must respond)")
        if win and win.get("intent"):
            self._wrapped(f"intent: {win['intent']}", indent="        ")
        if e.get("speaker_note"):
            self._wrapped(f"private note: {e['speaker_note']}", indent="        ")

    def _ev_utterance(self, e):
        if e["speaker"] == GAME_MASTER:
            if e["text"].startswith("New evidence:"):
                return  # the clue itself is printed in full by _ev_clue_revealed
            self._p()
            self._wrapped(f"Game Master: {e['text']}", indent="  ")
            return
        if e.get("selection_rule") == "intro_order":
            self._turn_header(e["turn"])
        tags = []
        if e.get("move") and e["move"] != "none" and e.get("selection_rule") != "intro_order":
            tags.append(e["move"])
        if e.get("addressed_to"):
            tags.append(f"→ {e['addressed_to']}")
        if e.get("suspects_raised"):
            tags.append("suspects: " + ", ".join(e["suspects_raised"]))
        self._speech(e["speaker"], e["text"], f"  [{' · '.join(tags)}]" if tags else "")
        if e.get("fallback"):
            self._p("   (fallback utterance: the LLM call failed)")
        self.last_speaker = e["speaker"]
        self.round_utts.append(e)

    # ── end of round ─────────────────────────────────────────────────────
    def _ev_round_summarized(self, e):
        bullets = e.get("bullets") or []
        self._p()
        self._p(f"   Round {e['round']} summary: {len(bullets)} key facts (Game Master)")
        for b in bullets:
            self._wrapped(f"• {b}", indent="     ")
        if self.phase == "discussion" and self.round_utts:
            counts = Counter(u["speaker"] for u in self.round_utts)
            self._p(f"\n   Round {e['round']} dialogue health:")
            self._p("     Turns by agent: " + ", ".join(f"{self._first(n)} {counts.get(n, 0)}" for n in self.names))
            self._p("     How the speaker was chosen: "
                    + ", ".join(f"{r} {c}" for r, c in self.round_rules.most_common()))
            self._p(f"\n   Generating private suspicion assessments for Round {e['round']}...")

    def _ev_suspicion_assessed(self, e):
        self.pending_suspicion[e["agent"]] = e

    def _flush_suspicion(self) -> None:
        if not self.pending_suspicion:
            return
        snaps, self.pending_suspicion = self.pending_suspicion, {}
        rnd = next(iter(snaps.values()))["round"]
        self.suspicion_by_round[rnd] = snaps
        self._p(f"   Private suspicion assessments complete ({len(snaps)} agents).")
        self._p()
        self._p(self._matrix(snaps, f"SUSPICION MATRIX - Round {rnd}"))
        if self.murderer:
            top1 = sum(1 for s in snaps.values() if s.get("top_suspect") == self.murderer)
            top3 = sum(1 for s in snaps.values() if self.murderer in self._top3(s))
            self._p(f"\n   → On the real murderer ({self.murderer}): {top1}/{len(snaps)} have them as top suspect, "
                    f"{top3}/{len(snaps)} have them in their top 3.")

    @staticmethod
    def _top3(snap: Dict[str, Any]) -> List[str]:
        ranked = sorted(snap.get("assessments") or [], key=lambda a: -a.get("suspicion_score", 0))
        return [a["suspect"] for a in ranked[:3]]

    def _matrix(self, snaps: Dict[str, Dict[str, Any]], title: str) -> str:
        col, name_w = 10, 18
        header = f"{'observer / suspect':<{name_w}}" + "".join(f"{self._first(s)[:col - 1]:>{col}}" for s in self.names)
        lines = [title, header, "-" * len(header)]
        for obs in self.names:
            if obs not in snaps:
                continue
            scores = {a["suspect"]: a.get("suspicion_score") for a in snaps[obs].get("assessments") or []}
            cells = "".join(f"{'—' if s == obs else str(scores.get(s, '·')):>{col}}" for s in self.names)
            snap = snaps[obs]
            lines.append(f"{obs[:name_w]:<{name_w}}{cells}  ◀ top: {snap.get('top_suspect')} "
                         f"(unc {snap.get('overall_uncertainty')}/10)")
        lines.append("scores: 1 (innocent) - 10 (guilty)   '*' = actual murderer   '—' = self   '·' = no score")
        return "\n".join(lines)

    # ── accusations and verdict ──────────────────────────────────────────
    def _ev_accusation(self, e):
        self.accusations.append(e)
        self._p(f"  {e['agent']} is deliberating... accuses {e.get('accused')}")

    def _ev_verdict(self, e):
        self._section("Final accusations")
        last_top = self._last_private_top()
        for a in self.accusations:
            self._p(f"\n{a['agent']} accuses {a.get('accused')}:")
            self._p(f"  Confidence: {a.get('confidence')}/100")
            if a["agent"] in last_top:
                self._p(f"  Belief state: last private top suspect was {last_top[a['agent']]}")
            self._p(f"  Primary basis: {a.get('primary_basis')}")
            self._wrapped(f"Reasoning: {a.get('reasoning', '')}", indent="  ")
            if a.get("evidence_items"):
                self._p("  Evidence:")
                for item in a["evidence_items"]:
                    self._wrapped(f"- {item}", indent="    ")
            if a.get("uncertainty"):
                self._wrapped(f"Uncertainty: {a['uncertainty']}", indent="  ")

        self._section("Vote tally")
        votes = e.get("votes") or {}
        for name in sorted(self.names, key=lambda n: -votes.get(n, 0)):
            n = votes.get(name, 0)
            marker = "  ← MURDERER" if name == self.murderer else ""
            self._p(f"  {name:<20} {'█' * n} ({n} votes){marker}")
        self._p(f"  VOTES: {', '.join(f'{k} {v}' for k, v in sorted(votes.items(), key=lambda kv: -kv[1]))}")

        self._section("Belief alignment")
        with_top = [a for a in self.accusations if a["agent"] in last_top]
        same = sum(1 for a in with_top if last_top[a["agent"]] == a.get("accused"))
        right = sum(1 for a in self.accusations if a.get("accused") == self.murderer)
        n_all = len(self.accusations) or 1
        if with_top:
            self._p(f"  Accused their own last private top suspect: {same}/{len(with_top)} "
                    f"({100 * same / len(with_top):.0f}%)")
        self._p(f"  Accused the real murderer:                  {right}/{n_all} ({100 * right / n_all:.0f}%)")

        self._banner("GROUP VERDICT")
        if e.get("tied"):
            self._p(f"TIE! The group suspects: {', '.join(e.get('leaders') or [])} → no group verdict")
        else:
            self._p(f"THE GROUP HAS DECIDED: {e.get('group_choice')} IS THE MURDERER!")
        self._banner("THE TRUTH REVEALED")
        self._p(f"The murderer was {e['murderer']}.")
        self._banner("FINAL VERDICT")
        if e.get("solved"):
            self._p(f"CORRECT! {e['murderer']} was indeed the murderer! The group solved the mystery.")
        else:
            self._p(f"WRONG! The real murderer was {e['murderer']}! The killer got away with it...")

        if self.suspicion_by_round and self.murderer:
            self._section(f"Suspicion convergence on {self.murderer}")
            self._p("  (how many agents privately suspected the real murderer each round)\n")
            for rnd, snaps in sorted(self.suspicion_by_round.items()):
                total = len(snaps)
                t1 = sum(1 for s in snaps.values() if s.get("top_suspect") == self.murderer)
                t3 = sum(1 for s in snaps.values() if self.murderer in self._top3(s))
                self._p(f"  Round {rnd}: [{'█' * t3}{'░' * (total - t3)}] top-3: {t3}/{total}   |   "
                        f"top suspect: {t1}/{total}")

    def _last_private_top(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for rnd in sorted(self.suspicion_by_round):
            for agent, snap in self.suspicion_by_round[rnd].items():
                out[agent] = snap.get("top_suspect")
        return out

    def _ev_llm_failure(self, e):
        self._p(f"   ⚠ LLM failure: {e.get('kind')} / {e.get('agent')} {e.get('detail', '')}")

    def _ev_run_finished(self, e):
        self._p(f"\n  run {e.get('status')} after {e.get('wallclock_s', 0) / 60:.1f} min")
