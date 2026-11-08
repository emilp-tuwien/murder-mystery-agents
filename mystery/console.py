"""Live terminal view of a running game.

The console only listens: it receives every event from ``EventLog`` and every
finished LLM call from ``LLMClient`` and prints them. It never changes the game,
and an error while printing is swallowed so it can't break a run.
"""
from __future__ import annotations

import sys
import textwrap
from typing import Any, Dict, Optional, TextIO

from mystery.record import GAME_MASTER

WIDTH = 72
KIND_LABEL = {"bid": "bid", "speak": "speaks", "turn": "bid+speech", "intro": "intro", "summary": "round summary", "suspicion": "suspicion",
              "accusation": "accusation"}


class Console:
    def __init__(self, stream: Optional[TextIO] = None, show_calls: bool = True):
        self.out = stream or sys.stdout
        self.show_calls = show_calls
        self.max_rounds = "?"

    # ── output helpers ───────────────────────────────────────────────────
    def _p(self, text: str = "") -> None:
        print(text, file=self.out, flush=True)

    def _box(self, title: str) -> None:
        self._p()
        self._p("┌" + "─" * (WIDTH - 2) + "┐")
        self._p("│ " + title.ljust(WIDTH - 4) + " │")
        self._p("└" + "─" * (WIDTH - 2) + "┘")

    def _wrapped(self, text: str, indent: str = "   ") -> None:
        for para in (text or "").splitlines() or [""]:
            for line in textwrap.wrap(para, WIDTH - len(indent)) or [""]:
                self._p(indent + line)

    def _speech(self, speaker: str, text: str, note: str = "") -> None:
        self._p()
        self._p(f" {speaker}{note}:")
        self._p("  ╭" + "─" * (WIDTH - 4) + "╮")
        for line in textwrap.wrap(text or "", WIDTH - 8) or [""]:
            self._p("  │ " + line.ljust(WIDTH - 6) + " │")
        self._p("  ╰" + "─" * (WIDTH - 4) + "╯")

    # ── listeners ────────────────────────────────────────────────────────
    def on_event(self, e: Dict[str, Any]) -> None:
        try:
            handler = getattr(self, "_ev_" + e["type"], None)
            if handler:
                handler(e)
        except Exception:  # never let the display break a game
            pass

    def on_llm_call(self, rec: Dict[str, Any]) -> None:
        if not self.show_calls:
            return
        try:
            kind = KIND_LABEL.get(rec.get("kind"), rec.get("kind"))
            if rec.get("event") == "ok":
                self._p(f"     · {rec.get('agent')} — {kind} ({rec.get('latency_s', 0):.0f}s)")
            else:
                self._p(f"     ! {rec.get('agent')} — {kind}: {rec.get('event')} {rec.get('error', '')[:120]}")
        except Exception:
            pass

    # ── events ───────────────────────────────────────────────────────────
    def _ev_run_started(self, e):
        self.max_rounds = e.get("max_rounds", "?")
        self._p("═" * WIDTH)
        self._p(f"  {e['run_id']}")
        self._p(f"  condition: {e.get('condition')}  ·  murderer: {e.get('murderer')}  ·  seed {e.get('seed')}")
        self._p(f"  {self.max_rounds} rounds, {e.get('conversations_per_round')} turns per discussion round")
        self._p("═" * WIDTH)

    def _ev_round_started(self, e):
        self._box(f"ROUND {e['round']}/{e.get('max_rounds', self.max_rounds)}  │  {e['phase'].upper()}")

    def _ev_clue_revealed(self, e):
        self._p()
        title = e.get("title") or f"CLUE #{e['clue_number']}"
        text = e.get("text", "")
        if text.strip().splitlines()[:1] == [title.strip()]:
            text = text.strip().split("\n", 1)[1] if "\n" in text.strip() else ""
        self._p(f"  🔎 {title}")
        self._wrapped(text.strip(), indent="     ")

    def _ev_turn_decided(self, e):
        decisions = e.get("decisions") or []
        effective = e.get("effective") or {}
        if decisions:
            self._p()
            self._p("   Bids:")
            for d in decisions:
                if d.get("failed"):
                    self._p(f"     {d['agent']:<20} (failed)")
                    continue
                score = d.get("expected")
                score = float(d.get("importance", 0)) if score is None else float(score)
                bar = max(0, min(9, round(score)))
                act = "SPEAK " if d.get("action") == "speak" else "listen"
                eff = effective.get(d["agent"])
                eff_s = f"  → {eff:.1f}" if eff is not None and abs(eff - score) > 1e-6 else ""
                intent = f"  “{d['intent']}”" if d.get("intent") else ""
                self._p(f"     {d['agent']:<20} {act} [{'█' * bar}{'░' * (9 - bar)}] {score:.1f}/9{eff_s}{intent}")
        self._p(f"   ▶ {e['speaker']}  ({e.get('selection_rule')})")
        if e.get("speaker_note"):
            self._wrapped(f"💭 {e['speaker_note']}", indent="     ")

    def _ev_utterance(self, e):
        if e["speaker"] == GAME_MASTER:
            if e["text"].startswith("New evidence:"):
                return  # the clue itself was printed in full by _ev_clue_revealed
            self._p()
            self._p(" Game Master:")
            self._wrapped(e["text"])
            return
        tags = []
        if e.get("move") and e["move"] != "none" and e.get("selection_rule") != "intro_order":
            tags.append(e["move"])
        if e.get("addressed_to"):
            tags.append(f"→ {e['addressed_to']}")
        if e.get("suspects_raised"):
            tags.append("suspects: " + ", ".join(e["suspects_raised"]))
        note = f"  [{' · '.join(tags)}]" if tags else ""
        self._p(f"\n   turn {e['turn']} · round {e['round']}/{self.max_rounds}")
        self._speech(e["speaker"], e["text"], note)
        if e.get("fallback"):
            self._p("   (fallback utterance: the LLM call failed)")

    def _ev_round_summarized(self, e):
        bullets = e.get("bullets") or []
        self._p()
        self._p(f"   Round {e['round']} summary:")
        for b in bullets:
            self._wrapped(f"• {b}", indent="     ")

    def _ev_suspicion_assessed(self, e):
        rows = sorted(e.get("assessments") or [], key=lambda a: -a.get("suspicion_score", 0))
        top = ", ".join(f"{a['suspect']} {a['suspicion_score']}" for a in rows[:3])
        self._p(f"   {e['agent']:<20} suspects most: {top}")

    def _ev_accusation(self, e):
        self._p(f"   {e['agent']:<20} accuses {e.get('accused')}  ({e.get('confidence')}%, {e.get('primary_basis')})")

    def _ev_verdict(self, e):
        votes = ", ".join(f"{k} {v}" for k, v in sorted(e["votes"].items(), key=lambda kv: -kv[1]))
        self._p()
        self._p("═" * WIDTH)
        self._p(f"  VOTES: {votes}")
        if e.get("tied"):
            self._p(f"  TIE between {', '.join(e['leaders'])} → no group verdict")
        else:
            self._p(f"  GROUP ACCUSES: {e.get('group_choice')}")
        self._p(f"  Murderer was {e['murderer']} → {'SOLVED' if e['solved'] else 'MURDERER ESCAPES'}")
        self._p("═" * WIDTH)

    def _ev_llm_failure(self, e):
        self._p(f"   ⚠ LLM failure: {e.get('kind')} / {e.get('agent')} {e.get('detail', '')}")

    def _ev_run_finished(self, e):
        self._p(f"\n  run {e.get('status')} after {e.get('wallclock_s', 0) / 60:.1f} min")
