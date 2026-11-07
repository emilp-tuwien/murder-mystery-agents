"""The public record: everything said aloud or announced, and how agents see it.

Rendering rules (memory_version ``public-record-v1``):

* every revealed clue appears once, in full, in the CLUES section;
* the conversation is shown **verbatim** (no truncation) for the last
  ``window`` entries, extended back so the current round is always complete;
* rounds that scrolled out of the verbatim window are shown as the Game
  Master's round summary.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from mystery.scenario import Clue

GAME_MASTER = "Game Master"


@dataclass
class Entry:
    turn: int
    round: int
    speaker: str
    text: str
    kind: str = "utterance"  # utterance | announcement
    move: str = ""
    addressed_to: Optional[str] = None
    suspects_raised: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RevealedClue:
    clue: Clue
    round: int


class PublicRecord:
    def __init__(self) -> None:
        self.entries: List[Entry] = []
        self.clues: List[RevealedClue] = []
        self.summaries: Dict[int, List[str]] = {}

    # ── writing ──────────────────────────────────────────────────────────
    def announce(self, turn: int, round_num: int, text: str) -> Entry:
        entry = Entry(turn=turn, round=round_num, speaker=GAME_MASTER, text=text, kind="announcement")
        self.entries.append(entry)
        return entry

    def reveal_clue(self, turn: int, round_num: int, clue: Clue) -> Entry:
        if any(rc.clue.number == clue.number for rc in self.clues):
            raise ValueError(f"clue {clue.number} already revealed")
        self.clues.append(RevealedClue(clue=clue, round=round_num))
        return self.announce(turn, round_num, f"New evidence: {clue.title} (full text under CLUES).")

    def say(self, entry: Entry) -> Entry:
        self.entries.append(entry)
        return entry

    def set_summary(self, round_num: int, bullets: List[str]) -> None:
        self.summaries[round_num] = bullets

    # ── reading ──────────────────────────────────────────────────────────
    def utterances(self, round_num: Optional[int] = None) -> List[Entry]:
        return [e for e in self.entries if e.kind == "utterance" and (round_num is None or e.round == round_num)]

    def last_utterance(self) -> Optional[Entry]:
        for e in reversed(self.entries):
            if e.kind == "utterance":
                return e
        return None

    def render(self, current_round: int, window: int) -> str:
        parts = [self.render_clues()]
        start = max(0, len(self.entries) - window)
        first_of_round = next((i for i, e in enumerate(self.entries) if e.round == current_round), len(self.entries))
        start = min(start, first_of_round)
        verbatim = self.entries[start:]
        first_verbatim_round = verbatim[0].round if verbatim else current_round
        older = [r for r in sorted(self.summaries) if r < first_verbatim_round]
        if older:
            lines = ["[EARLIER ROUNDS - Game Master summaries]"]
            for r in older:
                lines.append(f"Round {r}:")
                lines += [f"- {b}" for b in self.summaries[r]]
            parts.append("\n".join(lines))
        partially_shown = start > 0 and self.entries[start - 1].round == first_verbatim_round
        if partially_shown and first_verbatim_round in self.summaries:
            parts.append(f"[Round {first_verbatim_round} summary (its start is not shown verbatim below)]\n"
                         + "\n".join(f"- {b}" for b in self.summaries[first_verbatim_round]))
        parts.append("[CONVERSATION - verbatim, oldest first]\n" + (
            "\n".join(f"(R{e.round}) {e.speaker}: {e.text}" for e in verbatim) or "(nothing said yet)"))
        return "\n\n".join(parts)

    def render_clues(self) -> str:
        if not self.clues:
            return "[CLUES REVEALED]\n(no clues revealed yet)"
        return "[CLUES REVEALED]\n" + "\n\n".join(f"{rc.clue.full_text}\n(revealed in round {rc.round})" for rc in self.clues)

    def render_round(self, round_num: int) -> str:
        return "\n".join(f"{e.speaker}: {e.text}" for e in self.entries if e.round == round_num)
