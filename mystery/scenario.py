"""Scenario data: suspects, private briefings, clues and the clue schedule.

Everything scenario-specific lives in ``scenario.json`` plus the text files next
to it; this module only reads and normalises them. Layout::

    scenario.json
    clues/clue<N>.txt                      first line = "CLUE #N: Title"
    roles/<slug>/rounds/<R>/description.txt
    roles/<murderer-slug>/murderer_strategy.md   (active_deception only)

Round briefings: round 1 is the character background; rounds 2+ are each a
*complete* "recent events" briefing for that stage (they are cumulative in the
source material), so an agent's private knowledge at round R is
``background + briefing(R)``. Nothing is appended round after round.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


def reflow(text: str) -> str:
    """Join hard-wrapped lines into paragraphs; keep blank-line paragraph breaks.

    The source texts are typewriter-wrapped at ~65 chars. Re-flowing keeps each
    sentence intact (no mid-sentence fragments) without changing any words.
    Underline rules (``=====`` / ``-----``) are dropped.
    """
    paragraphs: List[str] = []
    current: List[str] = []
    for raw in text.replace("\r\n", "\n").split("\n"):
        line = raw.strip()
        if re.fullmatch(r"[=\-]{3,}", line):
            continue
        if not line:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        current.append(line)
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(re.sub(r"\s+", " ", p).strip() for p in paragraphs)


@dataclass(frozen=True)
class Clue:
    number: int
    title: str  # e.g. "CLUE #1: The Body"
    body: str   # reflowed text without the title line

    @property
    def full_text(self) -> str:
        return f"{self.title}\n{self.body}"


@dataclass(frozen=True)
class Suspect:
    name: str
    slug: str


class Scenario:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.root = self.path.parent
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.data = data
        self.scenario_id: str = data["scenario_id"]
        self.title: str = data["title"]
        self.victim: str = data["victim_name"]
        self.murderer: str = data["murderer_name"]
        self.location: str = data["location"]
        self.victim_status_line: str = data["victim_status_line"]
        self.introduction_text: str = data.get("introduction_text", "")
        self.investigation_goal: str = data["investigation_goal"]
        self.shared_facts: List[str] = data.get("shared_facts", [])  # known to everyone, every role
        self.accusation_question: str = data["accusation_question"]
        self.suspects: List[Suspect] = [Suspect(s["name"], s["slug"]) for s in data["suspects"]]
        self.address_aliases: Dict[str, List[str]] = data.get("address_aliases", {})
        self.max_rounds: int = int(data["max_rounds"])
        self.clue_schedule: Dict[int, List[int]] = {
            int(r): [int(c) for c in clues] for r, clues in data["clue_schedule"].items()
        }
        self.judge_gate_facts: List[dict] = data.get("judge_gate_facts", [])
        self.clues: Dict[int, Clue] = self._load_clues()
        self._validate()

    # ── loading ──────────────────────────────────────────────────────────
    def _load_clues(self) -> Dict[int, Clue]:
        clues: Dict[int, Clue] = {}
        for path in sorted((self.root / "clues").glob("clue*.txt")):
            number = int(re.findall(r"\d+", path.stem)[0])
            raw = path.read_text(encoding="utf-8").strip()
            first, _, rest = raw.partition("\n")
            clues[number] = Clue(number=number, title=first.strip(), body=reflow(rest))
        return clues

    def _validate(self) -> None:
        names = self.names
        if self.murderer not in names:
            raise ValueError(f"murderer {self.murderer!r} is not a listed suspect")
        scheduled = [c for clues in self.clue_schedule.values() for c in clues]
        if len(scheduled) != len(set(scheduled)):
            raise ValueError("clue_schedule reveals a clue more than once")
        missing = set(scheduled) - set(self.clues)
        if missing:
            raise ValueError(f"clue_schedule references missing clue files: {sorted(missing)}")
        for s in self.suspects:
            if not self._briefing_path(s.slug, 1).exists():
                raise ValueError(f"no round-1 briefing for {s.name}")

    def _briefing_path(self, slug: str, round_num: int) -> Path:
        return self.root / "roles" / slug / "rounds" / str(round_num) / "description.txt"

    # ── suspects ─────────────────────────────────────────────────────────
    @property
    def names(self) -> List[str]:
        return [s.name for s in self.suspects]

    def slug(self, name: str) -> str:
        for s in self.suspects:
            if s.name == name:
                return s.slug
        raise KeyError(name)

    # ── private knowledge ────────────────────────────────────────────────
    def briefing(self, name: str, round_num: int) -> str:
        """The briefing file for ``round_num`` (or the latest one before it)."""
        slug = self.slug(name)
        for r in range(round_num, 0, -1):
            path = self._briefing_path(slug, r)
            if path.exists():
                return path.read_text(encoding="utf-8").strip()
        return ""

    def private_knowledge(self, name: str, round_num: int) -> str:
        background = self.briefing(name, 1)
        if round_num <= 1:
            return background
        current = self.briefing(name, round_num)
        return f"{background}\n\n--- What you remember now (round {round_num}) ---\n{current}"

    def murderer_strategy(self) -> str:
        path = self.root / "roles" / self.slug(self.murderer) / "murderer_strategy.md"
        return path.read_text(encoding="utf-8").strip() if path.exists() else ""

    # ── clue schedule ────────────────────────────────────────────────────
    def clues_for_round(self, round_num: int, max_rounds: int) -> List[Clue]:
        """Clues revealed when entering ``round_num``.

        Rounds 2..max_rounds-1 are discussion rounds; round ``max_rounds`` is the
        accusation. If a run uses fewer rounds than the schedule (e.g. a smoke
        test), every clue scheduled later is revealed in the last discussion
        round, so all evidence is always debated before accusations.
        """
        last_discussion = max_rounds - 1
        if round_num < 2 or round_num > last_discussion:
            return []
        numbers = list(self.clue_schedule.get(round_num, []))
        if round_num == last_discussion:
            numbers += [c for r, cs in sorted(self.clue_schedule.items()) if r > round_num for c in cs]
        return [self.clues[n] for n in numbers]

    def clue_reveal_round(self, max_rounds: int) -> Dict[int, int]:
        return {c.number: r for r in range(2, max_rounds) for c in self.clues_for_round(r, max_rounds)}

    # ── provenance ───────────────────────────────────────────────────────
    def content_hash(self) -> str:
        h = hashlib.sha256()
        for path in sorted(self.root.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                h.update(str(path.relative_to(self.root)).encode())
                h.update(path.read_bytes())
        return h.hexdigest()[:16]


def name_patterns(name: str, aliases: Optional[Dict[str, List[str]]] = None) -> List[str]:
    """Lower-case ways a suspect can be addressed: full name, first name, aliases."""
    full = name.lower()
    out = [full, full.split()[0]]
    out += [a.lower() for a in (aliases or {}).get(name, [])]
    return list(dict.fromkeys(out))
