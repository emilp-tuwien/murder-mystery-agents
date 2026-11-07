"""One suspect: private knowledge, private notes, suspicion history, and its four calls.

An Agent never mutates the public record itself; it returns what it would say
and the game decides what happens.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from mystery import prompts
from mystery.config import RunConfig
from mystery.llm import LLMClient, LLMError, Message
from mystery.scenario import Scenario
from mystery.schemas import accusation_schema, suspicion_schema, turn_schema
from mystery.text import clean_utterance


@dataclass
class TurnDecision:
    agent: str
    action: str
    importance: int
    move: str
    addressed_to: Optional[str]
    suspects_raised: List[str]
    utterance: str
    private_note: str
    forced: bool = False
    failed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class Agent:
    name: str
    scenario: Scenario
    config: RunConfig
    llm: LLMClient
    is_murderer: bool = False
    notes: List[str] = field(default_factory=list)
    suspicion_history: List[dict] = field(default_factory=list)
    _round: int = 0
    _system: Optional[Message] = None

    @property
    def others(self) -> List[str]:
        return [n for n in self.scenario.names if n != self.name]

    @property
    def max_rounds(self) -> int:
        return self.config.max_rounds or self.scenario.max_rounds

    # ── private knowledge ────────────────────────────────────────────────
    def enter_round(self, round_num: int) -> None:
        self._round = round_num
        strategy = ""
        if self.is_murderer and self.config.murderer_behavior_mode == "active_deception":
            strategy = self.scenario.murderer_strategy()
        role = prompts.role_block(
            is_murderer=self.is_murderer, mode=self.config.murderer_behavior_mode, victim=self.scenario.victim,
            round_num=round_num, max_rounds=self.max_rounds, strategy=strategy,
        )
        self._system = prompts.system_message(
            name=self.name, scenario=self.scenario,
            private_knowledge=self.scenario.private_knowledge(self.name, round_num), role=role,
        )

    @property
    def system_message(self) -> Message:
        assert self._system is not None, "enter_round() must be called first"
        return self._system

    # ── calls ────────────────────────────────────────────────────────────
    def introduce(self) -> str:
        msgs = prompts.intro_messages(self.system_message, scenario=self.scenario, people=self.scenario.names)
        result = self.llm.text(msgs, kind="intro", agent=self.name, thinking=self.config.thinking.intro)
        return clean_utterance(result.content, self.name)

    def take_turn(self, *, record_text: str, turn_in_round: int, spoke_this_round: int, spoke_recently: bool,
                  forced_by: Optional[tuple[str, str]] = None, quiet_room: bool = False) -> TurnDecision:
        msgs = prompts.turn_messages(
            self.system_message, record_text=record_text, notes=self.notes[-self.config.private_notes_shown:],
            round_num=self._round, max_rounds=self.max_rounds, turn_in_round=turn_in_round,
            turns_per_round=self.config.conversations_per_round, people=self.scenario.names,
            spoke_this_round=spoke_this_round, spoke_recently=spoke_recently, forced_by=forced_by,
            quiet_room=quiet_room,
        )
        try:
            out, _ = self.llm.structured(msgs, turn_schema(self.others), kind="turn", agent=self.name,
                                         thinking=self.config.thinking.turn)
        except LLMError:
            return TurnDecision(self.name, "listen", 0, "none", None, [], "", "",
                                forced=bool(forced_by or quiet_room), failed=True)
        utterance = clean_utterance(out.utterance, self.name)
        action = out.action if utterance else "listen"
        if (forced_by or quiet_room) and utterance:
            action = "speak"
        if out.private_note:
            self.notes.append(out.private_note.strip())
        return TurnDecision(
            agent=self.name, action=action, importance=out.importance,
            move=out.move if action == "speak" else "none",
            addressed_to=out.addressed_to if action == "speak" else None,
            suspects_raised=list(dict.fromkeys(out.suspects_raised)) if action == "speak" else [],
            utterance=utterance if action == "speak" else "",
            private_note=out.private_note, forced=bool(forced_by or quiet_room),
        )

    def assess_suspicion(self, *, record_text: str, round_num: int) -> Optional[dict]:
        msgs = prompts.suspicion_messages(
            self.system_message, record_text=record_text, prior=self.suspicion_history, round_num=round_num,
            others=self.others, is_murderer=self.is_murderer,
        )
        schema = suspicion_schema(self.others)
        for _ in range(2):
            try:
                out, _ = self.llm.structured(msgs, schema, kind="suspicion", agent=self.name,
                                             thinking=self.config.thinking.suspicion)
            except LLMError:
                return None
            covered = {a.suspect for a in out.assessments}
            if covered == set(self.others):
                snap = {"round": round_num, **out.model_dump()}
                self.suspicion_history.append(snap)
                return snap
        return None  # never covered everyone; logged as a failure by the caller

    def accuse(self, *, record_text: str) -> Optional[dict]:
        msgs = prompts.accusation_messages(
            self.system_message, scenario=self.scenario, record_text=record_text,
            prior=self.suspicion_history, others=self.others,
        )
        try:
            out, _ = self.llm.structured(msgs, accusation_schema(self.others), kind="accusation", agent=self.name,
                                         thinking=self.config.thinking.accusation)
        except LLMError:
            return None
        return out.model_dump()
