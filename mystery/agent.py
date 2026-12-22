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
from mystery.schemas import (BID_GRAMMAR, BID_PREFILL, accusation_schema, bid_schema, expected_digit,
                             speech_schema, suspicion_schema)
from mystery.text import clean_utterance


@dataclass
class BidDecision:
    """An agent's bid for the floor (the cheap call).

    ``importance`` is the digit the model wrote; ``expected`` is the probability-weighted
    mean over all ten digits (what the turn policy uses); ``digit_probs`` is p(0..9)."""
    agent: str
    action: str
    importance: int
    intent: str = ""
    failed: bool = False
    expected: Optional[float] = None
    digit_probs: List[float] = field(default_factory=list)

    @property
    def score(self) -> float:
        return self.importance if self.expected is None else self.expected

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class Speech:
    """What an agent says when it has the floor, plus its private bookkeeping."""
    agent: str
    utterance: str
    move: str = "reason"
    addressed_to: Optional[str] = None
    suspects_raised: List[str] = field(default_factory=list)
    private_note: str = ""
    forced: bool = False
    failed: bool = False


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
            rules=prompts.rules_block(scenario=self.scenario, max_rounds=self.max_rounds,
                                      turns_per_round=self.config.conversations_per_round),
        )

    @property
    def system_message(self) -> Message:
        assert self._system is not None, "enter_round() must be called first"
        return self._system

    # ── calls ────────────────────────────────────────────────────────────
    def introduce(self) -> str:
        msgs = prompts.intro_messages(self.system_message, scenario=self.scenario, people=self.scenario.names)
        result = self.llm.text(msgs, kind="intro", agent=self.name, thinking=self.config.thinking.intro)
        return clean_utterance(result.content, self.name, self.scenario.address_aliases)

    def _turn_view(self, record_text: str, turn_in_round: int) -> Dict[str, Any]:
        return dict(record_text=record_text, notes=self.notes[-self.config.private_notes_shown:] if self.config.private_notes_shown else [],
                    round_num=self._round, max_rounds=self.max_rounds, turn_in_round=turn_in_round,
                    turns_per_round=self.config.conversations_per_round, people=self.scenario.names)

    def bid(self, *, record_text: str, turn_in_round: int, spoke_this_round: int,
            spoke_recently: bool) -> BidDecision:
        msgs = prompts.bid_messages(self.system_message, **self._turn_view(record_text, turn_in_round),
                                    spoke_this_round=spoke_this_round, spoke_recently=spoke_recently)
        try:
            out, result = self.llm.scored(msgs, bid_schema(), prefill=BID_PREFILL, grammar=BID_GRAMMAR,
                                          kind="bid", agent=self.name, thinking=self.config.thinking.bid)
        except LLMError:
            return BidDecision(self.name, "listen", 0, failed=True)
        expected, dist = expected_digit(result.first_token_probs, fallback=out.importance)
        return BidDecision(self.name, out.action, out.importance,
                           out.intent.strip() if out.action == "speak" else "", expected=expected, digit_probs=dist)

    def speak(self, *, record_text: str, turn_in_round: int, forced_by: Optional[tuple[str, str]] = None,
              quiet_room: bool = False, intent: str = "") -> Speech:
        msgs = prompts.speak_messages(self.system_message, **self._turn_view(record_text, turn_in_round),
                                      forced_by=forced_by, quiet_room=quiet_room, intent=intent,
                                      is_murderer=self.is_murderer)
        forced = bool(forced_by or quiet_room)
        try:
            out, _ = self.llm.structured(msgs, speech_schema(self.others), kind="speak", agent=self.name,
                                         thinking=self.config.thinking.speak)
        except LLMError:
            return Speech(self.name, "", forced=forced, failed=True)
        utterance = clean_utterance(out.utterance, self.name, self.scenario.address_aliases)
        if not utterance:
            return Speech(self.name, "", forced=forced, failed=True)
        if out.private_note:
            self.notes.append(out.private_note.strip())
        return Speech(agent=self.name, utterance=utterance, move=out.move, addressed_to=out.addressed_to,
                      suspects_raised=list(dict.fromkeys(out.suspects_raised)),
                      private_note=out.private_note, forced=forced)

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
