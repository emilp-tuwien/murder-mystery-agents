"""Game state and the four game steps the graph calls.

Round 1 is introductions, rounds 2..max_rounds-1 are discussion rounds of
``conversations_per_round`` turns, and round ``max_rounds`` is the accusation.
Clues are revealed when a round starts, following the scenario's clue_schedule.
"""
from __future__ import annotations

import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from mystery import prompts
from mystery.agent import Agent, BidDecision, Speech
from mystery.config import RunConfig
from mystery.events import EventLog
from mystery.llm import LLMClient, LLMError
from mystery.record import GAME_MASTER, Entry, PublicRecord
from mystery.scenario import Scenario
from mystery.schemas import RoundSummary
from mystery.text import detect_direct_address, topic_saturation
from mystery.turn_policy import Bid, choose_speaker, forced_addressee


def tally(votes: Counter, murderer: str) -> dict:
    """The group's verdict: the unique plurality; a tie gives no verdict."""
    top = max(votes.values()) if votes else 0
    leaders = sorted(n for n, c in votes.items() if c == top)
    choice = leaders[0] if len(leaders) == 1 else None
    return {"votes": dict(votes), "group_choice": choice, "tied": len(leaders) > 1, "leaders": leaders,
            "murderer": murderer, "solved": choice == murderer, "n_valid_accusations": sum(votes.values())}


class Game:
    def __init__(self, config: RunConfig, scenario: Scenario, llm: LLMClient, events: EventLog):
        self.cfg = config
        self.scenario = scenario
        self.llm = llm
        self.events = events
        self.max_rounds = config.max_rounds or scenario.max_rounds
        if self.max_rounds < 3:
            raise ValueError("max_rounds must be >= 3 (intro, >=1 discussion round, accusation)")
        self.rng = random.Random(config.run_seed)
        self.agents: Dict[str, Agent] = {
            name: Agent(name=name, scenario=scenario, config=config, llm=llm, is_murderer=(name == scenario.murderer))
            for name in scenario.names
        }
        self.record = PublicRecord()
        self.round = 0
        self.turn = 0                 # global utterance counter
        self.turn_in_round = 0
        self.turns_this_round: Counter = Counter()
        self.forced_chain: List[tuple[str, str]] = []
        self.verdict: Optional[dict] = None

    # ── helpers ──────────────────────────────────────────────────────────
    @property
    def last_discussion_round(self) -> int:
        return self.max_rounds - 1

    def _pool(self, fn, items):
        workers = max(1, self.cfg.llm.max_parallel_calls)
        if workers == 1:
            return [fn(i) for i in items]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fn, items))

    def _record_text(self) -> str:
        return self.record.render(self.round, self.cfg.transcript_window_turns)

    def _failure(self, kind: str, agent: str, detail: str = "") -> None:
        self.events.emit("llm_failure", round=self.round, turn=self.turn, kind=kind, agent=agent, detail=detail)

    def _announce(self, text: str) -> None:
        entry = self.record.announce(self.turn, self.round, text)
        self.events.emit("utterance", **entry.to_dict(), selection_rule="game_master", forced=False)

    # ── steps ────────────────────────────────────────────────────────────
    def start_round(self) -> None:
        self.round += 1
        self.turn_in_round = 0
        self.turns_this_round = Counter()
        self.forced_chain = []
        for agent in self.agents.values():
            agent.enter_round(self.round)
        phase = ("introduction" if self.round == 1 else
                 "accusation" if self.round == self.max_rounds else "discussion")
        self.events.emit("round_started", round=self.round, phase=phase, max_rounds=self.max_rounds)
        if self.round == 1:
            self._announce(f"{self.scenario.victim_status_line} {self.scenario.introduction_text} "
                           "Before anything else, please introduce yourselves.")
        elif phase == "discussion":
            final = " This is the last round of discussion before accusations." if self.round == self.last_discussion_round else ""
            self._announce(f"Round {self.round} begins. {self.scenario.investigation_goal} One of you is the killer.{final}")
        else:
            self._announce(f"The investigation is over. {self.scenario.accusation_question} Each of you must now accuse one person.")
        for clue in self.scenario.clues_for_round(self.round, self.max_rounds):
            entry = self.record.reveal_clue(self.turn, self.round, clue)
            self.events.emit("clue_revealed", round=self.round, clue_number=clue.number, title=clue.title,
                             text=clue.full_text)
            self.events.emit("utterance", **entry.to_dict(), selection_rule="game_master", forced=False)

    @property
    def intros_done(self) -> bool:
        return self.turn_in_round >= len(self.agents)

    def intro_turn(self) -> None:
        name = self.scenario.names[self.turn_in_round]
        try:
            text = self.agents[name].introduce()
        except LLMError as exc:
            self._failure("intro", name, str(exc))
            text = ""
        self._commit(Speech(name, text or f"I'm {name}.", move="reveal", failed=not text),
                     rule="intro_order", bids=None)

    @property
    def round_done(self) -> bool:
        return self.turn_in_round >= self.cfg.conversations_per_round

    def discussion_turn(self) -> None:
        """One turn: a forced reply, or cheap bids from everyone but the last speaker and then
        one speaking call by the winner."""
        record_text = self._record_text()
        utterances = [e for e in self.record.utterances() if e.round == self.round]
        last = utterances[-1] if utterances else None
        recent = [e.speaker for e in self.record.utterances()][-self.cfg.recent_speaker_window:]
        turn_no = self.turn_in_round + 1

        def speak(name: str, **kw) -> Speech:
            return self.agents[name].speak(record_text=record_text, turn_in_round=turn_no, **kw)

        target = forced_addressee(utterances, self.forced_chain, self.cfg.max_forced_pair_exchanges)
        if target:
            speech = speak(target, forced_by=(last.speaker, last.text))
            if not speech.failed:
                self.forced_chain.append((last.speaker, target))
                self._commit(speech, rule="forced_reply", bids=[])
                return
            self._failure("speak", target, "forced reply failed; falling back to bidding")
        self.forced_chain = []

        def bid(name: str) -> BidDecision:
            return self.agents[name].bid(record_text=record_text, turn_in_round=turn_no,
                                         spoke_this_round=self.turns_this_round[name], spoke_recently=name in recent)

        bidders = [n for n in self.scenario.names if last is None or n != last.speaker]
        bids: List[BidDecision] = self._pool(bid, bidders)
        for b in bids:
            if b.failed:
                self._failure("bid", b.agent, "bid failed")
        live = [b for b in bids if not b.failed]
        if not live:
            raise LLMError(f"every bid failed in round {self.round}, turn {turn_no}")
        window = [e.text for e in self.record.utterances()][-self.cfg.saturation_window:]
        saturated, concentration, novelty = topic_saturation(
            window, self.cfg.saturation_concentration, self.cfg.saturation_max_novelty)
        selection = choose_speaker(
            [Bid(b.agent, b.action, b.score) for b in live],
            recent_speakers=recent, turns_this_round=dict(self.turns_this_round), saturated=saturated,
            rng=self.rng, min_speak_importance=self.cfg.min_speak_importance,
            recent_speaker_window=self.cfg.recent_speaker_window,
            recent_speaker_penalty=self.cfg.recent_speaker_penalty,
        )
        winner = next(b for b in live if b.agent == selection.speaker)
        if selection.rule == "no_bid_lowest_participation":
            speech = speak(winner.agent, quiet_room=True)
        else:
            speech = speak(winner.agent, intent=winner.intent)
        if speech.failed:
            self._failure("speak", winner.agent, "speaking call failed; fallback utterance used")
            speech.utterance = "I don't have anything new to add right now."
        self._commit(speech, rule=selection.rule, bids=bids, effective=selection.effective,
                     saturation={"saturated": saturated, "concentration": concentration, "novelty": novelty})

    def _commit(self, s: Speech, *, rule: str, bids: Optional[List[BidDecision]],
                effective: Optional[Dict[str, float]] = None, saturation: Optional[dict] = None) -> None:
        self.turn += 1
        self.turn_in_round += 1
        self.turns_this_round[s.agent] += 1
        entry = Entry(turn=self.turn, round=self.round, speaker=s.agent, text=s.utterance, move=s.move,
                      addressed_to=s.addressed_to, suspects_raised=s.suspects_raised)
        self.record.say(entry)
        regex_addressee = detect_direct_address(s.utterance, self.scenario.names, self.scenario.address_aliases,
                                                exclude=s.agent)
        if bids is not None:
            self.events.emit("turn_decided", round=self.round, turn=self.turn, speaker=s.agent, selection_rule=rule,
                             effective=effective or {}, saturation=saturation or {},
                             decisions=[b.to_dict() for b in bids], speaker_note=s.private_note)
        self.events.emit("utterance", **entry.to_dict(), selection_rule=rule, forced=s.forced,
                         addressed_to_regex=regex_addressee, fallback=s.failed)

    def end_round(self) -> None:
        conversation = self.record.render_round(self.round)
        try:
            out, _ = self.llm.structured(prompts.summary_messages(scenario=self.scenario, round_num=self.round,
                                                                  conversation=conversation,
                                                                  clues=self.record.render_clues()),
                                         RoundSummary, kind="summary", agent=GAME_MASTER,
                                         thinking=self.cfg.thinking.summary)
            bullets = out.bullets
        except LLMError as exc:
            self._failure("summary", GAME_MASTER, str(exc))
            bullets = []
        self.record.set_summary(self.round, bullets)
        self.events.emit("round_summarized", round=self.round, bullets=bullets)
        if self.round < 2:
            return
        record_text = self._record_text()

        def assess(name: str):
            return name, self.agents[name].assess_suspicion(record_text=record_text, round_num=self.round)

        # The murderer's private suspicion is not used by any research question, so it is
        # skipped by default (saves ~5 min per game); ``murderer_suspicion: true`` restores it.
        assessors = [n for n in self.scenario.names if self.cfg.murderer_suspicion or n != self.scenario.murderer]
        for name, snap in self._pool(assess, assessors):
            if snap is None:
                self._failure("suspicion", name)
            else:
                self.events.emit("suspicion_assessed", agent=name, **snap)

    def accusation(self) -> None:
        record_text = self._record_text()

        def accuse(name: str):
            return name, self.agents[name].accuse(record_text=record_text)

        votes: Counter = Counter()
        for name, result in self._pool(accuse, self.scenario.names):
            if result is None:
                self._failure("accusation", name)
                continue
            votes[result["accused"]] += 1
            self.events.emit("accusation", round=self.round, agent=name, **result)
        self.verdict = tally(votes, self.scenario.murderer)
        self.events.emit("verdict", **self.verdict)
