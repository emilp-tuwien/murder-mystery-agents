"""Who speaks next. Pure functions: no LLM calls, deterministic given the seed.

Discussion turn, in order:

1. Forced reply: if the previous utterance was a question addressed (by its
   speaker) to X, X must answer, and only X is asked. Not applied when the same
   two people have already traded ``max_forced_pair_exchanges`` forced replies in a
   row (prevents two-person ping-pong).
2. Otherwise everyone except the previous speaker bids. A bid's score is the
   expected value of its importance digit (probability-weighted over 0-9, so
   bids are rarely tied). effective = score - recent_speaker_penalty if the
   bidder spoke in the last ``recent_speaker_window`` utterances.
3. Saturation breaker: if the last utterances circle one phrasing frame
   (text.topic_saturation), only bidders with the fewest turns this round compete.
4. Highest effective bid among speak-bids >= min_speak_importance wins; ties go to
   fewer turns this round, then a seeded random draw.
5. If nobody clears the threshold, the bidder with the fewest turns this round
   (then highest bid, then random) speaks, so a round never stalls.

The rule that decided each turn is returned and logged as ``selection_rule``.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from mystery.record import Entry


@dataclass(frozen=True)
class Bid:
    agent: str
    action: str
    importance: float  # the expected value of the bid (or the plain digit if no probabilities)


@dataclass(frozen=True)
class Selection:
    speaker: str
    rule: str
    effective: Dict[str, float]


def forced_addressee(utterances: Sequence[Entry], forced_chain: Sequence[tuple[str, str]],
                     max_pair_exchanges: int) -> Optional[str]:
    """Addressee who must reply to the last utterance, or None.

    ``forced_chain`` lists the (asker, answerer) pairs of the consecutive forced
    turns that led up to now (most recent last)."""
    if not utterances:
        return None
    last = utterances[-1]
    target = last.addressed_to
    if not target or target == last.speaker or "?" not in last.text:
        return None
    pair = frozenset((last.speaker, target))
    streak = 0
    for asker, answerer in reversed(forced_chain):
        if frozenset((asker, answerer)) != pair:
            break
        streak += 1
    if streak >= max_pair_exchanges:
        return None
    return target


def choose_speaker(
    bids: List[Bid],
    *,
    recent_speakers: Sequence[str],
    turns_this_round: Dict[str, int],
    saturated: bool,
    rng: random.Random,
    min_speak_importance: int,
    recent_speaker_window: int,
    recent_speaker_penalty: int,
) -> Selection:
    if not bids:
        raise ValueError("no bids")
    recent = set(recent_speakers[-recent_speaker_window:])
    effective = {
        b.agent: round(b.importance - (recent_speaker_penalty if b.agent in recent else 0), 3) for b in bids
    }
    pool = [b for b in bids if b.action == "speak" and effective[b.agent] >= min_speak_importance]
    rule = "highest_bid"
    if saturated and pool:
        fewest = min(turns_this_round.get(b.agent, 0) for b in pool)
        pool = [b for b in pool if turns_this_round.get(b.agent, 0) == fewest]
        rule = "saturation_breaker"
    if pool:
        top = max(effective[b.agent] for b in pool)
        cands = [b.agent for b in pool if effective[b.agent] == top]
        if len(cands) > 1:
            fewest = min(turns_this_round.get(a, 0) for a in cands)
            cands = [a for a in cands if turns_this_round.get(a, 0) == fewest]
            rule += "+tiebreak"
        return Selection(sorted(cands)[0] if len(cands) == 1 else rng.choice(sorted(cands)), rule, effective)

    fewest = min(turns_this_round.get(b.agent, 0) for b in bids)
    cands = [b for b in bids if turns_this_round.get(b.agent, 0) == fewest]
    top = max(effective[b.agent] for b in cands)
    names = sorted(b.agent for b in cands if effective[b.agent] == top)
    return Selection(names[0] if len(names) == 1 else rng.choice(names), "no_bid_lowest_participation", effective)
