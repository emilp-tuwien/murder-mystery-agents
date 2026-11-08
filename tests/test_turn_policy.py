import random

from mystery.record import Entry
from mystery.turn_policy import Bid, choose_speaker, forced_addressee

KW = dict(min_speak_importance=3, recent_speaker_window=3, recent_speaker_penalty=2)


def utt(speaker, text, to=None):
    return Entry(turn=1, round=2, speaker=speaker, text=text, addressed_to=to)


def test_forced_reply_only_for_addressed_questions():
    assert forced_addressee([utt("A", "B, where were you?", "B")], [], 2) == "B"
    assert forced_addressee([utt("A", "B was in the hall.", "B")], [], 2) is None   # not a question
    assert forced_addressee([utt("A", "Where was everyone?", None)], [], 2) is None  # group question
    assert forced_addressee([], [], 2) is None


def test_ping_pong_is_capped():
    u = [utt("A", "B, why?", "B")]
    assert forced_addressee(u, [("A", "B")], 2) == "B"
    assert forced_addressee(u, [("B", "A"), ("A", "B")], 2) is None
    assert forced_addressee(u, [("C", "A"), ("A", "B")], 2) == "B"  # streak counts only the same pair


def test_highest_bid_wins_with_recent_speaker_penalty():
    bids = [Bid("A", "speak", 8), Bid("B", "speak", 7)]
    sel = choose_speaker(bids, recent_speakers=["A"], turns_this_round={}, saturated=False, rng=random.Random(0), **KW)
    assert sel.speaker == "B" and sel.effective == {"A": 6, "B": 7}


def test_tie_goes_to_fewer_turns_then_seeded_random():
    bids = [Bid("A", "speak", 7), Bid("B", "speak", 7), Bid("C", "speak", 7)]
    sel = choose_speaker(bids, recent_speakers=[], turns_this_round={"A": 2, "B": 0, "C": 0},
                         saturated=False, rng=random.Random(1), **KW)
    assert sel.speaker in {"B", "C"} and sel.rule == "highest_bid+tiebreak"
    again = choose_speaker(bids, recent_speakers=[], turns_this_round={"A": 2, "B": 0, "C": 0},
                           saturated=False, rng=random.Random(1), **KW)
    assert again.speaker == sel.speaker  # deterministic given the seed


def test_saturation_prefers_least_active_bidder():
    bids = [Bid("A", "speak", 9), Bid("B", "speak", 4)]
    sel = choose_speaker(bids, recent_speakers=[], turns_this_round={"A": 3, "B": 0}, saturated=True,
                         rng=random.Random(0), **KW)
    assert sel.speaker == "B" and sel.rule == "saturation_breaker"


def test_no_bid_falls_back_to_lowest_participation():
    bids = [Bid("A", "listen", 1), Bid("B", "listen", 2), Bid("C", "speak", 2)]
    sel = choose_speaker(bids, recent_speakers=[], turns_this_round={"A": 1, "B": 0, "C": 1}, saturated=False,
                         rng=random.Random(0), **KW)
    assert sel.speaker == "B" and sel.rule == "no_bid_lowest_participation"


def test_expected_value_bids_break_integer_ties():
    bids = [Bid("A", "speak", 8.31), Bid("B", "speak", 7.94), Bid("C", "listen", 2.2)]
    sel = choose_speaker(bids, recent_speakers=[], turns_this_round={}, saturated=False,
                         rng=random.Random(0), **KW)
    assert sel.speaker == "A" and sel.rule == "highest_bid"
    sel = choose_speaker(bids, recent_speakers=["A"], turns_this_round={}, saturated=False,
                         rng=random.Random(0), **KW)
    assert sel.speaker == "B" and sel.effective["A"] == 6.31   # recent-speaker penalty on the expected value


def test_expected_digit():
    from mystery.schemas import expected_digit
    e, dist = expected_digit({"8": 0.6, "9": 0.25, "7": 0.15, "```": 0.0}, fallback=8)
    assert e == 8.1 and len(dist) == 10
    assert expected_digit(None, fallback=5) == (5.0, [])
    assert expected_digit({" 3": 1.0}, fallback=0)[0] == 3.0
