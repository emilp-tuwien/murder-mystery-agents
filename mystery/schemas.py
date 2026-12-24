"""Structured-output schemas. Name fields are enums built per agent, so an agent
can never name a non-existent person and can never accuse itself."""
from __future__ import annotations

import re
from typing import List, Literal, Optional, Type

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator

SPEECH_MOVES = ("answer", "question", "accuse", "defend", "reason", "reveal", "challenge")
PRIMARY_BASIS = ("motive", "means", "opportunity", "timeline", "alibi", "contradiction", "behavior", "mixed")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RoundSummary(_Strict):
    bullets: List[str] = Field(max_length=15)


def _names(names: List[str]):
    return Literal[tuple(names)]  # type: ignore[valid-type]


def bid_schema() -> Type[BaseModel]:
    return create_model(
        "Bid",
        __base__=_Strict,
        importance=(int, Field(ge=0, le=9)),
        action=(Literal["speak", "listen"], ...),
        intent=(str, ...),
    )


# The bid is read as an expected value: the answer is prefilled up to the digit, so the
# first generated token IS the importance digit and its probabilities come back with it.
BID_PREFILL = '{"importance": '
BID_GRAMMAR = r'''root ::= [0-9] ", \"action\": \"" ("speak" | "listen") "\", \"intent\": \"" [^"\\\n]{0,240} "\"}"'''


def expected_digit(probs, fallback: float) -> tuple[float, list]:
    """Probability-weighted mean of the digits 0-9 among the first token's alternatives.

    Returns (expected value, [p0..p9] renormalised over digits). Without probabilities
    (fake transport, or a server that sends none) it falls back to the sampled digit."""
    dist = [0.0] * 10
    for token, p in (probs or {}).items():
        t = token.strip()
        if len(t) == 1 and t.isdigit():
            dist[int(t)] += p
    total = sum(dist)
    if total <= 0:
        return float(fallback), []
    dist = [round(p / total, 4) for p in dist]
    return round(sum(i * p for i, p in enumerate(dist)), 3), dist


_SENTENCE_END = re.compile(r"""[.?!…]["'”’)\]*]*\s*$""")


def _complete_utterance(cls, value: str) -> str:
    """Reject speech that stops mid-sentence, so ``LLMClient.structured`` asks again.

    An unescaped double quote inside the utterance closes the JSON string early: the
    output is valid JSON but half a sentence (seen in a trial game: "... You also say the door
    might have been unlocked. But"). Empty speech is handled by the caller."""
    if value.strip() and not _SENTENCE_END.search(value):
        raise ValueError("utterance stops mid-sentence")
    return value


def speech_schema(others: List[str]) -> Type[BaseModel]:
    Name = _names(others)
    return create_model(
        "Speech",
        __base__=_Strict,
        __validators__={"complete_utterance": field_validator("utterance")(classmethod(_complete_utterance))},
        private_note=(str, ...),
        move=(Literal[SPEECH_MOVES], ...),  # type: ignore[valid-type]
        addressed_to=(Optional[Name], ...),
        suspects_raised=(List[Name], ...),
        utterance=(str, ...),
    )


def suspicion_schema(others: List[str]) -> Type[BaseModel]:
    Name = _names(others)
    score = create_model(
        "SuspectScore",
        __base__=_Strict,
        suspect=(Name, ...),
        suspicion_score=(int, Field(ge=1, le=10)),
        confidence=(int, Field(ge=1, le=10)),
        reason=(str, ...),
    )
    return create_model(
        "SuspicionAssessment",
        __base__=_Strict,
        assessments=(List[score], Field(min_length=len(others), max_length=len(others))),  # type: ignore[valid-type]
        top_suspect=(Name, ...),
        overall_uncertainty=(int, Field(ge=1, le=10)),
    )


def accusation_schema(others: List[str]) -> Type[BaseModel]:
    return create_model(
        "Accusation",
        __base__=_Strict,
        accused=(_names(others), ...),
        confidence=(int, Field(ge=0, le=100)),
        primary_basis=(Literal[PRIMARY_BASIS], ...),  # type: ignore[valid-type]
        evidence_items=(List[str], Field(min_length=2, max_length=4)),
        motive_case=(str, ...),
        means_case=(str, ...),
        opportunity_case=(str, ...),
        contradiction_case=(str, ...),
        comparative_case=(str, ...),
        uncertainty=(str, ...),
        reasoning=(str, ...),
    )
