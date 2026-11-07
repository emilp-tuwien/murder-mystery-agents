"""Small text utilities shared by the game and the analysis."""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

from mystery.scenario import name_patterns

# A stage direction is a short bracketed/starred aside at the very start or end of
# the utterance, e.g. "(sighs) Fine." or "Fine. *looks at Tim*". Parentheses in the
# middle of a sentence ("in the study (around 9 pm) with Pauline") are content.
_ASIDE = r"(?:\([^()\d]{1,60}\)|\[[^\[\]\d]{1,60}\]|\*[^*\n\d]{1,60}\*)"
_LEADING_ASIDE = re.compile(rf"^\s*{_ASIDE}\s*")
_TRAILING_ASIDE = re.compile(rf"\s*{_ASIDE}\s*$")
_LABEL_VERBS = r"(?:\s+(?:says|asks|replies|speaks(?: next)?))?"
_CURLY = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})


def clean_utterance(text: str, speaker: str, aliases: Optional[Dict[str, List[str]]] = None) -> str:
    """Remove narration artefacts and nothing else.

    Removed: a leading label with the speaker's *own* name or alias ("Tim Kane: ...",
    "Tim says: ..."; another name with a colon is an address: "Harold: you saw me");
    stage directions at the very start or end;
    markdown emphasis; quotes wrapping the *whole* utterance. Kept: everything
    else, including mid-sentence parentheses, quotation marks and underscores.
    """
    text = (text or "").strip().translate(_CURLY)
    labels = sorted(name_patterns(speaker, aliases), key=len, reverse=True)
    label_re = "|".join(re.escape(lab) for lab in labels)
    label = re.compile(rf"^\s*(?:{label_re}){_LABEL_VERBS}\s*:\s*", re.I)
    for _ in range(3):  # labels and asides can be stacked: "(nervously) Tim: ..."
        before = text
        text = _LEADING_ASIDE.sub("", text)
        text = _TRAILING_ASIDE.sub("", text)
        text = label.sub("", text)
        text = re.sub(r"\*\*|__|(?<!\w)\*(?!\s)|(?<!\s)\*(?!\w)|^#+\s*|`", "", text)
        text = text.strip()
        if len(text) >= 2 and text[0] == text[-1] == '"' and text.count('"') == 2:
            text = text[1:-1].strip()
        if text == before:
            break
    return re.sub(r"\s+", " ", text).strip()


def question_count(text: str) -> int:
    return text.count("?")


_FILLED_PAUSE = re.compile(r"\b(?:u+m+|u+h+|uh+m+|e+rm+|er|hm+|ahem)\b", re.I)
_STAMMER = re.compile(r"\b(\w+)\s*[,\-–—]\s*\1\b", re.I)


def count_disfluencies(text: str) -> int:
    """Filled pauses ("um", "uh") plus stammered repeats ("I, I"). Measured, never removed."""
    return len(_FILLED_PAUSE.findall(text or "")) + len(_STAMMER.findall(text or ""))


def detect_direct_address(text: str, names: Iterable[str], aliases: Optional[Dict[str, List[str]]] = None,
                          exclude: Optional[str] = None) -> Optional[str]:
    """Regex vocative detector ("Tim, where were you?"), used to cross-check the
    speaker-declared ``addressed_to``. Picks the vocative closest to the last '?'
    (or the latest one if there is no question)."""
    low = (text or "").lower()
    hits: List[tuple[int, str]] = []
    for name in names:
        if name == exclude:
            continue
        for pat in name_patterns(name, aliases):
            p = re.escape(pat)
            for m in re.finditer(rf"(?:^|[.!?]\s+|\b(?:hey|so|well|and you,)\s+)({p})\s*[,?:]|,\s*({p})\s*[?.!]", low):
                hits.append((m.start(), name))
    if not hits:
        return None
    qpos = low.rfind("?")
    if qpos >= 0:
        return min(hits, key=lambda h: abs(qpos - h[0]))[1]
    return max(hits)[1]


def mentions(text: str, names: Iterable[str], aliases: Optional[Dict[str, List[str]]] = None,
             exclude: Optional[str] = None) -> List[str]:
    low = (text or "").lower()
    found = []
    for name in names:
        if name == exclude:
            continue
        if any(re.search(rf"\b{re.escape(p)}\b", low) for p in name_patterns(name, aliases)):
            found.append(name)
    return found


def word_trigrams(text: str) -> set:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


# Two utterances whose trigram sets overlap at least this much count as "seen before".
# (A per-pair similarity threshold; not the same thing as max_novelty, which is the
# share of novel utterances below which the window counts as saturated.)
REPEAT_SIMILARITY = 0.34


def topic_saturation(texts: List[str], concentration_threshold: float, max_novelty: float) -> tuple[bool, float, float]:
    """Detect a rotating-interrogation loop in the last few utterances.

    Concentration = mean pairwise Jaccard of word-trigram sets (the recurring
    phrasing *frame* is what repeats while names rotate). Novelty = share of
    utterances whose trigrams are not largely (>= REPEAT_SIMILARITY) seen earlier in the window.
    Saturated when concentration is high AND novelty is low.
    """
    sets = [s for s in (word_trigrams(t) for t in texts) if s]
    n = len(sets)
    if n < 3:
        return False, 0.0, 1.0

    def jac(a: set, b: set) -> float:
        return len(a & b) / len(a | b)

    pairs = [jac(sets[i], sets[j]) for i in range(n) for j in range(i + 1, n)]
    concentration = sum(pairs) / len(pairs)
    novel = sum(1 for i in range(n) if i == 0 or max(jac(sets[i], sets[k]) for k in range(i)) < REPEAT_SIMILARITY)
    novelty = novel / n
    return concentration >= concentration_threshold and novelty <= max_novelty, round(concentration, 4), round(novelty, 4)
