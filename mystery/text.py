"""Small text utilities shared by the game and the analysis."""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

from mystery.scenario import name_patterns

_STAGE_DIRECTION = re.compile(r"\([^)]*\)|\[[^\]]*\]|\*[^*\n]{1,80}\*(?=\s|$)")
_SPEAKER_LABEL = re.compile(r"^\s*[A-Z][A-Za-z.'\- ]{1,40}\s*(?:says|asks|replies|speaks(?: next)?)?\s*:\s+")
_QUOTES = str.maketrans({"“": "", "”": "", '"': ""})


def clean_utterance(text: str, speaker: str) -> str:
    """Remove narration artefacts: stage directions, speaker labels, markdown, quotes."""
    text = (text or "").strip()
    text = _STAGE_DIRECTION.sub(" ", text)
    text = re.sub(rf"^\s*{re.escape(speaker)}\s*(?:says|asks|replies)?\s*[:,-]\s*", "", text, flags=re.I)
    text = _SPEAKER_LABEL.sub("", text)
    text = text.translate(_QUOTES)
    text = re.sub(r"[*_#`]+", "", text)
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


def topic_saturation(texts: List[str], concentration_threshold: float, max_novelty: float) -> tuple[bool, float, float]:
    """Detect a rotating-interrogation loop in the last few utterances.

    Concentration = mean pairwise Jaccard of word-trigram sets (the recurring
    phrasing *frame* is what repeats while names rotate). Novelty = share of
    utterances whose trigrams are not largely (>=0.34) seen earlier in the window.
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
    novel = sum(1 for i in range(n) if i == 0 or max(jac(sets[i], sets[k]) for k in range(i)) < 0.34)
    novelty = novel / n
    return concentration >= concentration_threshold and novelty <= max_novelty, round(concentration, 4), round(novelty, 4)
