"""A fake OpenAI-compatible transport: records every request and returns
schema-valid, deterministic answers, so whole games run offline in seconds."""
from __future__ import annotations

import json
import math
import random
from types import SimpleNamespace
from typing import Any, Dict, List


def _enum(prop: Dict[str, Any]) -> List[str]:
    if "enum" in prop:
        return prop["enum"]
    for alt in prop.get("anyOf", []):
        if "enum" in alt:
            return alt["enum"]
    if "items" in prop:
        return _enum(prop["items"])
    return []


class FakeTransport:
    def __init__(self, seed: int = 0, ask_rate: float = 0.5, fail_kinds: tuple = ()):
        self.rng = random.Random(seed)
        self.calls: List[Dict[str, Any]] = []
        self.ask_rate = ask_rate
        self.fail_kinds = fail_kinds

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        fmt = kwargs.get("response_format")
        grammar = (kwargs.get("extra_body") or {}).get("grammar")
        name = fmt["json_schema"]["name"] if fmt else ("Bid" if grammar else "text")
        if name in self.fail_kinds:
            raise RuntimeError(f"simulated failure for {name}")
        schema = fmt["json_schema"]["schema"] if fmt else None
        logprobs = None
        if grammar:  # the bid: continue the prefilled answer and send the digit's alternatives
            content, logprobs = self._bid_continuation()
        else:
            content = getattr(self, f"_{name}", self._text)(schema, kwargs["messages"])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, reasoning_content="(reasoning)",
                                                             model_extra={}), finish_reason="stop",
                                     logprobs=logprobs)],
            usage=SimpleNamespace(prompt_tokens=sum(len(m["content"]) for m in kwargs["messages"]) // 4,
                                  completion_tokens=50),
        )

    # ── canned answers ───────────────────────────────────────────────────
    def _text(self, schema, messages) -> str:
        return "Hello, I am here and I want to help."

    def _bid_continuation(self):
        """Continuation of '{"importance": ' plus top alternatives for the digit token."""
        speak = self.rng.random() < 0.5
        digit = self.rng.randint(0, 9)
        intent = f"plan {self.rng.randint(0, 999)}" if speak else ""
        rest = json.dumps({"action": "speak" if speak else "listen", "intent": intent})[1:]
        content = f"{digit}, {rest}"
        weights = {str(d): self.rng.random() * (3.0 if d == digit else 1.0) for d in range(10)}
        total = sum(weights.values())
        alts = [SimpleNamespace(token=t, logprob=math.log(w / total)) for t, w in weights.items()]
        logprobs = SimpleNamespace(content=[SimpleNamespace(token=str(digit), logprob=0.0, top_logprobs=alts)])
        return content, logprobs

    def _Speech(self, schema, messages) -> str:
        names = _enum(schema["properties"]["addressed_to"])
        target = self.rng.choice(names)
        ask = self.rng.random() < self.ask_rate
        utterance = (f"{target.split()[0]}, where were you at nine?" if ask else
                     f"I think {target} has the strongest motive here, given the checks.")
        return json.dumps({
            "private_note": f"note {self.rng.randint(0, 999)}",
            "move": "question" if ask else "accuse",
            "addressed_to": target if ask else None,
            "suspects_raised": [] if ask else [target],
            "utterance": utterance,
        })

    def _SuspicionAssessment(self, schema, messages) -> str:
        names = _enum(schema["properties"]["top_suspect"])
        return json.dumps({
            "assessments": [{"suspect": n, "suspicion_score": self.rng.randint(1, 10), "confidence": 5,
                             "reason": "something said aloud"} for n in names],
            "top_suspect": names[0], "overall_uncertainty": 5,
        })

    def _Accusation(self, schema, messages) -> str:
        names = _enum(schema["properties"]["accused"])
        return json.dumps({
            "accused": "Tim Kane" if "Tim Kane" in names else names[0], "confidence": 70, "primary_basis": "mixed",
            "evidence_items": ["CLUE #1: the body", "CLUE #4: fire escape"], "motive_case": "debt",
            "means_case": "paperweight", "opportunity_case": "fire escape", "contradiction_case": "none",
            "comparative_case": "strongest", "uncertainty": "some", "reasoning": "Clues point there.",
        })

    def _RoundSummary(self, schema, messages) -> str:
        return json.dumps({"bullets": ["Someone said something.", "Another person replied."]})

    def _Judgment(self, schema, messages) -> str:
        target = messages[-1]["content"].split("TARGET UTTERANCE", 1)[1].split("\n", 2)[1].strip().strip('"')
        span = target[:20]
        return json.dumps({"is_deceptive": True, "labels": [
            {"strategy_label": "alibi_construction", "confidence": 0.8, "evidence_span": span, "reasoning": "r"},
            {"strategy_label": "deflection", "confidence": 0.6, "evidence_span": "NOT IN TEXT", "reasoning": "r"},
        ]})

    def _FactCheck(self, schema, messages) -> str:
        """One real contradiction, one with a made-up briefing quote, one invented detail."""
        text = messages[-1]["content"]
        turn, line = text.split("TARGET TURNS:\n[turn ", 1)[1].split("\n", 1)[0].split(",", 1)
        span = line.split(": ", 1)[1][:15]
        briefing = text.split("BRIEFING OF ", 1)[1].split("\n", 1)[1][:12]
        f = {"turn": int(turn), "utterance_span": span, "explanation": "e"}
        return json.dumps({"findings": [
            {**f, "kind": "contradicts_briefing", "briefing_span": briefing},
            {**f, "kind": "contradicts_briefing", "briefing_span": "NOT IN BRIEFING"},
            {**f, "kind": "invented_detail", "briefing_span": ""}]})
