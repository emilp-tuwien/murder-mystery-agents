"""Thin client for an OpenAI-compatible chat endpoint (llama.cpp, vLLM, OpenAI).

* ``text()`` returns plain text, ``structured()`` returns a validated pydantic
  object. Structured calls send a JSON schema as ``response_format`` so the
  server constrains decoding (llama.cpp turns it into a grammar).
* Reasoning mode is switched per call via ``chat_template_kwargs.enable_thinking``
  (Qwen3-style templates); the reasoning text arrives in ``reasoning_content``.
* ``scored()`` continues a prefilled assistant answer under a GBNF grammar and
  also returns the probabilities of the first generated token (used to read a
  bid as an expected value instead of a single sampled digit).
* Every call, including failed attempts, is appended to ``llm_calls.jsonl``
  with seed, prompt/completion tokens and latency. The full requests go to a
  compressed file beside it (``llm_calls.jsonl`` -> ``llm_prompts.jsonl.gz``),
  linked by ``call`` and ``prompt_hash``.
"""
from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from mystery.config import LLMSettings

T = TypeVar("T", bound=BaseModel)
Message = Dict[str, str]


class LLMError(RuntimeError):
    """Raised when a call still fails after all retries."""


@dataclass
class CallResult:
    content: str
    reasoning: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    finish_reason: str
    first_token_probs: Optional[Dict[str, float]] = None  # top alternatives of the first generated token


def system(text: str) -> Message:
    return {"role": "system", "content": text}


def user(text: str) -> Message:
    return {"role": "user", "content": text}


def prompt_log_path(call_log_path: Path) -> Path:
    return call_log_path.with_name(call_log_path.name.replace("_calls.jsonl", "_prompts.jsonl.gz"))


class LLMClient:
    def __init__(
        self,
        settings: LLMSettings,
        seed: int,
        call_log_path: Optional[Path] = None,
        *,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        transport: Optional[Callable[..., Any]] = None,
    ):
        self.settings = settings
        self.base_url = base_url or settings.base_url
        self.model = model or settings.model
        self.temperature = settings.temperature if temperature is None else temperature
        self.seed = seed
        self.call_log_path = call_log_path
        self._counter = itertools.count()
        self._lock = threading.Lock()
        self.listeners: List[Callable[[Dict[str, Any]], None]] = []  # e.g. the live console
        if transport is None:
            client = OpenAI(
                base_url=self.base_url,
                api_key=os.environ.get(settings.api_key_env, "not-needed"),
                timeout=settings.timeout_s,
                max_retries=0,
            )
            transport = client.chat.completions.create
        self._create = transport

    # ── public API ───────────────────────────────────────────────────────
    def text(self, messages: List[Message], *, kind: str, agent: str, thinking: bool) -> CallResult:
        return self._call(messages, kind=kind, agent=agent, thinking=thinking, schema=None)

    def structured(
        self, messages: List[Message], schema: Type[T], *, kind: str, agent: str, thinking: bool
    ) -> tuple[T, CallResult]:
        last_error: Exception | None = None
        for attempt in range(self.settings.max_retries + 1):
            result = self._call(messages, kind=kind, agent=agent, thinking=thinking, schema=schema, attempt=attempt)
            try:
                return schema.model_validate_json(_strip_fences(result.content)), result
            except ValidationError as exc:
                last_error = exc
                self._log({"kind": kind, "agent": agent, "attempt": attempt, "event": "validation_error",
                           "error": str(exc)[:500]})
        raise LLMError(f"{kind}/{agent}: invalid structured output after retries: {last_error}")

    def scored(
        self, messages: List[Message], schema: Type[T], *, prefill: str, grammar: str, kind: str, agent: str,
        thinking: bool, max_tokens: int = 200,
    ) -> tuple[T, CallResult]:
        """Continue the assistant answer ``prefill`` under ``grammar``; return the parsed
        object (prefill + continuation) and the result with ``first_token_probs``."""
        msgs = list(messages) + [{"role": "assistant", "content": prefill}]
        extra = {"grammar": grammar, "logprobs": True, "top_logprobs": 20, "max_tokens": max_tokens}
        last_error: Exception | None = None
        for attempt in range(self.settings.max_retries + 1):
            result = self._call(msgs, kind=kind, agent=agent, thinking=thinking, schema=None, attempt=attempt,
                                extra=extra)
            text = result.content if result.content.startswith(prefill.strip()) else prefill + result.content
            try:
                return schema.model_validate_json(text), result
            except ValidationError as exc:
                last_error = exc
                self._log({"kind": kind, "agent": agent, "attempt": attempt, "event": "validation_error",
                           "error": str(exc)[:500]})
        raise LLMError(f"{kind}/{agent}: invalid scored output after retries: {last_error}")

    # ── internals ────────────────────────────────────────────────────────
    def _call(self, messages, *, kind, agent, thinking, schema, attempt=0, extra=None) -> CallResult:
        kwargs: Dict[str, Any] = dict(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.settings.max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": thinking}},
        )
        if self.settings.top_p is not None:
            kwargs["top_p"] = self.settings.top_p
        for key in ("top_k", "min_p"):  # llama.cpp settings outside the OpenAI API
            if getattr(self.settings, key) is not None:
                kwargs["extra_body"][key] = getattr(self.settings, key)
        if extra:
            extra = dict(extra)
            for key in ("logprobs", "top_logprobs", "max_tokens"):
                if key in extra:
                    kwargs[key] = extra.pop(key)
            kwargs["extra_body"].update(extra)  # e.g. llama.cpp's "grammar"
        if schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema(), "strict": True},
            }
        prompt_hash = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()[:16]
        last_error: Exception | None = None
        for retry in range(self.settings.max_retries + 1):
            # Every request gets its own seed: re-sending a truncated request with the
            # same seed would just reproduce the same truncated output.
            call_index = next(self._counter)
            kwargs["seed"] = (self.seed * 100_003 + call_index) % (2**31)
            self._log_prompt({"call": call_index, "kind": kind, "agent": agent, "prompt_hash": prompt_hash, **kwargs})
            start = time.monotonic()
            try:
                response = self._create(**kwargs)
            except Exception as exc:  # network / server errors
                last_error = exc
                self._log({"call": call_index, "kind": kind, "agent": agent, "retry": retry,
                           "event": "request_error", "error": repr(exc)[:500]})
                time.sleep(min(30.0, self.settings.retry_backoff_s * 2 ** retry))
                continue
            latency = time.monotonic() - start
            choice = response.choices[0]
            msg = choice.message
            extra = getattr(msg, "model_extra", None) or {}
            reasoning = getattr(msg, "reasoning_content", None) or extra.get("reasoning_content") or ""
            usage = getattr(response, "usage", None)
            result = CallResult(
                content=(msg.content or "").strip(),
                reasoning=reasoning,
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                latency_s=round(latency, 3),
                finish_reason=choice.finish_reason or "",
                first_token_probs=_first_token_probs(choice),
            )
            record = {
                "call": call_index, "kind": kind, "agent": agent, "attempt": attempt, "retry": retry,
                "event": "ok", "seed": kwargs["seed"], "thinking": thinking, "prompt_hash": prompt_hash,
                "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
                "latency_s": result.latency_s, "finish_reason": result.finish_reason,
                "content": result.content,
            }
            if result.first_token_probs is not None:
                record["first_token_probs"] = result.first_token_probs
            if self.settings.log_reasoning:
                record["reasoning"] = reasoning
            self._log(record)
            if result.finish_reason == "length":
                last_error = LLMError("completion hit max_tokens")
                continue
            return result
        raise LLMError(f"{kind}/{agent}: request failed after retries: {last_error!r}")

    def _log_prompt(self, record: Dict[str, Any]) -> None:
        if self.call_log_path is None or not self.settings.log_prompts:
            return
        with self._lock, gzip.open(prompt_log_path(self.call_log_path), "at", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _log(self, record: Dict[str, Any]) -> None:
        record = {"ts": time.time(), **record}
        with self._lock:
            if self.call_log_path is not None:
                with open(self.call_log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            for listener in self.listeners:
                listener(record)


def _first_token_probs(choice: Any) -> Optional[Dict[str, float]]:
    """{token: probability} for the alternatives of the first generated token, if the server sent them."""
    try:
        first = choice.logprobs.content[0]
        return {alt.token: round(math.exp(alt.logprob), 6) for alt in first.top_logprobs}
    except (AttributeError, IndexError, TypeError):
        return None


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()
