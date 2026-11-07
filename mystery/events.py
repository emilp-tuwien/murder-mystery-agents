"""Append-only event log (``events.jsonl``) — the single source of truth of a run.

Every analysis table is derived from these events. Event types:

    run_started, round_started, clue_revealed, utterance, turn_decided,
    round_summarized, suspicion_assessed, accusation, verdict, llm_failure,
    run_finished
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List


class EventLog:
    def __init__(self, path: Path, run_id: str):
        self.path = path
        self.run_id = run_id
        self._index = 0
        self._lock = threading.Lock()
        self.listeners: List[Callable[[Dict[str, Any]], None]] = []  # e.g. the live console
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def emit(self, event_type: str, **payload: Any) -> None:
        with self._lock:
            record = {
                "index": self._index,
                "ts": datetime.now(timezone.utc).isoformat(),
                "type": event_type,
                "run_id": self.run_id,
                **payload,
            }
            self._index += 1
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            for listener in self.listeners:
                listener(record)


def read_events(path: Path) -> List[Dict[str, Any]]:
    return list(iter_events(path))


def iter_events(path: Path) -> Iterator[Dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)
