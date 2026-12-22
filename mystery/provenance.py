"""Where a result came from: code state and LLM server settings.

The server fills in every sampling setting a request leaves out, and those defaults can change
without a trace in this repository. ``server_snapshot`` therefore stores what llama.cpp reports
under ``/props`` with every game and every judge run.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
_SAMPLING = ("temperature", "top_k", "top_p", "min_p", "typical_p", "top_n_sigma", "xtc_probability",
             "repeat_penalty", "presence_penalty", "frequency_penalty", "dry_multiplier", "mirostat",
             "dynatemp_range", "samplers")


def git_state() -> Dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    dirty = git("status", "--porcelain", "--", "mystery", "experiments", "analysis", "scenarios", "configs")
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(dirty), "dirty_files": dirty.splitlines()[:50]}


def _get(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.load(resp)


def server_info(base_url: str) -> Any:
    try:
        data = _get(base_url.rstrip("/") + "/models")
        return data.get("data", data)
    except Exception as exc:  # informational only
        return {"error": repr(exc)}


def server_snapshot(base_url: str) -> Dict[str, Any]:
    """The llama.cpp settings that can change results; {"error": ...} if the server has no /props."""
    try:
        props = _get(base_url.rstrip("/").removesuffix("/v1") + "/props")
        params = props["default_generation_settings"]["params"]
        return {"model_path": props.get("model_path"), "model_ftype": props.get("model_ftype"),
                "build_info": props.get("build_info"), "total_slots": props.get("total_slots"),
                "n_ctx": props["default_generation_settings"].get("n_ctx"),
                "default_sampling": {k: params.get(k) for k in _SAMPLING},
                "chat_template_sha256": hashlib.sha256((props.get("chat_template") or "").encode()).hexdigest()}
    except Exception as exc:  # another server type, or offline
        return {"error": repr(exc)}


def snapshot_diff(a: Any, b: Any) -> List[str]:
    """Names of the settings that differ. A snapshot that could not be taken is not comparable."""
    if not (isinstance(a, dict) and isinstance(b, dict)) or "error" in a or "error" in b:
        return []
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
