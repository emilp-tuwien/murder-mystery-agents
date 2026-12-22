"""Keep every judge, fact-check and baseline result, with the code version that produced it.

``start_step`` moves the results of an earlier analysis to ``earlier_analysis/<step>-<time>/``
instead of overwriting them, and writes ``<step>_manifest.json`` for the new one.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from mystery.config import RunConfig
from mystery.provenance import git_state, server_snapshot

CODE_DIR = Path(__file__).parent


def start_step(run_dir: Path, step: str, files: List[str], cfg: RunConfig, *, transport=None,
               base_url: str | None = None, model: str | None = None, temperature: float | None = None) -> None:
    manifest_path = run_dir / f"{step}_manifest.json"
    old = [p for p in [manifest_path, *(run_dir / f for f in files)] if p.exists()]
    if any(p != manifest_path for p in old):
        when = datetime.fromtimestamp(max(p.stat().st_mtime for p in old), timezone.utc)
        base = run_dir / "earlier_analysis" / f"{step}-{re.sub(r'[^0-9]', '', when.isoformat())[:14]}"
        target, n = base, 1
        while target.exists():
            n += 1
            target = base.with_name(f"{base.name}-{n}")
        target.mkdir(parents=True)
        for p in old:
            p.rename(target / p.name)
    url = base_url or cfg.llm.base_url
    manifest: Dict[str, Any] = {
        "step": step, "started_at": datetime.now(timezone.utc).isoformat(),
        "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(CODE_DIR.glob("*.py")) if p.name in
                        ("judge.py", "taxonomy.py", "factcheck.py", "baseline.py")},
        "git": git_state(), "base_url": url, "model": model or cfg.llm.model,
        "temperature": cfg.llm.temperature if temperature is None else temperature,
        "judge_settings": cfg.judge.model_dump(),
        "server_settings": server_snapshot(url) if transport is None else None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
