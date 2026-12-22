"""Copy a finished run to a second place, as one verified .tar.gz per game.

The target folder comes from ``--backup-dir`` or the environment variable ``MMA_BACKUP_DIR``.
The archive name contains the game's start time, so a re-run never replaces the backup of an
earlier game; analysing the same game again refreshes its archive.
"""
from __future__ import annotations

import json
import os
import re
import tarfile
from pathlib import Path


def backup_run(run_dir: Path, backup_dir: Path) -> Path:
    backup_dir = Path(backup_dir).expanduser()
    if not backup_dir.is_dir():  # never create it: an unplugged disk must not become a local folder
        raise FileNotFoundError(f"backup folder does not exist: {backup_dir}")
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    stamp = re.sub(r"\D", "", manifest["started_at"])[:14]
    target_dir = backup_dir / run_dir.parent.parent.name
    target_dir.mkdir(exist_ok=True)
    target = target_dir / f"{run_dir.name}__{stamp}.tar.gz"
    tmp = target.with_suffix(".partial")
    files = sorted(p for p in run_dir.rglob("*") if p.is_file())
    with tarfile.open(tmp, "w:gz") as tar:
        for p in files:
            tar.add(p, arcname=f"{run_dir.name}/{p.relative_to(run_dir)}")
    with tarfile.open(tmp, "r:gz") as tar:  # read everything back before it counts as a backup
        for p in files:
            stored = tar.extractfile(f"{run_dir.name}/{p.relative_to(run_dir)}")
            if stored is None or stored.read() != p.read_bytes():
                raise OSError(f"backup of {p} does not match")
    os.replace(tmp, target)
    return target
