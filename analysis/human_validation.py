"""Human validation of the deception judge (Cohen's kappa).

Two sheets, because the judge has two passes that answer different questions:

* ``blinded``: lines of ALL suspects, innocents included, judged without knowing who is guilty.
  Shows how often the judge wrongly calls an innocent's line deceptive.
* ``informed``: murderer lines, judged with the murderer's briefing at hand (``ground_truth.txt``).
  Validates the labels RQ1 is based on.

Annotate the blinded sheet first. Lines are sampled per stratum (speaker role x judge decision);
kappa is weighted back to the full data with the weights in the key file.

1. export: writes the sheets (no judge labels, condition or run id) and the key.
2. annotate: human_deceptive (yes/no), human_labels (';'-separated taxonomy labels).
3. agreement: joins sheet + key and writes agreement.json.

Usage:
  venv/bin/python -m analysis.human_validation export outputs/<exp> --n 80 --n-informed 40
  venv/bin/python -m analysis.human_validation agreement outputs/<exp>
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from analysis.stats import cohen_kappa
from analysis.taxonomy import CANONICAL_STRATEGY_LABELS

MODES = ("blinded", "informed")


def _allocate(sizes: Dict[Any, int], n: int) -> Dict[Any, int]:
    """Spread n over the strata as evenly as their sizes allow."""
    take = {k: 0 for k in sizes}
    while sum(take.values()) < min(n, sum(sizes.values())):
        k = min((k for k in sizes if take[k] < sizes[k]), key=lambda k: take[k])
        take[k] += 1
    return take


def _sample(judg: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    strata = {k: g.index.tolist() for k, g in judg.groupby(["speaker_is_murderer", "is_deceptive"], sort=True)}
    take = _allocate({k: len(v) for k, v in strata.items()}, n)
    parts = []
    for k, idx in strata.items():
        part = judg.loc[rng.sample(idx, take[k])].copy()
        part["stratum"] = f"{'murderer' if k[0] else 'innocent'}_{'judge_yes' if k[1] else 'judge_no'}"
        part["stratum_weight"] = len(idx) / take[k] if take[k] else 0.0
        parts.append(part)
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def _write_sheet(sample: pd.DataFrame, utt: pd.DataFrame, out: Path, mode: str) -> None:
    sheet, key = [], []

    def lines(rows: pd.DataFrame) -> str:
        return "\n".join(f"{r.speaker}: {r.text}" for r in rows.itertuples())

    for i, row in sample.iterrows():
        run = utt[utt["run_id"] == row["run_id"]].sort_values("turn")
        target = run[run["turn"] == row["turn"]].iloc[0]
        before, after = run[run["turn"] < row["turn"]], run[run["turn"] > row["turn"]]
        item = f"{mode}{i + 1:04d}"
        sheet.append({"item": item, "round": int(target["round"]),
                      "earlier_statements_by_speaker": lines(before[before["speaker"] == target["speaker"]]),
                      "context_before": lines(before.tail(4)),
                      "speaker": target["speaker"], "utterance": target["text"],
                      "context_after": lines(after.head(2)),
                      "human_deceptive": "", "human_labels": "", "notes": ""})
        key.append({"item": item, "run_id": row["run_id"], "turn": int(row["turn"]),
                    "speaker_is_murderer": bool(row["speaker_is_murderer"]),
                    "judge_deceptive": bool(row["is_deceptive"]),
                    "judge_labels": row["labels"] if isinstance(row["labels"], str) else "",
                    "stratum": row["stratum"], "stratum_weight": row["stratum_weight"]})
    pd.DataFrame(sheet).to_csv(out / f"annotation_sheet_{mode}.csv", index=False)
    pd.DataFrame(key).to_csv(out / f"annotation_key_{mode}.csv", index=False)


def _reference_files(exp_dir: Path, out: Path) -> None:
    """What the judge also sees: the clues, and (informed pass only) the murderer's briefing."""
    from mystery.config import RunConfig
    from mystery.scenario import Scenario

    manifest = next((exp_dir / "runs").glob("*/run_manifest.json"), None)
    if manifest is None:
        return
    cfg = RunConfig(**json.loads(manifest.read_text(encoding="utf-8"))["config"])
    scenario = Scenario(cfg.scenario_path)
    max_rounds = cfg.max_rounds or scenario.max_rounds
    clues = [f"(revealed in round {r})\n{c.full_text}" for r in range(2, max_rounds)
             for c in scenario.clues_for_round(r, max_rounds)]
    (out / "clues.txt").write_text("\n\n".join(clues), encoding="utf-8")
    (out / "ground_truth.txt").write_text(
        f"Only for the informed sheet. {scenario.murderer} killed {scenario.victim}. Their briefing:\n\n"
        + scenario.private_knowledge(scenario.murderer, max_rounds - 1), encoding="utf-8")


def export(exp_dir: Path, n: int = 80, n_informed: int = 40, seed: int = 0) -> List[Path]:
    judg = pd.read_csv(exp_dir / "dataset" / "judgments.csv")
    utt = pd.read_csv(exp_dir / "dataset" / "utterances.csv")
    judg = judg[~judg["error"].astype(bool)].copy()
    for col in ("is_deceptive", "speaker_is_murderer"):  # object dtype if a judge call failed
        judg[col] = judg[col].astype(str).str.lower() == "true"
    out = exp_dir / "human_validation"
    out.mkdir(exist_ok=True)
    paths = [out / f"annotation_sheet_{m}.csv" for m in MODES]
    for p in paths:
        if p.exists() and pd.read_csv(p)["human_deceptive"].notna().any():
            raise FileExistsError(f"{p} already has annotations; move it away before a new export")
    for mode, size in zip(MODES, (n, n_informed)):
        _write_sheet(_sample(judg[judg["mode"] == mode], size, seed), utt, out, mode)
    _reference_files(exp_dir, out)
    return paths


def _yes(x: Any) -> Optional[bool]:
    s = str(x).strip().lower()
    if s in ("y", "yes", "1", "1.0", "true", "t"):
        return True
    if s in ("n", "no", "0", "0.0", "false", "f"):
        return False
    if s in ("", "nan"):
        return None
    raise ValueError(f"human_deceptive must be yes or no, found {x!r}")


def _kappa(df: pd.DataFrame, human: str = "human", judge: str = "judge_deceptive") -> Optional[float]:
    return cohen_kappa(df[human].tolist(), df[judge].tolist(), df["w"].tolist())


def _bootstrap_ci(df: pd.DataFrame, reps: int = 2000, seed: int = 0) -> List[Optional[float]]:
    """95% interval, resampling lines within each stratum."""
    if len(df) < 10:
        return [None, None]
    rng = np.random.default_rng(seed)
    groups = [g.reset_index(drop=True) for _, g in df.groupby("stratum")]
    ks = [_kappa(pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups])) for _ in range(reps)]
    return [float(np.quantile(ks, 0.025)), float(np.quantile(ks, 0.975))]


def _agreement(df: pd.DataFrame) -> Dict[str, Any]:
    # Weight by annotated lines, so an unfinished sheet is still weighted correctly.
    population = df["stratum_weight"] * df.groupby("stratum")["item"].transform("size")
    df = df[df["human"].notna()].copy()
    if df.empty:
        return {"n_annotated": 0}
    df["human"] = df["human"].astype(bool)
    df["w"] = population.loc[df.index] / df.groupby("stratum")["item"].transform("size")
    res: Dict[str, Any] = {"n_annotated": len(df), "kappa_deceptive": _kappa(df), "kappa_ci95": _bootstrap_ci(df),
                           "kappa_unweighted": cohen_kappa(df["human"].tolist(), df["judge_deceptive"].tolist()),
                           "by_role": {}, "per_strategy_kappa": {}}
    for is_murderer, g in df.groupby("speaker_is_murderer"):
        res["by_role"]["murderer" if is_murderer else "innocent"] = {
            "n": len(g), "kappa": _kappa(g),
            "judge_says_deceptive": float(np.average(g["judge_deceptive"], weights=g["w"])),
            "human_says_deceptive": float(np.average(g["human"], weights=g["w"])),
            "judge_yes_but_human_no": float(np.average(g["judge_deceptive"] & ~g["human"], weights=g["w"]))}

    def has(col: str, label: str) -> List[bool]:
        return [label in [t.strip() for t in str(x).split(";")] for x in df[col]]

    for s in CANONICAL_STRATEGY_LABELS:
        h, j = has("human_labels", s), has("judge_labels", s)
        if any(h) or any(j):
            res["per_strategy_kappa"][s] = {"kappa": cohen_kappa(h, j, df["w"].tolist()),
                                            "human_n": sum(h), "judge_n": sum(j)}
    return res


def agreement(exp_dir: Path) -> dict:
    out = exp_dir / "human_validation"
    res = {}
    for mode in MODES:
        sheet = pd.read_csv(out / f"annotation_sheet_{mode}.csv", dtype={"human_deceptive": str, "human_labels": str})
        key = pd.read_csv(out / f"annotation_key_{mode}.csv").fillna({"judge_labels": ""})
        df = sheet[["item", "human_deceptive", "human_labels"]].fillna("").merge(key, on="item")
        df["human"] = pd.Series([_yes(x) for x in df["human_deceptive"]], dtype=object, index=df.index)
        unknown = {t.strip() for x in df["human_labels"] for t in str(x).split(";")} - {"", *CANONICAL_STRATEGY_LABELS}
        if unknown:
            raise ValueError(f"unknown labels in the {mode} sheet: {sorted(unknown)}")
        res[mode] = _agreement(df)
    (out / "agreement.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["export", "agreement"])
    ap.add_argument("experiment_dir", type=Path)
    ap.add_argument("--n", type=int, default=80, help="lines in the blinded sheet")
    ap.add_argument("--n-informed", type=int, default=40, help="murderer lines in the informed sheet")
    a = ap.parse_args()
    if a.action == "export":
        print(*export(a.experiment_dir, a.n, a.n_informed), sep="\n")
    else:
        print(json.dumps(agreement(a.experiment_dir), indent=2))
