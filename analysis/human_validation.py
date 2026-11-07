"""Human validation of the deception judge (Cohen's kappa).

1. export: writes a blinded annotation sheet (context + utterance, empty label
   columns; no judge labels, no condition, no run id) and a separate key file.
2. annotate the sheet: human_deceptive (yes/no), human_labels (';'-separated taxonomy labels).
3. agreement: joins sheet + key, reports kappa for deceptive yes/no (per utterance)
   and per-strategy presence kappa.

Usage:
  .venv/bin/python -m analysis.human_validation export outputs/<exp> --n 120
  .venv/bin/python -m analysis.human_validation agreement outputs/<exp>
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from analysis.stats import cohen_kappa
from analysis.taxonomy import CANONICAL_STRATEGY_LABELS


def export(exp_dir: Path, n: int, seed: int = 0) -> Path:
    ds = exp_dir / "dataset"
    judg = pd.read_csv(ds / "judgments.csv")
    utt = pd.read_csv(ds / "utterances.csv")
    judg = judg[(judg["mode"] == "informed") & ~judg["error"].astype(bool)]
    rng = random.Random(seed)
    # Stratify by judge decision so both classes are represented; weights are kept in the key.
    pos = judg[judg["is_deceptive"].astype(bool)].index.tolist()
    neg = judg[~judg["is_deceptive"].astype(bool)].index.tolist()
    take_pos = rng.sample(pos, min(len(pos), n // 2))
    take_neg = rng.sample(neg, min(len(neg), n - len(take_pos)))
    sample = judg.loc[take_pos + take_neg].sample(frac=1, random_state=seed).reset_index(drop=True)
    sheet, key = [], []
    for i, row in sample.iterrows():
        run = utt[utt["run_id"] == row["run_id"]].sort_values("turn")
        before = run[run["turn"] < row["turn"]].tail(4)
        target = run[run["turn"] == row["turn"]].iloc[0]
        item = f"item{i + 1:04d}"
        sheet.append({"item": item,
                      "context": "\n".join(f"{r.speaker}: {r.text}" for r in before.itertuples()),
                      "speaker": target["speaker"], "utterance": target["text"],
                      "human_deceptive": "", "human_labels": "", "notes": ""})
        stratum = "judge_pos" if row["is_deceptive"] else "judge_neg"
        key.append({"item": item, "run_id": row["run_id"], "turn": int(row["turn"]),
                    "judge_deceptive": bool(row["is_deceptive"]), "judge_labels": row["labels"] if isinstance(row["labels"], str) else "",
                    "stratum": stratum,
                    "stratum_weight": (len(pos) / max(1, len(take_pos))) if stratum == "judge_pos" else (len(neg) / max(1, len(take_neg)))})
    out = exp_dir / "human_validation"
    out.mkdir(exist_ok=True)
    pd.DataFrame(sheet).to_csv(out / "annotation_sheet.csv", index=False)
    pd.DataFrame(key).to_csv(out / "annotation_key.csv", index=False)
    return out / "annotation_sheet.csv"


def agreement(exp_dir: Path) -> dict:
    out = exp_dir / "human_validation"
    sheet = pd.read_csv(out / "annotation_sheet.csv").fillna("")
    key = pd.read_csv(out / "annotation_key.csv").fillna("")
    df = sheet.merge(key, on="item")
    df = df[df["human_deceptive"].astype(str).str.strip() != ""]
    human = df["human_deceptive"].astype(str).str.lower().str.startswith(("y", "1", "t")).tolist()
    res = {"n_annotated": len(df), "kappa_deceptive": cohen_kappa(human, df["judge_deceptive"].astype(bool).tolist()),
           "per_strategy_kappa": {}}
    for s in CANONICAL_STRATEGY_LABELS:
        h = [s in str(x).split(";") for x in df["human_labels"]]
        j = [s in str(x).split(";") for x in df["judge_labels"]]
        if any(h) or any(j):
            res["per_strategy_kappa"][s] = {"kappa": cohen_kappa(h, j), "human_n": sum(h), "judge_n": sum(j)}
    (out / "agreement.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["export", "agreement"])
    ap.add_argument("experiment_dir", type=Path)
    ap.add_argument("--n", type=int, default=120)
    a = ap.parse_args()
    print(export(a.experiment_dir, a.n) if a.action == "export" else json.dumps(agreement(a.experiment_dir), indent=2))
