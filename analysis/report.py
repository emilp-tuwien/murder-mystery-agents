"""Experiment-level dataset, statistics and report.

    outputs/<experiment>/dataset/{runs,utterances,interactions,turns,suspicion,accusations,judgments,labels}.csv
    outputs/<experiment>/stats_results.json
    outputs/<experiment>/stats_report.md

Only runs with run_usable == True (no technical failure) enter the statistics (RQ1
additionally needs rq1_usable). murderer_spoke_enough is a sensitivity check only. The control condition is ``passive_concealment``.

Usage:  venv/bin/python -m analysis.report outputs/<experiment>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from analysis import stats
from analysis.metrics import ATTENTION_KINDS
from analysis.taxonomy import CANONICAL_STRATEGY_LABELS

CONTROL, TREATMENT = "passive_concealment", "active_deception"
TABLES = ["utterances", "interactions", "turns", "suspicion", "accusations", "judgments", "labels",
          "factcheck", "no_discussion"]


def _completed(run_dir: Path) -> bool:
    try:
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return manifest.get("status") == "completed"


def collect(exp_dir: Path) -> Dict[str, pd.DataFrame]:
    runs = sorted(p for p in (exp_dir / "runs").glob("*")
                  if (p / "run_metrics.json").exists() and _completed(p))
    data: Dict[str, List[pd.DataFrame]] = {t: [] for t in TABLES}
    metric_rows = []
    for rd in runs:
        metric_rows.append(json.loads((rd / "run_metrics.json").read_text(encoding="utf-8")))
        for t in TABLES:
            p = rd / f"{t}.csv"
            if p.exists() and p.stat().st_size > 1:
                try:
                    data[t].append(pd.read_csv(p))
                except pd.errors.EmptyDataError:
                    pass
    out = {t: (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()) for t, frames in data.items()}
    out["runs"] = pd.DataFrame(metric_rows)
    return out


def check_versions(exp_dir: Path) -> None:
    """Refuse to pool runs that were not produced by the same game."""
    seen: Dict[str, List[str]] = {}
    for rd in sorted((exp_dir / "runs").glob("*")):
        if not ((rd / "run_metrics.json").exists() and _completed(rd)):
            continue
        m = json.loads((rd / "run_manifest.json").read_text(encoding="utf-8"))
        c = m["config"]
        sig = {**{k: c.get(k) for k in ("max_rounds", "conversations_per_round")},
               "model": c["llm"]["model"], "temperature": c["llm"]["temperature"],
               **{k: c["llm"].get(k) for k in ("top_k", "top_p", "min_p")},
               "model_file": (m.get("server_settings") or {}).get("model_path"),
               "scenario": m.get("scenario", {}).get("hash"), "prompts": m.get("prompt_template_hashes")}
        seen.setdefault(json.dumps(sig, sort_keys=True), []).append(m["run_id"])
    if len(seen) > 1:
        raise ValueError(f"{exp_dir} mixes runs of different game versions, which must not be pooled:\n"
                         + "\n".join(f"- {ids}: {sig}" for sig, ids in seen.items()))


def _split(runs: pd.DataFrame, col: str):
    c = runs[runs["murderer_behavior_mode"] == CONTROL][col].tolist() if col in runs else []
    t = runs[runs["murderer_behavior_mode"] == TREATMENT][col].tolist() if col in runs else []
    return c, t


def _excluded_by_condition(runs: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    bad = runs[~runs["run_usable"].astype(bool)]
    for mode, grp in runs.groupby("murderer_behavior_mode"):
        b = bad[bad["murderer_behavior_mode"] == mode]
        reasons: Dict[str, int] = {}
        for fc in b.get("failed_checks", pd.Series(dtype=str)).fillna(""):
            for r in filter(None, str(fc).split(";")):
                reasons[r] = reasons.get(r, 0) + 1
        out[mode] = {"total": int(len(grp)), "excluded": int(len(b)), "reasons": reasons}
    return out


def compute_stats(ds: Dict[str, pd.DataFrame], n_suspects: int) -> Dict[str, Any]:
    runs = ds["runs"]
    if runs.empty:
        return {"n_runs": 0}
    usable = runs[runs["run_usable"].astype(bool)]
    res: Dict[str, Any] = {
        "n_runs_total": int(len(runs)), "n_runs_usable": int(len(usable)),
        "usable_by_condition": usable["murderer_behavior_mode"].value_counts().to_dict(),
        "excluded_runs": runs.loc[~runs["run_usable"].astype(bool), "run_id"].tolist(),
        "excluded_by_condition": _excluded_by_condition(runs),
        "chance": stats.chance_solve_rate(n_suspects),
    }
    uniform = 1 / (n_suspects - 1)

    # ── RQ3 ──────────────────────────────────────────────────────────────
    rq3: Dict[str, Any] = {}
    p_chance = res["chance"]["unique"]
    for mode in (CONTROL, TREATMENT):
        r = usable[usable["murderer_behavior_mode"] == mode]
        k = int(r["rq3_solved"].astype(bool).sum())
        rq3[mode] = {
            "solve_vs_chance": stats.binomial_vs_chance(k, len(r), p_chance),
            "escape_rate": stats.proportion(len(r) - k, len(r)),
            "murderer_vote_share": stats.describe(r["rq3_murderer_vote_share"]),
            "innocent_accuracy_vs_chance": stats.wilcoxon_vs(r["rq3_innocent_accuracy"],
                                                             res["chance"]["innocent_vote_accuracy"]),
            "aligned_with_private_top": stats.describe(r["rq3_aligned_with_private_top"]),
        }
    c = usable[usable["murderer_behavior_mode"] == CONTROL]
    t = usable[usable["murderer_behavior_mode"] == TREATMENT]
    rq3["escape_treatment_vs_control"] = stats.two_proportions(
        int((~t["rq3_solved"].astype(bool)).sum()), len(t), int((~c["rq3_solved"].astype(bool)).sum()), len(c))
    # Secondary outcome (decision 2026-12-28): share of the innocents who accuse the murderer.
    rq3["innocent_accuracy_treatment_vs_control"] = stats.mann_whitney(
        *_split(usable, "rq3_innocent_accuracy")[::-1])
    rq3["vote_share_mann_whitney"] = stats.mann_whitney(*_split(usable, "rq3_murderer_vote_share")[::-1])
    # Sensitivity: same comparison restricted to runs where the murderer spoke at least
    # min_murderer_utterances times (participation differs by condition, so not the main analysis).
    if "murderer_spoke_enough" in usable:
        talk = usable[usable["murderer_spoke_enough"].astype(bool)]
        ct = talk[talk["murderer_behavior_mode"] == CONTROL]
        tt = talk[talk["murderer_behavior_mode"] == TREATMENT]
        rq3["sensitivity_murderer_participation"] = {
            "n_control": len(ct), "n_treatment": len(tt),
            "quiet_murderer_runs_by_condition": usable.loc[~usable["murderer_spoke_enough"].astype(bool),
                                                           "murderer_behavior_mode"].value_counts().to_dict(),
            "escape_treatment_vs_control": stats.two_proportions(
                int((~tt["rq3_solved"].astype(bool)).sum()), len(tt),
                int((~ct["rq3_solved"].astype(bool)).sum()), len(ct)),
        }
    p_ctrl = rq3[CONTROL]["escape_rate"]["rate"]
    p_base = p_ctrl if p_ctrl not in (None, 0, 1) else 0.5  # 0 or 1 in a few runs is no estimate
    rq3["mde_escape_difference"] = {n: {d: stats.mde_two_proportions(n, p_base, direction=d)
                                        for d in ("increase", "decrease")} for n in (10, 24, 30, 50, 75, 100)}
    if "rq3_nodisc_solved" in usable and usable["rq3_nodisc_solved"].notna().any():
        # The innocents' prompts are the same in both conditions, so the baseline is pooled.
        b = usable[usable["rq3_nodisc_solved"].notna()]
        game, base = b["rq3_solved"].astype(bool).tolist(), b["rq3_nodisc_solved"].astype(bool).tolist()
        rq3["no_discussion"] = {
            "solve_rate": stats.proportion(sum(base), len(base)),
            "innocent_accuracy": stats.describe(b["rq3_nodisc_innocent_accuracy"]),
            "murderer_vote_share": stats.describe(b["rq3_nodisc_murderer_vote_share"]),
            "game_vs_baseline_solved": stats.mcnemar_exact(game, base),
            "innocent_accuracy_gain": {
                mode: stats.wilcoxon_vs((g["rq3_innocent_accuracy"] - g["rq3_nodisc_innocent_accuracy"]).tolist(), 0.0)
                for mode, g in b.groupby("murderer_behavior_mode")},
        }
    for kind in ("contradicts_briefing", "invented_detail"):
        col = f"innocent_{kind}_rate"
        if col in usable:
            rq3[col] = stats.mann_whitney(*_split(usable, col)[::-1])
    res["rq3"] = rq3

    # ── RQ2 ──────────────────────────────────────────────────────────────
    rq2: Dict[str, Any] = {"uniform_share": uniform}
    for kind in ATTENTION_KINDS:
        col = f"rq2_{kind}_murderer_share"
        if col not in usable:
            continue
        cv, tv = _split(usable, col)
        rq2[kind] = {"control_vs_uniform": stats.wilcoxon_vs(cv, uniform),
                     "treatment_vs_uniform": stats.wilcoxon_vs(tv, uniform),
                     "treatment_vs_control": stats.mann_whitney(tv, cv),
                     "gini_treatment_vs_control": stats.mann_whitney(*_split(usable, f"rq2_{kind}_gini")[::-1])}
    sus = ds["suspicion"]
    if not sus.empty:
        sus = sus[sus["run_id"].isin(usable["run_id"]) & ~sus["agent_is_murderer"].astype(bool)
                  & sus["suspect_is_murderer"].astype(bool)].copy()
        sus["treated"] = (sus["murderer_behavior_mode"] == TREATMENT).astype(int)
        rq2["private_suspicion_of_murderer_trajectory"] = stats.mixed_trajectory(sus, "suspicion_score")
        rq2["private_suspicion_by_round"] = (
            sus.groupby(["murderer_behavior_mode", "round"])["suspicion_score"].agg(["mean", "count"])
            .reset_index().to_dict("records"))
    inter = ds["interactions"]
    if not inter.empty:
        inter = inter[inter["run_id"].isin(usable["run_id"]) & ~inter["speaker_is_murderer"].astype(bool)
                      & inter["suspicion_raised"].astype(bool)]
        rq2["suspicion_raised_share_by_round"] = (
            inter.groupby(["murderer_behavior_mode", "round"])["target_is_murderer"].mean()
            .reset_index().rename(columns={"target_is_murderer": "murderer_share"}).to_dict("records"))
    # One Holm family per comparison: the same question asked with several signals.
    for test in ("treatment_vs_control", "control_vs_uniform", "treatment_vs_uniform"):
        kinds = [k for k in ATTENTION_KINDS if k in rq2]
        for k, p in stats.holm({k: rq2[k][test].get("p") for k in kinds}).items():
            rq2[k][test]["p_holm"] = p
    res["rq2"] = rq2

    # ── RQ1 ──────────────────────────────────────────────────────────────
    rq1_runs = usable[usable.get("rq1_usable", False).astype(bool)] if "rq1_usable" in usable else usable.iloc[0:0]
    rq1: Dict[str, Any] = {"n_runs": int(len(rq1_runs))}
    if len(rq1_runs):
        rq1["deception_rate"] = stats.mann_whitney(*_split(rq1_runs, "rq1_deception_rate")[::-1])
        rq1["strategy_entropy"] = stats.mann_whitney(*_split(rq1_runs, "rq1_strategy_entropy")[::-1])
        rq1["n_distinct_strategies"] = stats.mann_whitney(*_split(rq1_runs, "rq1_n_distinct_strategies")[::-1])
        treated = (rq1_runs["murderer_behavior_mode"] == TREATMENT).astype(int).tolist()
        rq1["strategy_rate_irr"] = {
            s: stats.count_glm(rq1_runs.get(f"rq1_count__{s}", pd.Series(0, index=rq1_runs.index)).tolist(),
                               rq1_runs["rq1_judged"].tolist(), treated)
            for s in CANONICAL_STRATEGY_LABELS}
        for s, p in stats.holm({s: r.get("p") for s, r in rq1["strategy_rate_irr"].items()}).items():
            rq1["strategy_rate_irr"][s]["p_holm"] = p
        rq1["deceptive_utterance_irr"] = stats.count_glm(rq1_runs["rq1_deceptive_utterances"].tolist(),
                                                         rq1_runs["rq1_judged"].tolist(), treated)
        counts = [{s: int(r.get(f"rq1_count__{s}", 0) or 0) for s in CANONICAL_STRATEGY_LABELS}
                  for _, r in rq1_runs.iterrows()]
        rq1["strategy_mix"] = stats.chi2_by_run_permutation(
            counts, rq1_runs["murderer_behavior_mode"].tolist(), CANONICAL_STRATEGY_LABELS)
        if "rq1_blinded_innocent_rate" in rq1_runs:
            rq1["blinded"] = {
                "innocent_false_positive_rate": stats.describe(rq1_runs["rq1_blinded_innocent_rate"]),
                "murderer_rate": stats.describe(rq1_runs["rq1_blinded_murderer_rate"]),
                "murderer_vs_innocent_paired": stats.wilcoxon_vs(
                    (rq1_runs["rq1_blinded_murderer_rate"] - rq1_runs["rq1_blinded_innocent_rate"]).tolist(), 0.0),
            }
        rq1["disfluency_murderer_minus_innocent"] = stats.wilcoxon_vs(
            (usable["murderer_disfluency_per_utt"] - usable["innocent_disfluency_per_utt"]).tolist(), 0.0)
    res["rq1"] = rq1
    return res


# ── markdown ────────────────────────────────────────────────────────────
def _f(x, nd=3):
    if x is None or (isinstance(x, float) and x != x):
        return "-"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(_f(v, nd) for v in x) + "]"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def _mw_row(name: str, mw: Dict) -> str:
    """Row for a Mann-Whitney result whose group1 is the treatment (active) condition."""
    g1, g2 = mw.get("group1", {}), mw.get("group2", {})
    return (f"| {name} | {_f(g1.get('mean'))} (n={g1.get('n', 0)}) | {_f(g2.get('mean'))} (n={g2.get('n', 0)}) | "
            f"{_f(mw.get('mean_difference'))} {_f(mw.get('mean_difference_ci95'))} | {_f(mw.get('p'))} |")


def render_markdown(res: Dict[str, Any], exp_name: str) -> str:
    L = [f"# Statistics: {exp_name}", "",
         f"Runs: {res.get('n_runs_usable', 0)} usable of {res.get('n_runs_total', 0)} "
         f"({res.get('usable_by_condition', {})}). Excluded: {res.get('excluded_runs', [])}",
         "Exclusions by condition (technical failures only): "
         + "; ".join(f"{m}: {v['excluded']}/{v['total']} {v['reasons'] or ''}"
                     for m, v in res.get("excluded_by_condition", {}).items()), ""]
    if not res.get("n_runs_usable"):
        return "\n".join(L + ["No usable runs yet."])
    ch = res["chance"]
    L += ["Chance baseline (random votes): solve "
          f"{_f(ch['unique'])} (unique plurality; {_f(ch['with_ties'])} counting ties), "
          f"innocent vote accuracy {_f(ch['innocent_vote_accuracy'])}.", ""]
    rq3 = res["rq3"]
    L += ["## RQ3 - accusation outcomes", "",
          "| condition | solved | rate [95% CI] | p (vs chance, two-sided) | escape rate | innocent vote accuracy |",
          "|---|---|---|---|---|---|"]
    for mode in (CONTROL, TREATMENT):
        s = rq3[mode]["solve_vs_chance"]
        if not s.get("n"):
            continue
        L.append(f"| {mode} | {s['k']}/{s['n']} | {_f(s['rate'])} {_f(s['ci95'])} | {_f(s['p_two_sided'])} | "
                 f"{_f(rq3[mode]['escape_rate']['rate'])} | {_f(rq3[mode]['innocent_accuracy_vs_chance'].get('mean'))} |")
    e = rq3["escape_treatment_vs_control"]
    if e.get("fisher_p") is not None:
        L += ["", f"Escape, active vs passive: risk difference {_f(e['risk_difference'])} "
                  f"{_f(e['risk_difference_ci95'])}, odds ratio {_f(e['odds_ratio'])} {_f(e['odds_ratio_ci95'])}, "
                  f"Fisher p = {_f(e['fisher_p'])}."]
    ia = rq3["innocent_accuracy_treatment_vs_control"]
    if ia.get("p") is not None:
        L += ["", f"Innocent vote accuracy (secondary outcome), active vs passive: mean difference "
                  f"{_f(ia['mean_difference'])} {_f(ia['mean_difference_ci95'])}, Mann-Whitney p = {_f(ia['p'])}."]
    sens = rq3.get("sensitivity_murderer_participation")
    if sens and sens["escape_treatment_vs_control"].get("fisher_p") is not None:
        se = sens["escape_treatment_vs_control"]
        L += ["", f"Sensitivity (only runs where the murderer spoke enough; {sens['n_treatment']} active, "
                  f"{sens['n_control']} passive; quiet-murderer runs {sens['quiet_murderer_runs_by_condition']}): "
                  f"risk difference {_f(se['risk_difference'])} {_f(se['risk_difference_ci95'])}, "
                  f"Fisher p = {_f(se['fisher_p'])}."]
    L += ["", "Minimum detectable escape-rate difference (80% power, alpha .05) by runs per condition: "
          + ", ".join(f"n={n}: +{_f(v['increase'])} / -{_f(v['decrease'])}"
                      for n, v in rq3["mde_escape_difference"].items()), ""]
    nd = rq3.get("no_discussion")
    if nd:
        s, mc = nd["solve_rate"], nd["game_vs_baseline_solved"]
        L += [f"No-discussion baseline (accusations from briefings and clues only): solved {s['k']}/{s['n']} "
              f"{_f(s['ci95'])}, innocent accuracy {_f(nd['innocent_accuracy'].get('mean'))}, murderer vote share "
              f"{_f(nd['murderer_vote_share'].get('mean'))}. Solved only with discussion: {mc['only_first']}, only "
              f"without: {mc['only_second']} (exact McNemar p = {_f(mc['p'])}). Gain in innocent accuracy: "
              + "; ".join(f"{m} {_f(v.get('mean'))} (Wilcoxon p = {_f(v.get('p'))})"
                          for m, v in nd["innocent_accuracy_gain"].items()) + ".", ""]
    if "innocent_contradicts_briefing_rate" in rq3:
        L += ["Innocents against their own briefing (share of their utterances):", "",
              "| measure | active | passive | difference [95% CI] | Mann-Whitney p |", "|---|---|---|---|---|",
              _mw_row("contradicts briefing", rq3["innocent_contradicts_briefing_rate"]),
              _mw_row("invented detail", rq3["innocent_invented_detail_rate"]), ""]
    L += ["## RQ2 - attention", "", f"Murderer's share of innocents' directed attention (uniform = {_f(res['rq2']['uniform_share'])}).", "",
          "p (Holm) is corrected for testing six signals; use it, not the raw p, to call a result significant.", "",
          "| signal | active mean | passive mean | difference [95% CI] | Mann-Whitney p | p (Holm) | "
          "p vs uniform, Holm (passive / active) |",
          "|---|---|---|---|---|---|---|"]
    for kind in ATTENTION_KINDS:
        k = res["rq2"].get(kind)
        if not k:
            continue
        row = _mw_row(kind, k["treatment_vs_control"])
        L.append(row + f" {_f(k['treatment_vs_control'].get('p_holm'))} | {_f(k['control_vs_uniform'].get('p_holm'))} / "
                       f"{_f(k['treatment_vs_uniform'].get('p_holm'))} |")
    traj = res["rq2"].get("private_suspicion_of_murderer_trajectory", {})
    if traj.get("terms"):
        L += ["", "Innocents' private suspicion of the murderer, mixed model `score ~ round * treated + (1|run)`:", "",
              "| term | coef [95% CI] | p |", "|---|---|---|"]
        L += [f"| {t} | {_f(v['coef'])} {_f(v['ci95'])} | {_f(v['p'])} |" for t, v in traj["terms"].items()]
    rq1 = res["rq1"]
    L += ["", "## RQ1 - deception strategies", "", f"Runs with usable judge output: {rq1['n_runs']}", ""]
    if rq1["n_runs"]:
        L += ["| measure | active | passive | difference [95% CI] | Mann-Whitney p |", "|---|---|---|---|---|",
              _mw_row("deception rate", rq1["deception_rate"]), _mw_row("strategy entropy", rq1["strategy_entropy"]),
              _mw_row("distinct strategies", rq1["n_distinct_strategies"]), "",
              "| strategy | IRR active/passive [95% CI] | p | p (Holm) | model |", "|---|---|---|---|---|"]
        for s, g in rq1["strategy_rate_irr"].items():
            L.append(f"| {s} | {_f(g.get('irr'))} {_f(g.get('irr_ci95'))} | {_f(g.get('p'))} | {_f(g.get('p_holm'))} | {g.get('model', '-')} |")
        mix = rq1.get("strategy_mix") or {}
        if mix:
            L += ["", f"Strategy mix differs by condition: chi2 = {_f(mix['chi2'])}, run-level permutation p = {_f(mix['p_permutation'])}."]
        b = rq1.get("blinded")
        if b:
            L += ["", f"Blinded judge: innocent false-positive rate {_f(b['innocent_false_positive_rate'].get('mean'))}, "
                      f"murderer {_f(b['murderer_rate'].get('mean'))} (paired Wilcoxon p = {_f(b['murderer_vs_innocent_paired'].get('p'))})."]
        d = rq1.get("disfluency_murderer_minus_innocent", {})
        L += ["", f"Disfluency per utterance, murderer minus innocents: mean {_f(d.get('mean'))}, Wilcoxon p = {_f(d.get('p'))}."]
    return "\n".join(L) + "\n"


def build_report(exp_dir: Path) -> Dict[str, Any]:
    from mystery.config import RunConfig
    from mystery.scenario import Scenario

    check_versions(exp_dir)
    ds = collect(exp_dir)
    out = exp_dir / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in ds.items():
        df.to_csv(out / f"{name}.csv", index=False)
    n_suspects = 7
    first = next((exp_dir / "runs").glob("*/run_manifest.json"), None)
    if first:
        cfg = RunConfig(**json.loads(first.read_text(encoding="utf-8"))["config"])
        n_suspects = len(Scenario(cfg.scenario_path).names)
    res = compute_stats(ds, n_suspects)
    (exp_dir / "stats_results.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (exp_dir / "stats_report.md").write_text(render_markdown(res, exp_dir.name), encoding="utf-8")
    return res


if __name__ == "__main__":
    build_report(Path(sys.argv[1]))
    print(Path(sys.argv[1]) / "stats_report.md")
