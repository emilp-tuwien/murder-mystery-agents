"""Statistical tests for RQ1-RQ3. Pure functions; the unit of analysis is the run.

Every test returns a plain dict (estimate, CI, p-value, n) so results can be
written to JSON and rendered as tables without further processing.
"""
from __future__ import annotations

import itertools
import math
import warnings
from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import stats as sps

Z95 = 1.959963984540054


# ── proportions ─────────────────────────────────────────────────────────
def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[Optional[float], Optional[float]]:
    if n == 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def proportion(k: int, n: int) -> Dict:
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": [lo, hi]}


def chance_solve_rate(n_suspects: int) -> Dict[str, float]:
    """Exact probability that random voting 'solves' the case.

    Each of n voters votes uniformly for one of the other n-1 suspects
    (nobody votes for themselves, the murderer included). Enumerates all
    (n-1)^n vote profiles. ``unique`` = murderer has strictly the most votes
    (the game's rule); ``with_ties`` = murderer is among the leaders.
    """
    murderer = 0
    unique = ties = 0
    total = 0
    choices = [[c for c in range(n_suspects) if c != v] for v in range(n_suspects)]
    for profile in itertools.product(*choices):
        counts = Counter(profile)
        top = max(counts.values())
        leaders = [c for c, k in counts.items() if k == top]
        total += 1
        if murderer in leaders:
            ties += 1
            if len(leaders) == 1:
                unique += 1
    return {"unique": unique / total, "with_ties": ties / total, "vote_share": 1 / n_suspects,
            "innocent_vote_accuracy": 1 / (n_suspects - 1)}


def binomial_vs_chance(k: int, n: int, p0: float) -> Dict:
    if n == 0:
        return {"n": 0}
    res = {alt: sps.binomtest(k, n, p0, alternative=alt).pvalue for alt in ("two-sided", "greater", "less")}
    return {**proportion(k, n), "chance": p0, "p_two_sided": res["two-sided"], "p_greater": res["greater"],
            "p_less": res["less"]}


def newcombe_diff_ci(k1: int, n1: int, k2: int, n2: int) -> tuple[Optional[float], Optional[float]]:
    """Newcombe hybrid-score CI for p1 - p2."""
    if n1 == 0 or n2 == 0:
        return None, None
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_ci(k1, n1)
    l2, u2 = wilson_ci(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return lo, hi


def two_proportions(k1: int, n1: int, k2: int, n2: int) -> Dict:
    """Fisher exact test + risk difference (Newcombe CI) + odds ratio (Haldane-corrected CI)."""
    if n1 == 0 or n2 == 0:
        return {"n1": n1, "n2": n2}
    table = [[k1, n1 - k1], [k2, n2 - k2]]
    odds, p = sps.fisher_exact(table)
    a, b, c, d = (x + 0.5 for x in (k1, n1 - k1, k2, n2 - k2))
    log_or = math.log(a * d / (b * c))
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    lo, hi = newcombe_diff_ci(k1, n1, k2, n2)
    return {"group1": proportion(k1, n1), "group2": proportion(k2, n2),
            "risk_difference": k1 / n1 - k2 / n2, "risk_difference_ci95": [lo, hi],
            "odds_ratio": odds, "odds_ratio_ci95": [math.exp(log_or - Z95 * se), math.exp(log_or + Z95 * se)],
            "fisher_p": p}


def mde_two_proportions(n_per_group: int, p_control: float, alpha: float = 0.05, power: float = 0.8,
                        direction: str = "increase") -> Optional[float]:
    """Smallest absolute increase (or decrease) from p_control that is detectable (two-sided test,
    arcsine approximation); None if no rate in [0, 1] is far enough away."""
    if n_per_group <= 0:
        return None
    h = (sps.norm.ppf(1 - alpha / 2) + sps.norm.ppf(power)) * math.sqrt(2 / n_per_group)
    phi2 = 2 * math.asin(math.sqrt(p_control)) + (h if direction == "increase" else -h)
    return abs(math.sin(phi2 / 2) ** 2 - p_control) if 0 <= phi2 <= math.pi else None


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> Dict:
    """Paired yes/no outcomes of the same runs: exact McNemar test on the discordant pairs."""
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = only_a + only_b
    return {"n": len(a), "only_first": only_a, "only_second": only_b,
            "p": float(sps.binomtest(only_a, n, 0.5).pvalue) if n else 1.0}


def holm(pvalues: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Holm-adjusted p-values for one family of tests. Tests without a p-value are left out."""
    valid = sorted(((p, k) for k, p in pvalues.items() if p is not None and not math.isnan(p)))
    out: Dict[str, Optional[float]] = {k: None for k in pvalues}
    running = 0.0
    for i, (p, k) in enumerate(valid):
        running = max(running, min(1.0, (len(valid) - i) * p))
        out[k] = running
    return out


# ── continuous / counts ─────────────────────────────────────────────────
def _clean(xs: Sequence) -> np.ndarray:
    arr = np.asarray([x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    return arr


def describe(xs: Sequence) -> Dict:
    a = _clean(xs)
    if not len(a):
        return {"n": 0}
    return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
            "sd": float(a.std(ddof=1)) if len(a) > 1 else None, "mean_ci95": bootstrap_mean_ci(a)}


def bootstrap_mean_ci(a: np.ndarray, reps: int = 5000, seed: int = 0) -> List[Optional[float]]:
    if len(a) < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    means = rng.choice(a, size=(reps, len(a)), replace=True).mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, reps: int = 5000, seed: int = 0) -> List[Optional[float]]:
    if len(a) < 2 or len(b) < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    d = rng.choice(a, (reps, len(a))).mean(1) - rng.choice(b, (reps, len(b))).mean(1)
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


def mann_whitney(xs: Sequence, ys: Sequence) -> Dict:
    a, b = _clean(xs), _clean(ys)
    if len(a) == 0 or len(b) == 0:
        return {"n1": len(a), "n2": len(b)}
    if np.all(np.concatenate([a, b]) == a[0]):
        p, u = 1.0, len(a) * len(b) / 2
    else:
        res = sps.mannwhitneyu(a, b, alternative="two-sided")
        p, u = float(res.pvalue), float(res.statistic)
    return {"group1": describe(a), "group2": describe(b), "U": u, "p": p,
            "rank_biserial": 2 * u / (len(a) * len(b)) - 1,
            "mean_difference": float(a.mean() - b.mean()), "mean_difference_ci95": bootstrap_diff_ci(a, b)}


def wilcoxon_vs(xs: Sequence, mu: float) -> Dict:
    a = _clean(xs)
    d = a - mu
    d = d[d != 0]
    if len(d) == 0:
        return {**describe(a), "mu": mu, "p": 1.0 if len(a) else None}
    res = sps.wilcoxon(d, alternative="two-sided")
    return {**describe(a), "mu": mu, "W": float(res.statistic), "p": float(res.pvalue)}


def shannon(counts: Sequence[float]) -> float:
    total = sum(counts)
    return -sum((c / total) * math.log(c / total) for c in counts if c > 0) if total else 0.0


def chi2_by_run_permutation(counts_by_run: List[Dict[str, int]], groups: List[str], categories: List[str],
                            reps: int = 5000, seed: int = 0) -> Dict:
    """Chi-square statistic on (category x group) totals; p-value from permuting the group
    labels of whole runs (respects clustering of labels within runs)."""
    groups_u = sorted(set(groups))
    if len(groups_u) != 2 or not counts_by_run:
        return {}
    mat = np.array([[r.get(c, 0) for c in categories] for r in counts_by_run], float)
    keep = mat.sum(0) > 0
    mat = mat[:, keep]
    cats = [c for c, k in zip(categories, keep) if k]
    g = np.array([groups_u.index(x) for x in groups])

    def stat(labels: np.ndarray) -> float:
        table = np.vstack([mat[labels == 0].sum(0), mat[labels == 1].sum(0)])
        if (table.sum(1) == 0).any() or table.shape[1] < 2:
            return 0.0
        return float(sps.chi2_contingency(table, correction=False)[0])

    observed = stat(g)
    rng = np.random.default_rng(seed)
    perm = [stat(rng.permutation(g)) for _ in range(reps)]
    p = (1 + sum(1 for s in perm if s >= observed)) / (reps + 1)
    table = {groups_u[i]: dict(zip(cats, mat[g == i].sum(0).astype(int).tolist())) for i in range(2)}
    return {"chi2": observed, "p_permutation": p, "table": table, "categories": cats}


def count_glm(counts: Sequence[int], exposure: Sequence[float], treated: Sequence[int]) -> Dict:
    """Negative-binomial GLM (Poisson fallback): count ~ treated + offset(log exposure).
    Returns the incidence-rate ratio for treated vs control."""
    import statsmodels.api as sm

    y = np.asarray(counts, float)
    e = np.asarray(exposure, float)
    x = np.asarray(treated, float)
    ok = e > 0
    y, e, x = y[ok], e[ok], x[ok]
    if len(y) < 4 or y.sum() == 0 or len(set(x)) < 2:
        return {"n": int(len(y))}
    if y[x == 1].sum() == 0 or y[x == 0].sum() == 0:
        # A label that never occurs in one arm has no finite rate ratio (the estimate runs to
        # 0 or infinity). Report a rank test on the per-run rates instead.
        return {"model": "Mann-Whitney (zero in one arm)", "n": int(len(y)), "irr": None, "irr_ci95": [None, None],
                "count_treated": int(y[x == 1].sum()), "count_control": int(y[x == 0].sum()),
                "p": mann_whitney((y / e)[x == 1], (y / e)[x == 0])["p"]}
    X = sm.add_constant(x)
    offset = np.log(e)
    fits = (("negative_binomial", lambda: sm.NegativeBinomial(y, X, offset=offset).fit(disp=0)),
            ("poisson", lambda: sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit()))
    for name, fit_model in fits:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = fit_model()
        except Exception:
            continue
        coef, se, p = fit.params[1], fit.bse[1], fit.pvalues[1]
        if np.isfinite(coef) and np.isfinite(se) and abs(coef) + Z95 * se < 700:  # exp() overflows above ~709
            return {"model": name, "n": int(len(y)), "irr": float(math.exp(coef)),
                    "irr_ci95": [float(math.exp(coef - Z95 * se)), float(math.exp(coef + Z95 * se))], "p": float(p)}
    return {"n": int(len(y)), "error": "model did not converge"}


def mixed_trajectory(df, value: str, round_col: str = "round", group_col: str = "treated",
                     cluster: str = "run_id") -> Dict:
    """Linear mixed model value ~ round * treated + (1 | run)."""
    import statsmodels.formula.api as smf

    d = df[[value, round_col, group_col, cluster]].dropna()
    if d[cluster].nunique() < 4 or d[group_col].nunique() < 2:
        return {"n_runs": int(d[cluster].nunique())}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.mixedlm(f"{value} ~ {round_col} * {group_col}", d, groups=d[cluster]).fit(reml=True)
    except Exception as exc:
        return {"error": repr(exc)[:200]}
    ci = fit.conf_int()
    return {"n_obs": int(len(d)), "n_runs": int(d[cluster].nunique()),
            "terms": {t: {"coef": float(fit.params[t]), "ci95": [float(ci.loc[t, 0]), float(ci.loc[t, 1])],
                          "p": float(fit.pvalues[t])} for t in fit.params.index if t != "Group Var"}}


def cohen_kappa(a: Sequence, b: Sequence, weights: Optional[Sequence[float]] = None) -> Optional[float]:
    """Cohen's kappa. ``weights``: how many items of the full data each sampled item stands for."""
    w = [1.0] * len(a) if weights is None else list(weights)
    rows = [(x, y, v) for x, y, v in zip(a, b, w) if x is not None and y is not None]
    n = sum(v for _, _, v in rows)
    if not n:
        return None
    ca: Counter = Counter()
    cb: Counter = Counter()
    for x, y, v in rows:
        ca[x] += v
        cb[y] += v
    po = sum(v for x, y, v in rows if x == y) / n
    pe = sum(ca[c] * cb[c] for c in ca) / (n * n)
    return 1.0 if math.isclose(pe, 1) else (po - pe) / (1 - pe)
