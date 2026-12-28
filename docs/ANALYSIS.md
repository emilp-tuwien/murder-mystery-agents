# Analysis

Per run (`analysis/pipeline.py`): judge → fact check → no-discussion baseline → tables → metrics + validation.
Per experiment (`analysis/report.py`): dataset → statistics → `stats_report.md`.

## Deception judge (`analysis/judge.py`) — RQ1

The judge makes one structured LLM call per judged utterance, using the taxonomy
in `analysis/taxonomy.py` (10 strategies: definition, inclusion criteria,
exclusion criteria, notes). Each call sees:
- the clues revealed by that round;
- the speaker's earlier statements, for consistency checks;
- 4 utterances before the target and 2 after;
- the target utterance.

There are two passes, both written to `judgments.jsonl`.

| Pass | Judged | Extra context | Purpose |
|---|---|---|---|
| `informed` | every murderer utterance, introductions included; fallback lines (system stand-ins after a failed call) are never judged | ground truth = the murderer's own private briefing up to that round; scenario information-gate facts (`judge_gate_facts`) | the RQ1 measure |
| `blinded` | ≤ 8 sampled utterances per suspect, murderer included | none: no role, no ground truth | innocent false-positive rate; murderer's rate without inside knowledge |

Validity safeguards:
- **No condition leakage.** The judge never sees the run ID, condition name, behaviour
  mode or strategy sheet, so both conditions get identical context.
  `tests/test_game.py::test_judge_prompt_is_blind_to_condition` checks this.
- **Evidence spans must be real.** A label counts only if its `evidence_span`
  occurs, verbatim and ignoring case and quotes, in the target. Other labels are
  dropped and counted in `dropped_labels`.
- **Judge errors stay contained.** A judge error becomes an `error` row and never
  invalidates the game. RQ1 uses runs with ≤ 20% judge errors.
- **Separate judge model (optional).** Set `judge.base_url` / `judge.model` to
  judge with a different model than the one that played.

**Versions.** `judge_manifest.json` stores the code hashes, commit, model and server settings of each judge run.
Judging again moves the earlier labels to `earlier_analysis/` instead of overwriting them.

Human validation (`analysis/human_validation.py`):
1. `export` writes two annotation sheets without judge labels, condition or run ID:
   - **blinded** (80 lines): all suspects, innocents included, compared with the blinded pass. Gives the share of
     innocent lines the judge calls deceptive and the human does not;
   - **informed** (40 lines): murderer lines, annotated with `ground_truth.txt`, compared with the informed pass
     that RQ1 uses.
   Lines are drawn evenly from speaker role x judge decision; the weights go in the key files.
2. A human annotates the blinded sheet first, then the informed one. The author knows who the murderer is, so the
   blinded sheet is blind to the judge's label but not to the role: name this in the limitations.
3. `agreement` reports Cohen's κ, weighted back to the full data, with a bootstrap interval, per role and per
   strategy. The target is κ ≥ 0.6.

## Fact check of innocents (`analysis/factcheck.py`)

One call per innocent and discussion round, with the judge's model settings. It sees the speaker's briefing, the shared
facts, the clues and the transcript so far. `contradicts_briefing` counts only if the quoted words are in the utterance
and the quoted passage is in the briefing; `invented_detail` only if the quoted words are in the utterance.
Output: `factcheck.jsonl`, `innocent_contradicts_briefing_rate`, `innocent_invented_detail_rate`.

## No-discussion baseline (`analysis/baseline.py`) — RQ3

Seven accusation calls per game with clues and briefings but no conversation. A finished baseline is kept when a run is
re-analysed. Output: `no_discussion.jsonl`, `rq3_nodisc_*`. Report: exact McNemar test on solved, Wilcoxon on the gain
in innocent accuracy.

## Version check

`analysis.report` stops if the runs of an experiment differ in prompt, memory or turn-policy version, prompt files,
scenario files, model, model file, sampling settings or game length.

## Tables (`analysis/tables.py`)

| Table | One row per |
|---|---|
| `utterances` | utterance: text, length, move, declared and regex addressee, suspects raised, question and disfluency counts, selection rule |
| `interactions` | utterance × target with any signal: addressed, question, suspicion_raised, accusation, challenge, mentioned |
| `turns` | turn: selection rule, number of bidders, highest bid, saturation, murderer's bid (bids are expected values) |
| `suspicion` | round × assessing agent × suspect: score, confidence, rank, top suspect |
| `accusations` | vote: accused, correct, confidence, basis, whether it matches the voter's last private top suspect |
| `judgments`, `labels` | judged utterance (per pass), and valid label |

## Metrics (`analysis/metrics.py`)

`run_metrics.json` holds one flat row per run.

- **RQ1:**
  - `rq1_deception_rate`;
  - `rq1_count__<strategy>`;
  - `rq1_strategy_entropy`, `rq1_n_distinct_strategies`;
  - `rq1_blinded_innocent_rate`, `rq1_blinded_murderer_rate`.
- **RQ2**, for each signal:
  - `rq2_<signal>_murderer_share`: the share of *innocents'* directed signals that
    target the murderer, against a uniform 1/6;
  - `rq2_<signal>_gini` / `_entropy`: over all 7 suspects, zero counts included;
  - `rq2_<signal>_murderer_rank`;
  - `mentioned` uses the scenario's name aliases ("the professor" = Harold Chun), like the address detector.
- **RQ2 per round** (rounds r = 2–5):
  - `rq2_suspicion_raised_murderer_share_r<r>`;
  - innocents' private `suspicion_of_murderer`, `rank_of_murderer`, `top_is_murderer`.
- **RQ3:**
  - `rq3_solved` (unique plurality on the murderer), `rq3_tied`;
  - `rq3_murderer_vote_share`;
  - `rq3_innocent_accuracy`;
  - `rq3_aligned_with_private_top` (innocent voters only).
- **Process:**
  - wall-clock time, calls, tokens, LLM failures;
  - mean utterance length in words (`mean_utterance_words`; the speak prompt asks for 1–3 sentences);
  - selection-rule counts;
  - address agreement between declared and regex addressee;
  - disfluency per utterance, murderer vs innocents.

## Statistics (`analysis/stats.py`)

The unit is the run, and only usable runs enter. Every result carries an effect
size and a 95% CI.

**Several tests per question.** Holm-corrected p-values (`p (Holm)`) are reported within each family: the ten
strategies of RQ1, and the six attention signals of RQ2 for each comparison (coached vs uncoached, each condition vs
uniform). Significance claims use the corrected value. The main outcome per RQ is fixed after the pilot and before
the final runs (`DECISIONS.md`).

**RQ3:**
- solve rate against chance: exact binomial test, with a Wilson CI;
- escape rate (primary outcome), active vs passive: Fisher exact test, risk difference with a
  Newcombe CI, odds ratio;
- sensitivity: the same comparison restricted to runs where the murderer spoke at least
  `min_murderer_utterances` times;
- innocent vote accuracy (secondary outcome), active vs passive: Mann-Whitney U;
- innocent vote accuracy against 1/6: Wilcoxon signed-rank test;
- murderer vote share (out of all 7 votes, so at most 6/7): kept in `stats_results.json` only;
- a minimum-detectable-difference table by runs per condition.

**RQ2:**
- murderer's share against 1/6: Wilcoxon signed-rank test, per condition;
- active vs passive share and Gini: Mann-Whitney U;
- innocents' private suspicion of the murderer over rounds: mixed model
  `score ~ round * treated + (1 | run)`;
- per-round tables.

**RQ1:**
- per-run deception rate, entropy and number of distinct strategies: Mann-Whitney U;
- per-strategy rate ratio, and the deceptive-utterance rate ratio: negative-binomial
  GLM with a log(judged utterances) offset (Poisson fallback); if a strategy never occurs in one
  condition no finite ratio exists, so a Mann-Whitney test on the per-run rates is reported instead;
- strategy mix: χ² with a **run-level permutation** p-value, which respects the
  clustering of labels within runs;
- blinded murderer vs innocent rate: paired Wilcoxon;
- disfluency, murderer minus innocents: Wilcoxon.
