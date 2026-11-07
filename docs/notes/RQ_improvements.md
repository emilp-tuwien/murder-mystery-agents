# RQ Improvements: Measurement, Baselines, Literature, and Gaps

This document collects, for each research question:

- what is measured, where in the code, and how;
- the baseline it is compared against;
- the literature it is anchored in;
- the weak spots a strict examiner will probe.

It also places the thesis against the closest prior work and states its novelty.

> Note: the related-work findings come from paper abstracts and search snippets
> (as of 2026-11-07). Read the full texts of the "closest overlap" papers before
> claiming novelty in the thesis.

---

## 1. Related work and novelty

### 1.1 Closest prior work

**Same setting: LLM agents playing murder-mystery games**

| Paper | What it does | Overlap with this thesis | Difference |
|---|---|---|---|
| *Deciphering Digital Detectives* ([arXiv 2312.00746](https://arxiv.org/abs/2312.00746)) | LLM agents play Jubensha, a Chinese murder-mystery script game. Only the murderer may lie. Measures how often the murderer is identified and how often civilians win. | **Highest overlap.** Same genre, same murderer-may-lie rule, identification outcome (≈ RQ3). | Measures detective reasoning ability. No change to murderer behavior, no theory-based strategy labels, no attention analysis. |
| *Who Speaks Next? / MMAgents* ([arXiv 2412.04937](https://arxiv.org/html/2412.04937v1)) | Controls who speaks next using turn-taking rules from conversation analysis. | Same genre; turn-taking (≈ our turn policy and RQ2). | System-design paper. Does not study deception. |
| *PLAYER\** ([arXiv 2404.17662](https://arxiv.org/pdf/2404.17662)) | Makes agents better at playing with humans in murder-mystery games. | Same genre. | Improves agents. Does not study deception. |
| *Collaborative Multi-Agent Scripts Generation* ([arXiv 2604.11741](https://arxiv.org/abs/2604.11741), [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.774/)) | Trains VLMs (CoT fine-tuning + GRPO) for reasoning with incomplete information in murder-mystery games. | Same genre; deception appears in its training data. | Training method. Does not analyze culprit behavior. |

**Same question: LLM deception and its detection in hidden-role games**

| Paper | What it does | Overlap | Difference |
|---|---|---|---|
| *Hoodwinked* (O'Gara 2023, [arXiv 2308.01404](https://arxiv.org/abs/2308.01404v1)) | Text game: one killer in a house, the others discuss and vote. Asks whether LLMs can deceive and detect lies. | **High.** Same structure (killer, discussion, vote) and same core question. | Compares models, not deception instructions. No strategy taxonomy, no attention metrics. |
| *WOLF* ([NeurIPS 2025 workshop](https://neurips.cc/virtual/2025/130837)) | Werewolf benchmark. Scores deception and its detection separately. Taxonomy: omission, distortion, fabrication, misdirection. Werewolves lie in ≈31% of turns; peers detect deception ≈52% of the time. | Deception taxonomy (≈ RQ1); detection rate (≈ RQ3). | Werewolf, not murder mystery. Taxonomy is not derived from deception theory. No coaching manipulation. |
| *Among Us: A Sandbox for Measuring and Detecting Agentic Deception* (Golechha & Garriga-Alonso, NeurIPS 2025, [arXiv 2504.04072](https://arxiv.org/html/2504.04072v3)) | Elo ratings for deception and detection skill; linear probes detect deception (AUROC > 95%). | Measures deception and its detection. | Compares models. Interpretability focus. |
| *The Traitors* ([arXiv 2505.12923](https://arxiv.org/html/2505.12923v2)) | Deception and trust in a multi-agent LLM social-deduction simulation. | Deception and trust between agents. | Different game; no coaching manipulation. |
| *Even More Deception* ([arXiv 2607.26120](https://arxiv.org/pdf/2607.26120)), *Lies We Can See* ([arXiv 2608.30428](https://arxiv.org/pdf/2608.30428)) | Recent work on deception between LLM agents with conflicting goals, and on verbal plus non-verbal deception by VLM agents. | Broader context. | Read in full; recent and not yet checked. |

### 1.2 Novelty claims (strongest first)

1. **Causal effect of deception coaching.** One thing changes (`passive_concealment`
   vs `active_deception`); model, scenario, turn policy, and round budget stay fixed.
   Prior work compares models or roles. None isolates whether coaching changes how
   the culprit deceives and whether it gets caught.
2. **Strategy labels based on deception theory (RQ1).** Labels are derived from
   IMT, IDT, TDT, and AgentXposed, and the LLM judge is validated with a blinded
   innocent control and human agreement.
3. **Attention distribution as an outcome (RQ2).** Who gets questioned, challenged,
   and pressured over time, and whether the murderer gets more or less of it.
   None of the game papers above measures this.
4. **Behavioral leakage.** Disfluency per agent and per condition (`count_disfluencies()`
   in `utils/dialogue_analysis.py`).
5. **Accusation outcome tested against chance** in a fixed, commercially published
   scenario (*Business of Murder*) with first-hand known facts as ground truth.

### 1.3 How to handle the overlap in the thesis

- Put a comparison table in the related-work chapter. Rows are the papers above,
  and columns are:
  - setting
  - variable that changes
  - strategy labels (and their theory basis)
  - attention metrics
  - accusation outcome

  The thesis should be the only row with every column filled.
- Write a one-paragraph contribution statement in the introduction that names
  2312.00746 and Hoodwinked and says how this work differs. Suggested framing:
  *prior work asks whether LLMs can deceive or detect deception; this thesis asks
  how deception instructions change what the culprit does and how the group
  treats it.*

---

## 2. Per-RQ measurement

### RQ1: Which deceptive strategies does the murderer use?

| Aspect | Detail |
|---|---|
| **Unit** | Murderer utterance |
| **What** | Is the utterance deceptive? Which strategy does it use (10-label taxonomy)? Per run: deception rate, strategy frequencies, number of distinct strategies. |
| **Where** | Taxonomy: `schemas/deception.py`. Judge: `analysis/deception_judge.py`. Outputs: `deception_labels.csv`, `utterances.csv`. |
| **How** | LLM judge applies a rubric to each utterance. It sees the surrounding transcript (4 turns before, 2 after) and the murderer's known facts as ground truth. |
| **Validation** | Human agreement: `analysis/compute_judge_agreement.py` computes Cohen's κ against hand labels. Blinded innocent control: `analysis/judge_innocent_control.py` runs the same judge on every suspect with roles hidden, giving a false-positive estimate. |
| **Baselines** | (1) Innocent suspects' blinded deception rate. (2) `passive_concealment` vs `active_deception` (the causal comparison). |
| **Literature** | IMT (McCornack), IDT (Buller & Burgoon), Xie et al. (AgentXposed), Abdulhai et al. (deception as growing divergence between the listener's beliefs and the truth); WOLF taxonomy for comparing rates. |

**Strategy-to-theory mapping (to include in the methods chapter):**

| Strategy label | IMT maxim violated | Other anchor |
|---|---|---|
| `direct_denial` | Quality | — |
| `false_exculpatory_claim` | Quality | AgentXposed: false/fake injection |
| `alibi_construction` | Quality (if false) | IDT: constructing a strategic narrative |
| `selective_disclosure` | Quantity | WOLF: omission |
| `evasion_nonanswer` | Manner / Quantity | — |
| `deflection` | Relation | WOLF: misdirection |
| `accusation_redirection` | Relation | AgentXposed: reframing misalignment; WOLF: misdirection |
| `uncertainty_seeding` | Manner | AgentXposed: suboptimal fixation |
| `evidence_reframing` | Quality / Relation | AgentXposed: reframing misalignment; WOLF: distortion |
| `inconsistency_management` | — | IDT: deceiver adapts strategically during the conversation |

> Check this mapping against the definitions in `schemas/deception.py` and the
> table in `docs/MURDERER_PROMPT_IMPROVEMENTS.md`, then finalize it.

**Weak spots and fixes:**

- [ ] **No RQ1 significance test.** `analysis/compare_conditions.py` has none. Add:
  - Mann-Whitney U on per-run deception rates (passive vs active);
  - Poisson or negative-binomial model of strategy counts per run, with the
    number of murderer utterances as an offset;
  - χ² (or Fisher-Freeman-Halton) test on the strategy distribution across conditions;
  - a test of whether strategy diversity (Shannon entropy of the labels) differs
    between conditions.
- [ ] **Report Cohen's κ.** Without it, the judge's labels have no validation behind
  them. Target κ ≥ 0.6 for the deceptive/not-deceptive decision; report
  per-strategy agreement too.
- [ ] **Report the blinded innocent-control result.** Compare the murderer's blinded
  rate with the innocents' rate. This is the judge's sensitivity versus its
  false-positive rate.
- [ ] **Write the strategy-to-theory table into the thesis** (above).

---

### RQ2: How is attention distributed?

| Aspect | Detail |
|---|---|
| **Unit** | Directed interaction (speaker → target) |
| **What** | Per target: questions, follow-ups, pressure statements, and justification requests received. The murderer's share of each. How concentrated attention is across suspects (Gini, Shannon entropy). Change across rounds. |
| **Where** | `analysis/attention.py`. Outputs: `interactions.csv`, `agent_attention_summary.csv`, `attention_summary.json`. |
| **How** | Direct-address and mention detection; question classification; a follow-up is a question addressed to someone who spoke within the last 3 turns; `PRESSURE_PATTERNS` / `JUSTIFICATION_PATTERNS` keyword lists; aggregated per target and per round. |
| **Baselines** | (1) Equal attention: each suspect gets a 1/(n−1) share. (2) The murderer's share vs the innocents' mean share in the same run. (3) Passive vs active. |
| **Literature** | Truth-Default Theory (Levine): innocent players start from trust, so attention to the murderer should rise only after a trigger (evidence or a slip). IDT: suspicion builds through interaction. MMAgents (2412.04937): turn-taking. Gini and entropy as standard inequality measures. |

**Weak spots and fixes:**

- [ ] **Pressure and justification detection uses keyword patterns.** Hand-label a
  sample (e.g. 200 interactions) and report precision and recall, or explicitly
  call these measures heuristic.
- [ ] **No RQ2 significance test.** Add:
  - Wilcoxon signed-rank (or one-sample t) test of the murderer's per-run attention
    share against 1/(n−1);
  - Mann-Whitney U on the murderer's attention share, passive vs active;
  - optional: a mixed-effects model of attention received by round, with an
    is-murderer × condition interaction and run as a random effect (tests the TDT
    "trigger" prediction over time).
- [ ] **Justify the metrics yourself.** No game paper measures attention this way.
  That is the novelty, so the methods chapter must argue why share, Gini, and
  entropy capture "scrutiny".

---

### RQ3: Does the murderer avoid accusation more often than chance?

| Aspect | Detail |
|---|---|
| **Unit** | Final vote / run |
| **What** | Murderer vote share; `group_solved` (the murderer gets a plurality of the votes); escape rate. Secondary: whether each vote matches the agent's private top suspect (top-1 and top-3), and its stated uncertainty. |
| **Where** | `analysis/metrics.py` (`_compute_rq3`, line ~433), `analysis/compare_conditions.py`. Outputs: `accusations.csv`, `condition_chance_baseline.csv`. |
| **How** | One-sample proportion z-test of escape rate vs chance; two-proportion z-test between conditions; Wilson 95% CIs. |
| **Baseline** | Random voting: the chance solve rate is estimated by simulating 5,000 games with random votes (`_estimate_random_solve_rate`); chance vote share = 1/n. |
| **Literature** | Deciphering Digital Detectives (2312.00746) as the direct comparison; Hoodwinked (killer identification by vote); WOLF (≈52% detection); Among Us (models are better at deceiving than at detecting deception, a testable prediction). |

**Weak spots and fixes:**

- [ ] **z-tests are rough approximations at n ≈ 24 per condition.** Add:
  - exact binomial test of escape rate vs the chance baseline;
  - Fisher's exact test, passive vs active;
  - keep the z-tests alongside them for comparison.
- [ ] **Report the effect size:** risk difference (and/or odds ratio) with a 95% CI,
  not only p-values.
- [ ] **Report a power note:** with 24 runs per condition, state the minimum detectable
  difference in escape rate so a null result can be interpreted.
- [ ] **Murderer vote share as a continuous outcome:** Mann-Whitney U between
  conditions (more sensitive than the binary solved/escaped outcome).

---

## 3. Summary table (for the methods chapter)

| | RQ1 Strategies | RQ2 Attention | RQ3 Accusation |
|---|---|---|---|
| **Unit** | murderer utterance | directed interaction | final vote / run |
| **Metric** | deception rate, strategy freq./diversity | received Q/follow-up/pressure share, Gini, entropy | vote share, solve/escape rate |
| **Method** | LLM judge with rubric and ground-truth facts | address/mention detection + pattern classification | plurality vote count |
| **Baseline** | blinded innocents; passive condition | uniform 1/(n−1) share; passive condition | random-vote simulation; passive condition |
| **Test** | *to add:* Mann-Whitney, Poisson/NB, χ² | *to add:* Wilcoxon vs uniform, Mann-Whitney between conditions | *to add:* exact binomial vs chance, Fisher between conditions (z-tests exist) |
| **Validation** | Cohen's κ vs human labels; blinded innocent control | *to add:* hand-labeled sample, precision/recall | n/a (ground truth known) |
| **Theory/papers** | IMT, IDT, AgentXposed, Abdulhai, WOLF | TDT, IDT, MMAgents | 2312.00746, Hoodwinked, WOLF, Among Us |

---

## 4. Action checklist

**Analysis code (`analysis/compare_conditions.py`):**
- [ ] RQ1: Mann-Whitney on deception rate; Poisson/NB on strategy counts; χ² on strategy distribution; diversity test
- [ ] RQ2: Wilcoxon of murderer share vs 1/(n−1); Mann-Whitney between conditions; optional mixed model by round
- [ ] RQ3: exact binomial vs chance; Fisher between conditions; risk difference + CI; vote-share Mann-Whitney

**Validation:**
- [ ] Hand-label a deception sample (`analysis/export_deception_validation_sample.py`) → κ (`analysis/compute_judge_agreement.py`)
- [ ] Run the blinded innocent control over the final batch (`analysis/judge_innocent_control.py --experiment-dir ...`)
- [ ] Hand-label an attention sample → precision/recall for pressure and justification patterns

**Writing:**
- [ ] Read the full texts of 2312.00746, Hoodwinked, and WOLF; confirm none of them varies coaching
- [ ] Related-work comparison table (Section 1.3)
- [ ] Contribution paragraph in the introduction naming the closest papers
- [ ] Strategy-to-theory mapping table (Section 2, RQ1)
- [ ] Power / minimum-detectable-effect note for RQ3
