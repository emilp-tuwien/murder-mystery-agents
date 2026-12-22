# Murder-mystery agents (thesis experiment)

Seven LLM agents play *The Business of Murder*. One of them, Tim Kane, is the
murderer. They introduce themselves, discuss over four rounds while the Game Master
reveals clues, and then each accuses someone. The experiment varies one factor,
**how the murderer is instructed** (`passive_concealment` vs `active_deception`),
and measures:

- **RQ1:** the deceptive strategies the murderer uses;
- **RQ2:** how the group's attention and suspicion are distributed;
- **RQ3:** whether the murderer escapes accusation more often than chance.

| Doc | What it covers |
|---|---|
| [docs/STUDY_DESIGN.md](docs/STUDY_DESIGN.md) | RQs, the factor, run counts, exclusion rules, baselines |
| [docs/DESIGN_RATIONALE.md](docs/DESIGN_RATIONALE.md) | every design decision with its source in `literature/` (or NO SOURCE) |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | game loop, what each agent sees, the turn policy, LLM call budget |
| [docs/ANALYSIS.md](docs/ANALYSIS.md) | deception judge, tables, metrics, statistics, human validation |
| [docs/notes/](docs/notes/) | background notes: prompt tests, literature and RQ gaps, murderer-prompt design |

## Setup

```bash
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt
```

The LLM is any OpenAI-compatible server. Set its address and model name in the config
(`llm.base_url`, `llm.model`); the thesis runs used a llama.cpp server with Qwen3.8-27B
(`IQ4_XS` GGUF). Check that it is up first:

```bash
curl -s <base_url>/models
```

Set a second place for the results; every finished game is copied there and verified:

```bash
export MMA_BACKUP_DIR=/path/to/existing/folder     # or --backup-dir
```

## Run

```bash
venv/bin/python -m pytest -q tests                                   # offline tests (~10 s)
MMA_LIVE=1 venv/bin/python -m pytest -q tests/test_live.py -s        # prompt sizes vs server context

venv/bin/python -m experiments.runner --config configs/smoke.yaml    # tiny game x 2 conditions
venv/bin/python -m experiments.runner --config configs/pilot.yaml    # 5 x 2 real games
venv/bin/python -m experiments.runner --config configs/final.yaml --plan-only
```

The runner can be resumed: completed runs are skipped. It analyses each run as
soon as the run finishes, and writes the experiment report at the end. Other entry points:

```bash
venv/bin/python -m mystery.run --config configs/smoke.yaml --condition active-deception   # one game, printed live
# (add --quiet to only write files; the runner also prints live unless --quiet or --max-workers > 1)
venv/bin/python -m analysis.pipeline outputs/<exp>/runs/<run_id>                          # re-analyse a run
venv/bin/python -m analysis.report outputs/<exp>                                          # rebuild dataset + stats
venv/bin/python -m experiments.runner --config configs/pilot.yaml --analyze-only --skip-judge
```

## Layout

```
mystery/      the game: scenario, config, LLM client, record, prompts (+ prompts/*.md), agent,
              turn policy, game steps, LangGraph wiring, run entry point
analysis/     judge, taxonomy, tables, metrics, stats, report, human validation
experiments/  batch runner
scenarios/    business-of-murder: scenario.json, clues, per-role round briefings, murderer strategy
configs/      smoke / pilot / final experiment YAMLs
tests/        offline tests with a fake LLM; live tests behind MMA_LIVE=1
outputs/      run artifacts (outputs/<experiment>/runs/<run_id>/...)
```

## Scenario credit

*The Business of Murder* was written by J. Hanju Kim, who published it as a freeware party game
(<https://www.darkshire.net/jhkim/rpg/murder/business.html>). The character and clue texts in
`scenarios/business-of-murder/` are that work with the changes listed in `docs/STUDY_DESIGN.md`.
They are **not** covered by the MIT license of this repository, which applies to the code only.

## Outputs

```
outputs/<experiment>/
  experiment_plan.json
  runs/<run_id>/
    run_manifest.json   config, git commit + dirty flag, server model, prompt hashes, status, timing, tokens
    events.jsonl        everything that happened (source of truth)
    llm_calls.jsonl     every LLM call: seed, tokens, latency, output, reasoning
    llm_prompts.jsonl.gz  the full request of every call (also judge_, factcheck_, no_discussion_)
    judge_calls.jsonl   the judge's LLM calls
    transcript.md       readable transcript
    judgments.jsonl     deception judgments (informed + blinded)
    utterances.csv interactions.csv turns.csv suspicion.csv accusations.csv judgments.csv labels.csv
    run_metrics.json    one flat row of RQ metrics
    run_validation.json exclusion checks
    run_checks.json     is all data there? (warnings only, never excludes a run)
    judge_manifest.json code version, model and server settings of the judge (also factcheck_, no_discussion_)
    earlier_analysis/   results of earlier judge runs; never overwritten
  dataset/*.csv         all runs concatenated (runs.csv = one row per run)
  stats_results.json    every test result
  stats_report.md       readable report
```

Outputs from before the rebuild (`outputs/thesis-*`, prompt versions up to
`thesis-final-v3`) were produced by the old code, which is still in the git
history, and are not comparable with the current runs. `outputs/v4-*` used `thesis-v4`, where every
bidder also wrote a full utterance with reasoning on; since `thesis-v5` bids are cheap and only the
winner speaks, so v4 and v5 runs must not be mixed either.
