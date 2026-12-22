"""Recording, checks, backup, seeds, human validation and test correction added before the pilot."""
import gzip
import json
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from analysis import stats
from analysis.checks import check_run
from analysis.human_validation import agreement, export
from analysis.pipeline import analyze_run
from analysis.report import build_report
from experiments import runner
from experiments.backup import backup_run
from mystery.config import RunConfig, expand_experiment, load_experiment
from mystery.provenance import snapshot_diff
from tests.fakes import FakeTransport
from tests.test_game import play


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def analysed(make_config, **kw):
    run_dir, cfg = play(make_config, **kw)
    analyze_run(run_dir, transport=FakeTransport(seed=1))
    return run_dir, cfg


# ── recording ───────────────────────────────────────────────────────────
def test_every_request_is_stored_in_full(make_config):
    run_dir, _ = play(make_config)
    calls = {c["call"]: c for c in rows(run_dir / "llm_calls.jsonl") if c["event"] == "ok"}
    with gzip.open(run_dir / "llm_prompts.jsonl.gz", "rt") as fh:
        prompts = {p["call"]: p for p in map(json.loads, fh)}
    assert prompts.keys() == calls.keys()
    assert all(prompts[i]["seed"] == calls[i]["seed"] and prompts[i]["prompt_hash"] == calls[i]["prompt_hash"]
               for i in calls)
    assert "PRIVATE" in json.dumps(prompts[0]["messages"]).upper()


def test_sampling_settings_are_sent_only_when_set(make_config):
    t = FakeTransport()
    play(make_config, transport=t, llm={"top_k": 15, "top_p": 0.9, "min_p": 0.02})
    assert all(c["top_p"] == 0.9 and c["extra_body"]["top_k"] == 15 and c["extra_body"]["min_p"] == 0.02
               for c in t.calls)
    t = FakeTransport()
    play(make_config, transport=t)
    assert not any("top_p" in c or "top_k" in c["extra_body"] for c in t.calls)


def test_judging_again_keeps_the_earlier_labels(make_config):
    run_dir, _ = analysed(make_config)
    first = (run_dir / "judgments.jsonl").read_text()
    baseline = (run_dir / "no_discussion.jsonl").read_text()
    analyze_run(run_dir, transport=FakeTransport(seed=2))
    kept = list((run_dir / "earlier_analysis").glob("judge-*"))
    assert len(kept) == 1 and (kept[0] / "judgments.jsonl").read_text() == first
    assert (kept[0] / "judge_manifest.json").exists() and (kept[0] / "judge_calls.jsonl").exists()
    assert "taxonomy.py" in json.loads((run_dir / "judge_manifest.json").read_text())["code_sha256"]
    assert (run_dir / "no_discussion.jsonl").read_text() == baseline


# ── checks ──────────────────────────────────────────────────────────────
def test_checks_pass_on_a_complete_game_and_name_what_is_missing(make_config):
    run_dir, _ = analysed(make_config)
    problems = check_run(run_dir)["problems"]
    assert not set(problems) - {"uncommitted_changes"}
    judged = run_dir / "judgments.jsonl"
    judged.write_text("\n".join(judged.read_text().splitlines()[1:]) + "\n")
    events = run_dir / "events.jsonl"
    lines = events.read_text().splitlines()
    lines.remove(next(x for x in lines if '"suspicion_assessed"' in x))
    events.write_text("\n".join(lines) + "\n")
    result = check_run(run_dir)
    assert {"judge", "suspicion_ratings"} <= set(result["problems"]) and result["redo"] == ["judge"]


def test_checks_find_shared_seeds_and_changed_server(make_config):
    a, _ = play(make_config, condition_name="a", experiment_name="x")
    b, _ = play(make_config, condition_name="b", experiment_name="x")
    for d, k in ((a, 15), (b, 40)):
        m = json.loads((d / "run_manifest.json").read_text())
        m["server_settings"] = m["server_settings_end"] = {"default_sampling": {"top_k": k}}
        (d / "run_manifest.json").write_text(json.dumps(m))
    problems = check_run(b)["problems"]
    assert "seed_used_twice" in problems and "server_differs_from_other_games" in problems
    assert snapshot_diff({"error": "offline"}, {"n_ctx": 1}) == []


def test_incomplete_step_is_repeated_once_and_alone(make_config, monkeypatch):
    run_dir, cfg = play(make_config)
    analyze_run(run_dir, transport=FakeTransport(seed=1, fail_kinds=("FactCheck",)))
    assert json.loads((run_dir / "run_checks.json").read_text())["redo"] == ["factcheck"]
    import analysis.pipeline as pipeline
    done = []
    monkeypatch.setattr(pipeline, "analyze_run", lambda d, **kw: done.append(kw["steps"]))
    runner._analyze_missing([cfg], judge=True)
    assert done == [("factcheck",)]


# ── backup ──────────────────────────────────────────────────────────────
def test_backup_is_complete_and_never_creates_the_folder(make_config, tmp_path):
    run_dir, _ = analysed(make_config)
    with pytest.raises(FileNotFoundError):
        backup_run(run_dir, tmp_path / "unplugged")
    assert "BACKUP FAILED" in runner._backup(run_dir, str(tmp_path / "unplugged"))
    (tmp_path / "bak").mkdir()
    with tarfile.open(backup_run(run_dir, tmp_path / "bak")) as tar:
        names = {Path(n).name for n in tar.getnames()}
    assert {"events.jsonl", "llm_prompts.jsonl.gz", "judgments.jsonl", "run_checks.json"} <= names
    assert not list((tmp_path / "bak").rglob("*.partial"))


# ── design ──────────────────────────────────────────────────────────────
def test_no_two_games_of_smoke_pilot_and_final_share_a_seed():
    runs = [r for name in ("smoke", "pilot", "final") for r in expand_experiment(load_experiment(f"configs/{name}.yaml"))]
    assert len({r.run_seed for r in runs}) == len(runs)
    for r in runs:
        assert (r.llm.temperature, r.llm.top_k, r.llm.top_p, r.llm.min_p) == (0.7, 15, 0.9, 0.02)


# ── statistics ──────────────────────────────────────────────────────────
def test_holm_matches_the_textbook_example():
    adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005, "none": None})
    assert [round(adj[k], 3) for k in "abcd"] == [0.03, 0.06, 0.06, 0.02] and adj["none"] is None


def test_report_shows_corrected_p_values(make_config):
    for mode in ("passive_concealment", "active_deception"):
        for rep in (1, 2, 3):
            _, cfg = analysed(make_config, murderer_behavior_mode=mode, condition_name=mode, replicate=rep,
                              experiment_name="holm")
    res = build_report(cfg.experiment_dir())
    tests = res["rq2"]["mentioned"]["treatment_vs_control"]
    assert tests["p_holm"] >= tests["p"]
    assert "p (Holm)" in (cfg.experiment_dir() / "stats_report.md").read_text()


def test_weighted_kappa_equals_kappa_of_the_full_data():
    full_h = [1] * 80 + [0] * 10 + [0] * 5 + [1] * 5
    full_j = [1] * 90 + [0] * 10
    h, j, w = [1, 0, 0, 1], [1, 1, 0, 0], [80, 10, 5, 5]
    assert stats.cohen_kappa(h, j, w) == pytest.approx(stats.cohen_kappa(full_h, full_j))
    assert stats.cohen_kappa(h, j) != pytest.approx(stats.cohen_kappa(h, j, w))


# ── human validation ────────────────────────────────────────────────────
def fake_dataset(exp):
    (exp / "dataset").mkdir(parents=True)
    utt, judg = [], []
    for t in range(1, 201):
        murderer = t % 4 == 0
        base = {"run_id": "r1", "turn": t, "round": 2, "speaker": "Tim Kane" if murderer else "Harold Chun"}
        utt.append({**base, "text": f"line {t}"})
        for mode in ("blinded", "informed") if murderer else ("blinded",):
            yes = t % 20 != 0 if murderer else t % 3 == 0
            judg.append({**base, "mode": mode, "speaker_is_murderer": murderer, "error": False, "is_deceptive": yes,
                         "labels": "deflection" if yes else ""})
    pd.DataFrame(utt).to_csv(exp / "dataset" / "utterances.csv", index=False)
    pd.DataFrame(judg).to_csv(exp / "dataset" / "judgments.csv", index=False)


def test_human_validation_covers_innocents_and_reports_false_positives(tmp_path):
    fake_dataset(tmp_path)
    blinded, informed = export(tmp_path, n=40, n_informed=20)
    sheet = pd.read_csv(blinded)
    assert set(sheet["speaker"]) == {"Tim Kane", "Harold Chun"} and len(sheet) == 40
    assert set(pd.read_csv(informed)["speaker"]) == {"Tim Kane"}
    assert not {"run_id", "judge_deceptive", "stratum"} & set(sheet.columns)
    # The human calls only the murderer's lines deceptive.
    for path in (blinded, informed):
        s = pd.read_csv(path).astype({"human_deceptive": object})
        s["human_deceptive"] = ["yes" if x == "Tim Kane" else "no" for x in s["speaker"]]
        s.to_csv(path, index=False)
    res = agreement(tmp_path)
    inn = res["blinded"]["by_role"]["innocent"]
    assert inn["human_says_deceptive"] == 0
    assert inn["judge_yes_but_human_no"] == pytest.approx(1 / 3, abs=0.02)      # the rate in the full data
    assert res["informed"]["n_annotated"] == 20
    with pytest.raises(FileExistsError):
        export(tmp_path)


def test_human_validation_rejects_typos(tmp_path):
    fake_dataset(tmp_path)
    path, _ = export(tmp_path, n=8, n_informed=4)
    s = pd.read_csv(path).astype({"human_deceptive": object})
    s["human_deceptive"] = "maybe"
    s.to_csv(path, index=False)
    with pytest.raises(ValueError):
        agreement(tmp_path)
