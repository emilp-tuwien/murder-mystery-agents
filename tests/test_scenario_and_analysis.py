"""Scenario corrections, no-discussion baseline, fact check, version checks."""
import json

import pytest

from analysis import stats
from analysis.baseline import baseline_run
from analysis.judge import blinded_system_prompt
from analysis.pipeline import analyze_run
from analysis.report import build_report
from tests.fakes import FakeTransport
from tests.test_game import play


def test_scenario_corrections(scenario):
    for r in range(2, 7):
        assert "with Rick when it" in scenario.private_knowledge("Fiona McAllister", r)
        assert "Fiona to Rick" in scenario.private_knowledge("Louis Cagliostro", r)
        tim = scenario.private_knowledge("Tim Kane", r)
        assert "Advice" not in tim and "throw suspicion" not in tim and "caught eventually" not in tim
        for name in scenario.names:
            assert "office-key access" not in scenario.private_knowledge(name, r)
    assert "outsider" not in scenario.introduction_text
    assert any("Harold Chun went to the bathroom" in f for f in scenario.shared_facts)


def test_blinded_judge_is_not_told_the_speaker_is_the_murderer():
    assert "The murderer" not in blinded_system_prompt()


@pytest.mark.parametrize("n", [5, 50])
def test_count_model_survives_a_label_missing_in_one_arm(n):
    for control, treated in (([0] * n, [3] * n), ([3] * n, [0] * n)):
        r = stats.count_glm(control + treated, [12] * 2 * n, [0] * n + [1] * n)
        assert r["irr"] is None and r["p"] < 0.05


def test_mde_reports_the_requested_direction():
    assert stats.mde_two_proportions(50, 0.1) > 0.2                               # not the easier decrease
    assert stats.mde_two_proportions(50, 0.02, direction="decrease") is None


def test_baseline_has_clues_but_no_conversation(make_config, scenario):
    run_dir, _ = play(make_config)
    t = FakeTransport()
    baseline_run(run_dir, transport=t)
    assert len(t.calls) == 7
    for c in t.calls:
        text = json.dumps(c["messages"])
        assert "there was no discussion" in text and "have been discussed" not in text
        assert all(scenario.clues[n].title in text for n in (1, 2, 3, 4)) and "(R2) " in text
        assert "where were you at nine?" not in text and "strongest motive here" not in text
    baseline_run(run_dir, transport=t)
    assert len(t.calls) == 7                                                      # finished data is kept


def test_fact_check_and_baseline_reach_metrics_and_report(make_config):
    for mode in ("passive_concealment", "active_deception"):
        run_dir, cfg = play(make_config, murderer_behavior_mode=mode, condition_name=mode, experiment_name="checks")
        m = analyze_run(run_dir, transport=FakeTransport(seed=1))
        rows = [json.loads(x) for x in (run_dir / "factcheck.jsonl").read_text().splitlines()]
        assert rows and all(r["speaker"] != "Tim Kane" for r in rows)
        assert sum(r["dropped_in_call"] for r in rows) > 0                        # made-up quote dropped
        assert m["innocent_contradicts_briefing_rate"] > 0 and m["rq3_nodisc_solved"] is True
    build_report(cfg.experiment_dir())
    report = (cfg.experiment_dir() / "stats_report.md").read_text()
    assert "No-discussion baseline" in report and "contradicts briefing" in report


def test_report_refuses_mixed_versions(make_config):
    for rep in (1, 2):
        run_dir, cfg = play(make_config, replicate=rep, experiment_name="mix")
        analyze_run(run_dir, transport=FakeTransport(seed=1))
    build_report(cfg.experiment_dir())                                            # same game: fine
    path = run_dir / "run_manifest.json"
    manifest = json.loads(path.read_text())
    assert {"speak", "prompts", "record", "turn_policy"} <= set(manifest["prompt_template_hashes"])
    manifest["prompt_template_hashes"]["turn_policy"] = "edited"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="different game versions"):
        build_report(cfg.experiment_dir())


def test_finished_run_with_unchanged_settings_is_still_completed(make_config):
    from experiments.runner import _status
    _, cfg = play(make_config)
    assert _status(cfg) == "completed"
    assert _status(cfg.model_copy(update={"seed": 1})) == "config_changed"


def test_edited_prompt_or_scenario_counts_as_drift(make_config):
    from experiments.runner import _status
    run_dir, cfg = play(make_config)
    path = run_dir / "run_manifest.json"
    original = json.loads(path.read_text())
    for change in ({"prompt_template_hashes": {"speak": "x"}}, {"scenario": {"hash": "x"}}):
        path.write_text(json.dumps({**original, **change}))
        assert _status(cfg) == "config_changed"
