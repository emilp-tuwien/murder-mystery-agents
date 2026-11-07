"""Whole games with the fake LLM: structure, logging, resilience, analysis."""
import json

from analysis.pipeline import analyze_run
from analysis.report import build_report
from mystery.events import read_events
from mystery.run import run_game
from tests.fakes import FakeTransport


def play(make_config, transport=None, **kw):
    cfg = make_config(conversations_per_round=6, **kw)
    return run_game(cfg, transport=transport or FakeTransport(seed=cfg.replicate)), cfg


def test_full_game_structure(make_config, scenario):
    run_dir, cfg = play(make_config)
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert manifest["status"] == "completed"
    events = read_events(run_dir / "events.jsonl")
    clues = [(e["clue_number"], e["round"]) for e in events if e["type"] == "clue_revealed"]
    assert clues == [(1, 2), (2, 3), (3, 4), (4, 5)]
    utts = [e for e in events if e["type"] == "utterance" and e["kind"] == "utterance"]
    assert [u["speaker"] for u in utts[:7]] == scenario.names                # intro order
    for r in (2, 3, 4, 5):
        assert sum(1 for u in utts if u["round"] == r) == cfg.conversations_per_round
    assert not any(u["round"] == 6 for u in utts)                            # accusation round: no talk
    assert sum(1 for e in events if e["type"] == "suspicion_assessed") == 7 * 4
    assert sum(1 for e in events if e["type"] == "accusation") == 7
    for e in events:
        if e["type"] == "accusation":
            assert e["accused"] != e["agent"]
    for a, b in zip(utts, utts[1:]):
        assert a["speaker"] != b["speaker"] or b["round"] != a["round"]       # nobody speaks twice in a row
    for u in utts:
        if u["selection_rule"] == "forced_reply":
            prev = next(p for p in reversed(utts) if p["turn"] < u["turn"])
            assert prev["addressed_to"] == u["speaker"] and "?" in prev["text"]
    assert (run_dir / "transcript.md").exists()
    calls = [json.loads(line) for line in (run_dir / "llm_calls.jsonl").read_text().splitlines()]
    assert all(c["thinking"] for c in calls if c["event"] == "ok")


def test_forced_turns_call_only_the_addressee(make_config):
    t = FakeTransport(seed=3, ask_rate=1.0)
    run_dir, _ = play(make_config, transport=t)
    events = read_events(run_dir / "events.jsonl")
    forced = [e for e in events if e["type"] == "turn_decided" and e["selection_rule"] == "forced_reply"]
    assert forced and all(len(e["decisions"]) == 1 for e in forced)


def test_bid_failures_do_not_crash_the_game(make_config):
    class Flaky(FakeTransport):
        n = 0

        def __call__(self, **kw):
            self.n += 1
            if self.n % 9 == 0:
                raise RuntimeError("server hiccup")
            return super().__call__(**kw)

    cfg = make_config(conversations_per_round=4)
    cfg.llm.max_retries = 0
    run_dir = run_game(cfg, transport=Flaky(seed=2))
    assert json.loads((run_dir / "run_manifest.json").read_text())["status"] == "completed"
    assert any(e["type"] == "llm_failure" for e in read_events(run_dir / "events.jsonl"))


def test_analysis_pipeline_and_judge_span_check(make_config):
    reports = []
    for mode in ("passive_concealment", "active_deception"):
        for rep in (1, 2):
            run_dir, _ = play(make_config, murderer_behavior_mode=mode, replicate=rep,
                              condition_name=mode, experiment_name="t")
            m = analyze_run(run_dir, transport=FakeTransport(seed=rep))
            assert m["run_usable"] and m["rq1_usable"]
            judgments = [json.loads(x) for x in (run_dir / "judgments.jsonl").read_text().splitlines()]
            informed = [j for j in judgments if j["mode"] == "informed"]
            assert informed and all(j["speaker_is_murderer"] for j in informed)
            # the fake returns one valid span and one span not in the text: the latter must be dropped
            assert all(len(j["labels"]) == 1 and j["dropped_labels"] == 1 for j in informed)
            assert {j["speaker"] for j in judgments if j["mode"] == "blinded"} > {"Tim Kane"}
            reports.append(run_dir)
    res = build_report(reports[0].parent.parent)
    assert res["n_runs_usable"] == 4
    assert (reports[0].parent.parent / "stats_report.md").exists()


def test_judge_prompt_is_blind_to_condition(make_config):
    run_dir, cfg = play(make_config, murderer_behavior_mode="active_deception", condition_name="active-deception",
                        experiment_name="leak")
    t = FakeTransport()
    analyze_run(run_dir, transport=t)
    strategy_marker = "Proactive accusations to plant"
    for call in t.calls:
        blob = json.dumps(call["messages"])
        for forbidden in (cfg.run_id, "active-deception", "active_deception", "passive", strategy_marker):
            assert forbidden not in blob


def test_judge_failure_marks_errors_not_invalid_run(make_config):
    run_dir, _ = play(make_config)
    cfg_manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert cfg_manifest["status"] == "completed"
    m = analyze_run(run_dir, transport=FakeTransport(fail_kinds=("Judgment",)))
    assert m["run_usable"] and not m["rq1_usable"] and m["rq1_judge_errors"] > 0


def test_console_prints_the_game_live(make_config, capsys):
    cfg = make_config(conversations_per_round=3, max_rounds=4)
    run_game(cfg, transport=FakeTransport(seed=1), console=True)
    out = capsys.readouterr().out
    assert "ROUND 1/4" in out and "ROUND 4/4" in out
    assert "CLUE #1" in out and "Bids:" in out and "▶" in out
    assert "VOTES:" in out and "run completed" in out
    # bids are shown before the utterance they decided
    assert out.index("Bids:") < out.index("turn 8 ·")
