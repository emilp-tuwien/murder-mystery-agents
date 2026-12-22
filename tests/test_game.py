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
    assessed = [e["agent"] for e in events if e["type"] == "suspicion_assessed"]
    assert len(assessed) == 6 * 4 and scenario.murderer not in assessed   # murderer skipped by default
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
    ok = [c for c in calls if c["event"] == "ok"]
    assert all(c["thinking"] for c in ok if c["kind"] != "bid")       # everything said is reasoned
    assert not any(c["thinking"] for c in ok if c["kind"] == "bid")   # bids are cheap
    speaks = [c for c in ok if c["kind"] == "speak"]
    assert len(speaks) == sum(1 for u in utts if u["round"] >= 2)      # exactly one speaking call per turn


def test_forced_turns_call_only_the_addressee(make_config):
    t = FakeTransport(seed=3, ask_rate=1.0)
    run_dir, _ = play(make_config, transport=t)
    events = read_events(run_dir / "events.jsonl")
    forced = [e for e in events if e["type"] == "turn_decided" and e["selection_rule"] == "forced_reply"]
    assert forced and all(e["decisions"] == [] for e in forced)       # no bidding round at all


def test_bid_winner_gets_its_intent(make_config):
    t = FakeTransport(seed=4, ask_rate=0.0)
    run_dir, _ = play(make_config, transport=t)
    events = read_events(run_dir / "events.jsonl")
    won = [(e, d) for e in events if e["type"] == "turn_decided" and e["selection_rule"] != "forced_reply"
           for d in e["decisions"] if d["agent"] == e["speaker"] and d["intent"]]
    assert won
    intent = won[0][1]["intent"]
    speak_prompts = [c["messages"][-1]["content"] for c in t.calls
                     if (c.get("response_format") or {}).get("json_schema", {}).get("name") == "Speech"]
    assert intent and any(f'you planned to: "{intent}"' in p for p in speak_prompts)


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
        if call["response_format"]["json_schema"]["name"] == "Accusation":
            continue                                                  # the no-discussion vote: players, not judges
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
    assert "NEW CLUE DISCOVERED!" in out and "CLUE #1" in out
    assert "Agent Thoughts" in out and "Game Master selects:" in out
    assert "SUSPICION MATRIX - Round 2" in out
    assert "VOTE TALLY" in out and "FINAL VERDICT" in out and "run completed" in out
    # within a turn: header, then the bids, then the utterance they decided
    t8 = out.index("TURN 8 ")
    assert t8 < out.index("Agent Thoughts", t8) < out.index("╭", t8)


def test_truncated_reply_is_retried_with_a_new_seed(make_config):
    from types import SimpleNamespace

    from mystery.llm import LLMClient

    seeds = []

    def transport(**kw):
        seeds.append(kw["seed"])
        reason = "length" if len(seeds) == 1 else "stop"
        msg = SimpleNamespace(content="hi", reasoning_content="", model_extra={})
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=reason)],
                               usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))

    cfg = make_config()
    llm = LLMClient(cfg.llm, seed=1, transport=transport)
    assert llm.text([{"role": "user", "content": "x"}], kind="t", agent="a", thinking=True).content == "hi"
    assert len(seeds) == 2 and seeds[0] != seeds[1]


def test_failed_rerun_leaves_no_stale_metrics(make_config):
    from analysis.report import collect

    run_dir, cfg = play(make_config, experiment_name="stale")
    analyze_run(run_dir, transport=FakeTransport(seed=1))
    assert (run_dir / "run_metrics.json").exists()
    every_call_fails = FakeTransport(seed=1, fail_kinds=("text", "Bid", "Speech", "RoundSummary"))
    cfg.llm.max_retries = 0
    run_game(cfg, transport=every_call_fails)                         # re-run that fails
    assert json.loads((run_dir / "run_manifest.json").read_text())["status"] == "failed"
    assert not (run_dir / "run_metrics.json").exists()
    assert collect(cfg.experiment_dir())["runs"].empty


def test_fallback_lines_are_not_judged_and_aliases_count_as_mentions(make_config):
    from analysis.judge import _speaker_utterances
    from analysis.tables import build_tables

    run_dir, _ = play(make_config)
    events = read_events(run_dir / "events.jsonl")
    last = max(e["turn"] for e in events if e["type"] == "utterance")
    extra = [
        {"type": "utterance", "kind": "utterance", "turn": last + 1, "round": 3, "speaker": "Tim Kane",
         "text": "I don't have anything new to add right now.", "fallback": True},
        {"type": "utterance", "kind": "utterance", "turn": last + 2, "round": 3, "speaker": "Fiona McAllister",
         "text": "The professor was upstairs the whole time.", "fallback": False},
    ]
    assert not any(e.get("fallback") for e in _speaker_utterances(events + extra))
    with open(run_dir / "events.jsonl", "a") as fh:
        for e in extra:
            fh.write(json.dumps({"run_id": "x", **e}) + "\n")
    inter = build_tables(run_dir)["interactions"]
    row = inter[(inter["turn"] == last + 2) & (inter["target"] == "Harold Chun")]
    assert len(row) == 1 and bool(row["mentioned"].iloc[0])


def test_sequential_runner_survives_a_crashing_run(make_config, monkeypatch):
    import experiments.runner as runner

    def boom(*a, **k):
        raise RuntimeError("judge exploded")

    monkeypatch.setattr(runner, "_run_one", boom)
    assert runner._safe_run_one(make_config(), True, False).startswith("crashed")


def test_quiet_murderer_is_not_excluded(make_config):
    run_dir, _ = play(make_config, min_murderer_utterances=999)
    m = analyze_run(run_dir, transport=FakeTransport(seed=1))
    assert m["run_usable"] and not m["murderer_spoke_enough"]


def test_murderer_suspicion_can_be_restored(make_config, scenario):
    run_dir, _ = play(make_config, murderer_suspicion=True)
    events = read_events(run_dir / "events.jsonl")
    assert sum(1 for e in events if e["type"] == "suspicion_assessed") == 7 * 4


def test_bids_are_expected_values_and_rarely_tied(make_config):
    transport = FakeTransport(seed=3)
    run_dir, _ = play(make_config, transport=transport)
    bid_calls = [c for c in transport.calls if (c.get("extra_body") or {}).get("grammar")]
    assert bid_calls
    for c in bid_calls:
        assert c["messages"][-1] == {"role": "assistant", "content": '{"importance": '}
        assert c["logprobs"] is True and "response_format" not in c
        assert c["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    events = read_events(run_dir / "events.jsonl")
    decided = [e for e in events if e["type"] == "turn_decided" and e["decisions"]]
    assert decided
    for e in decided:
        for d in e["decisions"]:
            if not d["failed"]:
                assert 0.0 <= d["expected"] <= 9.0 and len(d["digit_probs"]) == 10
                assert abs(sum(d["digit_probs"]) - 1.0) < 1e-2
    assert not any("tiebreak" in e["selection_rule"] for e in decided)
