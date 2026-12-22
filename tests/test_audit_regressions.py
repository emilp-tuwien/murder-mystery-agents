"""Desired-behavior regressions for defects found in the code audit.

Strict xfails document unfixed defects; remove the marks when fixing them.
"""
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mystery.config import RunConfig, ExperimentConfig, expand_experiment
from mystery.agent import Agent
from mystery.run import run_game
from experiments.runner import _status


@pytest.mark.xfail(strict=True, reason="Zero notes currently uses [-0:] and exposes all notes")
def test_zero_private_notes_hides_notes(scenario):
    agent = Agent(scenario.names[0], scenario, RunConfig(private_notes_shown=0), None)
    agent.notes = ["private old note"]
    assert agent._turn_view("", 1)["notes"] == []


@pytest.mark.xfail(strict=True, reason="RunConfig lacks numeric bounds")
@pytest.mark.parametrize("field,value", [("max_rounds", 0), ("conversations_per_round", -1),
                                          ("private_notes_shown", -1), ("transcript_window_turns", -1)])
def test_invalid_configuration_rejected(field, value):
    with pytest.raises(ValidationError):
        RunConfig(**{field: value})


@pytest.mark.xfail(strict=True, reason="Duplicate conditions produce identical output paths")
def test_duplicate_condition_names_rejected():
    with pytest.raises(ValueError):
        expand_experiment(ExperimentConfig(base={}, conditions=[{"name": "same"}, {"name": "same"}]))


def test_changed_config_not_treated_as_completed(tmp_path):
    original = RunConfig(output_root=str(tmp_path), conversations_per_round=2)
    original.run_dir().mkdir(parents=True)
    (original.run_dir() / "run_manifest.json").write_text(json.dumps(
        {"status": "completed", "config": original.model_dump()}))
    changed = original.model_copy(update={"conversations_per_round": 100})
    assert _status(changed) != "completed"


def test_invalid_rerun_preserves_previous_results(tmp_path):
    cfg = RunConfig(output_root=str(tmp_path), scenario_path=str(tmp_path / "missing.json"))
    cfg.run_dir().mkdir(parents=True)
    artifact = cfg.run_dir() / "events.jsonl"
    artifact.write_text("previous results\n")
    with pytest.raises(FileNotFoundError):
        run_game(cfg, transport=lambda **kw: None)
    assert artifact.read_text() == "previous results\n"


def test_initialization_failure_finalizes_manifest(tmp_path, monkeypatch):
    import mystery.run as run
    cfg = RunConfig(output_root=str(tmp_path), max_rounds=2)
    monkeypatch.setattr(run, "git_state", lambda: {})
    with pytest.raises(ValueError):
        run_game(cfg, transport=lambda **kw: None)
    manifest = json.loads((cfg.run_dir() / "run_manifest.json").read_text())
    assert manifest["status"] == "failed"


def test_unchanged_config_stays_completed_and_judge_changes_do_not_count(tmp_path):
    cfg = RunConfig(output_root=str(tmp_path))
    cfg.run_dir().mkdir(parents=True)
    old = cfg.model_dump()
    del old["murderer_suspicion"]  # a field added after the run
    old["judge"]["context_before"] = 9
    (cfg.run_dir() / "run_manifest.json").write_text(json.dumps({"status": "completed", "config": old}))
    assert _status(cfg) == "completed"


def test_batch_refuses_to_overwrite_runs_with_other_settings(tmp_path):
    import yaml
    from experiments.runner import main
    base = {"output_root": str(tmp_path), "experiment_name": "e", "conversations_per_round": 5}
    old = RunConfig(**{**base, "condition_name": "c", "conversations_per_round": 2})
    old.run_dir().mkdir(parents=True)
    manifest = old.run_dir() / "run_manifest.json"
    manifest.write_text(json.dumps({"status": "completed", "config": old.model_dump()}))
    before = manifest.read_text()
    path = tmp_path / "e.yaml"
    path.write_text(yaml.safe_dump({"base": base, "conditions": [{"name": "c"}]}))
    assert main(["--config", str(path)]) == 2
    assert manifest.read_text() == before


def test_speech_cut_off_mid_sentence_is_asked_again(scenario):
    names = scenario.names
    speech = {"private_note": "n", "move": "challenge", "addressed_to": names[1], "suspects_raised": []}
    answers = [json.dumps({**speech, "utterance": u}) for u in ("You say the door was unlocked. But ", "Was it locked?")]

    def transport(**kw):
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(
            message=SimpleNamespace(content=answers.pop(0), reasoning_content="", model_extra={}),
            finish_reason="stop", logprobs=None)])

    from mystery.llm import LLMClient
    from mystery.schemas import speech_schema
    cfg = RunConfig()
    out, _ = LLMClient(cfg.llm, seed=1, transport=transport).structured(
        [{"role": "user", "content": "x"}], speech_schema(names[1:]), kind="speak", agent=names[0], thinking=False)
    assert out.utterance == "Was it locked?" and not answers
