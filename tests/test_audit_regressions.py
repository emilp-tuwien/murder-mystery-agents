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


@pytest.mark.xfail(strict=True, reason="Resume checks status but ignores config drift")
def test_changed_config_not_treated_as_completed(tmp_path):
    original = RunConfig(output_root=str(tmp_path), conversations_per_round=2)
    original.run_dir().mkdir(parents=True)
    (original.run_dir() / "run_manifest.json").write_text(json.dumps(
        {"status": "completed", "config": original.model_dump()}))
    changed = original.model_copy(update={"conversations_per_round": 100})
    assert _status(changed) != "completed"


@pytest.mark.xfail(strict=True, reason="Cleanup deletes previous artifacts before validating scenario")
def test_invalid_rerun_preserves_previous_results(tmp_path):
    cfg = RunConfig(output_root=str(tmp_path), scenario_path=str(tmp_path / "missing.json"))
    cfg.run_dir().mkdir(parents=True)
    artifact = cfg.run_dir() / "events.jsonl"
    artifact.write_text("previous results\n")
    with pytest.raises(FileNotFoundError):
        run_game(cfg, transport=lambda **kw: None)
    assert artifact.read_text() == "previous results\n"


@pytest.mark.xfail(strict=True, reason="Game construction is outside the failure-finalization block")
def test_initialization_failure_finalizes_manifest(tmp_path, monkeypatch):
    import mystery.run as run
    cfg = RunConfig(output_root=str(tmp_path), max_rounds=2)
    monkeypatch.setattr(run, "git_state", lambda: {})
    with pytest.raises(ValueError):
        run_game(cfg, transport=lambda **kw: None)
    manifest = json.loads((cfg.run_dir() / "run_manifest.json").read_text())
    assert manifest["status"] == "failed"
