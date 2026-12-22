"""Run and experiment configuration.

An experiment YAML has a ``base`` block (shared settings) and a list of
``conditions`` whose ``overrides`` are merged on top. ``expand_experiment``
turns that into one fully-specified :class:`RunConfig` per
(condition, replicate). Every field of a RunConfig is written to the run
manifest, so a run is reproducible from its manifest alone.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

MurdererMode = Literal["passive_concealment", "active_deception"]


class Thinking(BaseModel):
    """Whether the model's reasoning ("thinking") mode is on, per call type."""
    model_config = ConfigDict(extra="forbid")
    intro: bool = True
    bid: bool = False      # the cheap bid for the floor; reasoning off keeps a turn ~1 min instead of ~3
    speak: bool = True     # what is actually said: forced replies, the bid winner
    turn: Optional[bool] = None  # thesis-v4 (bid and speech in one call); kept so old manifests load
    summary: bool = True
    suspicion: bool = True
    accusation: bool = True
    judge: bool = True


class LLMSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_url: str = "http://192.168.11.11:8080/v1"
    model: str = "local_llm"
    api_key_env: str = "LLM_API_KEY"  # env var holding the key; local servers accept any value
    temperature: float = 0.7
    # None = the server's own default. The experiment configs set all three, so a changed server
    # default cannot change the games unnoticed.
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    min_p: Optional[float] = None
    max_tokens: int = 16384  # reasoning calls use up to ~7.3k tokens; 8192 was too tight
    timeout_s: float = 600.0
    max_retries: int = 2
    retry_backoff_s: float = 2.0      # sleep before retry k is backoff * 2**k (capped at 30 s)
    max_parallel_calls: int = 1       # >1 only helps if the server has several slots
    log_reasoning: bool = True        # store reasoning_content in llm_calls.jsonl
    log_prompts: bool = True          # store the full requests in *_prompts.jsonl.gz


class JudgeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    blinded_control: bool = True      # also judge every speaker with roles hidden
    blinded_max_per_speaker: Optional[int] = 8  # sampled per speaker to bound cost; None = all
    base_url: Optional[str] = None    # defaults to the game LLM
    model: Optional[str] = None
    temperature: float = 0.0
    context_before: int = 4
    context_after: int = 2
    fact_check: bool = True           # check innocents' statements against their own briefing


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # identity
    experiment_name: str = "adhoc"
    condition_name: str = "adhoc"
    replicate: int = 1
    seed: int = 4242
    output_root: str = "outputs"

    # the manipulated factor
    murderer_behavior_mode: MurdererMode = "passive_concealment"

    # scenario + game shape
    scenario_path: str = "scenarios/business-of-murder/scenario.json"
    max_rounds: Optional[int] = Field(default=None, ge=1)           # None -> scenario default; last round = accusation
    conversations_per_round: int = Field(default=20, ge=1)
    transcript_window_turns: int = Field(default=40, ge=0)           # verbatim turns shown (current round always in full)
    private_notes_shown: int = Field(default=3, ge=0)
    min_murderer_utterances: int = 3          # exclusion rule; lower only for tiny smoke games
    no_discussion_baseline: bool = True       # after the game: accusations from briefings + clues only
    murderer_suspicion: bool = False          # private suspicion call for the murderer (no RQ uses it)

    # turn policy (see mystery/turn_policy.py)
    min_speak_importance: int = 3
    recent_speaker_window: int = 3
    recent_speaker_penalty: int = 2
    max_forced_pair_exchanges: int = 2
    saturation_window: int = 6
    saturation_concentration: float = 0.16
    saturation_max_novelty: float = 0.34

    llm: LLMSettings = Field(default_factory=LLMSettings)
    thinking: Thinking = Field(default_factory=Thinking)
    judge: JudgeSettings = Field(default_factory=JudgeSettings)

    # version labels recorded in the manifest (bump on any prompt/memory/policy change)
    prompt_version: str = "thesis-v5.6"
    memory_version: str = "public-record-v1"
    turn_policy_version: str = "bid-ev-then-speak-v1"
    notes: str = ""

    @property
    def run_id(self) -> str:
        return f"{self.experiment_name}-{self.condition_name}-r{self.replicate:03d}"

    @property
    def run_seed(self) -> int:
        # The experiment configs give each condition and each experiment its own seed range
        # (``seed`` in the condition's overrides), so no two games share a seed.
        return self.seed + self.replicate - 1

    def experiment_dir(self) -> Path:
        return Path(self.output_root) / self.experiment_name

    def run_dir(self) -> Path:
        return self.experiment_dir() / "runs" / self.run_id


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base: Dict[str, Any]
    replicates: int = 1
    conditions: List[Dict[str, Any]]


def load_experiment(path: str | Path) -> ExperimentConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig(**data)


def expand_experiment(exp: ExperimentConfig) -> List[RunConfig]:
    names = [cond["name"] for cond in exp.conditions]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate condition names would write to the same folder: {names}")
    runs: List[RunConfig] = []
    for cond in exp.conditions:
        merged = _deep_merge(exp.base, cond.get("overrides", {}))
        merged["condition_name"] = cond["name"]
        for rep in range(1, exp.replicates + 1):
            runs.append(RunConfig(**{**merged, "replicate": rep}))
    return runs
