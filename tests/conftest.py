import pytest

from mystery.config import RunConfig
from mystery.scenario import Scenario

SCENARIO = "scenarios/business-of-murder/scenario.json"


@pytest.fixture(scope="session")
def scenario():
    return Scenario(SCENARIO)


@pytest.fixture
def make_config(tmp_path):
    def make(**kw):
        cfg = RunConfig(output_root=str(tmp_path), **kw)
        cfg.llm.retry_backoff_s = 0.0
        return cfg
    return make
