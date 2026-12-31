import sys
from datetime import datetime, timedelta

import pytest

from experiments import runner, window


def at(month, day, hour, minute=0):
    return datetime(2026 if month == 12 else 2027, month, day, hour, minute, tzinfo=window.TZ)


@pytest.mark.parametrize("now, is_open, may_start", [
    (at(12, 31, 12), True, True),
    (at(1, 6, 12), True, True),        # Wednesday, still unrestricted
    (at(1, 7, 2, 30), True, True),     # Thursday, first restricted day
    (at(1, 7, 2, 31), True, False),
    (at(1, 7, 5, 54), True, False),
    (at(1, 7, 6), False, False),
    (at(1, 7, 19, 59), False, False),
    (at(1, 7, 20), True, True),
    (at(1, 8, 12), False, False),      # Friday
    (at(1, 8, 20), True, True),
    (at(1, 9, 12), True, True),        # Saturday
    (at(1, 10, 23), True, True),       # Sunday
    (at(1, 11, 3), True, False),       # Monday
    (at(1, 11, 6), False, False),
])
def test_window(now, is_open, may_start):
    assert window.is_open(now) is is_open
    assert window.may_start_game(now) is may_start


def test_next_close_and_open():
    assert window.next_close(at(12, 31, 16)) == at(1, 7, 5, 55)
    assert window.next_close(at(1, 7, 20)) == at(1, 8, 5, 55)
    assert window.next_close(at(1, 8, 20)) == at(1, 11, 5, 55)
    assert window.next_open(at(1, 7, 3)) == at(1, 7, 20)
    assert window.next_open(at(1, 11, 3)) == at(1, 11, 20)


def test_runner_is_interrupted_at_closing_time():
    child = [sys.executable, "-c", "import time; time.sleep(60)"]
    assert window._run_until(child, window.now_local() + timedelta(seconds=1)) is None
    assert window._run_until([sys.executable, "-c", "raise SystemExit(3)"], window.now_local() + timedelta(minutes=1)) == 3


def test_runner_starts_no_game_when_closed(make_config, monkeypatch):
    monkeypatch.setattr(runner, "load_experiment", lambda path: None)
    monkeypatch.setattr(runner, "expand_experiment", lambda exp: [make_config()])
    monkeypatch.setattr(runner, "may_start_game", lambda now: False)
    monkeypatch.setattr(runner, "_safe_run_one", lambda *a, **k: pytest.fail("a game was started"))
    assert runner.main(["--config", "x", "--respect-window"]) == window.CLOSED_EXIT
