"""Run an experiment only while the shared LLM server may be used.

    venv/bin/python -m experiments.window --config configs/final.yaml --backup-dir ~/murder-mystery-backup

Until 7 January 2027, 06:00 (Vienna time) the games run around the clock. From then on they run on working
days only from 20:00 to 06:00, and all day on Saturday and Sunday (so from Friday 20:00 to Monday 06:00).
No game starts less than 3 h 25 min before closing, so that it can finish; whatever still runs at 05:55 is
interrupted. An interrupted game is played again from the start with the same seed (see runner.py).
All arguments are passed on to ``experiments.runner``. Scheduling only: nothing here changes a game.
"""
from __future__ import annotations

import signal
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from datetime import time as clock
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Europe/Vienna")
RESTRICTED_FROM = date(2027, 1, 7)
CLOSES, OPENS = clock(5, 55), clock(20, 0)   # working days; 5 minutes of reserve before 06:00
GAME_TIME = timedelta(hours=3, minutes=25)   # longest pilot game with its analysis: just under 3 h
CLOSED_EXIT = 3                              # the runner's exit code for "no more games may start now"


def now_local() -> datetime:
    return datetime.now(TZ)


def _restricted(day: date) -> bool:
    return day >= RESTRICTED_FROM and day.weekday() < 5  # Monday to Friday


def is_open(now: datetime) -> bool:
    return not _restricted(now.date()) or not CLOSES <= now.time() < OPENS


def may_start_game(now: datetime) -> bool:
    return is_open(now) and now + GAME_TIME <= next_close(now)


def next_close(now: datetime) -> datetime:
    day = now.date()
    while not _restricted(day) or now >= datetime.combine(day, CLOSES, TZ):
        day += timedelta(days=1)
    return datetime.combine(day, CLOSES, TZ)


def next_open(now: datetime) -> datetime:
    """The next 20:00 of a working day; only called when no game may start."""
    day = now.date()
    while not _restricted(day) or now >= datetime.combine(day, OPENS, TZ):
        day += timedelta(days=1)
    return datetime.combine(day, OPENS, TZ)


def _say(text: str) -> None:
    print(f"[window {now_local():%d %b %H:%M}] {text}", flush=True)


def _sleep_until(when: datetime) -> None:
    while (left := (when - now_local()).total_seconds()) > 0:
        time.sleep(min(left, 60))


def _run_until(cmd: list[str], close: datetime) -> int | None:
    """Exit code of the runner, or None if it was interrupted because the window closed."""
    # A process started in the background may ignore Ctrl-C; the runner must not inherit that.
    proc = subprocess.Popen(cmd, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    try:
        while proc.poll() is None:
            if now_local() >= close:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                return None
            time.sleep(1)
    except KeyboardInterrupt:  # Ctrl-C reaches the runner too; let it record the interruption
        proc.wait()
        raise
    return proc.returncode


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    cmd = [sys.executable, "-m", "experiments.runner", "--respect-window", *args]
    while True:
        if not may_start_game(now_local()):
            opening = next_open(now_local())
            _say(f"closed; next games from {opening:%d %b %H:%M}")
            _sleep_until(opening)
        close = next_close(now_local())
        _say(f"running; must stop by {close:%d %b %H:%M}")
        code = _run_until(cmd, close)
        if code is None:
            _say("window closed, runner interrupted")
        elif code != CLOSED_EXIT:
            _say(f"runner finished with exit code {code}")
            return code


if __name__ == "__main__":
    raise SystemExit(main())
