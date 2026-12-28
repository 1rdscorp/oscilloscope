# SPDX-License-Identifier: GPL-3.0-or-later
"""The self-test itself: does it pass, does it notice failures, and does it always end?"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from scopestudio import selftest
from scopestudio.selftest import CheckFailed, SelfTest
from timing import budget

SOURCE = Path(__file__).parents[1] / "src"


def test_headless_part_passes(tmp_path, capsys):
    path = tmp_path / "sub" / "report.json"
    home = os.environ["SCOPESTUDIO_HOME"]
    assert selftest.run(path, window=False) == 0, capsys.readouterr().out
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["passed"] and not report["failures"] and report["seconds"] < budget(60)
    names = [check["name"] for check in report["checks"]]
    assert {"USB library", "Firmware files", "Export and import", "SCPI server", "PDF report"} <= set(names)
    assert sum(name.startswith("Decoder: ") for name in names) >= 20
    assert all(v != "missing" for k, v in report["libraries"].items() if k != "sounddevice")
    assert os.environ["SCOPESTUDIO_HOME"] == home  # the files of the user are used again


def test_window_part(tmp_path, qapp, monkeypatch):
    """Which panels exist depends on the state of the program; here only the test of them is tested."""
    monkeypatch.setattr(selftest, "headless_checks", lambda: [("Nothing", lambda: "ok")])
    path = tmp_path / "report.json"
    result = selftest.run(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    checks = {check["name"]: check for check in report["checks"]}
    assert checks["Window: main window"]["ok"], checks["Window: main window"]["error"]
    assert any(name.startswith("Window: panel ") for name in checks)
    assert any(name.startswith("Window: dialog ") for name in checks)
    assert (tmp_path / "report.png").stat().st_size > 10_000
    failures = {name: check["error"] for name, check in checks.items() if not check["ok"]}
    assert result == (1 if failures else 0)
    assert not failures


def failing():
    raise CheckFailed("not as it should be")


def crashing():
    raise ZeroDivisionError("oops")


def test_failures_are_reported(tmp_path, monkeypatch, capsys):
    checks = [("Good", lambda: "fine"), ("Bad", failing), ("Ugly", crashing)]
    monkeypatch.setattr(selftest, "headless_checks", lambda: checks)
    path = tmp_path / "report.json"
    assert selftest.run(path, window=False) == 1
    report = json.loads(path.read_text(encoding="utf-8"))
    assert not report["passed"] and sorted(report["failures"]) == ["Bad", "Ugly"]
    errors = {check["name"]: check["error"] for check in report["checks"]}
    assert errors["Good"] == "" and errors["Bad"] == "not as it should be"
    assert "crashing" in errors["Ugly"] and "FAIL" in capsys.readouterr().out


def test_a_hanging_check_does_not_stop_the_others(tmp_path, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(selftest, "CHECK_LIMIT", 0.3)
    monkeypatch.setattr(selftest, "headless_checks", lambda: [("Stuck", release.wait), ("Good", lambda: "")])
    test = SelfTest(None, window=False)
    begin = time.monotonic()
    assert test.run() == 1 and time.monotonic() - begin < 5
    release.set()
    outcomes = {outcome.name: outcome for outcome in test.outcomes}
    assert (
        outcomes["Good"].ok
        and "no end within" in outcomes["Stuck"].error
        and "wait" in outcomes["Stuck"].error
    )


def test_the_watchdog_ends_a_blocked_window(tmp_path):
    """A message box that nobody answers must not block the CI job."""
    path = tmp_path / "report.json"
    code = f"""
import sys, time
sys.path.insert(0, {str(SOURCE)!r})
from scopestudio import selftest
selftest.TIME_LIMIT = 1.0
selftest.headless_checks = lambda: [("Good", lambda: "")]
selftest.WindowTest.checks = lambda self: iter([("Blocked", lambda: time.sleep(60))])
selftest.run({str(path)!r})
"""
    result = subprocess.run([sys.executable, "-c", code], timeout=30, capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    report = json.loads(path.read_text(encoding="utf-8"))
    assert (
        report["failures"] == ["Blocked"] and "sleep" in report["checks"][-1]["error"]
    ) or "Thread" in str(report)


def test_an_unwritable_report_is_a_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(selftest, "headless_checks", lambda: [("Good", lambda: "")])
    (tmp_path / "file").write_text("")
    assert selftest.run(tmp_path / "file" / "report.json", window=False) == 1


@pytest.mark.parametrize("name", ["Modules", "USB library"])
def test_single_checks_describe_what_they_found(name):
    check = dict(selftest.headless_checks())[name]
    assert check()
