# SPDX-License-Identifier: GPL-3.0-or-later
"""Fixtures for GUI tests.  ``state`` is an AppState on a demo device that runs by itself."""

import pytest
from PySide6.QtCore import QEvent, QSettings
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from scopestudio.device.demo import DemoDevice
from scopestudio.instrument import Instrument
from scopestudio.ui import theme
from scopestudio.ui.state import AppState
from timing import PATIENCE


@pytest.fixture(autouse=True)
def _patient_waiting(monkeypatch):
    """Waits end as soon as their condition holds, so longer limits cost nothing."""
    for name in ("waitUntil", "waitSignal", "waitSignals"):
        original = getattr(QtBot, name)

        def patient(self, *args, timeout=5000, _original=original, **kwargs):
            return _original(self, *args, timeout=int(timeout * PATIENCE), **kwargs)

        monkeypatch.setattr(QtBot, name, patient)


@pytest.fixture(autouse=True)
def _delete_closed_windows():
    """Without an event loop, windows closed by a test live on and are restyled by every later test."""
    yield
    if QApplication.instance() is not None:
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def state(qapp, tmp_path):
    theme.apply(qapp, "dark")
    instrument = Instrument()
    device = DemoDevice()
    device.set_signal("CH1", "sine", frequency=1000.0, amplitude=4.0)
    device.set_signal("CH2", "square", frequency=1000.0, amplitude=2.0)
    instrument.connect(device)
    app_state = AppState(instrument, QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat))
    yield app_state
    app_state.close()
    instrument.close()


@pytest.fixture
def scenario(state, qtbot):
    """``scenario("I2C sensor")`` loads a demo scenario and waits for a result."""

    def load(name: str, timeout: int = 8000):
        with qtbot.waitSignal(state.result, timeout=timeout):
            state.instrument.load_scenario(name)
        return state.latest

    return load
