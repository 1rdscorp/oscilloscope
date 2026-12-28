# SPDX-License-Identifier: GPL-3.0-or-later
"""What the second review found in the shell: whose settings are in use, connecting, driver setup, saved state."""

import json
import sys
import threading
import time
from functools import partial
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QMessageBox, QWidget

from scopestudio.core import types as T
from scopestudio.device import discovery, driver_setup
from scopestudio.device.demo import DemoDevice
from scopestudio.device.driver_setup import DriverSetup
from scopestudio.device.emulator import EmulatedBus
from scopestudio.device.hantek import Hantek6022
from scopestudio.device.protocol import FirmwareState
from scopestudio.device.transport import UsbFault
from scopestudio.dsp.mask import mask_from_points
from scopestudio.instrument import Instrument
from scopestudio.io import paths
from scopestudio.io.exporters import export
from scopestudio.io.presets import StateStore
from scopestudio.io.session import Session, load_session, save_session
from scopestudio.ui import main_window, theme
from scopestudio.ui.borrow import Swap, borrow_settings
from scopestudio.ui.dialogs.calibration import CalibrationWizard
from scopestudio.ui.dialogs.device import DeviceDialog
from scopestudio.ui.dialogs.probe import ProbeDialog
from scopestudio.ui.docks import registry
from scopestudio.ui.docks.base import Panel
from scopestudio.ui.main_window import MainWindow
from scopestudio.ui.state import AppState

LEFT = Qt.MouseButton.LeftButton
YES, NO = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No


# --------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------


@pytest.fixture
def make_state(qapp, tmp_path):
    """``make_state()`` is a program start with the same files: new instrument, same preferences."""
    theme.apply(qapp, "dark")
    made = []

    def make():
        app_state = AppState(Instrument(), QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat))
        made.append(app_state)
        return app_state

    first = make()
    first.preferences.setValue("welcome/show", False)
    made.remove(first)
    first.close()
    first.instrument.close()
    yield make
    for app_state in made:
        app_state.close()
        app_state.instrument.close()


@pytest.fixture
def make_window(qtbot, monkeypatch):
    """The window with its real dialogs and frequency response, but without the other panels."""
    real = registry.load_object

    class Area(QWidget):
        active_channel_changed = main_window.Signal(str)
        auto_set_wanted = main_window.Signal()
        active_channel = "CH1"

        def __init__(self, state, parent=None):
            super().__init__(parent)

        def clear_persistence(self):
            pass

    def load(target):
        if target == main_window.SCOPE_AREA:
            return Area
        return real(target) if ".dialogs." in target or "BodePanel" in target else Panel

    monkeypatch.setattr(main_window, "load_object", load)
    monkeypatch.setattr(registry, "load_object", load)

    def make(app_state, **options):
        window = MainWindow(app_state, **options)
        window.messages = []
        app_state.message.connect(lambda text, _: window.messages.append(text))
        qtbot.addWidget(window)
        window.resize(1280, 720)
        window.show()
        return window

    return make


@pytest.fixture
def bus(monkeypatch):
    """The real driver on an emulated USB bus, for everything that the window connects."""
    bus = EmulatedBus()
    monkeypatch.setattr(discovery, "default_backend", lambda: bus)
    monkeypatch.setattr(discovery, "open_device", partial(discovery.open_device, backend=bus))
    monkeypatch.setattr(main_window.Connector, "INTERVAL_MS", 50)
    return bus


@pytest.fixture
def answers(monkeypatch):
    """Answers of the user to the next questions; ``asked`` has their texts."""

    class Answers(list):
        asked = []

    answers = Answers()
    answers.asked = []

    def ask(_parent, _title, text, *_):
        answers.asked.append(text)
        return answers.pop(0) if answers else YES

    monkeypatch.setattr(QMessageBox, "question", ask)
    monkeypatch.setattr(QMessageBox, "warning", ask)
    return answers


MINE = {
    "ch1.probe": 10.0, "ch1.label": "Heater", "ch1.volts_per_div": 0.5, "ch1.position_div": -1.0,
    "ch2.unit": "A", "ch2.unit_per_volt": 5.0, "ch2.invert": True, "ch2.coupling": "AC",
    "timebase.seconds_per_div": 5e-4, "trigger.level": 3.0, "trigger.mode": "auto",
    "measurements": [T.MeasurementRequest("vmax", "CH1", "")],
}  # fmt: skip


def has_mine(settings) -> bool:
    get = Instrument(settings)
    try:
        return all(get.get(path) == value for path, value in MINE.items())
    finally:
        get.close()


def connected(state, *, demo=False):
    info = state.instrument.device_info
    return info is not None and info.is_demo == demo and state.instrument.running


def write_csv(path, *, amplitude=0.02, samples=2000, dt=1e-5):
    y = amplitude * np.sin(np.linspace(0, 20, samples, dtype=np.float32))
    export(path, T.Frame(1, {"CH1": T.Trace("CH1", y, dt)}, 1 / dt))
    return path


def open_file(window, qtbot, path):
    with qtbot.waitSignal(window.files.opened, timeout=8000) as opened:
        window.files.open_path(path)
    qtbot.waitUntil(lambda: window.state.latest is not None, timeout=5000)
    return opened.args[0]


# --------------------------------------------------------------------------------------
# Demo signals and files leave the settings of the user alone
# --------------------------------------------------------------------------------------


@pytest.fixture
def bench(make_state, make_window, bus, qtbot, answers):
    """A window with a running scope that the user has set up."""
    bus.add_device(serial="E1", state=FirmwareState.READY)
    state = make_state()
    window = make_window(state)
    window.start()
    qtbot.waitUntil(lambda: connected(state) and not window.connector.busy, timeout=8000)
    state.set_many(MINE)
    state.set("ch1.volts_per_div", 0.2)
    state.set("ch1.volts_per_div", 0.5)
    return window


def test_demo_signals_put_the_settings_of_the_scope_aside(bench, qtbot):
    window, state = bench, bench.state
    before = window.undo.undo_text
    window.load_scenario("Mains power")
    qtbot.waitUntil(lambda: connected(state, demo=True) and state.settings.ch1.probe == 200.0, timeout=8000)
    qtbot.waitUntil(lambda: any("put aside" in m for m in window.messages), timeout=3000)
    qtbot.waitUntil(lambda: "put aside" in window.status.currentMessage(), timeout=3000)
    qtbot.waitUntil(lambda: not window.connector.busy, timeout=3000)
    # What is saved is what belongs to the user, also after a second demo signal.
    window.load_scenario("Zener diode curve")
    qtbot.waitUntil(lambda: state.settings.ch2.unit_per_volt == 1e-3 and not window.connector.busy)
    state.set("display.grid", "half")  # the look of the screen is a choice for good
    assert window.save() is None
    saved = StateStore().load().settings
    assert has_mine(saved) and saved.display.grid == "half" and not saved.display.xy_mode

    found = discovery.find_devices()[0]
    window.connector.connect(found)
    qtbot.waitUntil(lambda: connected(state) and not window.connector.busy, timeout=8000)
    assert has_mine(state.settings)
    assert state.settings.display.grid == "half" and not state.settings.display.xy_mode
    qtbot.waitUntil(lambda: "are back" in window.status.currentMessage(), timeout=3000)
    assert "Connected to the" in window.status.currentMessage()
    # Ctrl+Z goes on with what the user did on the scope and never brings a probe factor of 200.
    assert window.undo.undo_text == before
    while window.undo.undo_text:
        window.undo.undo()
        assert state.settings.ch1.probe in (1.0, 10.0) and state.settings.ch2.unit in ("V", "A")


def test_the_look_chosen_with_a_file_stays_with_the_next_file(demo_window, qtbot, tmp_path):
    window, state = demo_window, demo_window.state
    open_file(window, qtbot, write_csv(tmp_path / "a.csv"))
    state.set_many({"display.grid": "cross", "display.line_width": 3.0, "ch1.position_div": 2.0})
    open_file(window, qtbot, write_csv(tmp_path / "b.csv"))
    window.run()
    display = state.settings.display
    assert (display.grid, display.line_width) == ("cross", 3.0)
    assert state.settings.ch1.position_div == 0.0  # that was about the file


def test_undo_notices_a_demo_before_it_is_told(bench, qtbot):
    """Merged changes of the connecting thread can overtake the signal about the swap."""
    keeper, history = bench.keeper, bench.undo
    before = history.undo_text
    keeper.swapped.disconnect(history._swapped)
    bench.load_scenario("Mains power")
    qtbot.waitUntil(
        lambda: bench.state.settings.ch1.probe == 200.0 and not bench.connector.busy, timeout=8000
    )
    qtbot.waitUntil(lambda: history.undo_text != before, timeout=2000)
    history._swapped(Swap("demo", ""))  # the late signal
    assert history.undo_text == "several settings"
    history._swapped(Swap("scope", "", keeper.own.settings))
    assert history.undo_text == before


def test_demo_device_without_a_scenario_is_a_playground_too(bench, qtbot):
    state = bench.state
    dialog = bench.open_dialog("device")
    qtbot.waitUntil(lambda: dialog.search is not None, timeout=5000)
    rows = dialog.devices._rows
    dialog.devices.list.setCurrentItem(dialog.devices.list.topLevelItem(len(rows) - 1))
    dialog.connect_selected()
    qtbot.waitUntil(lambda: connected(state, demo=True) and not dialog.busy, timeout=8000)
    state.set("ch1.probe", 1.0)
    assert bench.keeper.own.settings.ch1.probe == 10.0
    dialog.close()


def test_one_start_with_demo_signals_costs_nothing(make_state, make_window, qtbot):
    settings = T.ScopeSettings()
    settings.ch1.label, settings.ch1.probe, settings.ch2.unit = "Heater", 10.0, "A"
    StateStore().save(settings)
    state = make_state()
    window = make_window(state)
    window.restore()
    window.start(demo="")
    qtbot.waitUntil(lambda: connected(state, demo=True) and not window.connector.busy, timeout=8000)
    assert state.settings.ch1.label == ""
    assert window.close()
    saved = StateStore().load().settings
    assert (saved.ch1.label, saved.ch1.probe, saved.ch2.unit) == ("Heater", 10.0, "A")


@pytest.mark.parametrize("start", ["run", "single", "force", "autoset"])
def test_settings_come_back_after_a_look_at_a_file(bench, qtbot, tmp_path, start):
    window, state = bench, bench.state
    open_file(window, qtbot, write_csv(tmp_path / "wave.csv"))
    assert state.settings.ch1.probe != 10.0 and state.settings.ch1.label != "Heater"
    assert (
        "put aside" in window.status.currentMessage() and "Opened wave.csv" in window.status.currentMessage()
    )
    assert has_mine(window.keeper.own.settings)
    open_file(window, qtbot, write_csv(tmp_path / "second.csv", amplitude=300.0))
    state.set("ch1.probe", 5.0)  # to look at the file
    window.actions_[start].trigger()
    if start == "autoset":  # it chooses the scales by itself
        qtbot.waitUntil(lambda: window.actions_["autoset"].isEnabled(), timeout=8000)
        s = state.settings
        assert (s.ch1.probe, s.ch1.label, s.ch2.unit, s.ch2.invert) == (10.0, "Heater", "A", True)
        return
    assert has_mine(state.settings)
    assert "are back" in window.status.currentMessage()
    window.undo.undo()  # as the message promises
    assert state.settings.ch1.probe == 5.0


def test_a_remote_start_keeps_what_the_client_has_set(bench, qtbot, tmp_path):
    window, state = bench, bench.state
    open_file(window, qtbot, write_csv(tmp_path / "wave.csv"))
    assert state.settings.timebase.seconds_per_div == 2e-3
    state.instrument.update("timebase.seconds_per_div", 2e-3)  # leaves no trace, and still it was asked for
    state.instrument.update("ch1.volts_per_div", 0.05)
    state.instrument.run()  # as a script or the SCPI server does
    qtbot.waitUntil(lambda: state.settings.ch1.probe == 10.0, timeout=5000)
    s = state.settings
    assert (s.ch1.label, s.ch1.volts_per_div, s.timebase.seconds_per_div) == ("Heater", 0.05, 2e-3)
    # After *RST every setting is the wish of the client.
    state.instrument.stop()
    open_file(window, qtbot, tmp_path / "wave.csv")
    state.instrument.apply_settings(T.ScopeSettings())
    state.instrument.run()
    qtbot.waitUntil(lambda: not window.keeper.file, timeout=5000)
    assert T.to_dict(state.settings) == T.to_dict(T.ScopeSettings())


def test_a_file_that_cannot_be_shown_changes_nothing(bench, qtbot, tmp_path, monkeypatch):
    window, state = bench, bench.state
    path = write_csv(tmp_path / "wave.csv")

    def fail(settings, *_):
        state.instrument.apply_settings(settings)
        raise paths.FileError("Too large.")

    monkeypatch.setattr(state.instrument, "show_session", fail)
    with qtbot.waitSignal(window.files.failed, timeout=5000):
        window.files.open_path(path)
    assert has_mine(state.settings) and not window.keeper.file


def test_auto_set_waits_for_a_file_that_is_being_shown(bench, qtbot, tmp_path, monkeypatch):
    window, state = bench, bench.state
    entered, gate, show = threading.Event(), threading.Event(), state.instrument.show_session

    def slowly(*arguments):
        entered.set()
        assert gate.wait(10)
        show(*arguments)

    monkeypatch.setattr(state.instrument, "show_session", slowly)
    window.files.open_path(write_csv(tmp_path / "wave.csv"))
    assert entered.wait(5)
    window.actions_["autoset"].trigger()
    qtbot.wait(100)
    gate.set()
    qtbot.waitUntil(lambda: window.actions_["autoset"].isEnabled(), timeout=8000)
    assert (state.settings.ch1.probe, state.settings.ch1.label) == (10.0, "Heater")
    assert not window.keeper.file


def test_a_session_without_a_waveform_is_a_setup(bench, qtbot, tmp_path):
    settings = T.ScopeSettings()
    settings.ch1.probe = 100.0
    save_session(tmp_path / "setup.s6022", Session(settings))
    with qtbot.waitSignal(bench.files.opened, timeout=5000):
        bench.files.open_path(tmp_path / "setup.s6022")
    bench.run()
    assert bench.state.settings.ch1.probe == 100.0


# --------------------------------------------------------------------------------------
# Tools that borrow the settings
# --------------------------------------------------------------------------------------


@pytest.fixture
def demo_window(state, make_window, answers, qtbot):
    state.instrument.run()
    state.set_many({"timebase.seconds_per_div": 2e-4, "trigger.mode": "normal"})
    window = make_window(state)
    state.set("ch1.volts_per_div", 2.0)
    qtbot.waitUntil(lambda: state.latest is not None, timeout=5000)
    return window


def start_sweep(window, points):
    window.state.set_many({"bode.points": points, "bode.start_hz": 200.0, "bode.stop_hz": 5000.0})
    panel = window.show_dock("bode")
    panel.start_sweep()
    return panel


def test_closing_during_a_sweep_saves_the_settings_of_the_user(demo_window, qtbot, answers):
    window, state = demo_window, demo_window.state
    panel = start_sweep(window, 60)
    before = T.to_dict(window.keeper.own.settings)
    qtbot.waitUntil(lambda: state.settings.trigger.mode is T.TriggerMode.FREE, timeout=8000)
    assert T.to_dict(window.keeper.own.settings) == before  # what the autosave would write
    answers.append(NO)
    assert not window.close() and panel.running
    assert window.close()
    assert all("frequency response" in question for question in answers.asked)
    saved = StateStore().load().settings
    assert saved.trigger.mode is T.TriggerMode.NORMAL and saved.timebase.seconds_per_div == 2e-4
    assert T.to_dict(saved) == before


def test_a_sweep_is_no_step_of_undo(demo_window, qtbot):
    window, state = demo_window, demo_window.state
    panel = start_sweep(window, 3)
    qtbot.waitUntil(lambda: state.settings.trigger.mode is T.TriggerMode.FREE, timeout=8000)
    assert window.undo.undo_text == "" and not window.actions_["undo"].isEnabled()
    qtbot.waitUntil(lambda: not panel.running, timeout=30_000)
    qtbot.waitUntil(lambda: window.actions_["undo"].isEnabled(), timeout=3000)
    assert window.undo.undo_text == "Bode"  # the settings of the sweep itself, chosen by the user
    window.undo.undo()
    assert window.undo.undo_text == "CH1 V/div"
    assert state.settings.timebase.seconds_per_div == 2e-4


def test_the_probe_assistant_is_no_step_of_undo(demo_window, qtbot):
    window, state = demo_window, demo_window.state
    before, step = T.to_dict(state.settings), window.undo.undo_text
    dialog = window.open_dialog("probe")
    qtbot.waitUntil(lambda: state.settings.trigger.position == 0.1, timeout=5000)
    assert T.to_dict(window.keeper.own.settings) == before
    window.save()
    assert StateStore().load().settings.trigger.position == 0.5
    dialog.close()
    assert T.to_dict(state.settings) == before
    assert window.undo.undo_text == step == "CH1 V/div"
    window.undo.undo()
    assert state.settings.ch1.volts_per_div == 1.0 and state.settings.trigger.position == 0.5


def test_a_loan_covers_only_what_the_tool_changes(demo_window):
    window, state = demo_window, demo_window.state
    steps = len(window.undo._done)
    with pytest.raises(OSError), borrow_settings(state) as loan:
        loan.change({"trigger.mode": "free", "acquisition.segments": 5})
        loan.change({"trigger.mode": "single"})
        state.set("display.grid", "cross")  # by the user, meanwhile
        assert window.undo.undo_text == ""
        window.undo.undo()  # does nothing
        raise OSError("the tool failed")
    loan.give_back()  # once more does no harm
    assert not loan.active and not window.keeper.lent
    s = state.settings
    assert (s.trigger.mode, s.acquisition.segments, s.display.grid) == (T.TriggerMode.NORMAL, 1, "cross")
    assert len(window.undo._done) == steps + 1 and window.undo.undo_text == "display grid"
    with pytest.raises(RuntimeError):
        loan.change({"trigger.mode": "free"})


@pytest.mark.parametrize("delay", [0.0, 0.3])
def test_a_loan_outlives_a_look_at_a_file(demo_window, qtbot, delay):
    """Also if the news that the scope runs comes after the tool has given the settings back."""
    window, state = demo_window, demo_window.state
    keeper, before = window.keeper, T.to_dict(state.settings)
    if delay:
        observers = state.instrument._subscribers["state"]
        observers.insert(observers.index(keeper._state_changed), lambda _: time.sleep(delay))
    with borrow_settings(state) as loan:
        loan.change({"timebase.seconds_per_div": 0.05, "trigger.mode": "free"})
        with keeper.looking_at_file():
            state.instrument.apply_settings(T.ScopeSettings())
        assert T.to_dict(keeper.own.settings) == before
        state.instrument.run()  # the tool takes its next record
        loan.change({"timebase.seconds_per_div": 0.02, "trigger.mode": "free"})
        assert T.to_dict(keeper.own.settings) == before
    qtbot.waitUntil(lambda: not keeper.file, timeout=3000)
    assert T.to_dict(state.settings) == before


def test_midi_does_not_confuse_the_tools(state, qtbot, scenario):
    scenario("MIDI")
    device = state.instrument.device
    before = device.signal("CH1")
    assert before.key == "midi" and "channel" in before.params
    device.set_signal("CH1", "midi", **before.params)
    settings = T.to_dict(state.settings)
    probe = ProbeDialog(state)
    qtbot.addWidget(probe)
    probe.show()
    assert device.signal("CH1").key == "probe_comp"
    probe.close()
    assert device.signal("CH1") == before and T.to_dict(state.settings) == settings
    wizard = CalibrationWizard(state)
    qtbot.addWidget(wizard)
    wizard.show()
    wizard.simulate_voltage(0.0)
    assert device.signal("CH1").key == "dc"
    qtbot.mouseClick(wizard.close_button, LEFT)
    assert not wizard.isVisible() and device.signal("CH1") == before
    assert state.instrument.running


def test_demo_signals_of_different_kinds_come_back(qapp):
    device = DemoDevice()
    device.set_pair("i2c")
    device.set_signal("CH1", "sine", frequency=123.0)
    saved, before = device.save_signals(), (device.signal("CH1"), device.signal("CH2"))
    device.set_signal("CH1", "dc")
    device.set_signal("CH2", "dc")
    device.restore_signals(saved)
    assert (device.signal("CH1"), device.signal("CH2")) == before


# --------------------------------------------------------------------------------------
# The line above the waveform
# --------------------------------------------------------------------------------------


def test_sampling_badge_describes_the_record_on_the_screen(demo_window, qtbot, tmp_path):
    window, state = demo_window, demo_window.state
    badge = window.strip.sampling
    state.set("timebase.seconds_per_div", 0.02)
    state.set("trigger.mode", "auto")
    qtbot.waitUntil(lambda: state.latest.frame["CH1"].duration > 0.15, timeout=8000)
    live = badge.content.main
    state.instrument.stop()
    state.instrument.wait_idle()
    trace = state.instrument.last.frame["CH1"]
    rate = window.strip.sampling.content.main
    qtbot.waitUntil(lambda: state.latest is state.instrument.last, timeout=5000)
    state.set("timebase.seconds_per_div", 1e-6)
    planned = state.instrument.engine.plan.effective_rate
    assert planned > 1.5 * trace.sample_rate, "the test needs a time base that would be sampled faster"
    qtbot.waitUntil(lambda: "Next run" in badge.toolTip(), timeout=3000)
    rate = main_window.format_compact(trace.sample_rate, "S/s")
    assert badge.content.main.startswith(f"{rate} "), (live, badge.content.main)
    assert main_window.format_compact(planned, "S/s") in badge.toolTip()
    assert rate in window.strip.summary()

    open_file(window, qtbot, write_csv(tmp_path / "wave.csv"))
    qtbot.waitUntil(lambda: badge.content.main == "100 kS/s  2 kS", timeout=3000)
    assert badge.content.detail == "File"
    window.status.refresh()
    text = window.status.resolution.text()
    assert "from a file" in text and "/step" not in text and "±" not in text


def test_resolution_is_that_of_the_stopped_record(demo_window, qtbot):
    window, state = demo_window, demo_window.state
    state.set("trigger.mode", "auto")
    qtbot.waitUntil(lambda: state.instrument.running, timeout=3000)
    window.status.refresh()
    coarse = window.status.resolution.text()
    assert "±5 V" in coarse
    state.instrument.stop()
    state.instrument.wait_idle()
    state.set("ch1.volts_per_div", 0.05)  # would use the range of 0.5 V
    qtbot.waitUntil(lambda: state.latest is state.instrument.last, timeout=5000)
    window.status.refresh()
    assert window.status.resolution.text() == coarse


# --------------------------------------------------------------------------------------
# Connecting
# --------------------------------------------------------------------------------------


@pytest.fixture
def slow_bus(bus, monkeypatch):
    """Opening a scope takes until ``bus.gate`` is set, like the first time on a PC."""
    bus.gate = threading.Event()
    bus.opened = []
    fast = discovery.open_device

    def open_device(found, **options):
        if not found.is_demo:
            assert bus.gate.wait(20)
        device = fast(found, **options)
        bus.opened.append(device)
        return device

    monkeypatch.setattr(discovery, "open_device", open_device)
    monkeypatch.setattr(main_window.Connector, "SLOW_MS", 100)
    yield bus
    bus.gate.set()


@pytest.fixture
def welcome(slow_bus, make_state, make_window, qtbot):
    """The first start with a scope attached: the program connects it while the welcome window is open."""
    slow_bus.add_device(serial="AAA")
    state = make_state()
    state.preferences.setValue("welcome/show", True)
    window = make_window(state)
    window.start()
    qtbot.waitUntil(lambda: window.connector.busy, timeout=5000)
    return window._dialogs["welcome"]


def test_welcome_waits_for_the_connection_that_is_under_way(welcome, slow_bus, qtbot):
    qtbot.mouseClick(welcome.scope_button, LEFT)
    qtbot.waitUntil(lambda: "Connecting to the DSO-6022BE" in welcome.notice.title.text(), timeout=3000)
    qtbot.waitUntil(lambda: "a minute" in welcome.notice.text.text(), timeout=3000)
    assert "Demo mode" in welcome.parentWidget().banner.buttons()
    qtbot.wait(300)
    assert welcome.notice.kind == "info" and welcome.isVisible() and not welcome.device_button.isVisible()
    closed = []
    welcome.finished.connect(closed.append)
    state = welcome.state
    slow_bus.gate.set()
    qtbot.waitUntil(lambda: bool(closed), timeout=8000)
    assert connected(state) and len(slow_bus.opened) == 1


def test_demo_mode_beats_the_scope_that_is_being_connected(welcome, slow_bus, qtbot):
    state = welcome.state
    window = welcome.parentWidget()
    qtbot.mouseClick(welcome.scope_button, LEFT)
    assert welcome.demo_button.isEnabled()  # a change of mind while waiting
    qtbot.mouseClick(welcome.demo_button, LEFT)
    qtbot.waitUntil(lambda: connected(state, demo=True), timeout=8000)
    slow_bus.gate.set()
    qtbot.waitUntil(lambda: any(not d.info.is_demo for d in slow_bus.opened), timeout=8000)
    qtbot.waitUntil(lambda: window.connector._attempt is None, timeout=8000)
    assert connected(state, demo=True)
    scope = next(d for d in slow_bus.opened if not d.info.is_demo)
    assert not scope.connected
    # And the scope is only a click away.
    qtbot.waitUntil(lambda: not window.connector.busy, timeout=3000)
    window.connector.connect(discovery.find_devices()[0])
    qtbot.waitUntil(lambda: connected(state), timeout=8000)


def test_welcome_notices_a_scope_that_comes_later(bus, make_state, make_window, qtbot):
    state = make_state()
    state.preferences.setValue("welcome/show", True)
    window = make_window(state)
    window.start()
    dialog = window._dialogs["welcome"]
    qtbot.mouseClick(dialog.scope_button, LEFT)
    qtbot.waitUntil(lambda: dialog.device_button.isVisible(), timeout=5000)
    assert "No oscilloscope" in dialog.notice.title.text()
    closed = []
    dialog.finished.connect(closed.append)
    bus.add_device(serial="AAA", state=FirmwareState.READY)
    qtbot.waitUntil(lambda: bool(closed) and connected(state), timeout=8000)


def test_device_window_follows_the_main_window(slow_bus, make_state, make_window, qtbot):
    slow_bus.add_device(serial="AAA", state=FirmwareState.READY)
    window = make_window(make_state())
    window.start()
    qtbot.waitUntil(lambda: window.connector.busy, timeout=5000)
    dialog = window.open_dialog("device")
    assert dialog.busy and "Connecting" in dialog.devices.notice.title.text()
    slow_bus.gate.set()
    qtbot.waitUntil(lambda: not dialog.busy, timeout=8000)
    assert "Connected" in dialog.devices.current.text() and len(slow_bus.opened) == 1


def test_a_connection_given_up_and_wanted_again(slow_bus, make_state, make_window, qtbot):
    slow_bus.add_device(serial="AAA", state=FirmwareState.READY)
    state = make_state()
    window = make_window(state)
    window.start()
    qtbot.waitUntil(lambda: window.connector.busy, timeout=5000)
    attempt = window.connector._attempt
    attempt.abandoned = True
    slow_bus.gate.set()
    while not slow_bus.opened or slow_bus.opened[0].connected:  # without looking at events meanwhile
        time.sleep(0.01)
    attempt.abandoned = False  # too late for the worker
    qtbot.waitUntil(lambda: connected(state), timeout=8000)


def test_a_released_scope_stays_free(bus, make_state, make_window, qtbot):
    first = bus.add_device(serial="AAA", state=FirmwareState.READY)
    bus.add_device(serial="BBB", state=FirmwareState.READY).open_fault = UsbFault.ACCESS
    state = make_state()
    window = make_window(state)
    window.start()
    qtbot.waitUntil(lambda: connected(state) and not window.connector.busy, timeout=8000)
    window.actions_["disconnect"].trigger()
    qtbot.waitUntil(lambda: "not in use" in window.banner.title.text(), timeout=5000)
    requests, looks = len(first.requests), []
    listed = bus.list_devices
    bus.list_devices = lambda *a: looks.append(1) or listed(*a)
    first.open_fault = UsbFault.ACCESS  # another program uses it ...
    bus.devices[1].open_fault = None  # ... and gives the second one free
    qtbot.wait(250)
    first.open_fault = None  # and ends
    qtbot.wait(250)
    assert state.instrument.device is None and len(first.requests) == requests
    assert not looks, "even looking for a scope opens it for a moment"
    window.run()
    state.preferences.setValue("device/last", "AAA")
    qtbot.waitUntil(lambda: connected(state), timeout=8000)


def test_windows_gets_a_minute_for_the_second_identity():
    bus = EmulatedBus()
    bus.add_device(serial="AAA").driver_delay = 50.0
    scope = Hantek6022(backend=bus)
    scope.open()
    assert scope.info.serial == "AAA"
    scope.close()


# --------------------------------------------------------------------------------------
# Driver setup
# --------------------------------------------------------------------------------------


class PowerShell:
    """Stands in for Windows; the script runs until ``gate`` is set."""

    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()
        self.running = self.most = 0
        self.seen = []  # of ``look`` while the script runs
        self.look = lambda: None
        self.status = {"NativeArchitecture": "AMD64", "OurPackages": [], "OtherPackages": [], "Devices": []}

    def elevated(self, _program, _arguments, _window, _timeout):
        self.running += 1
        self.most = max(self.most, self.running)
        self.seen.append(self.look())
        self.gate.wait(20)
        self.running -= 1
        return 0

    def output(self, _program, _arguments, _timeout):
        return json.dumps(self.status)


@pytest.fixture
def windows(monkeypatch, tmp_path):
    """The driver page as it is on Windows."""
    shell = PowerShell()
    folder = tmp_path / "driver"
    folder.mkdir()
    (folder / driver_setup.SCRIPT).write_text("")
    make = partial(DriverSetup, folder, platform="win32", runner=shell)
    monkeypatch.setattr("scopestudio.ui.dialogs.device.DriverSetup", lambda **_: make())
    yield shell
    shell.gate.set()


def test_the_scope_is_free_while_its_driver_is_changed(windows, bench, qtbot):
    state = bench.state
    windows.look = lambda: (state.instrument.device, state.instrument.running)
    page = bench.open_dialog("driver").driver
    qtbot.waitUntil(page.check_button.isEnabled, timeout=5000)
    windows.gate.clear()
    page.install()
    qtbot.waitUntil(lambda: bool(windows.seen), timeout=5000)
    assert windows.seen == [(None, False)]
    bench.connector.search()  # nobody can take it now
    qtbot.wait(300)
    assert state.instrument.device is None
    windows.gate.set()
    qtbot.waitUntil(lambda: connected(state) and not page.busy, timeout=8000)
    assert page.result.kind == "ok" and has_mine(state.settings)
    bench._dialogs["driver"].close()


def test_only_one_driver_setup_at_a_time(windows, make_state, make_window, qtbot):
    window = make_window(make_state())
    dialog = window.open_dialog("driver")
    page = dialog.driver
    qtbot.waitUntil(page.check_button.isEnabled, timeout=5000)
    windows.gate.clear()
    page.install()
    qtbot.waitUntil(lambda: windows.running == 1, timeout=5000)
    assert window.open_dialog("driver") is dialog and dialog.isVisible()
    other = window.open_dialog("device", page="driver").driver
    assert not other.install_button.isEnabled() and not other.remove_button.isEnabled()
    assert "running already" in other.result.title.text()
    other.install()  # and if it was pressed at the same moment
    qtbot.waitUntil(lambda: not other.busy, timeout=5000)
    assert "already running" in other.result.title.text() and windows.most == 1
    windows.gate.set()
    qtbot.waitUntil(lambda: not page.busy, timeout=5000)
    other.activated()
    qtbot.waitUntil(other.install_button.isEnabled, timeout=5000)
    dialog.close()


@pytest.mark.parametrize(
    ("architecture", "service", "kind", "arm_hint"),
    [("ARM64", "WinUSB", "ok", False), ("ARM64", "", "warn", True), ("AMD64", "WinUSB", "ok", False)],
)
def test_windows_for_arm(windows, make_state, qtbot, architecture, service, kind, arm_hint):
    device = {"HardwareId": "USB\\VID_04B5&PID_6022", "Service": service}
    windows.status |= {"NativeArchitecture": architecture, "Devices": [device]}
    dialog = DeviceDialog(make_state(), page="driver", backend=EmulatedBus(), platform="win32")
    qtbot.addWidget(dialog)
    dialog.show()
    page = dialog.driver
    qtbot.waitUntil(page.check_button.isEnabled, timeout=5000)
    assert page.status.kind == kind and ("ARM" in page.status.text.text()) == arm_hint
    assert page.install_button.isEnabled() == (architecture != "ARM64")
    assert page._by_hand.is_collapsed() != arm_hint


# --------------------------------------------------------------------------------------
# Saved state
# --------------------------------------------------------------------------------------


def a_mask():
    return mask_from_points([(0.0, 1.0), (1e-3, 2.0)], [(0.0, -1.0), (1e-3, -2.0)])


def test_mask_comes_back_at_the_next_start(demo_window, make_state, make_window, qtbot):
    window, state = demo_window, demo_window.state
    window._save_timer.setInterval(10)
    mask = a_mask()
    state.set("mask.enabled", True)
    state.instrument.set_mask(mask)
    qtbot.waitUntil(lambda: "mask" in StateStore().load().extra, timeout=5000)  # also without closing
    window.close()
    second = make_state()
    fresh = make_window(second)
    fresh.restore()
    found = second.instrument.mask
    assert found is not None and np.array_equal(found.upper, mask.upper) and second.settings.mask.enabled
    second.instrument.set_mask(None)
    fresh.close()
    third = make_state()
    make_window(third).restore()
    assert third.instrument.mask is None and not third.settings.mask.enabled, "there is nothing to test with"


def test_mask_is_part_of_a_session(demo_window, qtbot, tmp_path):
    window, state = demo_window, demo_window.state
    mask = a_mask()
    state.set("mask.enabled", True)
    state.instrument.set_mask(mask)
    state.instrument.stop()
    path = tmp_path / "test.s6022"
    window.files.save_to(path)
    qtbot.waitUntil(lambda: any("Saved" in m for m in window.messages), timeout=8000)
    state.instrument.set_mask(None)
    loaded = open_file(window, qtbot, path)
    assert loaded.mask is not None and state.settings.mask.enabled
    assert np.array_equal(state.instrument.mask.lower, mask.lower)
    window.run()
    assert state.instrument.mask is None  # as before the look at the file


@pytest.mark.parametrize("stored", ["object", "damaged", "missing"])
def test_masks_in_other_sessions(demo_window, qtbot, tmp_path, stored):
    window, state = demo_window, demo_window.state
    settings = T.ScopeSettings()
    settings.mask.enabled = True
    extra = {"object": {"mask": a_mask().to_dict()}, "damaged": {"mask": "{"}, "missing": {}}[stored]
    frame = T.Frame(1, {"CH1": T.Trace("CH1", np.zeros(100, np.float32), 1e-5)}, 1e5)
    save_session(tmp_path / "x.s6022", Session(settings, frame, extra=extra))
    assert load_session(tmp_path / "x.s6022").extra.keys() == extra.keys()
    open_file(window, qtbot, tmp_path / "x.s6022")
    assert (state.instrument.mask is not None) == state.settings.mask.enabled == (stored == "object")


def test_failing_to_save_is_told_when_closing(demo_window, answers, monkeypatch):
    def fail(*_):
        raise paths.FileError("state.json cannot be written.", "Choose another folder.")

    monkeypatch.setattr(StateStore, "save", fail)
    answers.append(QMessageBox.StandardButton.Cancel)
    assert not demo_window.close() and demo_window.isVisible()
    assert "cannot be written" in answers.asked[0] and "another folder" in answers.asked[0]
    answers.append(QMessageBox.StandardButton.Close)
    assert demo_window.close()


@pytest.fixture
def portable(tmp_path, monkeypatch):
    """The packaged program with ``portable.flag``, which has been started before."""
    monkeypatch.delenv(paths.ENV_HOME)
    program, home = tmp_path / "program", tmp_path / "user"
    (program / "data").mkdir(parents=True)
    (program / paths.PORTABLE_FLAG).write_text("")
    home.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(program / "ScopeStudio6022.exe"))
    for name in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "APPDATA", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(home))
    return program / "data"


def test_portable_version_on_a_writable_folder(portable):
    assert paths.config_dir() == portable / "config" and paths.storage_notice() == ""
    assert not list(portable.rglob("*.tmp"))


@pytest.mark.parametrize("obstacle", ["data", "config"])
def test_portable_version_that_cannot_write_uses_the_profile(portable, monkeypatch, tmp_path, obstacle):
    (portable / "config").mkdir()
    locked = portable if obstacle == "data" else portable / "config"
    write = Path.write_bytes

    def guarded(path, data):
        if path.parent == locked:
            raise PermissionError(13, "Permission denied", str(path))
        return write(path, data)

    # Permissions do not stop the administrator, as whom some test machines run.
    monkeypatch.setattr(Path, "write_bytes", guarded)
    for folder in (paths.config_dir(), paths.log_dir(), paths.data_dir()):
        assert folder.is_relative_to(tmp_path / "user")
    StateStore().save(T.ScopeSettings())
    assert StateStore().load().source == "file"
    assert str(portable) in paths.storage_notice() and "user profile" in paths.storage_notice()


def test_the_user_learns_where_the_settings_are(make_state, make_window, monkeypatch):
    monkeypatch.setattr(paths, "storage_notice", lambda: "The settings are somewhere else.")
    window = make_window(make_state())
    window.start(path=Path("nothing.csv"))
    assert "The settings are somewhere else." in window.messages


def test_versions_are_known_without_package_data(monkeypatch):
    from scopestudio.ui.dialogs import about

    def missing(name):
        raise metadata.PackageNotFoundError(name)

    known = about.component_versions()
    monkeypatch.setattr(about.metadata, "version", missing)
    found = about.component_versions()
    assert found.keys() == known.keys() >= {"numpy", "scipy", "pyqtgraph", "libusb1", "reportlab"}
    assert all(found[name] == known[name] for name in ("numpy", "scipy", "libusb1"))
    monkeypatch.setitem(sys.modules, "usb1", None)
    assert about.component_versions()["libusb1"] == "missing"


def test_view_of_a_stopped_record_is_neither_saved_nor_undone(demo_window):
    window, state = demo_window, demo_window.state
    steps = len(window.undo._done)
    state.instrument.stop()
    state.set("timebase.view_offset_s", 1e-3)
    assert len(window.undo._done) == steps
    window.save()
    assert StateStore().load().settings.timebase.view_offset_s == 0.0
    window.undo.undo()
    assert state.settings.timebase.view_offset_s == 1e-3
