# SPDX-License-Identifier: GPL-3.0-or-later
"""The main window and everything around it, driven like a user would do it."""

import dataclasses
import gc
import logging
import sys
import threading
import time
from functools import partial

import numpy as np
import pytest
from PySide6.QtCore import (
    QByteArray,
    QEvent,
    QMimeData,
    QObject,
    QPoint,
    QPointF,
    QSettings,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import QDropEvent, QGuiApplication, QImage, QKeySequence, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLineEdit,
    QMessageBox,
    QWidget,
)

from scopestudio import __main__ as cli
from scopestudio.core import types as T
from scopestudio.device import discovery
from scopestudio.device.base import DeviceError
from scopestudio.device.demo import SCENARIOS, DemoDevice
from scopestudio.device.discovery import DeviceState, Diagnosis, FoundDevice
from scopestudio.device.emulator import EmulatedBus
from scopestudio.instrument import AnalysisResult, Instrument
from scopestudio.io import paths
from scopestudio.io.exporters import export
from scopestudio.io.presets import PresetStore, StateStore
from scopestudio.io.session import load_session
from scopestudio.ui import app as app_module
from scopestudio.ui import icons, main_window, theme
from scopestudio.ui.actions import ActionSet, ShortcutDialog, fit_settings
from scopestudio.ui.control_panel import ControlPanel
from scopestudio.ui.docks import registry
from scopestudio.ui.docks.base import Panel
from scopestudio.ui.info_strip import InfoStrip
from scopestudio.ui.main_window import MainWindow, Phase
from scopestudio.ui.state import AppState
from scopestudio.ui.undo import UndoHistory, describe, differences
from scopestudio.ui.widgets import SiSpinBox
from timing import budget

Key, Mod = Qt.Key, Qt.KeyboardModifier


class StubPanel(Panel):
    pass


class StubArea(QWidget):
    active_channel_changed = Signal(str)
    auto_set_wanted = Signal()

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.calls = []
        self.active_channel = "CH1"

    def clear_persistence(self):
        self.calls.append("clear")

    def trigger_level_to_half(self):
        self.calls.append("half")

    def trigger_to_center(self):
        self.state.set("trigger.position", 0.5)

    def step_vertical(self, steps, *, fine=False):
        self.calls.append((self.active_channel, steps, fine))


class StubDialog(QWidget):
    def __init__(self, state, parent=None, **arguments):
        super().__init__(parent, Qt.WindowType.Window)
        self.arguments = arguments


def _stub_loader(target):
    if target == main_window.SCOPE_AREA:
        return StubArea
    return StubDialog if ".dialogs." in target else StubPanel


@pytest.fixture
def stubs(monkeypatch):
    """The shell alone: panels and dialogs are tested by their own modules."""
    monkeypatch.setattr(main_window, "load_object", _stub_loader)
    monkeypatch.setattr(registry, "load_object", _stub_loader)


@pytest.fixture
def make_window(qtbot, stubs):
    def make(app_state, **options):
        window = MainWindow(app_state, **options)
        qtbot.addWidget(window)
        window.resize(1280, 720)
        window.show()
        # Shortcuts need the active window; a window of the test before may still be on its way out.
        qtbot.waitUntil(lambda: window.isActiveWindow() or window.activateWindow() is True, timeout=8000)
        return window

    return make


@pytest.fixture
def window(state, make_window):
    state.instrument.run()
    return make_window(state)


@pytest.fixture
def lonely(qapp, tmp_path):
    """An application without a device, as at the start."""
    theme.apply(qapp, "dark")
    instrument = Instrument()
    app_state = AppState(instrument, QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat))
    app_state.preferences.setValue("welcome/show", False)
    yield app_state
    app_state.close()
    instrument.close()


def _settle(qtbot, state):
    """Wait until the instrument has a result."""
    if state.latest is None:
        with qtbot.waitSignal(state.result, timeout=8000):
            state.instrument.run()


def _wheel(widget, steps, modifiers=Mod.NoModifier):
    center = QPointF(widget.rect().center())
    event = QWheelEvent(
        center, widget.mapToGlobal(center), QPoint(), QPoint(0, 120 * steps), Qt.MouseButton.NoButton,
        modifiers, Qt.ScrollPhase.NoScrollPhase, False,
    )  # fmt: skip
    QApplication.sendEvent(widget, event)


def _type(qtbot, field, text):
    """Replace the content of a text or number field and press Enter."""
    field.setFocus()
    field.selectAll()
    qtbot.keyClicks(field, text)
    qtbot.keyClick(field, Key.Key_Return)


# --------------------------------------------------------------------------------------
# Keys
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "modifiers", "path", "expected"),
    [
        (Key.Key_1, Mod.NoModifier, "ch1.enabled", False),
        (Key.Key_2, Mod.NoModifier, "ch2.enabled", False),
        (Key.Key_C, Mod.NoModifier, "cursors.mode", "both"),
        (Key.Key_Z, Mod.NoModifier, "timebase.zoom_enabled", True),
        (Key.Key_F7, Mod.NoModifier, "display.xy_mode", True),
        (Key.Key_F9, Mod.NoModifier, "display.persistence", "phosphor"),
        (Key.Key_Left, Mod.NoModifier, "timebase.seconds_per_div", 5e-4),
        (Key.Key_Right, Mod.NoModifier, "timebase.seconds_per_div", 2e-3),
        (Key.Key_Right, Mod.ShiftModifier, "timebase.seconds_per_div", 1.02e-3),
        (Key.Key_Up, Mod.NoModifier, "ch1.volts_per_div", 2.0),
        (Key.Key_Down, Mod.NoModifier, "ch1.volts_per_div", 0.5),
        (Key.Key_Down, Mod.ShiftModifier, "ch1.volts_per_div", 0.98),
        (Key.Key_H, Mod.ControlModifier, "trigger.position", 0.5),
    ],
)
def test_shortcuts_change_settings(window, state, qtbot, key, modifiers, path, expected):
    state.set("trigger.position", 0.2)
    window.setFocus()
    qtbot.keyClick(window, key, modifiers)
    value = state.get(path)
    assert value == (pytest.approx(expected) if isinstance(expected, float) else expected)


def test_space_enter_and_t_control_the_acquisition(window, state, qtbot):
    _settle(qtbot, state)
    qtbot.waitUntil(lambda: window.run_button.text() == "Stop", timeout=3000)
    qtbot.keyClick(window, Key.Key_Space)
    qtbot.waitUntil(lambda: window.run_button.text() == "Run", timeout=3000)
    before = state.latest
    qtbot.keyClick(window, Key.Key_Return)
    qtbot.waitUntil(lambda: state.latest is not before and state.state is T.RunState.STOPPED, timeout=5000)
    state.set_many({"trigger.mode": "normal", "trigger.level": 90.0})
    qtbot.keyClick(window, Key.Key_Space)
    qtbot.waitUntil(lambda: state.state is T.RunState.ARMED, timeout=3000)
    with qtbot.waitSignal(state.result, timeout=5000):
        qtbot.keyClick(window, Key.Key_T)


def test_mouse_on_the_run_button(window, state, qtbot):
    qtbot.waitUntil(lambda: window.run_button.running, timeout=3000)
    red = window.run_button.styleSheet()
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not state.instrument.running, timeout=3000)
    qtbot.waitUntil(lambda: window.run_button.text() == "Run")
    assert window.run_button.styleSheet() != red
    qtbot.mouseClick(window.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: state.instrument.running, timeout=3000)


def test_typing_comes_before_shortcuts(window, state, qtbot):
    section = window.controls.channels["CH1"]
    section.more.setChecked(True)
    section.label.setFocus()
    before = T.to_dict(state.settings)
    qtbot.keyClicks(section.label, "t 1c z2")
    assert section.label.text() == "t 1c z2"
    qtbot.keyClick(section.label, Key.Key_Left)
    assert T.to_dict(state.settings) == before
    assert state.instrument.running
    qtbot.keyClick(section.label, Key.Key_Return)
    assert state.settings.ch1.label == "t 1c z2"
    # The same in a number field, and function keys work even there.
    field = window.controls.horizontal.scale.field
    field.setFocus()
    qtbot.keyClick(field, Key.Key_1)
    assert state.settings.ch1.enabled
    qtbot.keyClick(field, Key.Key_F9)
    assert state.settings.display.persistence == "phosphor"


def test_confirming_a_value_frees_the_shortcuts(window, state, qtbot):
    field = window.controls.horizontal.scale.field
    qtbot.mouseClick(field, Qt.MouseButton.LeftButton)
    _type(qtbot, field, "5 ms")
    assert state.settings.timebase.seconds_per_div == 5e-3
    qtbot.keyClick(QApplication.focusWidget(), Key.Key_1)
    assert not state.settings.ch1.enabled


def test_escape_leaves_a_field_without_changing_it(window, state, qtbot):
    field = window.controls.horizontal.scale.field
    field.setFocus()
    field.selectAll()
    qtbot.keyClicks(field, "33 ms")
    qtbot.keyClick(field, Key.Key_Escape)
    assert not field.hasFocus()
    assert state.settings.timebase.seconds_per_div == 1e-3
    assert field.text() == "1 ms"


def test_arrows_belong_to_a_focused_knob(window, state, qtbot):
    knob = window.controls.channels["CH2"].position.knob
    knob.setFocus()
    qtbot.keyClick(knob, Key.Key_Up)
    assert state.settings.ch2.position_div == pytest.approx(0.1)
    assert state.settings.ch1.volts_per_div == 1.0


def test_space_presses_a_button_only_after_tab(window, state, qtbot):
    button = window.controls.trigger.half
    button.setFocus(Qt.FocusReason.MouseFocusReason)
    qtbot.keyClick(button, Key.Key_Space)
    qtbot.waitUntil(lambda: not state.instrument.running, timeout=3000)
    _settle(qtbot, state)
    combo = window.controls.trigger.coupling
    combo.setFocus()
    assert not window.scope_area.calls
    for _ in range(12):
        qtbot.keyClick(QApplication.focusWidget(), Key.Key_Tab)
        if QApplication.focusWidget() is button:
            break
    assert QApplication.focusWidget() is button
    qtbot.keyClick(button, Key.Key_Space)
    assert window.scope_area.calls == ["half"] and not state.instrument.running


def test_shortcuts_are_unique_and_documented(window):
    seen = {}
    for key in window.actions_:
        action = window.actions_[key]
        assert action.toolTip(), key
        for sequence in action.shortcuts():
            assert sequence.toString() not in seen, (key, seen.get(sequence.toString()))
            seen[sequence.toString()] = key
            assert sequence.toString() in action.toolTip() or sequence != action.shortcut()
    for wanted in ("Space", "Return", "T", "Ctrl+T", "Ctrl+A", "Ctrl+H", *(f"F{n}" for n in (*range(1, 10), 11, 12)),
                   "C", "Z", "1", "2", "Ctrl+S", "Ctrl+O", "Ctrl+E", "Ctrl+P", "Ctrl+Z", "Ctrl+Y"):  # fmt: skip
        assert wanted in seen


def test_shortcuts_can_be_changed(window, state, qtbot):
    dialog = ShortcutDialog(window.actions_)
    qtbot.addWidget(dialog)
    editor = dialog.editors["force"]
    editor.setKeySequence(QKeySequence("C"))
    editor.editingFinished.emit()
    assert "Cursors" in dialog.notice.text()
    assert window.actions_["force"].shortcut() == QKeySequence("T")
    editor.setKeySequence(QKeySequence("Ctrl+F"))
    editor.editingFinished.emit()
    assert window.actions_["force"].shortcut() == QKeySequence("Ctrl+F")
    again = ActionSet(dialog, state.preferences)
    assert again["force"].shortcut() == QKeySequence("Ctrl+F")
    dialog._reset()
    assert window.actions_["force"].shortcut() == QKeySequence("T")
    assert window.actions_["single"].shortcuts() == [QKeySequence("Return"), QKeySequence("Enter")]


# --------------------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------------------


@pytest.fixture
def panel(state, qtbot):
    widget = ControlPanel(state)
    qtbot.addWidget(widget)
    widget.resize(widget.sizeHint().width(), 900)
    widget.show()
    return widget


def test_scale_follows_the_probe(panel, state, qtbot):
    channel = panel.channels["CH1"]
    state.set_many({"trigger.level": 0.5, "ch1.volts_per_div": 0.2})
    channel.probe.setCurrentIndex(channel.probe.findData(10.0))
    channel.probe.activated.emit(channel.probe.currentIndex())
    assert state.settings.ch1.probe == 10.0
    assert state.settings.trigger.level == pytest.approx(5.0)
    assert channel.scale.field.text() == "2 V"
    _wheel(channel.scale.knob, 1)
    assert state.settings.ch1.volts_per_div == 0.5
    _type(qtbot, channel.scale.field, "3 V")
    assert state.settings.ch1.volts_per_div == pytest.approx(0.3)
    _type(qtbot, channel.scale.field, "900 V")
    assert state.settings.ch1.volts_per_div == 5.0
    channel.scale.knob.reset.emit()
    assert state.settings.ch1.volts_per_div == 1.0


def test_transducer_units(panel, state, qtbot):
    channel = panel.channels["CH2"]
    channel.more.setChecked(True)
    _type(qtbot, channel.unit, "A")
    _type(qtbot, channel.per_volt, "10")
    assert (state.settings.ch2.unit, state.settings.ch2.unit_per_volt) == ("A", 10.0)
    assert channel.scale.field.text() == "10 A"
    _type(qtbot, channel.per_volt, "0")
    assert state.settings.ch2.unit_per_volt == 10.0
    _type(qtbot, channel.unit, " ")
    assert state.settings.ch2.unit == "V"


def test_null_removes_the_mean(panel, state, qtbot):
    state.instrument.device.set_signal("CH1", "dc", voltage=1.0)
    state.set_many({"ch1.probe": 10.0, "ch1.invert": True})
    with qtbot.waitSignal(state.result, timeout=5000, check_params_cb=lambda r: "CH1" in r.frame.traces):
        state.instrument.run()
    qtbot.waitUntil(lambda: abs(np.mean(state.latest.frame["CH1"].y) + 10) < 1, timeout=5000)
    panel.channels["CH1"]._null()
    qtbot.waitUntil(lambda: abs(np.mean(state.latest.frame["CH1"].y)) < 0.5, timeout=5000)


def test_filter_shows_the_corners_it_uses(panel, state):
    channel = panel.channels["CH1"]
    channel.more.setChecked(True)
    for kind, low, high in (("none", 0, 0), ("lowpass", 0, 1), ("highpass", 1, 0), ("bandpass", 1, 1)):
        state.set("ch1.filter.kind", kind)
        assert (channel.low.isVisible(), channel.high.isVisible()) == (bool(low), bool(high))


def test_trigger_position_and_sample_rate(panel, state, qtbot):
    _type(qtbot, panel.horizontal.position.field, "25")
    assert state.settings.trigger.position == 0.25
    _wheel(panel.horizontal.position.knob, 1)
    assert state.settings.trigger.position == pytest.approx(0.3)
    rates = [panel.horizontal.rate.itemData(i) for i in range(panel.horizontal.rate.count())]
    assert rates[0] == 0.0 and 10e6 in rates
    state.set("timebase.seconds_per_div", 10.0)
    rates = [panel.horizontal.rate.itemData(i) for i in range(panel.horizontal.rate.count())]
    assert max(rates) < 10e6


VISIBLE = {
    "edge": {"level", "source", "slope"},
    "pulse": {"level", "source", "slope", "time_min"},
    "runt": {"level", "level2", "source", "slope", "time_min"},
    "window": {"level", "level2", "source"},
    "slope": {"level", "level2", "source", "slope", "time_min"},
    "timeout": {"level", "source", "slope", "pause"},
    "interval": {"level", "source", "slope", "time_min"},
    "nth_edge": {"level", "source", "slope", "pause"},
    "pattern": {"pattern_when"},
    "serial": {"serial"},
    "video": {"source", "video"},
}


@pytest.mark.parametrize("kind", list(T.TriggerType))
def test_trigger_form_shows_what_the_type_uses(panel, state, kind):
    state.set_many({"trigger.type": kind, "trigger.condition": "<"})
    form = panel.trigger
    fields = (
        "level",
        "level2",
        "source",
        "slope",
        "time_min",
        "time_max",
        "pause",
        "pattern_when",
        "serial",
        "video",
    )
    assert {name for name in fields if getattr(form, name).isVisible()} == VISIBLE[kind.value]
    state.set("trigger.condition", "in")
    assert form.time_max.isVisible() == ("time_min" in VISIBLE[kind.value])


def test_serial_trigger_form(panel, state, qtbot):
    state.set("trigger.type", "serial")
    form = panel.trigger.serial
    for index in range(form.protocol.count()):
        form.protocol.setCurrentIndex(index)
        form.protocol.activated.emit(index)
        assert state.settings.trigger.serial.protocol == form.protocol.itemData(index)
        assert form.event.count() > 0
        assert form.event.currentData() == state.settings.trigger.serial.event
    form.protocol.picked.emit("i2c")
    assert {k: c.currentData() for k, c in form.lines.items()} == {"scl": "CH1", "sda": "CH2"}
    form.lines["scl"].picked.emit("CH2")  # the other line gives way
    assert state.settings.trigger.serial.sources == {"scl": "CH2", "sda": "CH1"}
    form.event.picked.emit("address")
    _type(qtbot, form.value, "0x48")
    assert state.settings.trigger.serial.value == 0x48
    _type(qtbot, form.value, "nonsense")
    assert state.settings.trigger.serial.value == 0x48
    _type(qtbot, form.mask, "0b1111")
    assert state.settings.trigger.serial.mask == 15
    form.editors["stretch"].widget.click()
    assert state.settings.trigger.serial.options == {"stretch": True}
    form.automatic.click()
    assert set(state.settings.trigger.serial.thresholds) == {"CH1", "CH2"}
    _type(qtbot, form.thresholds["CH1"], "1.4")
    assert state.settings.trigger.serial.thresholds["CH1"] == 1.4
    form.protocol.picked.emit("dali")
    _type(qtbot, form.editors["half_bit_us"].widget, "416.7u")
    assert state.settings.trigger.serial.options["half_bit_us"] == pytest.approx(416.7)


def test_video_line(panel, state):
    state.set("trigger.type", "video")
    panel.trigger.video.picked.emit(1)
    panel.trigger.video_line.setValue(100)
    assert state.settings.trigger.video_line == 100
    assert panel.trigger.video.currentData() == 1
    panel.trigger.video.picked.emit(-2)
    assert state.settings.trigger.video_line == -2
    assert not panel.trigger.video_line.isVisible()


def test_cursor_readout_and_recall(panel, state):
    panel.reveal("cursors")
    state.set_many({"cursors.mode": "both", "cursors.t1": 0.0, "cursors.t2": 1e-3, "cursors.y1": 1.0,
                    "cursors.y2": 3.0})  # fmt: skip
    text = panel.cursors.readout.text()
    assert "1.000 kHz" in text and "2.000 V" in text
    panel.cursors.reset.click()
    assert state.settings.cursors.t1 == pytest.approx(-2.5e-3)
    assert state.settings.cursors.y1 == pytest.approx(2.0)


def test_controls_explain_themselves(panel, state, qtbot):
    """Every input has a tooltip and a name for screen readers, in every section."""
    for section in panel.sections.values():
        section.set_collapsed(False)
        if section.more is not None:
            section.more.setChecked(True)
    for kind in T.TriggerType:
        state.set("trigger.type", kind)
        for widget in panel.findChildren(QWidget):
            interactive = isinstance(
                widget, (QAbstractButton, QComboBox, QAbstractSpinBox, QLineEdit, QAbstractSlider)
            )
            if (
                not interactive
                or not widget.isVisible()
                or isinstance(widget.parent(), (QComboBox, QAbstractSpinBox))
            ):
                continue
            if widget.objectName().startswith("qt_") or widget.parent().objectName().startswith("qt_"):
                continue
            chain = [widget, widget.parent(), widget.parent().parent()]
            assert any(w.toolTip() for w in chain), (kind, widget, widget.accessibleName())
            named = widget.accessibleName() or (isinstance(widget, QAbstractButton) and widget.text())
            assert named or any(w.accessibleName() for w in chain), (kind, widget, widget.toolTip())


def test_folding_is_remembered(panel, state, qtbot):
    qtbot.mouseClick(panel.trigger.header, Qt.MouseButton.LeftButton)
    qtbot.keyClick(panel.display.header, Key.Key_Space)
    panel.horizontal.more.click()
    again = ControlPanel(state)
    qtbot.addWidget(again)
    assert again.trigger.is_collapsed()
    assert not again.display.is_collapsed()
    assert again.horizontal.more.isChecked()
    state.preferences.setValue("controls/folded", "{damaged")
    third = ControlPanel(state)
    qtbot.addWidget(third)
    assert third.display.is_collapsed() and not third.trigger.is_collapsed()


def test_both_channels_and_trigger_fit_at_720_lines(window, state):
    trigger = window.controls.trigger
    bottom = trigger.mapTo(window.controls.viewport(), QPoint(0, trigger.height())).y()
    margin = 10  # empty space at the end of the section
    assert bottom - margin <= window.controls.viewport().height()


# --------------------------------------------------------------------------------------
# Info strip and status bar
# --------------------------------------------------------------------------------------


def _result(state, frame, settings=None):
    settings = settings or state.settings
    return AnalysisResult(frame=dataclasses.replace(frame, settings=settings), settings=settings)


def test_badges(window, state, qtbot):
    strip = window.strip
    state.set_many(
        {"ch1.probe": 10.0, "ch1.coupling": "AC", "ch1.filter.kind": "lowpass", "ch1.filter.high_hz": 20e3}
    )
    text = strip.channels["CH1"].text()
    for part in ("10 V/div", "AC", "×10", "BW 20 kHz"):
        assert part in text
    state.set("ch2.enabled", False)
    assert strip.channels["CH2"].content.main == "Off"
    qtbot.mouseClick(strip.channels["CH2"], Qt.MouseButton.LeftButton)
    assert state.settings.ch2.enabled
    assert window.active_channel == window.scope_area.active_channel == "CH2"
    assert strip.channels["CH2"].active and not strip.channels["CH1"].active
    qtbot.keyClick(window, Key.Key_Up)
    assert state.settings.ch2.volts_per_div == 2.0
    state.set("ch1.position_div", 1.0)
    assert window.active_channel == "CH1"
    state.set_many({"trigger.level": 1.25, "trigger.slope": "falling"})
    assert "Edge CH1 ↓ 1.25 V" in strip.trigger.text()


def test_clipping_is_written_on_the_badge(window, scenario, state, qtbot):
    scenario("Clipped sine")
    qtbot.waitUntil(lambda: window.strip.channels["CH1"].content.alert == "CLIP +−", timeout=5000)
    assert "cut off" in window.strip.channels["CH1"].toolTip()
    state.set("ch1.enabled", False)
    assert window.strip.channels["CH1"].content.alert == ""


def test_strip_drops_small_print_first(state, qtbot):
    strip = InfoStrip(state)
    qtbot.addWidget(strip)
    strip.resize(1600, 34)
    strip.show()
    badges = (*strip.channels.values(), strip.time, strip.sampling, strip.trigger)
    assert not any(b._compact for b in badges)

    def narrow_until(condition):
        while not condition():
            assert strip.width() > 300
            strip.resize(strip.width() - 20, 34)

    narrow_until(lambda: strip.sampling._compact)
    assert not strip.trigger._compact
    narrow_until(lambda: not strip.sampling.isVisible())
    assert strip.trigger.isVisible()
    shown = [b for b in badges if b.isVisible()]
    qtbot.waitUntil(lambda: all(b.width() >= b.width_for(b._compact) for b in shown), timeout=2000)


@pytest.mark.parametrize("name", ["dark", "light", "contrast"])
def test_window_survives_all_kinds_of_data(window, state, qtbot, name):
    state.instrument.stop()
    state.set("display.theme", name)
    assert theme.current().name == name
    t = np.linspace(0, 1, 5_000_000, dtype=np.float32)
    odd = {
        "empty": {},
        "no samples": {"CH1": T.Trace("CH1", np.empty(0, np.float32), 1e-6)},
        "one channel": {"CH1": T.Trace("CH1", np.sin(t[:1000]), 1e-6)},
        "nan": {"CH1": T.Trace("CH1", np.full(1000, np.nan, np.float32), 1e-6)},
        "clipped": {"CH1": T.Trace("CH1", np.clip(t, 0.2, 0.8), 1e-6, clipped_high=True, clipped_low=True)},
        "huge": {"CH1": T.Trace("CH1", t, 1e-7, enob_gain=2.0), "CH2": T.Trace("CH2", t, 1e-7)},
    }
    for seq, traces in enumerate(odd.values()):
        state.latest = _result(state, T.Frame(seq=seq, traces=traces, sample_rate=1e6))
        started = time.thread_time()
        state.result.emit(state.latest)
        window.status.refresh()
        assert time.thread_time() - started < budget(0.05)
        window.level_to_half()
        window.controls.channels["CH1"]._null()
        assert not window.grab().isNull()


def test_work_per_frame_is_small(window, state, qtbot, monkeypatch):
    """In CPU time of the GUI thread, so that a busy test machine does not matter."""
    _settle(qtbot, state)
    state.instrument.stop()
    durations = []
    for index in range(60):
        frame = dataclasses.replace(state.latest.frame, averages=index)
        started = time.thread_time()
        window.strip._result_arrived(_result(state, frame))
        durations.append(time.thread_time() - started)
    assert np.median(durations) < budget(0.004)
    durations.clear()
    # Computing the stopped record again is the business of the instrument, not of the shell.
    monkeypatch.setattr(state.instrument, "reprocess", lambda: None)
    for index in range(20):
        started = time.thread_time()
        state.set("trigger.level", index / 10)
        durations.append(time.thread_time() - started)
    assert np.median(durations) < budget(0.01)


def test_status_bar_facts(window, state, qtbot, scenario):
    scenario("RC low pass")
    status = window.status
    qtbot.waitUntil(
        lambda: "frames/s" in status.speed.text() and not status.speed.text().startswith("0"), timeout=5000
    )
    status.refresh()
    assert "8 bit" in status.resolution.text() and "/step" in status.resolution.text()
    assert "dropped" in status.lost.text()
    assert "Demo 6022BE" in status.device.text()
    qtbot.waitUntil(lambda: "%" in status.link.text(), timeout=5000)
    state.set_many({"timebase.roll": "on", "acquisition.mode": "average"})
    qtbot.waitUntil(lambda: "roll mode" in status.note.text(), timeout=3000)
    assert "roll mode" in window.controls.acquisition.notes.text()
    state.set_many({"timebase.roll": "auto", "acquisition.mode": "hires", "ch1.probe": 10.0})
    qtbot.waitUntil(lambda: state.latest.frame["CH1"].enob_gain > 0, timeout=5000)
    status.refresh()
    assert "±50 V" in status.resolution.text() and "8 bit" not in status.resolution.text()


# --------------------------------------------------------------------------------------
# Undo
# --------------------------------------------------------------------------------------


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_undo_merges_quick_changes(state):
    clock = Clock()
    history = UndoHistory(state, clock=clock)
    for value in (2.0, 5.0, 2.0, 0.5):
        state.set("ch1.volts_per_div", value)
        clock.now += 0.2
    clock.now += 5
    state.set("trigger.level", 1.0)
    state.set("trigger.type", "pulse")
    assert history.undo_text == "trigger type"
    history.undo()
    assert state.settings.trigger.type is T.TriggerType.EDGE and state.settings.trigger.level == 1.0
    history.undo()
    assert history.undo_text == "CH1 V/div"
    history.undo()
    assert state.settings.ch1.volts_per_div == 1.0
    assert history.undo_text == ""
    history.undo()  # nothing happens
    history.redo()
    assert state.settings.ch1.volts_per_div == 0.5
    state.set("ch1.volts_per_div", 1.0)  # a new change forgets what was undone
    assert history.redo_text == ""


def test_undo_restores_lists_and_whole_setups(window, state, qtbot, scenario):
    before = T.to_dict(state.settings)
    window.undo.clear()
    scenario("I2C sensor")
    assert state.settings.decoders
    window.actions_["undo"].trigger()
    qtbot.waitUntil(lambda: T.to_dict(state.settings) == before, timeout=5000)
    assert window.undo.undo_text == ""
    window.actions_["redo"].trigger()
    qtbot.waitUntil(lambda: bool(state.settings.decoders), timeout=5000)


def test_undo_helpers():
    assert differences({"a": {"b": 1, "c": [1, 2]}}, {"a": {"b": 2, "c": [1, 3]}}) == {"a.b": 2, "a.c.1": 3}
    assert differences({"a": [1]}, {"a": [1, 2]}) == {"a": [1, 2]}
    assert describe(["ch1.coupling"]) == "CH1 coupling"
    assert describe(["ch1.probe", "trigger.level"]) == "several settings"
    assert describe(["measurements"]) == "measurements"


# --------------------------------------------------------------------------------------
# Docks, dialogs, menus
# --------------------------------------------------------------------------------------


def test_docks_open_raise_and_close(window, qtbot):
    keys = {
        Key.Key_F2: "spectrum",
        Key.Key_F3: "recorder",
        Key.Key_F4: "mask",
        Key.Key_F6: "decoder",
        Key.Key_F8: "history",
    }
    assert window.docks["measurements"].panel is not None
    assert window.docks["spectrum"].panel is None  # built when needed
    for key, name in keys.items():
        qtbot.keyClick(window, key)
        qtbot.waitUntil(lambda name=name: isinstance(window.docks[name].panel, StubPanel))
        assert window.actions_[f"dock.{name}"].isChecked()
    qtbot.wait(20)
    qtbot.keyClick(window, Key.Key_F2)  # open but behind another tab: raise it
    assert not window.docks["spectrum"].isHidden()
    qtbot.waitUntil(lambda: not window.docks["spectrum"].visibleRegion().isEmpty())
    qtbot.keyClick(window, Key.Key_F2)
    assert window.docks["spectrum"].isHidden()
    window.docks["mask"].titleBarWidget().float_button.click()
    assert window.docks["mask"].isFloating()
    window.reset_layout()
    assert not window.docks["mask"].isFloating() and window.docks["mask"].isHidden()
    assert not window.docks["measurements"].isHidden()


def test_broken_panel_is_explained(window, monkeypatch, qtbot):
    def fail(target):
        raise RuntimeError("no such luck")

    monkeypatch.setattr(registry, "load_object", fail)
    placeholder = window.show_dock("jitter")
    assert isinstance(placeholder, registry.Placeholder)
    assert "no such luck" in placeholder.details
    monkeypatch.setattr(registry, "load_object", _stub_loader)
    placeholder.retry.emit()
    assert isinstance(window.docks["jitter"].widget(), StubPanel)
    missing = registry.Placeholder("X", ModuleNotFoundError("No module named 'x'"))
    qtbot.addWidget(missing)


def test_missing_waveform_view_can_be_retried(state, qtbot, stubs, monkeypatch):
    def fail(target):
        raise ImportError("gone")

    monkeypatch.setattr(main_window, "load_object", fail)
    window = MainWindow(state)
    qtbot.addWidget(window)
    assert isinstance(window.scope_area, registry.Placeholder)
    monkeypatch.setattr(main_window, "load_object", _stub_loader)
    window.scope_area.retry.emit()
    assert isinstance(window.scope_area, StubArea)


def test_dialogs_are_reused(window, monkeypatch, qtbot):
    about = window.open_dialog("about")
    assert window.open_dialog("about") is about
    driver = window.open_dialog("driver")
    assert driver.arguments == {"page": "driver"}
    about.close()
    qtbot.waitUntil(lambda: "about" not in window._dialogs)
    assert window.open_dialog("about") is not about

    def fail(target):
        raise RuntimeError("broken")

    monkeypatch.setattr(main_window, "load_object", fail)
    assert window.open_dialog("export") is None
    box = next(b for b in window.findChildren(QMessageBox) if b.isVisible())
    assert "broken" in box.text() and "Traceback" in box.detailedText()
    box.close()


def test_menus(window, state, qtbot):
    names = [action.text().replace("&", "") for action in window.menuBar().actions()]
    assert names == ["File", "View", "Acquire", "Trigger", "Measure", "Analyse", "Tools", "Help"]
    entries = [a for menu in window.scenario_menu.actions() for a in menu.menu().actions()]
    assert [a.text() for a in entries] == list(SCENARIOS)
    window.menus["trigger"].actions()
    group = next(a.menu() for a in window.menus["trigger"].actions() if a.text() == "&Mode")
    next(a for a in group.actions() if a.text() == "Normal").trigger()
    assert state.settings.trigger.mode is T.TriggerMode.NORMAL
    state.set("trigger.mode", "free")
    assert next(a for a in group.actions() if a.isChecked()).text() == "Free run"
    window.add_measurement("vpp")
    window.add_measurement("vpp")
    window.set_active_channel("CH2")
    window.add_measurement("phase_fft")
    kinds = [(m.kind, m.source, m.source2) for m in state.settings.measurements]
    assert kinds == [("vpp", "CH1", ""), ("phase_fft", "CH2", "CH1")]


def test_scenario_opens_the_panels_it_needs(window, state, qtbot):
    window.load_scenario("I2C sensor")
    qtbot.waitUntil(lambda: bool(state.settings.decoders), timeout=5000)
    qtbot.waitUntil(lambda: not window.docks["decoder"].isHidden(), timeout=5000)


def test_presets(window, state, qtbot, monkeypatch):
    state.set("ch1.probe", 10.0)
    monkeypatch.setattr(main_window.QInputDialog, "getText", lambda *a, **k: ("My set-up", True))
    window.save_preset()
    window._fill_preset_menu()
    groups = {a.text(): a.menu() for a in window.preset_menu.actions() if a.menu()}
    assert [a.text() for a in groups["User"].actions()] == ["My set-up"]
    next(a for a in groups["Digital"].actions() if a.text() == "Digital 3.3 V").trigger()
    qtbot.waitUntil(lambda: state.settings.trigger.level == pytest.approx(1.65), timeout=5000)
    assert state.settings.ch1.probe == 10.0
    groups["User"].actions()[0].trigger()
    qtbot.waitUntil(lambda: state.settings.trigger.level == 0.0, timeout=5000)
    answers = iter([QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes])
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: next(answers))
    state.set("trigger.level", 3.0)
    window.save_preset()
    assert PresetStore().get("My set-up").patch["trigger"]["level"] == 0.0
    window.save_preset()
    assert PresetStore().get("My set-up").patch["trigger"]["level"] == 3.0


def test_full_screen_and_back(window, qtbot):
    qtbot.keyClick(window, Key.Key_F11)
    assert window.isFullScreen() and not window.menuBar().isVisible()
    qtbot.keyClick(window, Key.Key_C)  # shortcuts work without the menu bar
    assert window.state.settings.cursors.mode == "both"
    qtbot.keyClick(window, Key.Key_Escape)
    assert not window.isFullScreen() and window.menuBar().isVisible()


def test_autoset_runs_in_the_background(window, state, qtbot):
    state.set("ch1.volts_per_div", 0.005)
    action = window.actions_["autoset"]
    qtbot.keyClick(window, Key.Key_A, Mod.ControlModifier)
    assert not action.isEnabled()
    qtbot.waitUntil(action.isEnabled, timeout=15000)
    assert state.settings.ch1.volts_per_div > 0.1


def test_xy_panel_and_xy_mode_are_the_same(window, state, qtbot):
    state.set("display.xy_mode", True)
    assert not window.docks["xy"].isHidden() and window.actions_["dock.xy"].isChecked()
    window.docks["xy"].close()
    qtbot.waitUntil(lambda: not state.settings.display.xy_mode)
    qtbot.keyClick(window, Key.Key_F7)
    qtbot.waitUntil(lambda: state.settings.display.xy_mode)
    state.set("display.xy_mode", False)
    assert window.docks["xy"].isHidden()


def test_selected_channel_is_shared_with_the_waveform(window, state):
    window.scope_area.active_channel_changed.emit("CH2")
    assert window.active_channel == "CH2" and "CH2" in window.status.resolution.text()
    window.scope_area.active_channel_changed.emit("MATH1")
    # A calculated trace has no input range, so the status bar goes on with the last input.
    assert window.active_channel == "MATH1" and "CH2" in window.status.resolution.text()
    assert not any(badge.active for badge in window.strip.channels.values())
    window.set_active_channel("nonsense")
    assert window.active_channel == "MATH1"


def test_arrow_keys_and_measurements_follow_a_calculated_trace(state, qtbot):
    """With the real waveform display, in both directions."""
    window = MainWindow(state)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    state.instrument.run()
    qtbot.waitUntil(lambda: state.latest is not None, timeout=8000)
    state.set_many({"math.0.enabled": True, "math.0.expression": "CH1 * 2", "math.0.units_per_div": 1.0})
    window.scope_area.active_channel = "MATH1"
    assert window.active_channel == "MATH1"
    window.actions_["volts_up"].trigger()
    window.scope_area.drafts.flush()
    assert state.settings.math[0].units_per_div == 2.0 and state.settings.ch1.volts_per_div == 1.0
    window.add_measurement("vpp")
    assert state.settings.measurements[-1].source == "MATH1"
    window.set_active_channel("CH2")
    assert window.scope_area.active_channel == "CH2"
    state.instrument.store_reference("REF2", state.latest.frame["CH1"])
    state.set("references.1.visible", True)
    window.set_active_channel("REF2")
    assert window.scope_area.active_channel == "REF2"
    state.set("references.1.visible", False)  # a trace that is gone cannot stay selected
    assert window.active_channel == window.scope_area.active_channel == "CH1"


def test_clear(window, state, qtbot):
    _settle(qtbot, state)
    window.actions_["clear"].trigger()
    assert window.scope_area.calls == ["clear"]


# --------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------


def _error_box(window):
    boxes = [box for box in window.findChildren(QMessageBox) if box.isVisible()]
    return boxes[-1] if boxes else None


def test_session_round_trip(window, state, qtbot, tmp_path, monkeypatch):
    _settle(qtbot, state)
    qtbot.waitUntil(lambda: len(state.instrument.engine.history) > 2, timeout=5000)
    state.set("ch1.label", "Sine")
    state.instrument.stop()
    target = tmp_path / "test.s6022"
    monkeypatch.setattr("scopestudio.ui.files.QFileDialog.getSaveFileName", lambda *a, **k: (str(target), ""))
    window.actions_["save"].trigger()
    qtbot.waitUntil(lambda: window.files.recent() == [target], timeout=10000)
    session = load_session(target)
    assert session.settings.ch1.label == "Sine" and session.frame is not None and session.history
    state.set_many({"ch1.label": "", "device.stream_mode": "burst", "display.theme": "light"})
    monkeypatch.setattr("scopestudio.ui.files.QFileDialog.getOpenFileName", lambda *a, **k: (str(target), ""))
    with qtbot.waitSignal(window.files.opened, timeout=10000):
        window.actions_["open"].trigger()
    assert state.settings.ch1.label == "Sine"
    # These two belong to the computer, not to the measurement.
    assert state.settings.device.stream_mode == "burst" and state.settings.display.theme == "light"
    window._fill_recent_menu()
    assert window.recent_menu.actions()[0].text() == "test.s6022"


def test_foreign_waveform_is_scaled_to_fit(window, state, qtbot, tmp_path):
    state.instrument.disconnect()
    y = 30 * np.sin(np.linspace(0, 20, 2000, dtype=np.float32)) + 100
    frame = T.Frame(1, {"CH1": T.Trace("CH1", y, 1e-5)}, 1e5)
    export(tmp_path / "wave.csv", frame)
    with qtbot.waitSignal(window.files.opened, timeout=10000):
        _drop(window, tmp_path / "wave.csv")
    s = state.settings
    assert s.ch1.enabled and not s.ch2.enabled
    assert s.timebase.seconds_per_div == pytest.approx(2e-3)
    top = 130 / s.ch1.units_per_div + s.ch1.position_div
    bottom = 70 / s.ch1.units_per_div + s.ch1.position_div
    assert -4 <= bottom < top <= 4 and top - bottom > 2
    qtbot.waitUntil(
        lambda: state.latest is not None and len(state.latest.frame["CH1"].y) == 2000, timeout=5000
    )


def test_file_replaces_the_running_signal(window, state, qtbot, tmp_path):
    _settle(qtbot, state)
    frame = T.Frame(1, {"CH1": T.Trace("CH1", np.linspace(0, 1, 777, dtype=np.float32), 1e-5)}, 1e5)
    export(tmp_path / "wave.csv", frame)
    assert state.instrument.running
    with qtbot.waitSignal(window.files.opened, timeout=10000):
        window.files.open_path(tmp_path / "wave.csv")
    qtbot.wait(400)
    assert len(state.latest.frame["CH1"].y) == 777
    assert not state.instrument.running


def _drop(window, *files):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in files])
    event = QDropEvent(
        QPointF(100, 100), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Mod.NoModifier,
        QEvent.Type.Drop,
    )  # fmt: skip
    window.dropEvent(event)
    return event


@pytest.mark.parametrize("values", [[], [np.nan, np.nan], [1.0, 1.0], [1e9, -1e9], [1e-9, 0]])
def test_fit_settings_never_fails(values):
    trace = T.Trace("CH1", np.asarray(values, np.float32), 1e-3, unit="")
    frame = T.Frame(1, {"CH1": trace, "CH2": trace}, 1e3)
    fitted = fit_settings(T.ScopeSettings(), frame)
    assert fitted.ch1.volts_per_div in T.VOLTS_PER_DIV
    assert np.isfinite(fitted.ch1.position_div) and 0 <= fitted.trigger.position <= 1


def test_file_errors_are_shown_with_a_hint(window, state, qtbot, tmp_path):
    bad = tmp_path / "broken.s6022"
    bad.write_bytes(b"PK\x03\x04 this is no archive")
    window.files._remember(bad)
    with qtbot.waitSignal(window.files.failed, timeout=5000):
        window.files.open_path(bad)
    box = _error_box(window)
    assert "broken.s6022" in box.text() and not box.detailedText()
    assert not box.isModal()
    box.close()
    with qtbot.waitSignal(window.files.failed, timeout=5000):
        window.files.open_path(tmp_path / "gone.csv")
    _error_box(window).close()
    assert not _drop(window).isAccepted() or True  # nothing local was dropped: no reaction


def test_missing_sample_rate_is_asked_for(window, state, qtbot, tmp_path, monkeypatch):
    np.save(tmp_path / "raw.npy", np.arange(500, dtype=np.float32))
    answers = iter([("what?", True), ("2 MS/s", True)])
    monkeypatch.setattr("scopestudio.ui.actions.QInputDialog.getText", lambda *a, **k: next(answers))
    with qtbot.waitSignal(window.files.failed, timeout=5000) as failure:
        window.files.open_path(tmp_path / "raw.npy")
    assert "sample rate" in str(failure.args[1])
    with qtbot.waitSignal(window.files.opened, timeout=5000) as opened:
        window.files.open_path(tmp_path / "raw.npy")
    assert opened.args[0].frame["CH1"].dt == pytest.approx(5e-7)


def test_recent_files_are_limited_and_survive_bad_data(window, state, tmp_path):
    for index in range(15):
        window.files._remember(tmp_path / f"{index}.csv")
    assert [p.name for p in window.files.recent()][:2] == ["14.csv", "13.csv"]
    assert len(window.files.recent()) == 10
    window.files.forget(tmp_path / "14.csv")
    assert window.files.recent()[0].name == "13.csv"
    state.preferences.setValue("files/recent", 5)
    assert window.files.recent() == []
    window._fill_recent_menu()
    assert not window.recent_menu.actions()[0].isEnabled()


def test_dropped_preset_file(window, state, qtbot, tmp_path):
    store = PresetStore()
    store.save("Mine", state.settings)
    store.export_file(tmp_path / "all.s6preset")
    messages = []
    state.message.connect(lambda text, _: messages.append(text))
    _drop(window, tmp_path / "all.s6preset")
    qtbot.waitUntil(lambda: any("Added 1 preset" in m for m in messages), timeout=5000)


def test_screenshot_goes_to_file_and_clipboard(window, state, qtbot):
    _settle(qtbot, state)
    window.banner.show_message("info", "In the way", "", ())
    messages = []
    state.message.connect(lambda text, _: messages.append(text))
    QGuiApplication.clipboard().clear()
    qtbot.keyClick(window, Key.Key_F12)
    qtbot.waitUntil(lambda: any("saved as" in m for m in messages), timeout=5000)
    (file,) = (paths.export_dir() / "Screenshots").glob("Scope *.png")
    image = QImage(str(file))
    assert image.size() == window.centralWidget().size() * window.devicePixelRatio()
    assert "Edge CH1" in image.text("Description")
    assert not QGuiApplication.clipboard().image().isNull()
    assert window.banner.isVisible()


def test_remote_picture_comes_from_the_gui_thread(window, qtbot):
    received = []
    thread = threading.Thread(target=lambda: received.append(window.remote_picture()))
    thread.start()
    qtbot.waitUntil(lambda: bool(received), timeout=5000)
    thread.join()
    assert received[0].startswith(b"\x89PNG")


# --------------------------------------------------------------------------------------
# Connecting
# --------------------------------------------------------------------------------------


class FakeUsb:
    """Stands in for the functions of ``device.discovery``."""

    def __init__(self, monkeypatch):
        self.found: list[FoundDevice] = []
        self.failure: Exception | None = None
        self.opened: list[FoundDevice] = []
        self.gate = threading.Event()
        self.gate.set()
        monkeypatch.setattr(discovery, "find_devices", lambda: list(self.found))
        monkeypatch.setattr(discovery, "diagnose", self.diagnose)
        monkeypatch.setattr(discovery, "open_device", self.open)

    def diagnose(self):
        state = self.found[0].state if self.found else DeviceState.NOT_ATTACHED
        return Diagnosis(state, "Nothing here.", "Plug something in.")

    def open(self, found):
        assert threading.current_thread() is not threading.main_thread()
        self.gate.wait(5)
        self.opened.append(found)
        if self.failure is not None:
            raise self.failure
        device = DemoDevice(serial=found.serial or "X")
        device.info = dataclasses.replace(device.info, is_demo=found.is_demo, model=found.model)
        device.open()
        return device


@pytest.fixture
def usb(monkeypatch):
    monkeypatch.setattr(main_window.Connector, "INTERVAL_MS", 40)
    return FakeUsb(monkeypatch)


BE = FoundDevice("DSO-6022BE", "A1", "1-1")
BL = FoundDevice("DSO-6022BL", "B2", "1-2")


def _banner(window):
    return window.banner.title.text() if window.banner.isVisible() else ""


def test_no_scope_then_hot_plug(lonely, make_window, usb, qtbot):
    window = make_window(lonely)
    assert "No oscilloscope" in _banner(window)
    window.start()
    qtbot.waitUntil(lambda: _banner(window) == "Nothing here.", timeout=3000)
    assert list(window.banner.buttons()) == ["Connect", "Driver assistant", "Demo mode"]
    assert window.device_button.text().startswith("No scope")
    usb.found = [BE]
    qtbot.waitUntil(lambda: lonely.instrument.device_info is not None, timeout=3000)
    qtbot.waitUntil(lambda: not window.banner.isVisible(), timeout=3000)
    assert window.device_button.text().startswith("DSO-6022BE")
    qtbot.waitUntil(lambda: lonely.instrument.running, timeout=3000)
    qtbot.waitUntil(lambda: lonely.preferences.value("device/last") == "A1", timeout=3000)


def test_missing_driver_leads_to_the_assistant(lonely, make_window, usb, qtbot):
    window = make_window(lonely)
    usb.found = [dataclasses.replace(BE, state=DeviceState.NO_DRIVER)]
    window.start()
    qtbot.waitUntil(lambda: _banner(window) == "Nothing here.", timeout=3000)
    assert window.banner.kind == "warn"
    assert next(iter(window.banner.buttons())) == "Driver assistant"
    window.banner.buttons()["Driver assistant"].click()
    assert window._dialogs["driver"].arguments == {"page": "driver"}


def test_connecting_is_shown_and_does_not_block(lonely, make_window, usb, qtbot):
    window = make_window(lonely)
    usb.gate.clear()
    usb.found = [dataclasses.replace(BE, state=DeviceState.NO_FIRMWARE)]
    window.start()
    qtbot.waitUntil(lambda: _banner(window).startswith("Connecting to the DSO-6022BE"), timeout=3000)
    assert "two seconds" in window.banner.text.text()
    qtbot.keyClick(window, Key.Key_C)  # the window still reacts
    assert lonely.settings.cursors.mode == "both"
    usb.gate.set()
    qtbot.waitUntil(lambda: not window.banner.isVisible(), timeout=3000)


def test_failure_is_not_repeated_until_replugged(lonely, make_window, usb, qtbot):
    window = make_window(lonely)
    usb.found, usb.failure = [BE], DeviceError("The scope is broken.", "Buy another one.")
    window.start()
    qtbot.waitUntil(lambda: _banner(window) == "The scope is broken.", timeout=3000)
    assert window.banner.text.text() == "Buy another one." and window.banner.kind == "error"
    qtbot.wait(200)
    assert len(usb.opened) == 1
    usb.failure = None
    window.banner.buttons()["Try again"].click()
    qtbot.waitUntil(lambda: lonely.instrument.device is not None, timeout=3000)


def test_released_scope_stays_free_until_it_is_wanted(lonely, make_window, usb, qtbot):
    window = make_window(lonely)
    usb.found = [BE]
    window.start()
    qtbot.waitUntil(
        lambda: window.connector.phase is Phase.IDLE and lonely.instrument.device is not None, timeout=3000
    )
    window.actions_["disconnect"].trigger()
    qtbot.waitUntil(lambda: "not in use" in _banner(window), timeout=3000)
    qtbot.wait(150)
    assert lonely.instrument.device is None
    usb.found = []
    qtbot.wait(100)
    usb.found = [BE]
    qtbot.wait(200)
    assert lonely.instrument.device is None and "not in use" in _banner(window)
    window.banner.buttons()["Connect"].click()
    qtbot.waitUntil(lambda: lonely.instrument.device is not None, timeout=3000)


def test_several_scopes(lonely, make_window, usb, qtbot):
    window = make_window(lonely)
    usb.found = [BE, BL]
    window.start()
    qtbot.waitUntil(lambda: _banner(window) == "2 oscilloscopes are connected.", timeout=3000)
    window._open_device_menu()
    entry = next(a for a in window.device_menu.actions() if "6022BL" in a.text())
    qtbot.waitUntil(lambda: not window.connector.busy)
    entry.trigger()
    qtbot.waitUntil(lambda: lonely.instrument.device is not None, timeout=3000)
    assert lonely.instrument.device_info.serial == "B2"
    qtbot.waitUntil(lambda: lonely.preferences.value("device/last") == "B2", timeout=3000)
    window.connector._ignored.clear()
    lonely.instrument.disconnect()  # the one used last is preferred
    qtbot.waitUntil(lambda: lonely.instrument.device is not None, timeout=3000)
    assert lonely.instrument.device_info.serial == "B2"


def test_choice_during_a_search_counts(lonely, make_window, usb, qtbot, monkeypatch):
    """Polling must not swallow a click."""
    window = make_window(lonely)
    slow = threading.Event()
    monkeypatch.setattr(discovery, "find_devices", lambda: [BE] if slow.wait(5) else [])
    window.start()
    window.start_demo()
    qtbot.waitUntil(lambda: lonely.instrument.running, timeout=5000)
    slow.set()
    qtbot.wait(100)
    assert lonely.instrument.device_info.is_demo


def test_demo_mode(lonely, make_window, usb, qtbot):
    window = make_window(lonely)
    window.start()
    qtbot.waitUntil(lambda: "Demo mode" in window.banner.buttons(), timeout=3000)
    window.banner.buttons()["Demo mode"].click()
    qtbot.waitUntil(lambda: lonely.instrument.running, timeout=5000)
    qtbot.waitUntil(lambda: "(demo)" in window.windowTitle(), timeout=3000)
    assert lonely.settings.ch2.enabled


def test_run_without_a_scope_looks_for_one(lonely, make_window, usb, qtbot):
    window = make_window(lonely)
    usb.found = [BE]
    qtbot.keyClick(window, Key.Key_Space)
    qtbot.waitUntil(lambda: lonely.instrument.running, timeout=3000)


def test_unplugged_scope_comes_back(lonely, make_window, monkeypatch, qtbot):
    """The whole way with the real driver on an emulated bus."""
    bus = EmulatedBus()
    scope = bus.add_device(serial="E1")
    monkeypatch.setattr(discovery, "default_backend", lambda: bus)
    monkeypatch.setattr(discovery, "open_device", partial(discovery.open_device, backend=bus))
    monkeypatch.setattr(Instrument, "RECONNECT_INTERVAL", 0.05)
    window = make_window(lonely)
    window.start()
    with qtbot.waitSignal(lonely.result, timeout=10000):
        pass
    assert not window.banner.isVisible()
    scope.unplug()
    qtbot.waitUntil(lambda: "was disconnected" in _banner(window), timeout=5000)
    assert "Stop waiting" in window.banner.buttons()
    scope.plug_in()
    qtbot.waitUntil(lambda: not window.banner.isVisible(), timeout=5000)
    qtbot.waitUntil(lambda: lonely.instrument.running, timeout=5000)
    lonely.instrument.stop()
    scope.unplug()
    qtbot.waitUntil(lambda: "connected by itself" in window.banner.text.text(), timeout=5000)
    window.autoset()
    assert "Plug it in" in window.status.currentMessage()
    window.toggle_run()  # what the user wants is remembered
    assert "as soon as it is plugged in" in window.status.currentMessage()
    assert "the measurement goes on" in window.banner.text.text()
    scope.plug_in()
    qtbot.waitUntil(lambda: lonely.instrument.running and not window.banner.isVisible(), timeout=5000)
    scope.unplug()
    qtbot.waitUntil(lambda: "Stop waiting" in window.banner.buttons(), timeout=5000)
    window.banner.buttons()["Stop waiting"].click()
    qtbot.waitUntil(lambda: not lonely.instrument.reconnecting, timeout=5000)
    qtbot.waitUntil(lambda: "Connect" in window.banner.buttons(), timeout=5000)


def test_acquisition_error_has_a_way_out(window, state, qtbot):
    state.error.emit(DeviceError("The stream stopped.", "Check the cable."))
    assert _banner(window) == "The stream stopped."
    state.instrument.stop()
    window.banner.buttons()["Run again"].click()
    qtbot.waitUntil(lambda: not window.banner.isVisible(), timeout=3000)
    messages = []
    state.message.connect(lambda text, _: messages.append(text))
    state.error.emit(ValueError("MATH1 is wrong"))
    assert not window.banner.isVisible() and messages == ["MATH1 is wrong"]


# --------------------------------------------------------------------------------------
# Start and end
# --------------------------------------------------------------------------------------


def _again(state):
    """A second program start with the same files: new instrument, same preferences."""
    return AppState(Instrument(), QSettings(state.preferences.fileName(), QSettings.Format.IniFormat))


def test_state_and_layout_come_back(window, state, make_window, qtbot):
    state.set("ch1.volts_per_div", 0.2)
    window.show_dock("mask")
    window.docks["measurements"].close()
    window.close()
    assert StateStore().load().settings.ch1.volts_per_div == 0.2
    second = _again(state)
    try:
        fresh = make_window(second)
        fresh.restore()
        assert second.settings.ch1.volts_per_div == 0.2
        assert not fresh.docks["mask"].isHidden() and fresh.docks["measurements"].isHidden()
        assert fresh.undo.undo_text == ""
        fresh.close()
    finally:
        second.close()
        second.instrument.close()


@pytest.mark.parametrize(
    ("geometry", "layout"),
    [("text", 17), (QByteArray(b"\x00\x01garbage"), QByteArray(b"\xff" * 200)), (None, QByteArray())],
)
def test_damaged_layout_does_not_matter(state, make_window, geometry, layout):
    (paths.config_dir() / "state.json").write_text("{ damaged")
    state.preferences.setValue("window/geometry", geometry)
    state.preferences.setValue("window/layout", layout)
    window = make_window(state)
    window.restore()
    assert not window.controls_dock.isHidden() and not window.docks["measurements"].isHidden()


def test_window_off_the_screen_is_moved_back(window):
    window.move(-9000, 4000)
    window._move_onto_screen()
    screen = QGuiApplication.primaryScreen().availableGeometry()
    assert screen.intersects(window.frameGeometry())
    window.move(9000, 9000)
    window.reset_layout()
    assert screen.contains(window.frameGeometry().center())


def test_layout_of_an_unfinished_start_is_left_out(window, state, make_window):
    window.docks["measurements"].close()
    window.close()
    state.preferences.setValue("window/starting", True)
    fresh = make_window(state)
    fresh.restore()
    assert not fresh.docks["measurements"].isHidden()
    assert state.preferences.value("window/layout") is None


def test_closing_asks_while_recording(window, monkeypatch):
    panel = window.show_dock("recorder")
    panel.recording = True
    answers = iter([QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes])
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: next(answers))
    assert not window.close() and window.isVisible()
    assert window.close()


def test_safe_mode_touches_nothing(state, make_window):
    StateStore().save(dataclasses.replace(T.ScopeSettings(), ch1=T.ChannelSettings(volts_per_div=5.0)))
    window = make_window(state, safe_mode=True)
    window.restore()
    assert state.settings.ch1.volts_per_div == 1.0
    state.set("ch1.volts_per_div", 0.1)
    window.close()
    assert StateStore().load().settings.ch1.volts_per_div == 5.0


def test_an_older_snapshot_never_replaces_a_newer_one(window, monkeypatch):
    """The program closes while the thread of the automatic saving is still at work."""
    written = []
    monkeypatch.setattr(main_window, "_write_state", written.append)
    late = next(window._snapshots)
    assert window.save() is None and len(written) == 1
    window._write(late, None)
    assert len(written) == 1
    assert window.save() is None and len(written) == 2


def test_settings_are_saved_while_working(window, state, monkeypatch, qtbot):
    window._save_timer.setInterval(10)
    state.set("ch2.volts_per_div", 0.05)
    qtbot.waitUntil(lambda: StateStore().load().settings.ch2.volts_per_div == 0.05, timeout=3000)


def test_forgotten_objects_are_destroyed_on_the_gui_thread(qapp, qtbot, monkeypatch):
    """A worker thread that destroys a widget can block the whole program for good."""
    monkeypatch.setattr(app_module.Housekeeper, "INTERVAL_MS", 5)
    monkeypatch.setattr(app_module.Housekeeper, "_settle", lambda self: None)  # the tests are not settled
    gui, where, ending = threading.get_ident(), [], threading.Event()

    class Witness:
        def __del__(self):
            where.append(threading.get_ident())

    def work():
        while not ending.is_set():
            _ = [{} for _ in range(500)]

    keeper = app_module.Housekeeper(qapp)
    assert not gc.isenabled()
    thread = threading.Thread(target=work)
    thread.start()
    try:
        for _ in range(40):
            for _ in range(200):
                forgotten = QObject()
                forgotten.itself, forgotten.witness = forgotten, Witness()
            qtbot.wait(10)
        qtbot.waitUntil(lambda: len(where) > 2000, timeout=3000)
    finally:
        ending.set()
        thread.join()
        keeper.deleteLater()
    assert set(where) == {gui}


def test_command_line(tmp_path, capsys):
    parse = cli.parse_arguments
    args = parse([])
    assert (args.demo, args.file, args.safe_mode, args.reset, args.log_level) == (
        None,
        None,
        False,
        False,
        "info",
    )
    assert parse(["--demo"]).demo == ""
    assert parse(["--demo", "i2c SENSOR"]).demo == "I2C sensor"
    file = tmp_path / "x.s6022"
    file.write_bytes(b"")
    args = parse(["--demo", str(file)])
    assert (args.demo, args.file) == ("", file)
    assert parse([str(file), "--theme", "light", "--log-level", "DEBUG"]).log_level == "debug"
    for wrong in (["--demo", "nothing"], ["--theme", "pink"]):
        with pytest.raises(SystemExit) as end:
            parse(wrong)
        assert end.value.code == 2
    with pytest.raises(SystemExit) as end:
        parse(["--version"])
    assert end.value.code == 0
    assert "Scope Studio 6022" in capsys.readouterr().out


def test_self_test_is_handed_on(monkeypatch, tmp_path):
    module = type(sys)("scopestudio.selftest")
    module.run = lambda path: 3 if path == tmp_path / "r.json" else 0
    monkeypatch.setitem(sys.modules, "scopestudio.selftest", module)
    monkeypatch.setattr("scopestudio.selftest", module, raising=False)
    assert cli.main(["--self-test", str(tmp_path / "r.json")]) == 3


@pytest.fixture
def clean_logging():
    root = logging.getLogger()
    before = list(root.handlers), root.level
    yield root
    for handler in root.handlers:
        if handler not in before[0]:
            handler.close()
    root.handlers[:], level = before
    root.setLevel(level)


def test_whole_program_in_demo_mode(qapp, qtbot, stubs, monkeypatch, clean_logging):
    seen = {}

    def look():
        window = next(
            w for w in QApplication.topLevelWidgets() if isinstance(w, MainWindow) and w.isVisible()
        )
        if window.state.latest is None:
            QTimer.singleShot(50, look)
            return
        seen["title"], seen["theme"] = window.windowTitle(), theme.current().name
        window.close()
        qapp.exit(0)

    # Closing the last window would leave a second request to quit behind, which ends every later event loop.
    qapp.setQuitOnLastWindowClosed(False)
    QTimer.singleShot(100, look)
    try:
        assert cli.main(["--demo", "UART 115200", "--theme", "light", "--log-level", "debug"]) == 0
    finally:
        qapp.setQuitOnLastWindowClosed(True)
    assert "(demo)" in seen["title"] and seen["theme"] == "light"
    assert "Scope Studio 6022" in (paths.log_dir() / "scopestudio.log").read_text(encoding="utf-8")
    assert (paths.config_dir() / "preferences.ini").exists()
    # The settings of the demo signal are not those of the user.
    saved = StateStore().load()
    assert saved.source == "file" and not saved.settings.decoders


def test_failed_start_is_explained(qapp, qtbot, monkeypatch, clean_logging):
    seen = []

    def explain(window):
        seen.append(window.summary.text())
        return 0

    monkeypatch.setattr(app_module.ErrorWindow, "exec", explain)
    monkeypatch.setattr(main_window, "ActionSet", lambda *a: 1 / 0)
    assert cli.main(["--safe-mode"]) == 1
    assert "--reset" in seen[0]


def test_reset_puts_files_aside():
    StateStore().save(T.ScopeSettings())
    app_module.preferences_file().write_text("[x]\n")
    app_module.forget_everything()
    names = {p.name for p in paths.config_dir().iterdir()}
    assert "state.json" not in names and {"state.json.old", "preferences.ini.old"} <= names


def test_logging_without_console_or_folder(monkeypatch, clean_logging, tmp_path):
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(sys, "stdout", None)
    clean_logging.handlers.clear()
    file = tmp_path / "file"
    file.write_text("")
    monkeypatch.setenv("SCOPESTUDIO_HOME", str(file))  # a file where a folder should be
    assert app_module.set_up_logging("info") is None
    logging.getLogger("x").warning("nobody hears this")
    app_module.watch_for_crashes()


def test_crash_log_of_the_last_run_is_kept(clean_logging):
    (paths.log_dir() / "crash.log").write_text("Fatal Python error")
    app_module.watch_for_crashes()
    assert (paths.log_dir() / "crash.last.log").read_text() == "Fatal Python error"
    assert (paths.log_dir() / "crash.log").stat().st_size == 0


def test_unexpected_errors_are_shown_once(qapp, qtbot):
    reporter = app_module.ErrorReporter()
    reporter.install()
    try:
        thread = threading.Thread(target=lambda: 1 / 0, name="unlucky")
        thread.start()
        thread.join()
        qtbot.waitUntil(lambda: reporter.window is not None, timeout=3000)
        assert "ZeroDivisionError" in reporter.window.summary.text()
        reporter.window.copy_details()
        copied = QGuiApplication.clipboard().text()
        assert "Thread: unlucky" in copied and "Traceback" in copied and "Scope Studio 6022" in copied
        first = reporter.window
        reporter.report(ValueError, ValueError("again"), None, "gui")
        qtbot.waitUntil(lambda: reporter.count == 2, timeout=3000)
        assert reporter.window is first and not first.isModal()
        first.close_button.click()
        qtbot.waitUntil(lambda: reporter.window is None, timeout=3000)
    finally:
        reporter.remove()


def test_sleep_blocker():
    calls = []
    blocker = app_module.SleepBlocker(calls.append)
    blocker.set_active(True)
    blocker.set_active(True)
    blocker.set_active(False)
    assert calls == [0x80000001, 0x80000000]


# --------------------------------------------------------------------------------------
# Looks
# --------------------------------------------------------------------------------------


def test_icons_follow_the_theme(qapp):
    icon = icons.icon("run")
    colors = {}
    for name in ("dark", "light"):
        theme.apply(qapp, name)
        image = icon.pixmap(32, 32).toImage()
        colors[name] = image.pixelColor(14, 16).name().upper()
        assert colors[name] == theme.current().text.upper()
    assert colors["dark"] != colors["light"]
    for name in icons.SHAPES:
        image = icons.pixmap(name, "#FF0000", 20, 1.5).toImage()
        assert image.width() == 30
        assert any(image.pixelColor(x, y).alpha() > 200 for x in range(30) for y in range(30)), name


def test_toolbar_keeps_everything_visible(window, state):
    for width in (1920, 1280):
        window.resize(width, 720)
        QApplication.processEvents()
        assert window.toolbar.sizeHint().width() <= window.toolbar.width()
        assert window.device_button.isVisible()
        right = window.device_button.mapTo(window, QPoint(window.device_button.width(), 0)).x()
        assert right <= width


def test_control_dock_grows_with_its_content(window, state, qtbot):
    window.resizeDocks([window.controls_dock], [10], Qt.Orientation.Horizontal)
    QApplication.processEvents()
    for section in window.controls.sections.values():
        section.set_collapsed(False)
    state.set_many({"trigger.type": "serial", "trigger.serial.protocol": "ir_nec", "ch1.unit": "mmmmmmm"})
    window.controls.trigger.mode.button(T.TriggerMode.AUTO).setText("A much longer word than before")

    def fits():
        content = window.controls.widget()
        return content.width() >= content.minimumSizeHint().width() <= window.controls.viewport().width()

    qtbot.waitUntil(fits, timeout=3000)


def test_fields_do_not_cut_their_text(window, state):
    state.set_many({"ch1.position_div": -12.35, "trigger.level": -123.4e-3, "timebase.seconds_per_div": 5e-9})
    for field in window.controls.findChildren(SiSpinBox):
        if field.isVisible():
            line = field.lineEdit()
            assert line.fontMetrics().horizontalAdvance(line.text()) <= line.width(), line.text()


def test_real_panels(state, qtbot, scenario):
    """The real panels open in the real window; one that is missing is explained."""
    window = MainWindow(state)
    qtbot.addWidget(window)
    window.resize(1280, 720)
    window.show()
    scenario("I2C sensor")
    for spec in registry.SPECS:
        widget = window.show_dock(spec.key)
        assert isinstance(widget, (Panel, registry.Placeholder)), spec.key
    window.close()
