# SPDX-License-Identifier: GPL-3.0-or-later
"""Decoder, mask, power, jitter, frequency response, recorder and generator panels, and the sound output."""

import dataclasses
import json
import math
import time
import types

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QFontMetrics, QWheelEvent
from PySide6.QtWidgets import QApplication, QFileDialog

from scopestudio import audio
from scopestudio.core.types import (
    DecoderSettings,
    Frame,
    MeasurementRequest,
    RunState,
    ScopeSettings,
    Trace,
    TriggerMode,
    TriggerType,
    to_dict,
)
from scopestudio.decoders import REGISTRY, Annotation, decoder_list
from scopestudio.device.demo import SCENARIOS
from scopestudio.device.siggen import PAIRS, SIGNALS
from scopestudio.dsp.mask import Mask
from scopestudio.io.paths import FileError
from scopestudio.ui import theme
from scopestudio.ui.docks import bode, decoder, mask
from scopestudio.ui.docks.bode import BodePanel
from scopestudio.ui.docks.common import AnalysisPlot, ParameterForm
from scopestudio.ui.docks.decoder import DecoderPanel, Digest, EventFilter
from scopestudio.ui.docks.generator import GeneratorPanel, option_of
from scopestudio.ui.docks.jitter import JitterPanel
from scopestudio.ui.docks.mask import MaskPanel
from scopestudio.ui.docks.power import PowerPanel
from scopestudio.ui.docks.recorder import AlarmRule, RecorderPanel, clock_text
from scopestudio.ui.widgets import compact
from timing import budget

PANELS = (DecoderPanel, MaskPanel, PowerPanel, JitterPanel, BodePanel, RecorderPanel, GeneratorPanel)
WAIT = 10_000  # ms; generous, because the tests share the processor with others


@pytest.fixture
def show(state, qtbot):
    """``show(PanelClass)`` puts a panel on the (invisible) screen."""

    def make(cls, width=1000, height=320):
        panel = cls(state)
        qtbot.addWidget(panel)
        panel.resize(width, height)
        panel.show()
        qtbot.waitExposed(panel)
        return panel

    return make


@pytest.fixture
def chosen_file(tmp_path, monkeypatch):
    """``chosen_file("a.csv")`` lets the next file dialogs answer with that name."""

    def choose(name):
        path = tmp_path / name
        for dialog in ("getSaveFileName", "getOpenFileName"):
            monkeypatch.setattr(QFileDialog, dialog, lambda *_args, **_kw: (str(path), ""))
        return path

    return choose


def type_value(qtbot, field, text):
    """Type into a number field like a user: select all, type, Enter."""
    line = field.lineEdit()
    line.setFocus()
    line.selectAll()
    qtbot.keyClicks(line, text)
    qtbot.keyClick(line, Qt.Key.Key_Return)


def pick(combo, data):
    """Choose an entry like a user, including the signal that only users cause."""
    combo.set_data(data)
    assert combo.currentData() == data
    combo.activated.emit(combo.currentIndex())


def trace(y, name="CH1", dt=1e-6, **fields):
    y = np.asarray(y, dtype=np.float32)
    return Trace(name, y, dt, -0.5 * len(y) * dt, lsb=0.04, **fields)


def publish(state, qtbot, *traces, seq=1):
    """Send a frame through the analysis as if it came from the scope."""
    frame = Frame(seq=seq, traces={t.name: t for t in traces}, sample_rate=1e6)
    with qtbot.waitSignal(state.result, timeout=WAIT, check_params_cb=lambda r: r.frame.seq == seq):
        state.instrument.show_frame(frame)
    return state.latest


def stop(state, qtbot):
    """Stop, and wait for the last frame, which is longer than the ones before."""
    with qtbot.waitSignal(state.run_state, timeout=WAIT, check_params_cb=lambda s: s is RunState.STOPPED):
        state.instrument.stop()
    qtbot.wait(100)


# --------------------------------------------------------------------------------------
# All panels
# --------------------------------------------------------------------------------------


def _frames():
    t = np.arange(20_000)
    sine, square = np.sin(t / 100), np.sign(np.sin(t / 50))
    broken = square.copy()
    broken[5000:9000] = np.nan
    return {
        "empty": (),
        "no samples": (trace([]),),
        "one sample": (trace([1.0]),),
        "constant": (trace(np.full(500, 1.0)), trace(np.zeros(500), "CH2")),
        "single": (trace(square),),
        "clipped": (
            trace(np.clip(5 * sine, -5, 5), clipped_low=True, clipped_high=True),
            trace(square, "CH2"),
        ),
        "nan": (trace(broken), trace(broken, "CH2")),
        "all nan": (trace(np.full(1000, np.nan)), trace(np.full(1000, np.nan), "CH2")),
    }


@pytest.mark.parametrize("cls", PANELS)
def test_every_panel_survives_difficult_data_and_theme_changes(cls, state, show, qtbot):
    state.set("decoders", [DecoderSettings(protocol="uart"), DecoderSettings(protocol="i2c")])
    state.instrument.set_mask(Mask(np.array([-5e-3, 5e-3]), np.array([2.0, 2.0]), np.array([-2.0, -2.0])))
    state.set("mask.enabled", True)
    panel = show(cls)
    for number, traces in enumerate(_frames().values(), 1):
        publish(state, qtbot, *traces, seq=number)
        for kind in ("tie", "eye") if cls is JitterPanel else ("tie",):
            state.set("jitter.kind", kind)
            for tab in range(4) if cls is PowerPanel else (0,):
                if cls is PowerPanel:
                    panel.tabs.setCurrentIndex(tab)
                qtbot.wait(20)
                assert not panel.grab().isNull()
    for name, size in (("light", (380, 640)), ("contrast", (1800, 900)), ("print", (640, 220))):
        theme.apply(QApplication.instance(), name)
        panel.resize(*size)
        qtbot.wait(20)
        assert not panel.grab().isNull()


@pytest.mark.parametrize("cls", PANELS)
def test_controls_have_names_and_tooltips(cls, state, show):
    from PySide6.QtWidgets import QAbstractSpinBox, QCheckBox, QComboBox, QPushButton, QTableView

    state.set("decoders", [DecoderSettings(protocol="uart")])
    panel = show(cls)
    controls = [w for kind in (QAbstractSpinBox, QCheckBox, QComboBox, QPushButton, QTableView)
                for w in panel.findChildren(kind)]  # fmt: skip
    assert controls
    for widget in controls:
        name = widget.accessibleName() or getattr(widget, "text", str)()
        assert name, f"{type(widget).__name__} without a name"
        assert widget.toolTip() or isinstance(widget, QTableView), f"{name}: no tooltip"


@pytest.mark.parametrize("cls", [c for c in PANELS if c is not GeneratorPanel])
def test_panels_stack_in_a_narrow_dock(cls, state, show, qtbot):
    state.set("decoders", [DecoderSettings(protocol="uart")])
    panel = show(cls, 390, 700)
    page = panel.stream if cls is RecorderPanel else panel
    qtbot.waitUntil(lambda: page.splitter.orientation() == Qt.Orientation.Vertical)
    panel.resize(1200, 320)
    qtbot.waitUntil(lambda: page.splitter.orientation() == Qt.Orientation.Horizontal)


def test_tick_labels_do_not_overlap(qtbot):
    plot = AnalysisPlot("s", "V", "Test")
    qtbot.addWidget(plot)
    plot.resize(240, 200)
    plot.item.setRange(xRange=(0, 1), yRange=(3.0711, 3.0716), padding=0)
    plot.show()
    qtbot.waitExposed(plot)
    plot.grab()
    axis, width = plot.x_axis, plot.x_axis.size().width()
    spacing = axis.tickSpacing(0.0, 1.0, width)[0][0]
    texts = axis.tickStrings(dict(axis.tickValues(0.0, 1.0, width))[spacing], 1.0, spacing)
    assert len(texts) > 1 and len(set(texts)) == len(texts)
    assert max(map(QFontMetrics(plot.font()).horizontalAdvance, texts)) < spacing * width
    # Neighbouring values differ in their last digits, so the labels must show these.
    assert plot.y_axis.tickStrings([3.0712, 3.0714], 1.0, 2e-4) == ["3.0712 V", "3.0714 V"]


def test_panels_handle_five_million_samples(state, show, qtbot):
    rng = np.random.default_rng(1)
    n = np.arange(5_000_000)
    square = np.sign(np.sin(n * 2 * np.pi / 5000)) + rng.normal(0, 0.01, len(n))
    publish(state, qtbot, trace(square), trace(square, "CH2"))
    jitter, panel = show(JitterPanel), show(MaskPanel)
    panel.create_from_trace()
    qtbot.waitUntil(lambda: jitter.facts.text("count") != "---", timeout=20_000)
    assert jitter.facts.text("frequency") == "200.00 Hz"
    started = time.perf_counter()
    panel._show_waveform()
    assert time.perf_counter() - started < budget(0.1)


# --------------------------------------------------------------------------------------
# Forms
# --------------------------------------------------------------------------------------


def _definitions():
    yield from ((cls.id, cls.options) for cls in decoder_list())
    yield from ((key, [option_of(p) for p in d.params]) for key, d in {**SIGNALS, **PAIRS}.items())


def test_forms_return_the_defaults_of_every_definition(qtbot):
    form = ParameterForm()
    qtbot.addWidget(form)
    for name, options in _definitions():
        form.build(options)
        assert form.values() == {o.key: o.default for o in options}, name


def test_form_editors(qtbot):
    form = ParameterForm()
    qtbot.addWidget(form)
    changes = []
    form.changed.connect(lambda key, value: changes.append((key, value)))
    form.build(REGISTRY["sent"].options)
    form.show()
    assert form.editor("tick_us").text() == "Automatic" and form.editor("nibbles").text() == "Automatic"
    type_value(qtbot, form.editor("tick_us"), "3.2 us")
    type_value(qtbot, form.editor("nibbles"), "6")
    pick(form.editor("crc"), "Do not check")
    form.editor("invert").click()
    assert changes == [("tick_us", 3.2), ("nibbles", 6), ("crc", "Do not check"), ("invert", True)]
    form.set_values({"tick_us": 12.0})
    assert form.editor("tick_us").text() == "12 µs" and len(changes) == 4
    # The wheel only scrolls the panel while the field has no focus.
    form.editor("nibbles").clearFocus()
    wheel(form.editor("nibbles"), 120)
    assert form.values()["nibbles"] == 6


def test_number_texts():
    assert compact(115200, "Bd") == "115.2 kBd"
    assert compact(10417, "Bd") == "10.417 kBd"
    assert compact(0.0, "V") == "0 V"
    assert (
        clock_text(3723) == "1:02:03"
        and clock_text(83.46, 0.1) == "1:23.5"
        and clock_text(-61) == "\u22121:01"
    )
    assert clock_text(59.96, 0.1) == "1:00.0"


def wheel(widget, delta, position=None):
    centre = QPointF(position or widget.rect().center())
    event = QWheelEvent(
        centre, widget.mapToGlobal(centre), QPoint(), QPoint(0, delta), Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
    )  # fmt: skip
    QApplication.sendEvent(widget, event)


# --------------------------------------------------------------------------------------
# Decoder
# --------------------------------------------------------------------------------------


def test_decoder_list_add_duplicate_toggle_remove(state, show, qtbot):
    panel = show(DecoderPanel)
    assert panel.pages.currentIndex() == 1  # the invitation to add one
    menu = panel.start_page.findChild(type(panel.add_button)).menu()
    next(a for a in menu.actions() if a.text() == REGISTRY["i2c"].name).trigger()
    first = state.settings.decoders[0]
    assert first.protocol == "i2c" and first.sources == {"scl": "CH1", "sda": "CH2"}
    assert panel.pages.currentIndex() == 0
    panel.add("uart")
    assert [d.protocol for d in state.settings.decoders] == [
        "i2c",
        "uart",
    ] and panel.current.protocol == "uart"
    qtbot.mouseClick(panel.copy_button, Qt.MouseButton.LeftButton)
    assert [d.protocol for d in state.settings.decoders] == ["i2c", "uart", "uart"]
    panel.list.topLevelItem(0).setCheckState(0, Qt.CheckState.Unchecked)
    assert not state.settings.decoders[0].enabled
    panel.list.setCurrentItem(panel.list.topLevelItem(0))
    qtbot.mouseClick(panel.remove_button, Qt.MouseButton.LeftButton)
    assert [d.protocol for d in state.settings.decoders] == ["uart", "uart"]


def test_decoder_form_changes_the_settings(state, show, qtbot):
    panel = show(DecoderPanel)
    panel.add("uart")
    type_value(qtbot, panel.option_form.editor("baud"), "9600")
    pick(panel.option_form.editor("parity"), "even")
    assert state.settings.decoders[0].options["baud"] == 9600.0
    assert state.settings.decoders[0].options["parity"] == "even"
    pick(panel._line_boxes["rx"], "CH2")
    assert state.settings.decoders[0].sources == {"tx": "CH1", "rx": "CH2"}
    assert set(panel._threshold_fields) == {"CH1", "CH2"}
    panel._threshold_fields["CH2"].auto.click()
    type_value(qtbot, panel._threshold_fields["CH2"].field, "1.4")
    assert state.settings.decoders[0].thresholds == {"CH2": 1.4}
    panel._threshold_fields["CH2"].auto.click()
    assert state.settings.decoders[0].thresholds == {}
    panel.label.setText("Console")
    panel.label.editingFinished.emit()
    assert state.settings.decoders[0].label == "Console" and panel.list.topLevelItem(0).text(0) == "Console"
    pick(panel.protocol, "spi")
    qtbot.waitUntil(lambda: state.settings.decoders[0].protocol == "spi")
    assert set(panel._line_boxes) == {"clk", "mosi", "miso", "cs"}
    assert state.settings.decoders[0].options == {}


def test_changes_from_elsewhere_reach_the_form(state, show):
    panel = show(DecoderPanel)
    state.set(
        "decoders", [DecoderSettings(protocol="can", options={"bitrate": 250e3}, sources={"can": "CH2"})]
    )
    assert panel.option_form.editor("bitrate").text() == "250 kbit/s"
    assert panel._line_boxes["can"].currentData() == "CH2"
    state.set("decoders", [])
    assert panel.pages.currentIndex() == 1 and panel.current is None


@pytest.fixture
def uart(state, scenario, show, qtbot):
    panel = show(DecoderPanel)
    scenario("UART 115200")
    qtbot.waitUntil(lambda: panel.model.rowCount() > 0, timeout=WAIT)
    return panel


def test_event_table_rate_and_threshold(uart, qtbot):
    texts = [uart.model.index(row, 2).data() for row in range(uart.model.rowCount())]
    assert "H" in texts and "115.2 kBd" in uart.status.text() and "no errors" in uart.status.text()
    qtbot.waitUntil(lambda: "V" in uart._threshold_fields["CH1"].field.text(), timeout=WAIT)
    assert uart._threshold_fields["CH1"].field.value() == pytest.approx(1.65, abs=0.1)
    row = texts.index("H")
    assert uart.model.index(row, 3).data() == "0x48"
    uart.format.button("dec").click()
    assert uart.model.index(row, 3).data() == "72"
    uart.format.button("ascii").click()
    assert uart.model.index(row, 3).data() == "H"
    uart.fix_rate.click()
    assert uart.state.settings.decoders[0].options["baud"] == 115200.0


def test_filter_search_and_errors(state, scenario, show, qtbot):
    panel = show(DecoderPanel)
    scenario("UART parity error")
    qtbot.waitUntil(lambda: panel._digest.errors > 0, timeout=WAIT)
    stop(state, qtbot)
    everything = panel.model.rowCount()
    panel.errors_only.click()
    assert 0 < panel.model.rowCount() < everything
    assert all(e.error for e in panel.model.shown_events)
    # The colour is not the only sign.
    assert all("error" in panel.model.index(r, 1).data().lower() for r in range(panel.model.rowCount()))
    panel.errors_only.click()
    qtbot.keyClicks(panel.search, "0x3d")
    assert panel.model.rowCount() > 0 and {e.value for e in panel.model.shown_events} == {0x3D}
    panel.search.clear()
    pick(panel.kind, "packet")
    assert {e.kind for e in panel.model.shown_events} == {"packet"}
    qtbot.keyClicks(panel.search, "nothing like this")
    assert panel.table_stack.currentWidget() is panel.empty


def test_click_shows_the_event_in_the_scope(uart, state, qtbot):
    stop(state, qtbot)
    row = next(r for r in range(uart.model.rowCount()) if uart.model.event_at(r).kind == "data")
    event = uart.model.event_at(row)
    uart.table.scrollTo(uart.model.index(row, 0))
    position = uart.table.visualRect(uart.model.index(row, 1)).center()
    with qtbot.waitSignal(uart.event_selected):
        qtbot.mouseClick(uart.table.viewport(), Qt.MouseButton.LeftButton, pos=position)
    timebase = state.settings.timebase
    assert timebase.zoom_enabled and timebase.zoom_seconds_per_div <= timebase.seconds_per_div
    assert timebase.zoom_center == pytest.approx((event.t_start + event.t_stop) / 2)


def test_jump_while_running_moves_the_trigger_only_if_needed():
    s = ScopeSettings()
    s.timebase.seconds_per_div = 1e-3
    inside, outside = Annotation(1e-3, 1.1e-3, "data", ""), Annotation(7e-3, 7.1e-3, "data", "")
    assert decoder.jump_changes(s, inside, stopped=False) == {}
    assert decoder.jump_changes(s, outside, stopped=False) == {"trigger.position": 0.0}
    s.timebase.zoom_enabled = True
    assert decoder.jump_changes(s, inside, stopped=False)["timebase.zoom_center"] == pytest.approx(1.05e-3)


def test_trigger_on_the_selected_event(uart, state, qtbot):
    stop(state, qtbot)
    row = next(r for r in range(uart.model.rowCount()) if uart.model.event_at(r).text == "w")
    uart.table.setCurrentIndex(uart.model.index(row, 0))
    assert uart.trigger_button.isEnabled()
    uart.trigger_button.click()
    trigger = state.settings.trigger
    assert (trigger.type, trigger.mode, trigger.source) == (TriggerType.SERIAL, TriggerMode.NORMAL, "CH1")
    assert (trigger.serial.protocol, trigger.serial.event, trigger.serial.value) == ("uart", "data", ord("w"))
    stopped = state.latest.frame.seq
    state.instrument.run()

    def triggers_there():
        ends = [a.t_stop for a in state.latest.annotations[0] if a.text == "w"]
        return state.latest.frame.seq > stopped and min(map(abs, ends), default=1.0) < 2e-6

    qtbot.waitUntil(triggers_there, timeout=WAIT)


def test_trigger_settings_for_errors_and_unusable_events():
    d = DecoderSettings(protocol="uart", sources={"tx": "CH2"})
    error = Annotation(0, 1, "strange", "", value=5, error=True)
    changes = decoder.trigger_changes(d, error)
    assert changes["trigger.serial.event"] == "error" and changes["trigger.serial.value"] == -1
    assert changes["trigger.source"] == "CH2"
    assert decoder.trigger_changes(d, Annotation(0, 1, "bit", "1", value=1)) == {}


def test_export_events(uart, state, qtbot, chosen_file):
    path = chosen_file("events.csv")
    stop(state, qtbot)
    qtbot.keyClicks(uart.search, "0x48")
    # A long record is searched in the background.
    qtbot.waitUntil(
        lambda: bool(uart.model.shown_events) and {e.value for e in uart.model.shown_events} == {0x48},
        timeout=WAIT,
    )
    with qtbot.waitSignal(state.message, timeout=WAIT):
        shown = uart.model.rowCount()  # may grow later, when the complete record of the stopped scope arrives
        uart.export_button.click()
    lines = path.read_text("utf-8-sig").splitlines()
    assert lines[0].startswith("Decoder,Start (s)") and len(lines) == 1 + shown


def test_a_hundred_thousand_events(state, show, qtbot):
    panel = show(DecoderPanel)
    panel.add("uart")
    events = [
        Annotation(
            i * 1e-5, i * 1e-5 + 9e-6, "data", chr(65 + i % 26), value=65 + i % 26, error=i % 1000 == 0
        )
        for i in range(100_000)
    ]
    result = publish(state, qtbot, trace(np.zeros(1000)))
    panel.show_result(dataclasses.replace(result, annotations=[events]))
    qtbot.waitUntil(lambda: panel.model.rowCount() == 100_000, timeout=WAIT)
    started = time.perf_counter()
    for row in range(0, 100_000, 5000):
        panel.table.verticalScrollBar().setValue(row)
        panel.table.viewport().repaint()
    assert (time.perf_counter() - started) / 20 < budget(0.05)
    panel.table.selectRow(7)
    qtbot.keyClick(panel.table, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    assert QApplication.clipboard().text().splitlines()[1].split("\t")[2] == "H"
    panel.errors_only.click()
    qtbot.waitUntil(lambda: panel.model.rowCount() == 100, timeout=WAIT)


def test_problems_are_explained(state, show, qtbot):
    panel = show(DecoderPanel)
    state.set("decoders", [DecoderSettings(protocol="i2c", sources={"scl": "CH1"})])
    publish(state, qtbot, trace(np.zeros(1000)))
    qtbot.waitUntil(lambda: "SDA has no channel" in panel.status.text())
    assert not panel._line_boxes["sda"].currentData()
    panel.list.topLevelItem(0).setCheckState(0, Qt.CheckState.Unchecked)
    qtbot.waitUntil(lambda: "Switched off" in panel.status.text())


@pytest.mark.parametrize(
    "name", [n for n, s in SCENARIOS.items() if s.group == "Serial buses" and "UART" not in n]
)
def test_every_bus_example_fills_the_table(name, scenario, show, qtbot):
    panel = show(DecoderPanel)
    scenario(name)
    qtbot.waitUntil(lambda: panel.model.rowCount() > 0, timeout=WAIT)
    for fmt in ("hex", "dec", "ascii"):
        panel.model.set_format(fmt)
        for row in range(min(40, panel.model.rowCount())):
            for column in range(5):
                panel.model.index(row, column).data()
                panel.model.index(row, column).data(Qt.ItemDataRole.ToolTipRole)
    assert not panel.grab().isNull()


def test_digest_counts_and_kinds():
    events = [
        Annotation(0, 1, "bit", "1", row="bits"),
        Annotation(0, 8, "data", "A", value=65, detail={"baud": 9600.4}),
        Annotation(0, 9, "packet", "A", row="frame", error=True),
    ]
    digest = Digest.of(events, EventFilter(), {})
    assert (digest.rows, digest.count, digest.errors, digest.rate, digest.busy_s) == (
        [1, 2],
        2,
        1,
        "9.6 kBd",
        8,
    )
    assert Digest.of(events, EventFilter("frame"), {}).rows == [2]
    assert Digest.of(events, EventFilter("all", "a"), {}).rows == [1, 2]


# --------------------------------------------------------------------------------------
# Mask
# --------------------------------------------------------------------------------------


@pytest.fixture
def mask_test(state, show, qtbot):
    """Panel with a mask around the 1 kHz sine of CH1, scope running."""
    state.instrument.engine.max_triggers_per_second = 50
    state.set("timebase.seconds_per_div", 2e-4)
    panel = show(MaskPanel)
    with qtbot.waitSignal(state.result, timeout=WAIT):
        state.instrument.run()
    qtbot.waitUntil(lambda: state.latest.frame.triggered, timeout=WAIT)
    panel.create.click()
    return panel


def test_mask_pass_fail_and_counters(mask_test, state, qtbot):
    panel = mask_test
    assert state.settings.mask.enabled and state.instrument.mask is not None
    qtbot.waitUntil(lambda: panel.verdict.state == "pass", timeout=WAIT)
    qtbot.waitUntil(lambda: panel.facts.text("rate") == "100.00 %", timeout=WAIT)
    state.instrument.device.set_signal("CH1", "sine", frequency=1000.0, amplitude=1.0)
    qtbot.waitUntil(lambda: panel.verdict.state == "fail", timeout=WAIT)
    qtbot.waitUntil(lambda: panel.facts.text("failed") != "0", timeout=WAIT)
    assert panel.facts.text("rate") != "100.00 %"
    panel.enable.click()
    assert not state.settings.mask.enabled and panel.verdict.state == "off"
    panel.reset_button.click()
    # A waveform that was being compared at that moment may still be counted.
    qtbot.waitUntil(lambda: panel.facts.text("tested") in ("0", "1"), timeout=WAIT)


def test_mask_failure_stops_beeps_and_saves(mask_test, state, qtbot, monkeypatch):
    beeps = []
    monkeypatch.setattr(QApplication, "beep", lambda: beeps.append(1))
    for name in ("stop_on_fail", "beep_on_fail", "save_on_fail"):
        state.set(f"mask.{name}", True)
    with qtbot.waitSignal(state.mask_failed, timeout=WAIT):
        state.instrument.device.set_signal("CH1", "square", frequency=1000.0, amplitude=4.0)
    qtbot.waitUntil(lambda: not state.instrument.running and mask_test.saver.saved == 1, timeout=WAIT)
    assert beeps == [1]
    (path,) = mask_test.saver.folder().glob("*.s6022")
    from scopestudio.io.session import load_session

    session = load_session(path)
    assert "CH1" in session.frame.traces and session.extra["mask"]["name"]


def test_failures_are_saved_a_hundred_times_at_most(state, monkeypatch):
    monkeypatch.setattr(mask, "_save_failure", lambda *_: None)
    monkeypatch.setattr(state, "run_in_background", lambda work, done, _failed: done(work()))
    saver = mask.FailureSaver(state, lambda: None)
    frame = Frame(1, {"CH1": trace(np.zeros(10))}, 1e6)
    for _ in range(300):
        saver.save(frame, None)
    assert saver.saved == saver.LIMIT and saver.skipped == 200
    saver.reset()
    assert saver.saved == 0
    # A full disk is reported once, and nothing is counted as saved.
    errors = []
    monkeypatch.setattr(
        state, "run_in_background", lambda _work, _done, failed: failed(FileError("disk full"))
    )
    state.error.connect(errors.append)
    for _ in range(5):
        saver.save(frame, None)
    assert saver.saved == 0 and saver.skipped == 4 and len(errors) == 1


def test_mask_editing(mask_test, state, qtbot):
    panel = mask_test
    panel.edit.click()
    panel.editor.reduce.click()
    assert len(state.instrument.mask.t) <= 40
    panel.editor.number.setValue(3)
    type_value(qtbot, panel.editor.upper, "4.5")
    assert state.instrument.mask.upper[2] == pytest.approx(4.5)
    type_value(qtbot, panel.editor.lower, "no limit")
    assert state.instrument.mask.lower[2] == -math.inf
    count = len(state.instrument.mask.t)
    panel.editor.insert.click()
    assert len(state.instrument.mask.t) == count + 1 and panel.editor.selected == 3
    panel.editor.delete.click()
    assert len(state.instrument.mask.t) == count
    # Dragging moves the drawing at once and the mask when the button is released.
    before = state.instrument.mask
    panel.plot.handles.dragged.emit(1, True, float(before.t[1]), 6.0, False)
    assert state.instrument.mask is before
    panel.plot.handles.dragged.emit(1, True, float(before.t[1]), 6.0, True)
    assert state.instrument.mask.upper[1] == pytest.approx(6.0)
    # A limit cannot cross the other one, and a point cannot pass its neighbours.
    panel.plot.handles.dragged.emit(1, True, 1.0, -100.0, True)
    edited = state.instrument.mask
    assert edited.upper[1] == edited.lower[1] and edited.t[1] == edited.t[2]


def test_mask_files_and_shapes(state, show, qtbot, chosen_file):
    panel = show(MaskPanel)
    assert not panel.enable.isEnabled()
    pick(panel.template, "pulse")
    type_value(qtbot, panel.template_form.editor("width"), "2 ms")
    panel.create_from_template()
    assert state.instrument.mask.name == "Pulse" and state.settings.mask.enabled
    assert state.instrument.mask.span[1] == pytest.approx(3e-3)
    path = chosen_file("limits.json")
    panel.save_button.click()
    saved = state.instrument.mask
    panel.clear_button.click()
    assert state.instrument.mask is None and not state.settings.mask.enabled
    panel.load_button.click()
    np.testing.assert_allclose(state.instrument.mask.upper, saved.upper)
    errors = []
    state.error.connect(errors.append)
    path.write_text("{}")
    panel.load_button.click()
    type_value(qtbot, panel.template_form.editor("edge_time"), "5 ms")
    panel.create_from_template()
    assert len(errors) == 2 and all(isinstance(e, FileError) and e.hint for e in errors)
    assert state.instrument.mask.name == "limits"


def test_coarser_masks_never_cut_into_the_band():
    t = np.linspace(0, 1, 1000)
    band = Mask(t, np.sin(9 * t) + 0.1, np.sin(9 * t) - 0.1)
    coarse = mask.coarser(band, 25)
    upper, lower = coarse.limits(t)
    assert len(coarse.t) == 25 and np.all(upper >= band.upper - 1e-9) and np.all(lower <= band.lower + 1e-9)


# --------------------------------------------------------------------------------------
# Power
# --------------------------------------------------------------------------------------


def test_power_of_the_mains_example(state, scenario, show, qtbot):
    panel = show(PowerPanel)
    scenario("Mains power")
    qtbot.waitUntil(lambda: panel.power_facts.text("active") != "---", timeout=WAIT)
    power = panel._report.power
    assert power.v_rms == pytest.approx(230, rel=0.02) and 300 < power.active < 400
    assert panel.power_facts.text("v_rms").endswith(" V")
    panel.tabs.setCurrentIndex(1)
    qtbot.waitUntil(lambda: panel.harmonics.rowCount() == 40, timeout=WAIT)
    assert panel.verdict.state == "pass"
    # Lamps have stricter limits, which the rectifier current exceeds.
    pick(panel.iec_class, "C")
    assert state.settings.power.iec_class == "C"
    qtbot.waitUntil(lambda: panel.verdict.state == "fail", timeout=WAIT)
    assert "FAIL" in [row[6] for row in panel.harmonics.rows] and "order 3" in panel.verdict_text.text()
    panel.hold.click()
    assert "efficiency" in panel.balance.text()


def test_switching_loss_and_ripple(state, scenario, show, qtbot):
    panel = show(PowerPanel)
    scenario("Switching transistor")
    panel.tabs.setCurrentIndex(3)
    qtbot.waitUntil(lambda: panel.switching_facts.text("e_on") != "---", timeout=WAIT)
    assert panel.switching_facts.text("frequency").startswith("50.0")
    type_value(qtbot, panel.r_on, "0.5")
    assert state.settings.power.on_resistance_ohm == 0.5
    panel.tabs.setCurrentIndex(2)
    qtbot.waitUntil(lambda: panel.ripple_facts[0].text("pp") != "---", timeout=WAIT)


def test_probe_scales_and_missing_channels(state, show, qtbot):
    panel = show(PowerPanel)
    publish(state, qtbot, trace(np.sin(np.arange(5000) / 50)))
    qtbot.waitUntil(lambda: "CH2" in panel.notes.text(), timeout=WAIT)
    assert "CH2 still measures V" in panel.probe_hint.text()
    type_value(qtbot, panel.i_probe, "100 mV/A")
    assert state.settings.ch2.unit == "A" and state.settings.ch2.unit_per_volt == pytest.approx(10)
    assert panel.probe_hint.text() == ""
    pick(panel.v_probe, 200.0)
    assert state.settings.ch1.probe == 200.0
    state.set("ch2.enabled", False)
    qtbot.waitUntil(lambda: panel.switch_on.isVisible() and "CH2 is off" in panel.notes.text(), timeout=WAIT)
    panel.switch_on.click()
    assert state.settings.ch2.enabled


# --------------------------------------------------------------------------------------
# Jitter
# --------------------------------------------------------------------------------------


def test_jitter_and_eye(state, scenario, show, qtbot):
    panel = show(JitterPanel)
    scenario("PRBS eye")
    state.set("timebase.seconds_per_div", 1e-4)
    qtbot.waitUntil(
        lambda: bool(panel._report and panel._report.result and panel._report.result.count > 300),
        timeout=WAIT,
    )
    assert panel._report.result.frequency == pytest.approx(1e6, rel=1e-3)
    assert 10e-9 < panel._report.result.rms < 30e-9 and "Data signal" in panel.note.text()
    pick(panel.kind, "period")
    qtbot.waitUntil(lambda: "not a clock" in panel.note.text(), timeout=WAIT)
    pick(panel.kind, "eye")
    panel.mask_on.click()
    qtbot.waitUntil(lambda: panel.eye_facts.text("hits") == "0", timeout=WAIT)
    assert panel.eye_facts.text("rate") == "1.000 Mbit/s" and panel._report.eye.height > 1.5
    type_value(qtbot, panel.mask_height, "100")
    type_value(qtbot, panel.mask_width, "100")
    qtbot.waitUntil(lambda: panel._report.hits > 0, timeout=WAIT)
    type_value(qtbot, panel.rate, "2 MHz")
    assert state.settings.jitter.unit_interval_s == pytest.approx(5e-7)


def test_clock_jitter_uses_one_slope(state, show, qtbot):
    panel = show(JitterPanel)
    state.set("jitter.kind", "tie")
    publish(state, qtbot, trace(np.sign(np.sin(np.arange(50_000) * 2 * np.pi / 100.3))))
    qtbot.waitUntil(lambda: "Clock signal" in panel.note.text(), timeout=WAIT)
    assert panel._report.result.frequency == pytest.approx(1e6 / 100.3, rel=1e-4)
    type_value(qtbot, panel.loop, "100")
    assert float(state.preferences.value("jitter/loop_hz")) == 100.0
    publish(state, qtbot, trace(np.zeros(1000)), seq=2)
    qtbot.waitUntil(lambda: "Too few edges" in panel.note.text(), timeout=WAIT)
    assert panel.facts.text("rms") == "---"


# --------------------------------------------------------------------------------------
# Frequency response
# --------------------------------------------------------------------------------------


def _expect_low_pass(result, corner):
    ratio = result.frequency / corner
    np.testing.assert_allclose(result.magnitude_db, -10 * np.log10(1 + ratio**2), atol=0.25)
    np.testing.assert_allclose(result.phase_deg, -np.degrees(np.arctan(ratio)), atol=2.0)


def test_bode_sweep_of_the_simulated_filter(state, show, qtbot, chosen_file):
    panel = show(BodePanel)
    state.set_many(
        {"bode.start_hz": 200.0, "bode.stop_hz": 5000.0, "bode.points": 6, "ch2.volts_per_div": 5.0}
    )
    before, signal = to_dict(state.settings), state.instrument.device.signal("CH1")
    assert panel.source.currentText() == "Simulated RC low pass" and panel.tabs.currentIndex() == 0
    active = []
    panel.sweeping.connect(active.append)
    with qtbot.waitSignal(panel.sweeping, timeout=30_000, check_params_cb=lambda on: not on):
        qtbot.mouseClick(panel.run_button, Qt.MouseButton.LeftButton)
        assert panel.running and panel.run_button.text() == "Abort"
    assert active == [True, False]
    _expect_low_pass(panel.result, 1000.0)
    assert to_dict(state.settings) == before
    assert state.instrument.device.signal("CH1").params == signal.params
    assert "kHz" in panel.facts.text("corners") or "Hz" in panel.facts.text("corners")
    assert panel.facts.text("phase_margin") == "none" and panel.table.rowCount() == 6
    panel.magnitude.marker_moved.emit(0, 1000.0)
    assert bode.response_at(panel.result, 1000.0)[0] == pytest.approx(-3.0, abs=0.4)
    # Normalising a sweep with itself leaves a wire.
    panel.keep.click()
    np.testing.assert_allclose(panel.shown_result().magnitude_db, 0, atol=1e-9)
    panel.second.button("delay").click()
    path = chosen_file("filter.csv")
    with qtbot.waitSignal(state.message, timeout=WAIT):
        panel.export_button.click()
    assert "Normalised" in path.read_text("utf-8-sig")
    assert not panel.grab().isNull()
    panel.clear_button.click()
    assert not panel.result.points and not panel.export_button.isEnabled()


def test_bode_with_an_external_generator_and_abort(state, show, qtbot):
    panel = show(BodePanel)
    pick(panel.source, ("external", ""))
    state.set_many({"bode.start_hz": 1000.0, "bode.stop_hz": 4000.0, "bode.points": 3})
    state.instrument.device.set_pair("filter", frequency=1100.0, corner=1000.0)
    panel.run_button.click()
    qtbot.waitUntil(panel.measure_button.isVisible, timeout=WAIT)
    assert "1.000 kHz" in panel.status.text()
    panel.measure_button.click()
    qtbot.waitUntil(lambda: len(panel.result.points) == 1, timeout=WAIT)
    # What the generator delivers counts, not what it was asked for.
    assert panel.result.frequency[0] == pytest.approx(1100.0, rel=1e-3)
    qtbot.waitUntil(panel.skip_button.isVisible, timeout=WAIT)
    panel.skip_button.click()
    qtbot.waitUntil(lambda: "4.000 kHz" in panel.status.text(), timeout=WAIT)
    panel.run_button.click()
    qtbot.waitUntil(lambda: not panel.running, timeout=WAIT)
    assert "Aborted" in panel.status.text() and len(panel.result.points) == 1


def test_impossible_sweeps_are_refused(state, show):
    panel = show(BodePanel)
    state.set("bode.start_hz", 50e3)
    assert "below the stop frequency" in panel.duration.text()
    panel.run_button.click()
    assert not panel.running and "below the stop frequency" in panel.status.text()


def test_bode_through_the_sound_card(state, show, qtbot, monkeypatch):
    """The real driver on an emulated scope whose inputs follow the tone of a fake sound card."""
    from scopestudio.device.discovery import open_device
    from scopestudio.device.emulator import EmulatedBus

    tone = types.SimpleNamespace(frequency=1000.0, amplitude=0.0)

    class FakeOutput:
        latency = 0.05

        def __init__(self, device=""):
            tone.device = device

        def set(self, frequency, amplitude):
            tone.frequency, tone.amplitude = frequency, amplitude

        def close(self):
            tone.device = None

    def volts(channel, start, n, rate):
        phase = 2 * np.pi * tone.frequency * (start + np.arange(n)) / rate
        ratio = tone.frequency / 2000.0 if channel in ("CH2", 1) else 0.0
        return tone.amplitude / math.hypot(1, ratio) * np.sin(phase - math.atan(ratio))

    monkeypatch.setattr(audio, "ToneOutput", FakeOutput)
    monkeypatch.setattr(
        audio, "output_devices", lambda rescan=False: [audio.OutputDevice(3, "USB audio", 2, 48e3, True)]
    )
    bus = EmulatedBus()
    bus.add_device(signal=volts)
    state.instrument.connect(open_device(backend=bus))
    panel = show(BodePanel)
    qtbot.waitUntil(lambda: panel.source.findText("USB audio") >= 0, timeout=WAIT)
    pick(panel.source, ("sound", "USB audio"))
    state.set_many({"bode.start_hz": 1000.0, "bode.stop_hz": 4000.0, "bode.points": 3})
    with qtbot.waitSignal(panel.sweeping, timeout=30_000, check_params_cb=lambda on: not on):
        panel.run_button.click()
        qtbot.waitUntil(lambda: tone.device == "USB audio", timeout=WAIT)
    assert tone.device is None
    _expect_low_pass(panel.result, 2000.0)


def test_no_sound_card(state, show, qtbot, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise audio.AudioError("This PC has no sound output.", "Use an external generator.")

    monkeypatch.setattr(audio, "output_devices", refuse)
    monkeypatch.setattr(audio, "ToneOutput", refuse)
    state.instrument.disconnect()
    panel = show(BodePanel)
    qtbot.waitUntil(lambda: "no sound output" in panel.advice.text(), timeout=WAIT)
    panel.run_button.click()
    qtbot.waitUntil(lambda: not panel.running, timeout=WAIT)
    assert "No oscilloscope" in panel.status.text()


# --------------------------------------------------------------------------------------
# Recorder
# --------------------------------------------------------------------------------------


@pytest.fixture
def recorded(state, show, qtbot):
    """Recorder panel with half a second of the 1 kHz sine open."""
    state.set("timebase.seconds_per_div", 1e-3)
    state.set("timebase.sample_rate", 1e6)
    panel = show(RecorderPanel)
    qtbot.mouseClick(panel.stream.record_button, Qt.MouseButton.LeftButton)
    assert panel.recording and state.instrument.running
    qtbot.waitUntil(lambda: panel.stream._recorder.status.seconds > 0.5, timeout=WAIT)
    qtbot.waitUntil(lambda: panel.stream.facts.text("size") != "---", timeout=WAIT)
    panel.toggle_recording()
    qtbot.waitUntil(lambda: panel.stream.viewer.reader is not None, timeout=WAIT)
    yield panel
    panel.shutdown()


def test_record_browse_and_show(recorded, state, qtbot):
    page, viewer = recorded.stream, recorded.stream.viewer
    assert not recorded.recording and page.record_button.text() == "Start recording"
    reader = viewer.reader
    assert reader.complete and reader.channels == ("CH1", "CH2") and "no gaps" in page.info.text()
    qtbot.wait(50)
    whole = viewer.visible_range
    assert whole == pytest.approx((reader.t_start, reader.t_stop), rel=1e-6)
    port = viewer.plot.viewport()
    for _ in range(12):
        wheel(port, 120)
    zoomed = viewer.visible_range
    assert zoomed[1] - zoomed[0] < 0.6 * (whole[1] - whole[0])
    assert viewer.window_marker.getRegion() == pytest.approx(zoomed)
    viewer.window_marker.setRegion((0.1, 0.11))
    assert viewer.visible_range == pytest.approx((0.1, 0.11), abs=1e-6)
    page.show_range_in_scope()
    qtbot.waitUntil(lambda: state.latest is not None and state.latest.frame.seq < 0, timeout=WAIT)
    shown = state.latest.frame["CH1"]
    assert not state.instrument.running and state.settings.timebase.seconds_per_div == 1e-3
    assert shown.t0 == pytest.approx(-5e-3, abs=2e-6) and shown.duration == pytest.approx(0.01, rel=1e-3)
    assert np.ptp(shown.y) == pytest.approx(4.0, abs=0.2)
    qtbot.wait(200)
    assert state.latest.frame.seq < 0  # no late live frame replaces it
    page.all_button.click()
    assert viewer.visible_range == pytest.approx(whole, rel=1e-6)


@pytest.mark.parametrize("suffix", [".csv", ".s6rec"])
def test_export_a_range(suffix, recorded, state, qtbot, chosen_file):
    path = chosen_file(f"part{suffix}")
    recorded.stream.viewer.set_range(0.1, 0.12)
    with qtbot.waitSignal(state.message, timeout=WAIT, check_params_cb=lambda text, _ms: "Saved" in text):
        recorded.stream.export_button.click()
    assert path.stat().st_size > 10_000 and recorded.stream.export_button.isEnabled()
    if suffix == ".csv":
        rows = [line for line in path.read_text("utf-8-sig").splitlines() if line[:1] in "-0123456789"]
        assert len(rows) == pytest.approx(20_000, abs=3)


def test_recording_ends_at_the_time_limit(state, show, qtbot):
    panel = show(RecorderPanel)
    type_value(qtbot, panel.stream.max_time, "200 ms")
    with qtbot.waitSignal(panel.recording_changed, timeout=WAIT, check_params_cb=lambda on: not on):
        panel.toggle_recording()
    qtbot.waitUntil(lambda: panel.stream.viewer.reader is not None, timeout=WAIT)
    assert panel.stream.viewer.reader.t_stop == pytest.approx(0.2, abs=1e-3)
    panel.shutdown()


def test_recording_without_a_device(state, show, qtbot):
    panel = show(RecorderPanel)
    state.instrument.disconnect()
    with qtbot.waitSignal(state.error) as caught:
        panel.toggle_recording()
    assert "no signal" in str(caught.args[0]) and not panel.recording


def test_measurement_log_with_alarm(state, show, qtbot, monkeypatch):
    beeps = []
    monkeypatch.setattr(QApplication, "beep", lambda: beeps.append(1))
    panel = show(RecorderPanel)
    page = panel.log
    panel.tabs.setCurrentWidget(page)
    assert page.pages.currentIndex() == 1 and not page.log_button.isEnabled()
    page._add_examples()
    state.set("measurements", [*state.settings.measurements, MeasurementRequest("vpp", "CH2")])
    assert page.list.topLevelItemCount() == 3
    page.list.topLevelItem(2).setCheckState(0, Qt.CheckState.Unchecked)
    with qtbot.waitSignal(state.result, timeout=WAIT):
        state.instrument.run()
    page.list.setCurrentItem(page.list.topLevelItem(1))  # RMS of a 4 Vpp sine: 1.41 V
    pick(page.condition, "above")
    type_value(qtbot, page.high, "1.2 V")
    type_value(qtbot, page.interval, "100 ms")
    page.log_button.click()
    path = page._log.path
    panel.tabs.setCurrentIndex(0)  # logging goes on in the background
    qtbot.waitUntil(lambda: page._log.rows >= 4 and "active" in page.facts.text("alarms"), timeout=WAIT)
    assert beeps == [1] and not page.condition.isEnabled()
    panel.tabs.setCurrentWidget(page)
    page.log_button.click()
    lines = [line for line in path.read_text("utf-8-sig").splitlines() if not line.startswith("#")]
    assert lines[0].split(",")[3:] == ["Frequency CH1 (Hz)", "RMS CH1 (V)", "Alarms"]
    cells = lines[-2].split(",")
    assert float(cells[3]) == pytest.approx(1000, rel=1e-3) and "above 1.2" in cells[5]
    assert len(page._curve.getData()[0]) >= 4
    assert json.loads(state.preferences.value("logger/skipped")) == ["vpp|CH2|"]


def test_alarm_rules():
    rule = AlarmRule("outside", low=5.0, high=1.0)
    limit = rule.limit("x")
    assert (limit.low, limit.high) == (1.0, 5.0) and rule.text("V") == "outside 1.00 V to 5.00 V"
    assert AlarmRule().limit("x") is None and AlarmRule("above", high=2.0).limit("x").low == -math.inf


# --------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------


def test_generator_changes_the_demo_signals(state, show, qtbot):
    panel = show(GeneratorPanel)
    device = state.instrument.device
    card = panel.cards["CH1"]
    assert card.signal.currentData() == "sine"
    type_value(qtbot, card.form_widget.editor("frequency"), "2.5 kHz")
    assert device.signal("CH1").params["frequency"] == 2500.0
    pick(card.signal, "uart")
    assert device.signal("CH1").key == "uart" and device.signal("CH2").key == "square"
    panel.mode.button("pair").click()
    qtbot.waitUntil(lambda: panel.modes.currentIndex() == 1)
    assert device.signal("CH1").pair and "SCL" in panel.pair_card.description.text()
    pick(panel.pair_card.signal, "spi")
    data = panel.pair_card.form_widget.editor("data")
    data.setText("not hex")
    data.editingFinished.emit()
    assert panel.pair_card.problem.isVisible() and device.signal("CH1").params["data"] != "not hex"
    data.setText("AA 55")
    data.editingFinished.emit()
    assert not panel.pair_card.problem.isVisible() and device.signal("CH1").params["data"] == "AA 55"
    panel.mode.button("single").click()
    qtbot.waitUntil(lambda: panel.modes.currentIndex() == 0)


def test_generator_follows_examples_and_needs_the_demo_device(state, show, qtbot):
    panel = show(GeneratorPanel)
    pick(panel.scenario, "I2C sensor")
    panel.load.click()
    assert panel.pair_card.signal.currentData() == "i2c" and state.settings.decoders[0].protocol == "i2c"
    qtbot.waitUntil(lambda: state.latest is not None, timeout=WAIT)
    state.instrument.device.set_signal("CH1", "ecg")
    state.instrument.device.set_signal("CH2", "noise")
    qtbot.waitUntil(lambda: panel.cards["CH1"].signal.currentData() == "ecg", timeout=WAIT)
    state.instrument.disconnect()
    qtbot.waitUntil(lambda: panel.pages.currentIndex() == 1, timeout=WAIT)
    assert panel.explanation.title.text() == "No device connected"


# --------------------------------------------------------------------------------------
# Sound output
# --------------------------------------------------------------------------------------


class FakeStream:
    def __init__(self, device, samplerate, channels, dtype, callback):
        self.device, self.rate, self.channels, self.callback = device, samplerate, channels, callback
        self.active, self.latency = False, 0.12

    def start(self):
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        self.active = False

    def play(self, frames, underflow=False):
        out = np.full((frames, self.channels), np.nan, np.float32)
        self.callback(out, frames, None, types.SimpleNamespace(output_underflow=underflow))
        return out


@pytest.fixture
def sound(monkeypatch):
    """A sound system with the usual Windows duplicates."""

    def device(name, api, channels=2, rate=48000.0):
        return {"name": name, "hostapi": api, "max_output_channels": channels, "default_samplerate": rate}

    fake = types.SimpleNamespace(
        PortAudioError=type("PortAudioError", (Exception,), {}),
        devices=[
            device("Speakers (short na", 0), device("Speakers (Realtek)", 1), device("Microphone", 1, channels=0),
            device("Headphones", 1, rate=44100.0),
        ],
        apis=[
            {"name": "MME", "default_output_device": 0},
            {"name": "Windows WASAPI", "default_output_device": 3},
        ],
        streams=[],
        restarts=[],
    )  # fmt: skip
    fake.query_devices = lambda: fake.devices
    fake.query_hostapis = lambda: fake.apis
    fake._terminate = lambda: fake.restarts.append("stop")
    fake._initialize = lambda: fake.restarts.append("start")

    def stream(**options):
        fake.streams.append(FakeStream(**options))
        return fake.streams[-1]

    fake.OutputStream = stream
    monkeypatch.setattr(audio, "_load", lambda: fake)
    return fake


def test_output_devices(sound):
    devices = audio.output_devices(rescan=True)
    assert [d.name for d in devices] == ["Headphones", "Speakers (Realtek)"] and sound.restarts == [
        "stop",
        "start",
    ]
    assert devices[0].is_default and devices[0].max_frequency == pytest.approx(19845)
    assert audio.find_device().name == "Headphones" and audio.find_device("Speakers (Realtek)").index == 1
    with pytest.raises(audio.AudioError, match="not connected"):
        audio.find_device("USB")
    sound.devices.clear()
    with pytest.raises(audio.AudioError, match="no sound output") as caught:
        audio.find_device()
    assert caught.value.hint


def test_tone_output(sound):
    with audio.ToneOutput() as tone:
        stream = sound.streams[0]
        assert (stream.device, stream.rate) == (3, 44100.0) and tone.playing and tone.latency == 0.12
        tone.set(1000.0, 0.5)
        stream.play(2000)  # fade in
        block = stream.play(4410, underflow=True)
        assert tone.underflows == 1 and np.array_equal(block[:, 0], block[:, 1])
        spectrum = np.abs(np.fft.rfft(block[:, 0])) / 2205
        assert np.argmax(spectrum) == 100 and spectrum.max() == pytest.approx(0.5, rel=1e-3)
        with pytest.raises(audio.AudioError, match=r"19\.8"):
            tone.set(21_000.0, 0.5)
        stream.active = False  # unplugged
        with pytest.raises(audio.AudioError, match="stopped"):
            tone.set(1000.0, 0.5)
    assert not tone.playing
    tone.close()


def test_sound_errors_are_readable(sound, monkeypatch):
    def refuse(**_options):
        raise sound.PortAudioError("Error opening OutputStream: Device unavailable [PaErrorCode -9985]")

    monkeypatch.setattr(sound, "OutputStream", refuse)
    with pytest.raises(audio.AudioError, match=r"Device unavailable\.$"):
        audio.ToneOutput()


def test_missing_sound_library(monkeypatch):
    import builtins

    original = builtins.__import__

    def without(name, *args, **kwargs):
        if name == "sounddevice":
            raise OSError("PortAudio library not found")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without)
    with pytest.raises(audio.AudioError, match="PortAudio") as caught:
        audio.output_devices()
    assert "external generator" in caught.value.hint


def test_generator_shows_half_of_a_two_line_signal(state, show):
    device = state.instrument.device
    device.set_pair("i2c")
    panel = show(GeneratorPanel)
    assert panel.modes.currentIndex() == 1
    device.set_signal("CH1", "sine")  # as the probe assistant does; CH2 goes on with its line of the bus
    panel.refresh()
    assert panel.modes.currentIndex() == 0
    assert panel.cards["CH1"].signal.currentData() == "sine"
    assert "Choose a signal" in panel.cards["CH2"].description.text()
    pick(panel.cards["CH2"].signal, "square")
    assert device.signal("CH2").key == "square"
