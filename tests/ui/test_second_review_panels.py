# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the second review of the panels: tabs, recorder, decoder, sweep, meter, XY and reports."""

import threading
import time
from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QMainWindow, QTabWidget, QWidget

from scopestudio.core.types import (
    DecoderSettings,
    Frame,
    MeasurementRequest,
    ScopeSettings,
    Trace,
    TriggerMode,
    from_dict,
    to_dict,
)
from scopestudio.decoders import Annotation
from scopestudio.device.base import DeviceDisconnected
from scopestudio.device.demo import DemoDevice
from scopestudio.instrument import AnalysisResult, Instrument
from scopestudio.io import exporters, report
from scopestudio.ui import theme
from scopestudio.ui.borrow import keeper_of
from scopestudio.ui.dialogs.export import ExportDialog, shown_result
from scopestudio.ui.dialogs.report import ReportDialog
from scopestudio.ui.docks import bode, decoder
from scopestudio.ui.docks.base import Panel, in_front, is_seen, pause_after
from scopestudio.ui.docks.bode import BodePanel
from scopestudio.ui.docks.common import LatestJob, shown_window
from scopestudio.ui.docks.decoder import DecoderPanel
from scopestudio.ui.docks.jitter import JitterPanel
from scopestudio.ui.docks.mask import MaskPanel
from scopestudio.ui.docks.meter import MeterPanel
from scopestudio.ui.docks.power import PowerPanel
from scopestudio.ui.docks.recorder import RecorderPanel
from scopestudio.ui.docks.registry import SPECS, PanelDock
from scopestudio.ui.docks.spectrogram import SpectrogramPanel
from scopestudio.ui.docks.xy import XyPanel
from timing import PATIENCE

WAIT = 10_000  # ms


@pytest.fixture
def show(state, qtbot):
    def make(cls, width=1000, height=320):
        panel = cls(state)
        qtbot.addWidget(panel)
        panel.resize(width, height)
        panel.show()
        qtbot.waitExposed(panel)
        return panel

    return make


@pytest.fixture
def docks(state, qtbot):
    """``docks("spectrum", "meter")`` opens these panels as tabs, the last one in front."""
    window = QMainWindow()
    qtbot.addWidget(window)
    window.setCentralWidget(QWidget())
    window.resize(1200, 800)

    def make(*keys):
        found = {}
        for spec in (s for key in keys for s in SPECS if s.key == key):
            dock = found[spec.key] = PanelDock(spec, state, window)
            window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
            if len(found) > 1:
                window.tabifyDockWidget(next(iter(found.values())), dock)
        window.show()
        qtbot.waitExposed(window)
        for dock in found.values():
            dock.raise_()
            qtbot.waitUntil(lambda dock=dock: dock.panel is not None and is_seen(dock.panel), timeout=WAIT)
        return found

    return make


@pytest.fixture
def held(state, monkeypatch):
    """Background jobs wait in this list until the test delivers their results with ``deliver``."""
    jobs = []

    def hold(work, done, failed=None, *, owner=None):
        jobs.append(lambda: done(work()))

    monkeypatch.setattr(state, "run_in_background", hold)
    return jobs


def deliver(jobs):
    for job in tuple(jobs):
        jobs.remove(job)
        job()


def publish(state, qtbot, *traces, seq=1):
    frame = Frame(seq=seq, traces={t.name: t for t in traces}, sample_rate=1e6)
    with qtbot.waitSignal(state.result, timeout=WAIT, check_params_cb=lambda r: r.frame.seq == seq):
        state.instrument.show_frame(frame)
    return state.latest


def sine(name="CH1", amplitude=1.0, frequency=1000.0, unit="V"):
    t = np.arange(20_000) * 1e-6
    y = (amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    return Trace(name, y, 1e-6, -0.01, unit=unit, lsb=0.01)


def elsewhere(action):
    """Do something like a remote client: on another thread, before the window hears of it."""
    thread = threading.Thread(target=action)
    thread.start()
    thread.join(10)


# --------------------------------------------------------------------------------------
# Panels behind other tabs
# --------------------------------------------------------------------------------------


def test_a_panel_behind_another_tab_does_not_work(state, docks, qtbot):
    state.instrument.run()
    found = docks("jitter", "spectrum", "meter", "measurements")
    calls = dict.fromkeys(found, 0)
    for key, dock in found.items():

        def counted(result, key=key, original=dock.panel.show_result):
            calls[key] += 1
            original(result)

        dock.panel.show_result = counted
    meter = found["meter"].panel
    qtbot.waitUntil(lambda: calls["measurements"] >= 5, timeout=WAIT)
    assert calls["jitter"] == calls["spectrum"] == 0
    assert not state.settings.spectrum.enabled, "the analysis is only for the panel"
    assert not meter.meter.active and not meter._timer.isActive(), "the total has to stand still"

    found["spectrum"].raise_()
    qtbot.waitUntil(lambda: calls["spectrum"] and state.latest.spectra != {}, timeout=WAIT)
    assert state.settings.spectrum.enabled
    found["meter"].raise_()
    qtbot.waitUntil(lambda: meter.meter.active and meter._timer.isActive(), timeout=WAIT)
    assert not state.settings.spectrum.enabled


def test_a_running_average_survives_another_tab(state, docks, qtbot):
    state.set("spectrum.average", "peak_hold")
    found = docks("spectrum", "jitter")
    assert is_seen(found["jitter"].panel) and state.settings.spectrum.enabled


def test_the_newest_result_is_there_when_the_tab_comes_to_the_front(state, docks, qtbot):
    found = docks("jitter", "measurements")
    state.set("jitter.kind", "period")
    publish(state, qtbot, sine(), seq=5)
    assert found["jitter"].panel._report is None or found["jitter"].panel._report.result is None
    found["jitter"].raise_()  # the scope is stopped, so no other result will come
    panel = found["jitter"].panel
    qtbot.waitUntil(lambda: panel._report is not None and panel._report.result is not None, timeout=WAIT)


def test_a_minimised_window_does_not_draw_but_goes_on_counting(state, docks, qtbot):
    panel = docks("measurements", "meter")["meter"].panel
    window = panel.window()
    shown = []
    panel.show_result = shown.append
    window.showMinimized()
    qtbot.waitUntil(lambda: not panel.seen, timeout=WAIT)
    publish(state, qtbot, sine(), seq=7)
    qtbot.wait(50)
    assert not shown and in_front(panel) and panel.meter.active
    window.showNormal()
    qtbot.waitUntil(lambda: [r.frame.seq for r in shown] == [7], timeout=WAIT)


def test_pages_inside_a_panel_follow_its_dock(state, docks, qtbot):
    found = docks("measurements", "recorder")
    recorder = found["recorder"].panel
    told = []
    recorder.stream.deactivated = lambda: told.append("away")
    recorder.stream.activated = lambda: told.append("back")
    found["measurements"].raise_()
    qtbot.waitUntil(lambda: told == ["away"], timeout=WAIT)
    found["recorder"].raise_()
    qtbot.waitUntil(lambda: told == ["away", "back"], timeout=WAIT)
    assert in_front(recorder.stream) and not in_front(recorder.log)


def test_in_front_ignores_what_covers_a_widget_from_inside(qtbot):
    tabs, page = QTabWidget(), QWidget()
    qtbot.addWidget(tabs)
    tabs.addTab(page, "A")
    tabs.addTab(QWidget(), "B")
    child = QWidget()
    child.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
    layout = QHBoxLayout(page)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(child)
    assert not in_front(page)
    tabs.resize(300, 200)
    tabs.show()
    qtbot.waitExposed(tabs)
    assert page.visibleRegion().isEmpty() and in_front(page)
    page.move(-1000, 0)  # like a dock behind another tab
    assert page.isVisible() and not in_front(page)


class Slow(Panel):
    COST = 0.004

    def __init__(self, state):
        super().__init__(state)
        self.shown = []

    def show_result(self, result):
        time.sleep(self.COST)
        self.shown.append(result.frame.seq)


def test_several_panels_leave_time_for_the_live_display(state, qtbot):
    state.instrument.stop()
    qtbot.waitUntil(lambda: not state.instrument.running, timeout=WAIT)
    window = QWidget()
    qtbot.addWidget(window)
    row = QHBoxLayout(window)
    panels = [Slow(state) for _ in range(4)]
    for panel in panels:
        row.addWidget(panel)
    window.resize(800, 200)
    window.show()
    qtbot.waitExposed(window)
    assert pause_after(state, 0.01) >= 6 * 0.01 and pause_after(state, 0.0) >= 0.1

    began, results = time.perf_counter(), 0
    while time.perf_counter() - began < 0.6:
        results += 1
        state.latest = AnalysisResult(Frame(seq=results, traces={}, sample_rate=1e6), state.settings)
        state.result.emit(state.latest)
        qtbot.wait(2)
    updates = sum(len(panel.shown) for panel in panels)
    assert updates < 0.4 * results
    assert all(panel.shown == sorted(set(panel.shown)) for panel in panels)
    for panel in panels:  # what came during a pause is not lost
        qtbot.waitUntil(lambda panel=panel: panel.shown[-1] == results, timeout=WAIT)


def test_one_panel_alone_may_follow_every_result(state, show):
    show(Slow)
    assert pause_after(state, 0.0) == 0.0 and pause_after(state, 0.01) == 0.01


# --------------------------------------------------------------------------------------
# Results that come too late
# --------------------------------------------------------------------------------------


def test_cancelled_jobs_deliver_nothing(state, qtbot, held):
    owner = QWidget()
    qtbot.addWidget(owner)
    job, seen = LatestJob(state, owner), []
    job.submit(lambda: "old", seen.append)
    job.submit(lambda: "waiting", seen.append)
    job.cancel()
    deliver(held)
    qtbot.waitUntil(lambda: not job.busy, timeout=WAIT)
    assert seen == [] and held == []
    job.submit(lambda: "first", seen.append)
    job.cancel()
    job.submit(lambda: "new", seen.append)  # while the cancelled one is still running
    deliver(held)
    qtbot.waitUntil(lambda: len(held) == 1, timeout=WAIT)
    deliver(held)
    assert seen == ["new"]


@pytest.mark.parametrize("cls", [PowerPanel, JitterPanel, XyPanel, SpectrogramPanel])
def test_a_late_result_does_not_hide_that_the_channel_is_off(cls, state, show, qtbot, held):
    state.preferences.setValue("spectrogram/source", "CH2")
    state.set("jitter.source", "CH2")
    publish(state, qtbot, sine("CH1"), sine("CH2", unit="A"), seq=1)
    panel = show(cls)
    assert held, "the analysis of the record with both channels has begun"
    state.set("ch2.enabled", False)
    publish(state, qtbot, sine("CH1"), seq=2)

    def texts():
        if cls is PowerPanel:
            assert "mean" not in panel.power_plot._caption_text and not panel._mean_line.isVisible()
            return panel.notes.isVisible(), panel.notes.text(), panel.power_facts.text("active")
        if cls is JitterPanel:
            return panel.note.isVisible(), panel.note.text(), panel.facts.text("rms")
        return panel.hint.isVisible(), panel.hint.text(), "---"

    expected = (True, "CH2 is off. Switch it on first.", "---")
    qtbot.waitUntil(lambda: texts() == expected, timeout=WAIT)
    deliver(held)
    assert texts() == expected


# --------------------------------------------------------------------------------------
# Decoder that is removed while its events are prepared
# --------------------------------------------------------------------------------------


@pytest.fixture
def two_buses(state, qtbot, monkeypatch, held):
    """A decoder panel whose table is still being prepared; ``state`` shows no real frames."""
    monkeypatch.setattr(decoder, "_SYNC_LIMIT", 0)
    events = [
        [Annotation(i * 1e-3, i * 1e-3 + 5e-4, "data", f"{name}{i}", value=i, row="data") for i in range(5)]
        for name in "ab"
    ]
    buses = [DecoderSettings(protocol="uart", sources={"tx": key}) for key in ("CH1", "CH2")]
    state.instrument.stop()
    qtbot.waitUntil(lambda: not state.instrument.running, timeout=WAIT)
    state.set("decoders", buses)
    qtbot.wait(100)
    frame = Frame(seq=1, traces={"CH1": sine("CH1"), "CH2": sine("CH2")}, sample_rate=1e6)
    state.latest = AnalysisResult(frame, state.settings.copy(), annotations=events)
    panel = DecoderPanel(state)
    qtbot.addWidget(panel)
    panel.resize(1000, 320)
    panel.show()
    qtbot.waitExposed(panel)
    assert held and panel.model.rowCount() == 0
    return panel


def test_decoder_removed_by_a_remote_client_while_its_table_is_prepared(state, two_buses, held):
    elsewhere(lambda: state.instrument.update("decoders", []))
    deliver(held)  # before the window has heard of the change
    assert two_buses.model.rowCount() == 0 and not two_buses.export_button.isEnabled()
    two_buses.export()
    two_buses._set_option("baud", 9600)
    two_buses._set_threshold("CH1", 1.0)
    two_buses._wire("tx", "CH2")
    assert state.settings.decoders == []


def test_table_of_a_removed_decoder_is_not_shown_for_the_next_one(state, two_buses, held, qtbot):
    late = held.copy()
    qtbot.mouseClick(two_buses.remove_button, Qt.MouseButton.LeftButton)
    assert [d.sources["tx"] for d in state.settings.decoders] == ["CH2"]
    held[:] = late
    deliver(held)
    assert [e.text for e in two_buses.model.shown_events if e.text.startswith("a")] == []


# --------------------------------------------------------------------------------------
# Recorder and log need a scope that goes on
# --------------------------------------------------------------------------------------


@pytest.fixture
def recorder(state, show, tmp_path):
    state.preferences.setValue("folders/recordings", str(tmp_path))
    state.set("timebase.seconds_per_div", 1e-4)
    panel = show(RecorderPanel)
    yield panel
    panel.shutdown()


def test_recording_goes_on_with_trigger_mode_single(state, recorder, qtbot):
    state.set_many({"trigger.mode": TriggerMode.SINGLE, "acquisition.segments": 3})
    page = recorder.stream
    with qtbot.waitSignal(state.message, timeout=WAIT, check_params_cb=lambda text, _: "Normal" in text):
        page.record_button.click()
    qtbot.waitUntil(lambda: page._recorder.status.seconds > 0.5, timeout=WAIT)
    assert state.instrument.running and state.settings.trigger.mode is TriggerMode.NORMAL
    assert state.settings.acquisition.segments == 1 and not page.pause_note.isVisible()
    page.stop_recording()
    qtbot.waitUntil(lambda: page.viewer.reader is not None, timeout=WAIT)
    assert page.viewer.reader.t_stop > 0.5


def test_probe_factor_is_corrected_during_a_recording(state, recorder, qtbot):
    page = recorder.stream
    page.start_recording()
    qtbot.waitUntil(lambda: page._recorder.status.seconds > 0.2, timeout=WAIT)
    state.set("ch1.probe", 10.0)
    with keeper_of(state).looking_at_file():  # somebody opens a file: that is no correction
        state.instrument.update("ch1.probe", 500.0)
    keeper_of(state).back_to_live()
    state.instrument.run()
    seconds = page._recorder.status.seconds
    qtbot.waitUntil(lambda: page._recorder.status.seconds > seconds + 0.2, timeout=WAIT)
    page.stop_recording()
    qtbot.waitUntil(lambda: page.viewer.reader is not None, timeout=WAIT)
    reader = page.viewer.reader
    assert reader.settings.ch1.probe == 10.0
    trace = reader.trace("CH1", 0.0, 0.05).y
    assert np.nanmax(trace) - np.nanmin(trace) == pytest.approx(40, rel=0.1)  # 4 V in the demo device, x10
    assert "probe or unit changed" in page.info.text() and "changed during" in page.info.toolTip()

    state.set("ch1.probe", 1.0)
    page.viewer.set_range(0.02, 0.05)
    page.scale_button.click()
    trace = reader.trace("CH1", 0.0, 0.05).y
    assert np.nanmax(trace) - np.nanmin(trace) == pytest.approx(4, rel=0.1)
    assert page.viewer.visible_range == pytest.approx((0.02, 0.05), rel=1e-3)


def test_another_signal_source_ends_recording_and_log(state, recorder, qtbot):
    state.set("measurements", [MeasurementRequest("vpp", "CH1")])
    page, log = recorder.stream, recorder.log
    page.start_recording()
    log.start_log()
    qtbot.waitUntil(lambda: page._recorder.status.seconds > 0.3, timeout=WAIT)
    messages = []
    state.message.connect(lambda text, _: messages.append(text))
    other = DemoDevice()
    other.info = replace(other.info, serial="ANOTHER")
    other.set_signal("CH1", "dc", voltage=-4.0)
    state.instrument.connect(other)
    state.instrument.run()
    qtbot.waitUntil(lambda: page.viewer.reader is not None and not log.logging, timeout=WAIT)
    assert sum("Another signal source" in text for text in messages) == 2
    qtbot.wait(200)
    reader = page.viewer.reader
    assert float(np.nanmin(reader.overview("CH1", 0, reader.t_stop, 50).low)) > -3.0


def test_errors_of_a_closed_recording_are_not_told(state, recorder, qtbot):
    viewer, errors = recorder.stream.viewer, []
    state.error.connect(errors.append)
    viewer.reader = current = object()
    viewer._failed(object(), ValueError("cannot reshape array"))
    assert errors == []
    viewer._failed(current, ValueError("damaged"))
    assert len(errors) == 1
    viewer.reader = None


def test_recording_turns_an_armed_single_into_a_run(state, recorder, qtbot):
    state.set_many({"trigger.mode": TriggerMode.AUTO, "trigger.level": 100.0})
    state.instrument.single()
    recorder.stream.start_recording()
    state.set("trigger.level", 0.0)
    qtbot.waitUntil(lambda: recorder.stream._recorder.status.seconds > 0.4, timeout=WAIT)
    assert state.instrument.running


def test_a_paused_recording_says_so(state, recorder, qtbot, monkeypatch):
    page = recorder.stream
    monkeypatch.setattr(page, "PATIENCE", 0.3)
    page.start_recording()
    qtbot.waitUntil(lambda: page._recorder.status.samples > 0, timeout=WAIT)
    with qtbot.waitSignal(state.message, timeout=WAIT, check_params_cb=lambda text, _: "paused" in text):
        state.instrument.single()
    assert page.recording and page.pause_note.isVisible()
    assert page.pause_note.text() == "Paused: the scope is stopped. Press Run to go on."
    assert page.empty.title.text() == "Recording paused"
    assert page.lamp._color.name() == theme.current().warn.lower()
    before = page._recorder.status.samples
    state.instrument.run()
    qtbot.waitUntil(lambda: not page.pause_note.isVisible(), timeout=WAIT)
    assert page._recorder.status.samples > before
    assert page.lamp._color.name() == theme.current().error.lower()


def test_log_without_new_values_says_so(state, recorder, qtbot, monkeypatch):
    state.set_many({"trigger.mode": TriggerMode.SINGLE, "measurements": [MeasurementRequest("vpp", "CH1")]})
    page = recorder.log
    recorder.tabs.setCurrentIndex(1)
    monkeypatch.setattr(page, "PATIENCE", 0.3)
    page.log_button.click()
    qtbot.wait(800)
    assert state.instrument.running and state.settings.trigger.mode is TriggerMode.NORMAL
    qtbot.waitUntil(lambda: page.problem.isHidden(), timeout=WAIT)
    state.set("trigger.level", 100.0)
    qtbot.waitUntil(lambda: page.problem.text().endswith("the scope waits for a trigger."), timeout=WAIT)
    state.instrument.stop()
    qtbot.waitUntil(lambda: "the scope is stopped" in page.problem.text(), timeout=WAIT)
    assert page.lamp._color.name() == theme.current().warn.lower()
    page.log_button.click()
    assert page.problem.isHidden()


# --------------------------------------------------------------------------------------
# Frequency response
# --------------------------------------------------------------------------------------


@pytest.fixture
def sweep(state, show, qtbot):
    """A long sweep on a scope that was running with settings of the user."""
    state.set_many(
        {
            "timebase.seconds_per_div": 2e-4,
            "trigger.mode": TriggerMode.NORMAL,
            "bode.points": 200,
            "bode.start_hz": 500.0,
            "bode.stop_hz": 5000.0,
        }
    )
    state.instrument.run()
    qtbot.waitUntil(lambda: state.instrument.running, timeout=WAIT)
    panel = show(BodePanel)
    panel.start_sweep()
    qtbot.waitUntil(lambda: len(panel.result.points) >= 1, timeout=WAIT)
    yield panel
    panel.shutdown()


def users_settings(state):
    s = state.settings
    return s.timebase.seconds_per_div, s.timebase.sample_rate, s.trigger.mode


def test_unplugging_ends_a_sweep_and_the_scope_runs_when_it_is_back(state, sweep, qtbot, monkeypatch):
    instrument = state.instrument
    monkeypatch.setattr(Instrument, "RECONNECT_INTERVAL", 3.0)
    began = time.monotonic()
    elsewhere(lambda: instrument._on_error(DeviceDisconnected("The scope was disconnected.")))
    qtbot.waitUntil(lambda: not sweep.running, timeout=WAIT)
    assert time.monotonic() - began < 3 * PATIENCE and instrument.reconnecting
    assert "disconnected" in sweep.status.text() and "new sweep" in sweep.status.text()
    assert users_settings(state) == (2e-4, 0.0, TriggerMode.NORMAL)
    qtbot.waitUntil(lambda: instrument.device is not None and instrument.running, timeout=WAIT)


def test_a_sweep_puts_the_scope_back_even_if_the_source_cannot_be_closed(state, sweep, qtbot, monkeypatch):
    def broken(self):
        raise TypeError("got multiple values for argument 'channel'")

    monkeypatch.setattr(bode.DemoSource, "close", broken)
    assert users_settings(state) != (2e-4, 0.0, TriggerMode.NORMAL)
    sweep.toggle()
    qtbot.waitUntil(lambda: not sweep.running, timeout=WAIT)
    assert sweep.status.text().startswith("Aborted.")
    assert users_settings(state) == (2e-4, 0.0, TriggerMode.NORMAL)
    qtbot.waitUntil(lambda: state.instrument.running, timeout=WAIT)


# --------------------------------------------------------------------------------------
# Settings of the panels
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("changes", [{"ch1.probe": 10.0}, {"ch1.unit": "A"}, {"ch1.user_offset_v": 1.0}])
def test_voltmeter_does_not_mix_scales(changes, state, show, qtbot):
    state.instrument.device.set_signal("CH1", "sine", frequency=1000.0, amplitude=2.0, offset=1.0)
    state.preferences.setValue("meter/integration", 0.2)
    state.instrument.run()
    panel = show(MeterPanel)
    qtbot.waitUntil(lambda: "dc" in panel._extremes, timeout=WAIT)
    panel.null_button.click()
    assert panel._null is not None and panel.null_button.isChecked()
    state.set_many(changes)
    qtbot.waitUntil(lambda: not panel.null_button.isChecked(), timeout=WAIT)
    qtbot.waitUntil(lambda: "dc" in panel._extremes, timeout=WAIT)
    low, high = panel._extremes["dc"]
    assert panel._null is None
    assert high - low < 0.05 * abs(high), "nothing has changed at the input"
    assert low == pytest.approx(panel.meter.reading.dc, rel=0.05)


def test_component_test_is_a_setting(state, show, qtbot):
    panel = show(XyPanel)
    panel.iv.click()
    panel.resistor.lineEdit().selectAll()
    qtbot.keyClicks(panel.resistor.lineEdit(), "100")
    qtbot.keyClick(panel.resistor.lineEdit(), Qt.Key.Key_Return)
    state.set("xy.circuit", "direct")
    assert state.settings.xy.component_test and state.settings.xy.series_ohm == 100.0
    stored = from_dict(ScopeSettings, to_dict(state.settings))
    state.set_many({"xy.component_test": False, "xy.series_ohm": 1000.0, "xy.circuit": "low"})
    assert not panel.iv.isChecked() and panel.resistor.value() == 1000.0 and not panel.curve_row.isVisible()
    state.instrument.apply_settings(stored)  # a session or a preset
    qtbot.waitUntil(lambda: panel.iv.isChecked(), timeout=WAIT)
    assert panel.resistor.value() == 100.0 and panel.curve_row.isVisible()
    assert panel.wiring.currentData() == "direct"
    publish(state, qtbot, sine("CH1", 2.0), sine("CH2", 1.0), seq=3)
    qtbot.waitUntil(lambda: panel.table.rowCount() and panel.table.text(2, 1) == "10.00 mA", timeout=WAIT)


def test_mask_test_does_not_run_without_a_mask(state, show):
    state.set("mask.enabled", True)
    panel = show(MaskPanel)
    assert panel.enable.text() == "Start test" and not panel.enable.isChecked()


# --------------------------------------------------------------------------------------
# Reports and exports contain what was chosen
# --------------------------------------------------------------------------------------


@pytest.fixture
def busy_bus(state, qtbot):
    """A stopped record of 200 ms with a message every 100 us; the screen shows the last 1 ms of it."""
    settings = ScopeSettings()
    settings.timebase.seconds_per_div = 1e-4
    settings.trigger.position = 1.0
    settings.decoders = [DecoderSettings(protocol="uart")]
    state.instrument.stop()
    state.instrument.apply_settings(settings)
    state.instrument.wait_idle()
    qtbot.wait(100)
    items = [
        Annotation(t, t + 5e-5, "data", f"byte {i}", value=i, row="data")
        for i, t in enumerate(np.arange(-0.2, 0.0, 1e-4).tolist())
    ]
    items.append(Annotation(-1e-3, -9e-4, "bit", "1", row="bits"))
    frame = Frame(
        seq=1,
        traces={"CH1": Trace("CH1", np.zeros(200_001, np.float32), 1e-6, -0.2)},
        sample_rate=1e6,
        settings=settings,
    )
    state.latest = AnalysisResult(frame, settings, annotations=[items])
    return state


def test_report_lists_what_its_picture_shows(busy_bus, qtbot, tmp_path, monkeypatch):
    tables = []
    monkeypatch.setattr(report._Story, "_decoded", lambda _self, groups, _limit: tables.append(groups) or [])
    dialog = ReportDialog(busy_bus)
    qtbot.addWidget(dialog)
    dialog.open_after.setChecked(False)
    dialog.file.set_path(tmp_path / "r.pdf")
    assert dialog.range.choice.currentData() == "screen"
    with qtbot.waitSignal(dialog.created, timeout=30_000):
        dialog.create()
    (groups,) = tables
    (rows,) = groups.values()
    assert [row.text for row in rows] == [f"byte {i}" for i in range(1990, 2000)]


def test_report_without_a_range_lists_the_screen(busy_bus, monkeypatch):
    tables = []
    monkeypatch.setattr(report._Story, "_decoded", lambda _self, groups, _limit: tables.append(groups) or [])
    result = busy_bus.latest
    data = report.ReportData(
        result.frame, settings=result.settings, annotations={"UART": result.annotations[0]}
    )
    story = report._Story(500.0).build(data, dict(result.frame.traces), result.settings)
    (plot,) = [part for part in story if isinstance(part, report._WaveformPlot)]
    assert len(plot.annotations) == 10 and tables == [{"UART": plot.annotations}]


def test_waveform_export_contains_the_decoded_data_of_the_range(busy_bus, qtbot, tmp_path):
    dialog = ExportDialog(busy_bus)
    qtbot.addWidget(dialog)
    page = dialog.pages["waveform"]
    page.range.pick("screen")
    assert len(page.options().annotations) == 11  # with the single bit
    page.range.pick("record")
    assert len(page.options().annotations) == 2001
    result = busy_bus.latest
    path = tmp_path / "a.csv"
    exporters.export(path, result.frame, annotations=result.annotations[0], t_start=-0.1, t_stop=-0.09951)
    lines = [line for line in path.read_text("utf-8-sig").splitlines() if "Decoded" in line]
    assert len(lines) == 5 and "byte 1000" in lines[0]


def test_ranges_follow_the_view_of_a_stopped_record(busy_bus, qtbot):
    """Moving the screen or a cursor makes no new result."""
    busy_bus.set_many(
        {
            "timebase.view_offset_s": -0.05,
            "cursors.mode": "time",
            "cursors.t1": -0.03,
            "cursors.t2": -0.02,
        }
    )
    busy_bus.latest = replace(busy_bus.latest, settings=busy_bus.latest.frame.settings)
    assert shown_window(busy_bus.settings) == (pytest.approx(-0.051), pytest.approx(-0.05))
    dialog = ReportDialog(busy_bus)
    qtbot.addWidget(dialog)
    assert dialog.range.limits() == (pytest.approx(-0.051), pytest.approx(-0.05))
    dialog.range.pick("cursors")
    assert dialog.range.limits() == (pytest.approx(-0.03), pytest.approx(-0.02))
    assert shown_result(busy_bus).frame is busy_bus.latest.frame
