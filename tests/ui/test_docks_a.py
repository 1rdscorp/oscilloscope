# SPDX-License-Identifier: GPL-3.0-or-later
"""Measurements, spectrum, spectrogram, XY, history, math and references, meter."""

import math
import time

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFileDialog,
    QInputDialog,
    QLabel,
    QLineEdit,
    QScrollBar,
    QTabBar,
)

from scopestudio.core import types as T
from scopestudio.dsp.math_channels import PRESETS
from scopestudio.io.session import load_session
from scopestudio.ui import theme
from scopestudio.ui.docks import history as history_module
from scopestudio.ui.docks import measurements as measurements_module
from scopestudio.ui.docks import spectrogram as spectrogram_module
from scopestudio.ui.docks import xy as xy_module
from scopestudio.ui.docks.common import AdaptiveSplitter, LatestJob, Throttle, ToolRow
from scopestudio.ui.docks.history import Condition, HistoryPanel
from scopestudio.ui.docks.math_refs import MathRefPanel, scale_to_fit
from scopestudio.ui.docks.measurements import MeasurementsPanel
from scopestudio.ui.docks.meter import MeterPanel, StreamMeter, _Block, format_grouped, voltages
from scopestudio.ui.docks.spectrogram import SpectrogramPanel
from scopestudio.ui.docks.spectrum import SpectrumPanel
from scopestudio.ui.docks.xy import XyPanel
from scopestudio.ui.plots import SiAxis
from scopestudio.ui.widgets import tool_button
from timing import budget

PANELS = [
    MeasurementsPanel, SpectrumPanel, SpectrogramPanel, XyPanel, HistoryPanel, MathRefPanel, MeterPanel,
]  # fmt: skip
CTRL = Qt.KeyboardModifier.ControlModifier


@pytest.fixture
def show(state, qtbot):
    """``show(PanelClass)`` puts a panel on the (offscreen) screen."""

    def build(panel_class, size=(970, 260)):
        panel = panel_class(state)
        qtbot.addWidget(panel)
        panel.resize(*size)
        with qtbot.waitExposed(panel):
            panel.show()
        return panel

    return build


@pytest.fixture
def feed(state, qtbot):
    """``feed(CH1=y, ...)`` shows a made-up frame."""
    numbers = iter(range(10**6, 10**7))

    def send(dt=1e-6, t0=None, wait=True, **waves):
        traces = {}
        for name, wave in waves.items():
            y = np.asarray(wave, np.float32)
            options = {"clipped_high": True} if y.size and np.nanmax(np.r_[y, -9e9]) >= 5 else {}
            traces[name] = T.Trace(name, y, dt, -len(y) * dt / 2 if t0 is None else t0, lsb=0.04, **options)
        frame = T.Frame(next(numbers), traces, 1 / dt, triggered=True)
        if wait:
            with qtbot.waitSignal(state.result, timeout=20_000):
                state.instrument.show_frame(frame)
        else:
            state.instrument.show_frame(frame)
        return frame

    return send


def sine(n=10_000, dt=1e-6, f=1000.0, amplitude=1.0, phase=0.0, offset=0.0):
    t = (np.arange(n) - n / 2) * dt
    return offset + amplitude * np.sin(2 * np.pi * f * t + phase)


def wheel(widget, position, steps=1, modifiers=Qt.KeyboardModifier.NoModifier):
    event = QWheelEvent(
        QPointF(position), QPointF(widget.mapToGlobal(position)), QPoint(), QPoint(0, 120 * steps),
        Qt.MouseButton.NoButton, modifiers, Qt.ScrollPhase.NoScrollPhase, False,
    )  # fmt: skip
    QApplication.sendEvent(widget, event)


def save_as(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_, **__: (str(path), ""))


def type_into(qtbot, box, text):
    """Type a value into a number field and leave it."""
    box.setFocus()
    box.selectAll()
    qtbot.keyClicks(box, text)
    box.clearFocus()


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------


def test_axis_labels_always_differ(qapp):
    axis = SiAxis("left", "V")
    labels = axis.tickStrings([1.0130, 1.0132, 1.0134], 1.0, 0.0002)
    assert labels == ["1.0130 V", "1.0132 V", "1.0134 V"]
    assert axis.tickStrings([-1e-3, 0.0, 1e-3], 1.0, 1e-3) == ["-1 mV", "0 mV", "1 mV"]
    assert axis.tickStrings([0.0], 1.0, 2e-5) == ["0 µV"]
    axis.set_unit("%")
    assert axis.tickStrings([0.0, 0.5], 1.0, 0.5) == ["0.0 %", "0.5 %"]


def test_logarithmic_axis_labels_do_not_crowd(qapp):
    axis = SiAxis("bottom", "Hz")
    axis.setLogMode(x=True, y=False)
    wide = dict(axis.tickValues(1.0, 3.0, 1200))
    narrow = dict(axis.tickValues(1.0, 5.0, 200))
    assert len(wide[1.0]) > 2 * 4 and len(narrow[1.0]) <= 5
    zoomed = axis.tickValues(3.0, 3.1, 600)[0][1]
    assert len(zoomed) >= 4
    assert axis.tickStrings([3.0], 1.0, 1.0) == ["1 kHz"]


def test_tool_row_wraps_and_stretches(qtbot):
    row = ToolRow(*(tool_button(f"Button {i}", "x") for i in range(6)))
    qtbot.addWidget(row)
    assert row.heightForWidth(2000) < row.heightForWidth(200)


def test_latest_job_drops_what_is_outdated(state, qtbot):
    owner = QLabel()
    qtbot.addWidget(owner)
    job, seen = LatestJob(state, owner), []
    for i in range(20):
        job.submit(lambda i=i: (time.sleep(0.01), i)[1], seen.append)
    qtbot.waitUntil(lambda: 19 in seen, timeout=3000)
    assert seen == [0, 19]


def test_throttle_keeps_the_last_request(qtbot):
    owner, calls = QLabel(), []
    qtbot.addWidget(owner)
    throttle = Throttle(owner, 20, lambda: calls.append(1))
    for _ in range(5):
        throttle()
    assert len(calls) == 1
    qtbot.waitUntil(lambda: len(calls) == 2, timeout=1000)


# --------------------------------------------------------------------------------------
# All panels
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("panel_class", PANELS)
def test_every_control_explains_itself(show, panel_class):
    panel = show(panel_class)
    composite = (QAbstractSpinBox, QComboBox, QScrollBar, QLineEdit, QTabBar)  # Qt's own inner buttons
    for kind in (QAbstractButton, QAbstractSpinBox, QComboBox, QLineEdit):
        for widget in panel.findChildren(kind):
            if (
                isinstance(widget.parentWidget(), composite)
                or widget.metaObject().className() == "QTableCornerButton"
            ):
                continue
            name = f"{panel_class.__name__}: {type(widget).__name__} {getattr(widget, 'text', str)()!r}"
            assert widget.toolTip(), f"no tool tip: {name}"


@pytest.mark.parametrize("panel_class", PANELS)
def test_fits_into_a_small_window(show, panel_class):
    """The bottom dock of a 1280 x 720 window is about 960 x 190 pixels, or 670 with a dock at the side."""
    panel = show(panel_class, (670, 190))
    hint = panel.minimumSizeHint()
    assert hint.width() <= 670 and hint.height() <= 190


def test_parts_stack_in_a_tall_dock(show, qtbot):
    panel = show(XyPanel, (290, 640))
    splitter = panel.findChild(AdaptiveSplitter)
    assert splitter.orientation() == Qt.Orientation.Vertical
    qtbot.waitUntil(lambda: splitter.sizes()[0] > splitter.sizes()[1], timeout=1000)
    panel.resize(970, 260)
    assert splitter.orientation() == Qt.Orientation.Horizontal


@pytest.mark.parametrize("panel_class", PANELS)
def test_odd_data_and_themes(state, show, feed, qtbot, qapp, panel_class):
    """No exception (pytest-qt reports those in slots too) and a picture for everything a frame can hold."""
    state.set_many({"math.0.enabled": True, "math.0.expression": "CH1 - CH2"})
    panel = show(panel_class)
    if panel_class is MeasurementsPanel:
        panel.add_quick_set("Voltage")
        panel.add_quick_set("Two-channel")
    gaps = sine()
    gaps[2000:4000] = np.nan
    waves = [
        {"CH1": sine(), "CH2": sine(phase=1.0)},
        {"CH1": sine()},
        {"CH1": np.clip(sine(amplitude=9), -5.1, 5.1), "CH2": np.zeros(10_000)},
        {"CH1": gaps, "CH2": sine()},
        {"CH1": np.full(5000, np.nan), "CH2": np.full(5000, np.nan)},
        {"CH1": [1.0], "CH2": [2.0]},
        {"CH1": [], "CH2": []},
    ]
    for wave in waves:
        feed(**wave)
        qtbot.wait(30)
        assert not panel.grab().isNull()
    for name in ("light", "contrast", "dark"):
        theme.apply(qapp, name)
        qtbot.wait(20)
        assert not panel.grab().isNull()


@pytest.mark.parametrize("panel_class", PANELS)
def test_five_million_samples_do_not_block_the_window(state, show, feed, qtbot, panel_class):
    panel = show(panel_class)
    if panel_class is MeasurementsPanel:
        panel.add_quick_set("Time")
    y = sine(5_000_000, 1e-7, 50.0)
    frame = feed(1e-7, CH1=y, **({"CH2": y} if panel_class is XyPanel else {}))
    started = time.perf_counter()
    panel.show_result(state.latest)
    assert state.latest.frame.seq == frame.seq
    assert time.perf_counter() - started < budget(0.1)
    qtbot.wait(50)
    panel.grab()


# --------------------------------------------------------------------------------------
# Measurements
# --------------------------------------------------------------------------------------


def kinds(state):
    return [r.kind for r in state.settings.measurements]


def test_quick_set_shows_values(state, show, feed, qtbot):
    panel = show(MeasurementsPanel)
    assert panel.stack.currentIndex() == 1  # the invitation to add something
    panel.add_quick_set("Voltage")
    assert kinds(state) == list(measurements_module.QUICK_SETS["Voltage"])
    assert panel.stack.currentIndex() == 0
    feed(CH1=sine(amplitude=2, offset=1), CH2=sine())
    qtbot.waitUntil(lambda: panel.model.cells(0)[2] == "4.000 V", timeout=2000)
    assert panel.model.cells(1)[:3] == ["Maximum", "CH1", "3.000 V"]
    panel.add_quick_set("Voltage")
    assert len(state.settings.measurements) == 6  # nothing twice


def test_picker_searches_and_adds(state, show, feed, qtbot):
    panel = show(MeasurementsPanel)
    feed(CH1=sine(), CH2=sine(phase=-math.pi / 2))
    qtbot.mouseClick(panel.add_button, Qt.MouseButton.LeftButton)
    picker = panel._picker
    qtbot.keyClicks(picker.search, "phase fund")
    assert picker.tree.selected_kinds() == ["phase_fft"]
    qtbot.waitUntil(lambda: picker.values.get("phase_fft") is not None, timeout=5000)
    assert picker.values["phase_fft"] == pytest.approx(-90, abs=1)
    qtbot.keyClick(picker.search, Qt.Key.Key_Return)
    assert state.settings.measurements == [T.MeasurementRequest("phase_fft", "CH1", "CH2")]
    picker.reject()


def test_remove_reset_and_sources(state, show, feed, qtbot):
    panel = show(MeasurementsPanel)
    panel.add(["vpp", "freq"], "CH1")
    state.instrument.run()
    qtbot.waitUntil(lambda: int(panel.model.cells(0)[7]) >= 2, timeout=8000)
    feed(CH1=sine(), CH2=sine(amplitude=3))  # stops the scope
    qtbot.mouseClick(panel.reset_button, Qt.MouseButton.LeftButton)
    assert panel.model.cells(0)[7] == "0"
    panel._replace(state.settings.measurements[0], source="CH2")
    qtbot.waitUntil(lambda: panel.model.cells(0)[1:3] == ["CH2", "6.000 V"], timeout=2000)
    panel.table.selectRow(1)
    panel.table.setFocus()
    qtbot.keyClick(panel.table, Qt.Key.Key_Delete)
    assert kinds(state) == ["vpp"]


def test_gate_levels_and_statistics_columns(state, show, qtbot):
    panel = show(MeasurementsPanel)
    panel.add(["rise_time"], "CH1")
    panel.gate.setFocus()
    qtbot.keyClick(panel.gate, Qt.Key.Key_Down)
    assert state.settings.analysis.gate == "zoom"
    menu = panel.levels.menu()
    menu.actions()[1].trigger()
    assert (state.settings.analysis.threshold_low, state.settings.analysis.threshold_high) == (0.2, 0.8)
    menu.fields[0].setValue(60.0)
    menu.fields[0].valueChanged.emit(60.0)
    assert state.settings.analysis.threshold_low == 0.2  # above the middle level: refused with a reason
    assert not menu.error.isHidden()
    panel.statistics_action.trigger()
    assert not state.settings.analysis.statistics and panel.table.isColumnHidden(3)


def test_notes_say_what_is_wrong(state, show, feed, qtbot):
    panel = show(MeasurementsPanel)
    panel.add(["vpp"], "CH1")
    panel.add(["freq"], "CH2")
    feed(CH1=np.clip(sine(amplitude=9), -5.1, 5.1))
    qtbot.waitUntil(lambda: panel.model.cells(0)[8] == "CH1 is clipped", timeout=2000)
    assert "CH2" in panel.model.cells(1)[8]
    feed(CH1=sine(), CH2=np.zeros(10_000))
    qtbot.waitUntil(lambda: "whole cycle" in panel.model.cells(1)[8], timeout=2000)


def test_trend_histogram_and_single_cycles(state, show, feed, qtbot):
    panel = show(MeasurementsPanel)
    panel.add(["freq"], "CH1")

    def points():
        y = panel.trend.curve.getData()[1]
        return 0 if y is None else len(y)

    feed(CH1=sine())
    assert points() == 0  # looking at a stored record is not measuring
    for f in (900.0, 1000.0, 1100.0):
        state.instrument.device.set_signal("CH1", "sine", frequency=f, amplitude=4.0)
        with qtbot.waitSignal(state.result, timeout=5000):
            state.instrument.single()
        qtbot.waitUntil(lambda: not state.instrument.pending, timeout=5000)
    qtbot.waitUntil(lambda: points() == 3, timeout=2000)
    panel.trend.kind.button("histogram").click()
    assert "within 1/2/3 σ" in panel.trend.summary.text()
    panel.trend.kind.button("trend").click()
    panel.trend.each_cycle.click()
    qtbot.waitUntil(lambda: points() >= 9, timeout=2000)


def test_copy_export_and_snapshot(state, show, feed, qtbot, tmp_path, monkeypatch):
    panel = show(MeasurementsPanel)
    panel.add(["vpp"], "CH1")
    feed(CH1=sine(), CH2=sine())
    qtbot.waitUntil(lambda: panel.model.cells(0)[2] == "2.000 V", timeout=2000)
    panel.copy_table()
    assert "Peak-peak\tCH1\t2.000 V" in QApplication.clipboard().text()
    save_as(monkeypatch, tmp_path / "m.csv")
    with qtbot.waitSignal(state.message, timeout=3000):
        panel.export_table()
    assert "Peak-peak" in (tmp_path / "m.csv").read_text("utf-8-sig")
    dialog = measurements_module.SnapshotDialog(state, "CH1")
    qtbot.addWidget(dialog)
    qtbot.waitUntil(lambda: len(dialog.values) > 70, timeout=5000)
    assert "Frequency\t1.000 kHz" in dialog.tree.as_text()
    assert len(dialog.rows()) == len(dialog.values)


# --------------------------------------------------------------------------------------
# Spectrum
# --------------------------------------------------------------------------------------


@pytest.fixture
def spectrum(state, show, scenario, qtbot):
    scenario("Distorted sine")
    panel = show(SpectrumPanel, (1100, 400))
    qtbot.waitUntil(lambda: panel.peak_table.rowCount() >= 3, timeout=8000)
    return panel


def test_spectrum_peaks_quality_and_scale(state, spectrum, qtbot):
    assert spectrum.peak_table.text(0, 1).endswith("kHz")
    assert float(spectrum.peak_table.text(0, 1).split()[0]) == pytest.approx(1.0, abs=0.01)
    assert float(spectrum.peak_table.text(1, 3).split()[0]) == pytest.approx(-40, abs=1)
    row = [spectrum.quality_table.text(1, c) for c in range(3)]
    assert row[0] == "THD" and float(row[2].split()[0]) == pytest.approx(1.14, abs=0.1)
    spectrum.auto_scale()
    s = state.settings.spectrum
    top, bottom = s.ref_level_db, s.ref_level_db - 10 * s.db_per_div
    assert top > spectrum._view.top and bottom < spectrum._view.floor
    qtbot.mouseClick(spectrum.harmonics, Qt.MouseButton.LeftButton)
    words = [text.toPlainText() for text in spectrum.plot._texts if text.isVisible()]
    assert "H2" in words and "1" in words
    assert "RBW" in spectrum.info.text()


def test_spectrum_wheel_zooms_and_becomes_a_setting(state, spectrum, qtbot):
    spectrum.full_span()
    qtbot.wait(20)
    viewport = spectrum.plot.viewport()
    before = spectrum.plot.visible_span()
    wheel(viewport, QPoint(viewport.width() // 2, viewport.height() // 2), 3)
    after = spectrum.plot.visible_span()
    assert after[1] - after[0] < before[1] - before[0]
    qtbot.waitUntil(lambda: state.settings.spectrum.start_hz > 0, timeout=2000)
    assert state.settings.spectrum.stop_hz == pytest.approx(after[1], rel=1e-3)
    level = state.settings.spectrum.ref_level_db
    wheel(viewport, QPoint(15, viewport.height() // 2), 1)
    assert state.settings.spectrum.ref_level_db > level
    wheel(viewport, QPoint(15, viewport.height() // 2), 1, CTRL)
    assert state.settings.spectrum.db_per_div == 5.0


def test_spectrum_typed_span_log_axis_and_units(state, spectrum, qtbot):
    spectrum.tabs.setCurrentIndex(2)
    type_into(qtbot, spectrum.center, "5k")
    type_into(qtbot, spectrum.span, "2k")
    s = state.settings.spectrum
    assert (s.start_hz, s.stop_hz) == (4000.0, 6000.0)
    assert spectrum.plot.visible_span() == pytest.approx((4000, 6000))
    spectrum.log_axis.click()
    assert state.settings.spectrum.log_frequency
    qtbot.wait(100)
    assert spectrum.plot.visible_span() == pytest.approx((4000, 6000))
    spectrum.full_span()
    state.set("spectrum.units", "Vrms")
    qtbot.waitUntil(lambda: spectrum.plot._unit == "V rms", timeout=5000)
    assert spectrum.plot.box.viewRange()[1][0] == 0


def test_spectrum_marker_hold_and_sources(state, spectrum, qtbot):
    x = spectrum.plot.box.mapViewToScene(QPointF(1000.0, -20.0))
    spectrum.plot.set_marker(spectrum.plot._value_near(x))
    spectrum.plot._hover(spectrum.plot.box.mapViewToScene(QPointF(2000.0, -20.0)))
    text = spectrum.plot.readout.text()
    assert text.count("kHz") == 2 and "Δ" in text
    qtbot.keyClick(spectrum.plot, Qt.Key.Key_Escape)
    assert spectrum.plot._marker is None
    spectrum.hold.click()
    held = spectrum._result
    # A slow spectrum comes as a second message about the same record, so wait for another one.
    qtbot.waitUntil(lambda: state.latest is not held, timeout=5000)
    assert spectrum._result is held
    spectrum.hold.click()
    assert spectrum._result is not held
    spectrum.sources.button("CH2").click()
    assert state.settings.spectrum.sources == ["CH1", "CH2"]
    qtbot.waitUntil(lambda: not spectrum.focus.isHidden(), timeout=8000)
    for key in ("CH1", "CH2"):
        spectrum.sources.button(key).click()
    assert spectrum.hint.isVisible() or state.settings.spectrum.sources == []


def test_spectrum_peak_hold_can_be_cleared(state, spectrum, qtbot):
    state.set("spectrum.average", "peak_hold")
    qtbot.waitUntil(lambda: any(s.averages >= 2 for s in state.latest.spectra.values()), timeout=8000)
    state.instrument.stop()
    qtbot.waitUntil(lambda: not state.instrument.running, timeout=3000)
    qtbot.mouseClick(spectrum.clear_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: all(s.averages == 1 for s in state.latest.spectra.values()), timeout=5000)


def test_spectrum_runs_only_while_it_is_visible(state, spectrum, qtbot, tmp_path, monkeypatch):
    save_as(monkeypatch, tmp_path / "s.csv")
    with qtbot.waitSignal(state.message, timeout=5000):
        spectrum.export()
    assert "Frequency (Hz)" in (tmp_path / "s.csv").read_text("utf-8-sig")
    state.set("spectrum.enabled", False)
    spectrum.hide()
    spectrum.show()
    assert state.settings.spectrum.enabled
    spectrum.hide()
    assert not state.settings.spectrum.enabled


# --------------------------------------------------------------------------------------
# Spectrogram
# --------------------------------------------------------------------------------------


def test_waterfall_collects_acquisitions(state, show, feed, qtbot):
    panel = show(SpectrogramPanel)
    for _ in range(3):
        feed(CH1=sine(), CH2=sine())
        qtbot.waitUntil(lambda: not panel._job.busy, timeout=5000)
    assert np.isfinite(panel._picture.levels[:, 0]).sum() == 3
    assert len(panel._engine.times) == 3
    panel._hover(panel.box.mapViewToScene(QPointF(1000.0, 1.5)))
    assert "acquisitions ago" in panel.readout.text() and "dBV" in panel.readout.text()
    panel.clear_button.click()
    qtbot.waitUntil(lambda: np.isfinite(panel._picture.levels[:, 0]).sum() == 1, timeout=5000)


def test_spectrogram_of_a_sweep(state, show, feed, qtbot):
    panel = show(SpectrogramPanel)
    dt, n = 1e-5, 100_000
    t = np.arange(n) * dt
    feed(dt, CH1=np.sin(2 * np.pi * (1000 * t + 4000 * t**2)), CH2=np.zeros(n))
    panel.mode.button("record").click()
    qtbot.waitUntil(lambda: panel._picture is not None and not panel._job.busy, timeout=5000)
    levels, rect = panel._picture.levels, panel._picture.rect
    loudest = np.argmax(levels, axis=0) / levels.shape[0] * rect.height()
    assert loudest[2] == pytest.approx(1000, abs=400) and loudest[-3] == pytest.approx(9000, abs=400)
    type_into(qtbot, panel.limit, "20k")
    qtbot.waitUntil(
        lambda: panel._picture is not None and panel._picture.rect.height() < 21_000, timeout=5000
    )
    panel.auto.click()
    type_into(qtbot, panel.span, "40")
    qtbot.waitUntil(lambda: panel._picture.span == 40, timeout=5000)


def test_spectrogram_transform_lengths():
    assert spectrogram_module.waterfall_fft_size(1e6, 0, 800) == 4096
    assert spectrogram_module.waterfall_fft_size(1e6, 10_000, 800) == 131_072
    assert spectrogram_module.record_fft_size(100, 1e6, 0) <= 100
    assert spectrogram_module.record_fft_size(1_000_000, 5e6, 20_000) > 8192


# --------------------------------------------------------------------------------------
# XY
# --------------------------------------------------------------------------------------


def figure(panel, row):
    return panel.table.text(row, 1)


def test_xy_phase_and_swap(state, show, feed, qtbot):
    panel = show(XyPanel)
    feed(CH1=sine(), CH2=sine(amplitude=0.5, phase=-math.pi / 4))
    qtbot.waitUntil(lambda: panel.table.rowCount() > 0, timeout=5000)
    assert figure(panel, 0) == "-45.0 °" and figure(panel, 1) == "0.5"
    qtbot.mouseClick(panel.swap_button, Qt.MouseButton.LeftButton)
    assert (state.settings.xy.x, state.settings.xy.y) == ("CH2", "CH1")
    qtbot.waitUntil(lambda: panel.table.rowCount() and figure(panel, 0) == "45.0 °", timeout=5000)


def test_xy_scale_is_square_and_follows(state, show, feed, qtbot):
    panel = show(XyPanel)
    feed(CH1=sine(), CH2=sine(phase=1.5))
    qtbot.waitUntil(lambda: panel._figure is not None, timeout=5000)
    qtbot.wait(50)  # the axis labels have got their final width
    (x0, x1), (y0, y1) = panel.box.viewRange()
    per_pixel = (x1 - x0) / panel.box.width(), (y1 - y0) / panel.box.height()
    assert per_pixel[0] == pytest.approx(per_pixel[1], rel=0.03)
    feed(CH1=sine(amplitude=4), CH2=sine(amplitude=4, phase=1.5))
    qtbot.waitUntil(lambda: panel.box.viewRange()[1][1] > 4, timeout=5000)


def test_xy_density_accumulates(state, show, feed, qtbot):
    panel = show(XyPanel)
    panel.view.button("density").click()
    feed(CH1=sine(), CH2=sine(phase=1.5))
    qtbot.waitUntil(lambda: panel.image.image is not None and panel.image.image[..., 3].any(), timeout=5000)
    assert panel._engine.map.traces >= 1
    panel.clear_button.click()
    qtbot.waitUntil(lambda: not panel._job.busy, timeout=5000)
    assert panel._engine.map.traces == 1


def test_component_curve(state, show, feed, qtbot):
    panel = show(XyPanel)
    panel.iv.click()
    assert panel.curve_row.isVisible()
    type_into(qtbot, panel.resistor, "100")
    drive = sine(amplitude=3)
    current = drive / 1100  # 1 kΩ under test in series with 100 Ω to ground
    feed(CH1=drive, CH2=current * 100)
    qtbot.waitUntil(lambda: panel.table.rowCount() == 6, timeout=5000)
    assert figure(panel, 4) == "1.000 kΩ"
    assert figure(panel, 2) == "2.727 mA"


def test_current_voltage_for_each_circuit():
    v, i = np.array([1.0, 2.0]), np.array([0.01, 0.02])
    r = 50.0
    for wiring, x, y in (("low", v + r * i, r * i), ("high", v + r * i, v), ("direct", v, r * i)):
        got = xy_module.current_voltage(x, y, wiring, r)
        np.testing.assert_allclose(got, (v, i))


def test_long_xy_records_are_thinned_without_false_chords():
    slow = np.linspace(0, 6, 500_000)
    x, _, complete = xy_module.thin_path(np.sin(slow), np.cos(slow), 1000)
    assert complete and len(x) <= 1000
    fast = np.arange(500_000) * 0.5
    x, _, complete = xy_module.thin_path(np.sin(fast), np.cos(fast), 1000)
    assert not complete and np.abs(np.diff(x)).max() < 0.6


def test_xy_explains_a_missing_trace(state, show, feed, qtbot):
    panel = show(XyPanel)
    state.set("xy.y", "REF2")
    feed(CH1=sine(), CH2=sine())
    qtbot.waitUntil(lambda: "REF2 is empty" in panel.hint.text(), timeout=3000)


# --------------------------------------------------------------------------------------
# History
# --------------------------------------------------------------------------------------


@pytest.fixture
def browser(state, show, scenario, qtbot):
    """History panel with some acquisitions while the scope is running."""
    scenario("Runt pulses")
    panel = show(HistoryPanel)
    qtbot.waitUntil(lambda: len(panel.model.frames) >= 12, timeout=8000)
    return panel


def test_history_shows_a_frame_and_stops(state, browser, qtbot):
    browser.show_index(3)
    wanted = browser.model.frames[3].seq
    qtbot.waitUntil(lambda: not state.instrument.running and state.latest.frame.seq == wanted, timeout=5000)
    qtbot.wait(200)  # the last record of the engine must not take its place
    assert state.latest.frame.seq == wanted and browser.current_index() == 3
    assert browser.position.text().startswith("4 / ")
    for button, expected in (
        (browser.next, lambda: 4),
        (browser.last, lambda: len(browser.model.frames) - 1),  # may still grow after the stop
        (browser.first, lambda: 0),
    ):
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda expected=expected: browser.current_index() == expected(), timeout=3000)
    browser.slider.setValue(7)
    qtbot.waitUntil(lambda: browser.current_index() == 7, timeout=3000)
    browser.table.setFocus()
    qtbot.keyClick(browser.table, Qt.Key.Key_Down)
    qtbot.waitUntil(lambda: browser.current_index() == 8, timeout=3000)


def test_history_keyboard_position_survives_new_acquisitions(state, browser, monkeypatch):
    browser._syncing = True  # select without showing the frame, so that the scope goes on
    browser.table.selectRow(5)
    browser._syncing = False
    frames = browser.model.frames
    wanted = frames[5].seq
    # The oldest acquisition has made room for a new one.
    monkeypatch.setattr(state.instrument.engine.history, "snapshot", lambda: frames[1:])
    browser._update_list()
    current = browser.table.currentIndex()
    assert current.row() == 4 and browser.model.frame_at(4).seq == wanted


def test_history_replay(state, browser, qtbot):
    browser.show_index(0)
    qtbot.waitUntil(lambda: browser.current_index() == 0 and not state.instrument.running, timeout=5000)
    browser.speed.set_data(25.0)
    qtbot.mouseClick(browser.play_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: browser.current_index() >= 4, timeout=5000)
    qtbot.mouseClick(browser.play_button, Qt.MouseButton.LeftButton)
    qtbot.wait(150)
    here = browser.current_index()
    qtbot.wait(150)
    assert browser.current_index() == here


def test_history_search_by_value_and_event(state, browser, qtbot):
    state.instrument.stop()
    qtbot.waitUntil(lambda: not state.instrument.running, timeout=3000)
    qtbot.wait(400)
    browser.tabs.setCurrentIndex(1)
    search, count = browser.search, len(browser.model.frames)
    search.kind.set_data("vmax")
    search.test.set_data(">")
    type_into(qtbot, search.low, "1")
    qtbot.mouseClick(search.find_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: f"{count} of {count}" in search.outcome.text(), timeout=5000)
    type_into(qtbot, search.low, "100")
    qtbot.mouseClick(search.find_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: search.outcome.text().startswith("0 of"), timeout=5000)
    search.by.button("event").click()
    assert "Runt" in search.event_text.text()
    search.others.setChecked(False)
    qtbot.mouseClick(search.find_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: f"{count} of {count}" in search.outcome.text(), timeout=5000)
    qtbot.mouseClick(search.next, Qt.MouseButton.LeftButton)
    assert browser.model.found


def test_history_overlay_and_thumbnails(state, browser, qtbot):
    qtbot.waitUntil(lambda: "acquisition" in browser.overlay.count.text(), timeout=5000)
    assert browser.overlay.image.image[..., 3].any()
    delegate = browser.table.itemDelegateForColumn(browser.model.WAVEFORM)
    name, x, _ = delegate.curves(browser.model.frames[0])[0]
    assert name == "CH1" and x[0] == 0 and x[-1] <= 1
    browser.clear()
    if not state.instrument.running:
        assert browser.model.rowCount() == 0


def test_segmented_capture_fills_the_history(state, browser, qtbot):
    browser.tabs.setCurrentIndex(2)
    state.set("acquisition.segments", 5)
    browser.clear()
    qtbot.mouseClick(browser.capture.start, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not state.instrument.running, timeout=8000)
    qtbot.waitUntil(lambda: any(f.segments == 5 for f in browser.model.frames), timeout=3000)
    qtbot.waitUntil(browser.capture.progress.isHidden, timeout=3000)
    qtbot.waitUntil(lambda: "MB" in browser.capture.memory.text(), timeout=3000)


def test_history_selection_goes_into_a_session(state, browser, qtbot, tmp_path, monkeypatch):
    browser.show_index(2)
    qtbot.waitUntil(lambda: browser.current_index() == 2 and not state.instrument.running, timeout=5000)
    qtbot.wait(2 * browser.REFRESH_MS)  # the list has caught up with the history
    browser.table.selectAll()
    count = len(browser.selected_frames())
    save_as(monkeypatch, tmp_path / "h.s6022")
    with qtbot.waitSignal(state.message, timeout=10_000, check_params_cb=lambda text, _: "Saved" in text):
        browser.save()
    assert len(load_session(tmp_path / "h.s6022").history) == count == len(browser.model.frames)


def test_conditions_and_intervals():
    assert Condition("vpp", "CH1", "in", 2, 1).matches(1.5)
    assert Condition("vpp", "CH1", "out", 1, 2).matches(3)
    assert Condition("vpp", "CH1", "nan", 0, 0).matches(math.nan)
    assert not Condition("vpp", "CH1", ">", 0, 0).matches(math.nan)
    first = T.Frame(1, {}, 1e6, wall_time=100.0, stream_time=5.0)
    second = T.Frame(2, {}, 1e6, wall_time=100.021, stream_time=5.02)
    assert history_module.frame_interval(first, second) == pytest.approx(0.02)
    restarted = T.Frame(3, {}, 1e6, wall_time=160.0, stream_time=0.1)
    assert history_module.frame_interval(second, restarted) == pytest.approx(59.979)


# --------------------------------------------------------------------------------------
# Math and references
# --------------------------------------------------------------------------------------


def test_expression_is_applied_with_enter(state, show, feed, qtbot):
    panel = show(MathRefPanel)
    feed(CH1=sine(), CH2=sine(amplitude=2))
    row = panel.math[1]
    row.expression.setFocus()
    row.expression.clear()
    qtbot.keyClicks(row.expression, "CH2 * 10")
    qtbot.keyClick(row.expression, Qt.Key.Key_Return)
    s = state.settings.math[1]
    assert s.enabled and s.expression == "CH2 * 10"
    qtbot.waitUntil(lambda: state.settings.math[1].units_per_div == 10.0, timeout=5000)  # scaled by itself
    assert row.scale.text() == "10 V/div"


def test_faulty_expression_is_marked_and_not_applied(state, show, qtbot):
    panel = show(MathRefPanel)
    edit = panel.math[0].expression
    old = state.settings.math[0].expression
    edit.setFocus()
    edit.clear()
    qtbot.keyClicks(edit, "CH1 + foo(CH2)")
    assert edit._column == 7 and edit.property("invalid")
    assert "foo" in panel.math[0].message.text() and panel.math[0].message.isVisible()
    panel.grab()
    qtbot.keyClick(edit, Qt.Key.Key_Return)
    assert state.settings.math[0].expression == old
    qtbot.keyClick(edit, Qt.Key.Key_Escape)
    assert edit.text() == old and not panel.math[0].message.isVisible()


def test_completion_and_function_help(state, show, qtbot):
    panel = show(MathRefPanel)
    edit = panel.math[0].expression
    edit.setFocus()
    edit.clear()
    qtbot.keyClicks(edit, "2*lowp")
    assert edit._completer.popup().isVisible()
    qtbot.keyClick(edit, Qt.Key.Key_Return)
    assert edit.text() == "2*lowpass("
    panel.functions_button.click()
    panel.functions.search.setText("moving median")
    group = next(i for i in range(9) if not panel.functions.tree.topLevelItem(i).isHidden())
    item = next(
        c
        for c in map(panel.functions.tree.topLevelItem(group).child, range(20))
        if c is not None and not c.isHidden()
    )
    panel.functions.tree.setCurrentItem(item)
    assert "median" in panel.functions.help.text()
    panel.functions.insert_button.click()
    assert edit.text().endswith("lowpass(medfilt(")


def test_presets_scale_and_colour(state, show, feed, qtbot):
    panel = show(MathRefPanel)
    feed(CH1=sine(amplitude=3), CH2=sine(amplitude=3))
    preset = next(p for p in PRESETS if p.expression == "CH1 - CH2")
    panel.math[2].apply_preset(preset)
    assert state.settings.math[2].enabled
    state.set("math.2.color", "#123456")
    assert panel.math[2].color._color == "#123456"
    panel.math[2].color.actions()[0].trigger()
    assert state.settings.math[2].color == ""
    trace = T.Trace("X", np.array([1.0, 13.0]), 1e-3)
    assert scale_to_fit(trace) == (2.0, -3.5)
    assert scale_to_fit(T.Trace("X", np.array([6.0, 6.0]), 1e-3))[0] == 5.0


def test_runtime_error_of_an_expression_is_shown(state, show, feed, qtbot):
    panel = show(MathRefPanel)
    state.set_many({"math.0.expression": "REF3 + 1", "math.0.enabled": True})
    feed(CH1=sine(), CH2=sine())
    qtbot.waitUntil(lambda: "REF3" in panel.math[0].message.text(), timeout=3000)


def test_reference_store_scale_save_load_clear(state, show, feed, qtbot, tmp_path, monkeypatch):
    panel = show(MathRefPanel)
    panel.tabs.setCurrentIndex(1)
    row = panel.references[1]
    assert not row.save_button.isEnabled()
    state.set("ch1.position_div", 1.5)
    feed(CH1=sine(), CH2=sine())
    row._fill_sources(row.store_button.menu())
    row.store_button.menu().actions()[0].trigger()
    reference = state.settings.references[1]
    assert (
        reference.position_div == 1.5 and reference.units_per_div == 1.0 and reference.label.startswith("CH1")
    )
    assert row.save_button.isEnabled()
    type_into(qtbot, row.offset, "1m")
    assert state.settings.references[1].time_offset_s == 1e-3
    save_as(monkeypatch, tmp_path / "ref.csv")
    with qtbot.waitSignal(state.message, timeout=5000):
        row.save()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_, **__: (str(tmp_path / "ref.csv"), ""))
    panel.references[3].load()
    qtbot.waitUntil(lambda: "REF4" in state.instrument.references, timeout=5000)
    np.testing.assert_allclose(state.instrument.references["REF4"].y, sine(), atol=1e-5)
    assert state.settings.references[3].label == "ref"
    row.clear()
    assert "REF2" not in state.instrument.references and not row.scale.isEnabled()


def test_loading_a_damaged_reference_reports_the_reason(state, show, qtbot, tmp_path):
    panel = show(MathRefPanel)
    (tmp_path / "x.csv").write_text("nonsense")
    with qtbot.waitSignal(state.error, timeout=5000):
        panel.references[0].load_from(tmp_path / "x.csv")


# --------------------------------------------------------------------------------------
# Meter
# --------------------------------------------------------------------------------------


@pytest.fixture
def meter(state, show, qtbot):
    panel = show(MeterPanel)
    panel.integration.set_data(0.2)
    panel.integration.picked.emit(0.2)
    panel.gate.set_data(0.1)
    panel.gate.picked.emit(0.1)
    state.instrument.run()
    qtbot.waitUntil(
        lambda: panel.meter.reading.frequency > 0 and panel.meter.reading.voltage_count > 1, timeout=8000
    )
    return panel


def test_meter_reads_the_stream(state, meter, qtbot):
    reading = meter.meter.reading  # demo: 1 kHz, 4 V peak-peak
    assert reading.ac == pytest.approx(math.sqrt(2), rel=0.02)
    assert abs(reading.dc) < 0.05
    assert reading.frequency == pytest.approx(1000, rel=2e-5)
    assert reading.duty == pytest.approx(0.5, abs=0.01)
    meter.volt_tiles.buttons["ac"].click()
    assert meter.volts.text().endswith("V") and "min" in meter.extremes.text()
    meter.count_tiles.buttons["rpm"].click()
    meter.pulses.setValue(2)
    meter.refresh()
    assert meter.count.text() == "30 000 rpm"


def test_totaliser_counts_every_period(state):
    """Fed by hand, in blocks of odd length, because a busy PC may be late with a real stream."""
    meter = StreamMeter(state.instrument)
    meter.configure(gate_s=0.001)
    plan = state.instrument.engine.plan
    samples = np.where(np.arange(100_000) % 100 < 30, 180, 70).astype(np.uint8)
    for part in np.array_split(samples, 23):
        meter._process(_Block("CH1", part, False, plan))
    assert meter.reading.total == 999  # the first block begins high
    assert meter.reading.gaps == 0
    assert meter.reading.frequency == pytest.approx(plan.sample_rate / 100, rel=1e-6)
    assert meter.reading.duty == pytest.approx(0.3, abs=0.01)
    meter.configure(gate_s=0.02)  # a new counter goes on with the old total
    meter._process(_Block("CH1", samples, True, plan))
    assert meter.reading.total == 1998
    meter.configure(slope="either")
    meter._process(_Block("CH1", samples, True, plan))
    assert meter.reading.total == 1999


def test_total_can_be_reset(state, meter, qtbot):
    qtbot.waitUntil(lambda: meter.meter.reading.total > 100, timeout=8000)
    before = meter.meter.reading.total
    meter.meter.reset_total()
    assert meter.meter.reading.total == 0
    qtbot.waitUntil(lambda: 0 < meter.meter.reading.total < before + 1000, timeout=8000)


def test_null_and_other_channel(state, meter, qtbot):
    meter.volt_tiles.buttons["ac"].click()
    meter.null_button.click()
    meter.refresh()
    assert "Δ" in meter.extremes.text()
    meter.source.button("CH2").click()
    assert not meter.null_button.isChecked()
    qtbot.waitUntil(lambda: meter.meter.reading.ac == pytest.approx(1.0, rel=0.05), timeout=5000)
    state.set("ch2.enabled", False)
    qtbot.waitUntil(lambda: not meter.meter.reading.sampled, timeout=5000)
    meter.refresh()
    assert "CH2 is off" in meter.volt_note.text()


def test_crystal_correction_is_kept_per_scope(state, meter, qtbot, monkeypatch):
    monkeypatch.setattr(QInputDialog, "getText", lambda *_, **__: ("1.0001 kHz", True))
    meter.calibrate()
    ppm = meter.ppm.value()
    assert ppm == pytest.approx(100, abs=20)
    serial = state.instrument.device_info.serial
    assert float(state.preferences.value(f"meter/ppm/{serial}")) == ppm
    meter.count_tiles.buttons["frequency"].click()
    assert float(meter.count.text().replace(" ", "").rstrip("kHz")) == pytest.approx(1.0001, abs=2e-5)
    monkeypatch.setattr(QInputDialog, "getText", lambda *_, **__: ("5 kHz", True))
    meter.calibrate()
    assert meter.ppm.value() == ppm  # refused


def test_meter_listens_only_while_visible(state, meter, qtbot):
    engine = state.instrument.engine
    assert len(engine._stream_taps) == 1
    meter.hide()
    assert not engine._stream_taps and not meter.meter.active
    meter.keep_counting.setChecked(True)
    meter.show()
    meter.hide()
    assert meter.meter.active
    meter.meter.stop()


def test_fixed_threshold_and_inverted_channel(state, meter, qtbot):
    meter.auto_level.click()
    meter.level.selectAll()
    qtbot.keyClicks(meter.level, "0.5")
    qtbot.keyClick(meter.level, Qt.Key.Key_Return)
    assert meter.meter.config.level == 0.5
    qtbot.waitUntil(lambda: meter.meter.reading.duty == pytest.approx(0.42, abs=0.02), timeout=5000)
    state.set("ch1.invert", True)
    qtbot.waitUntil(lambda: meter.meter.reading.duty == pytest.approx(0.42, abs=0.02), timeout=5000)


def test_queue_overflow_is_reported_as_a_gap(state):
    meter = StreamMeter(state.instrument)
    meter.QUEUE_BYTES = 1000
    plan = state.instrument.engine.plan
    meter._lost = False
    meter._tap(np.zeros((900, len(plan.channels)), np.uint8), False, plan)
    meter._tap(np.zeros((900, len(plan.channels)), np.uint8), False, plan)
    assert len(meter._queue) == 1 and meter._lost


def test_voltages_from_a_histogram():
    y = np.array([100, 100, 200, 200], np.uint8)
    result = voltages(np.bincount(y, minlength=256), -0.1, 15.0)
    assert result["dc"] == pytest.approx(0.0)
    assert result["ac"] == result["rms"] == pytest.approx(5.0)
    assert (result["low"], result["high"]) == pytest.approx((-5.0, 5.0))
    assert format_grouped(1000.00235, "Hz", 9) == "1.000 002 35 kHz"


def test_deleted_panels_are_not_called_any_more(state, qtbot, qapp):
    for panel_class in PANELS:
        panel = panel_class(state)
        panel.show()
        panel.close()
        panel.deleteLater()
        del panel
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    state.instrument.run()
    with qtbot.waitSignal(state.result, timeout=5000):
        pass
    state.set("ch1.volts_per_div", 0.5)
    theme.apply(qapp, "light")
    qtbot.wait(100)
