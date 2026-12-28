# SPDX-License-Identifier: GPL-3.0-or-later
"""Frequency response (Bode plot) with the sound card, an external generator or the demo device as source."""

from __future__ import annotations

import abc
import logging
import math
import threading
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QCoreApplication, QObject, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from scopestudio import audio
from scopestudio.acquisition.planner import available_rates, gain_code
from scopestudio.automation.scpi import AcquisitionEnded, Completion
from scopestudio.core.types import (
    CHANNELS,
    H_DIVS,
    SECONDS_PER_DIV,
    VOLTS_PER_DIV,
    AcqMode,
    BodeSettings,
    RunState,
    ScopeSettings,
    Trace,
    TriggerMode,
)
from scopestudio.core.units import format_si
from scopestudio.device.base import DeviceDisconnected, DeviceError, DeviceNotFound
from scopestudio.dsp.bode import BodePoint, BodeResult, SweepPoint, measure_point, plan_sweep, sweep_duration
from scopestudio.dsp.phase import estimate_frequency
from scopestudio.instrument import Instrument
from scopestudio.ui import theme
from scopestudio.ui.borrow import Loan, borrow_settings
from scopestudio.ui.docks.common import (
    AdaptiveSplitter,
    AnalysisPlot,
    DenseTable,
    FactLine,
    FlowLayout,
    SidebarPanel,
    TextTable,
    VerticalScroll,
    bare_tabs,
)
from scopestudio.ui.files import (
    ask_save_path,
    save_in_background,
)
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    CountField,
    LineLabel,
    NumberField,
    Segmented,
    action_button,
    dim_label,
    set_emphasis,
    set_role,
)

log = logging.getLogger(__name__)

#: Peak-peak voltage of the demo source at full level, about what a sound card delivers.
_DEMO_FULL_SCALE = 2.8
#: Time the program needs per point besides waiting and recording.
_OVERHEAD_S = 0.2


# --------------------------------------------------------------------------------------
# Signal sources
# --------------------------------------------------------------------------------------


class Source(abc.ABC):
    """Something that applies a sine to the device under test.  Used on the sweep thread only."""

    latency = 0.0  # seconds from set() until the new sine arrives

    @abc.abstractmethod
    def set(self, frequency: float) -> bool:
        """Apply ``frequency``.  False: leave this point out."""

    @abc.abstractmethod
    def close(self) -> None:
        """Switch the signal off."""


class SoundSource(Source):
    def __init__(self, device: str, amplitude: float, highest: float) -> None:
        self._tone = audio.ToneOutput(device)
        self.latency = self._tone.latency
        self._amplitude = amplitude
        try:
            # Better now than after half of the sweep.
            self._tone.set(highest, 0.0)
        except audio.AudioError:
            self._tone.close()
            raise

    def set(self, frequency: float) -> bool:
        self._tone.set(frequency, self._amplitude)
        return True

    def close(self) -> None:
        self._tone.close()


class DemoSource(Source):
    """The demo device plays the generator and an RC low pass; its own signals return afterwards."""

    def __init__(self, device: Any, amplitude: float, corner: float) -> None:
        self._device, self._corner = device, corner
        self._amplitude = _DEMO_FULL_SCALE * amplitude
        self._before = [(channel, device.signal(channel)) for channel in CHANNELS]

    def set(self, frequency: float) -> bool:
        self._device.set_pair("filter", frequency=frequency, corner=self._corner, amplitude=self._amplitude)
        return True

    def close(self) -> None:
        first = self._before[0][1]
        if first.pair:
            self._device.set_pair(first.key, **first.params)
            return
        for channel, info in self._before:
            self._device.set_signal(channel, info.key, **info.params)


class ManualSource(Source):
    """The user sets a generator by hand; ``ask`` shows the frequency, ``answer`` continues."""

    def __init__(self, ask: Callable[[float], None], abort: threading.Event) -> None:
        self._ask, self._abort = ask, abort
        self._ready = threading.Event()
        self._measure = True

    def set(self, frequency: float) -> bool:
        self._ready.clear()
        self._ask(frequency)
        while not self._ready.wait(0.05):
            if self._abort.is_set():
                return False
        return self._measure

    def answer(self, measure: bool) -> None:
        self._measure = measure
        self._ready.set()

    def close(self) -> None:
        pass  # the generator belongs to the user


# --------------------------------------------------------------------------------------
# Sweep
# --------------------------------------------------------------------------------------


def capture_settings(point: SweepPoint, rates: tuple[float, ...]) -> dict[str, Any]:
    """Timebase for one point: just long enough, and no more samples than the result needs."""
    scale = min((s for s in SECONDS_PER_DIV if s * H_DIVS >= point.capture_s), default=SECONDS_PER_DIV[-1])
    wanted = max(40 * point.frequency, 20_000 / point.capture_s)
    rate = min((r for r in rates if r >= wanted), default=max(rates, default=0.0))
    return {
        "timebase.seconds_per_div": scale,
        "timebase.sample_rate": rate,
        "timebase.record_length": 0,
        "timebase.roll": "off",
        "timebase.zoom_enabled": False,
        "trigger.mode": TriggerMode.FREE,
        "trigger.delay_s": 0.0,
        "acquisition.mode": AcqMode.SAMPLE,
        "acquisition.segments": 1,
    }


def better_scale(settings: ScopeSettings, channel: str, trace: Trace) -> float:
    """Volts per division at which ``trace`` fills the converter without clipping."""
    own = settings.channel(channel)
    if trace.clipped_low or trace.clipped_high:
        larger = [v for v in VOLTS_PER_DIV if v > own.volts_per_div]
        return larger[min(2, len(larger) - 1)] if larger else own.volts_per_div
    peak = float(np.nanmax(np.abs(trace.y))) if len(trace.y) else 0.0
    volts = peak / abs(own.scale) if own.scale else 0.0
    return min((v for v in VOLTS_PER_DIV if 3.2 * v >= volts), default=VOLTS_PER_DIV[-1])


class Sweep(QObject):
    """Measures all points on a thread of its own and puts the scope back afterwards.

    All settings of the scope are changed through ``loan``, which knows those of the user.
    """

    point_done = Signal(object, int, int)  # BodePoint, points done, points in total
    generator_wanted = Signal(float)  # the user has to set this frequency, then answer()
    finished = Signal(str)  # "" = complete, else why it ended early
    failed = Signal(object)  # Exception

    _MAX_TRIES = 4  # captures per point until the ranges fit

    def __init__(
        self,
        instrument: Instrument,
        settings: BodeSettings,
        plan: list[SweepPoint],
        corner: float,
        loan: Loan,
    ) -> None:
        super().__init__()
        self._instrument, self._settings, self._plan = instrument, settings, plan
        self._corner = corner  # of the simulated filter
        self._loan = loan
        self._completion = Completion(instrument)
        self._abort = threading.Event()
        self._manual: ManualSource | None = None
        self._thread = threading.Thread(target=self._run, name="sweep", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def abort(self) -> None:
        self._abort.set()

    def wait(self, timeout: float = 5.0) -> None:
        self._thread.join(timeout)

    def answer(self, measure: bool) -> None:
        if self._manual is not None:
            self._manual.answer(measure)

    # -- sweep thread --------------------------------------------------------------------

    def _run(self) -> None:
        was_running = self._instrument.running
        source: Source | None = None
        try:
            source = self._open_source()
            for number, point in enumerate(self._plan):
                if self._abort.is_set():
                    break
                if source.set(point.frequency) and not self._abort.wait(point.settle_s + source.latency):
                    self.point_done.emit(self._measure(point), number + 1, len(self._plan))
        except Exception as error:
            log.info("sweep ended: %s", error)
            outcome: Callable[[], None] = partial(self.failed.emit, error)
        else:
            outcome = partial(self.finished.emit, "")
        finally:
            self._restore(source, was_running)
        if self._abort.is_set():
            outcome = partial(self.finished.emit, "Aborted.")
        outcome()

    def _open_source(self) -> Source:
        s, device = self._settings, self._instrument.device
        if device is None:
            raise DeviceNotFound("No oscilloscope is connected.", "Connect one, or choose the demo device.")
        if s.external_source:
            self._manual = ManualSource(self.generator_wanted.emit, self._abort)
            return self._manual
        if device.info.is_demo:
            return DemoSource(device, s.amplitude, self._corner)
        return SoundSource(s.sound_device, s.amplitude, max(p.frequency for p in self._plan))

    def _restore(self, source: Source | None, was_running: bool) -> None:
        """Give everything back.  What fails must not keep the rest from being done."""
        steps = [self._completion.close, self._loan.give_back]
        if source is not None:
            steps.insert(0, source.close)
        if was_running:
            steps.append(self._instrument.run)  # if the scope is unplugged, as soon as it is back
        for step in steps:
            try:
                step()
            except Exception as error:
                log.warning("after the sweep: %s", error)

    @property
    def _lost(self) -> bool:
        instrument = self._instrument
        return (
            instrument.reconnecting or instrument.device is None or instrument.state is RunState.DISCONNECTED
        )

    def _capture(self, timeout: float) -> dict[str, Trace]:
        """Traces of a fresh record.  Does not wait for a scope that is gone, or after an abort."""
        attempts = 3
        while True:
            attempts -= 1
            try:
                result = self._completion.capture(timeout, lambda: self._lost or self._abort.is_set())
                return result.frame.traces
            except Exception as error:
                if self._lost:
                    raise _disconnected() from None
                if not isinstance(error, AcquisitionEnded) or not attempts or self._abort.is_set():
                    raise
                log.debug("somebody has pressed Run or Stop, so this record is taken again: %s", error)

    def _measure(self, point: SweepPoint) -> BodePoint:
        s, instrument = self._settings, self._instrument
        channels = (s.reference, s.output)
        self._loan.change({f"{c.lower()}.enabled": True for c in channels})
        device = instrument.device
        if device is None:
            raise _disconnected()
        rates = available_rates(instrument.settings, device.capabilities)
        self._loan.change(capture_settings(point, rates))
        for _ in range(self._MAX_TRIES):
            found = self._capture(3 * point.capture_s + 5)
            traces = [found[c] for c in channels]
            scales = {}
            for channel, trace in zip(channels, traces, strict=True):
                scale = better_scale(instrument.settings, channel, trace)
                present = instrument.settings.channel(channel)
                # Only another gain of the front end improves the data.
                if gain_code(replace(present, volts_per_div=scale)) != gain_code(present):
                    scales[f"{channel.lower()}.volts_per_div"] = scale
            if not scales or self._abort.is_set():
                break
            self._loan.change(scales)
        frequency = point.frequency
        if s.external_source:
            # What the generator really delivers counts, not what the user was asked for.
            real = estimate_frequency(traces[0].y, traces[0].dt)
            frequency = real if math.isfinite(real) and real > 0 else frequency
        return measure_point(*traces, frequency)


def _disconnected() -> DeviceDisconnected:
    return DeviceDisconnected(
        "The oscilloscope was disconnected, so the sweep has ended.",
        "Plug it in again and start a new sweep.",
    )


def estimated_duration(settings: BodeSettings) -> float:
    """Seconds a sweep will take; the ranges may need a second capture now and then."""
    plan = make_plan(settings)
    return sweep_duration(plan) + _OVERHEAD_S * len(plan)


def make_plan(s: BodeSettings) -> list[SweepPoint]:
    if not 0 < s.start_hz < s.stop_hz:
        raise ValueError("The start frequency must be below the stop frequency.")
    if s.reference == s.output:
        raise ValueError("Reference and output must be different channels.")
    return plan_sweep(s.start_hz, s.stop_hz, max(2, s.points), logarithmic=s.logarithmic)


# --------------------------------------------------------------------------------------
# Wiring sketch
# --------------------------------------------------------------------------------------


class WiringSketch(QWidget):
    """Drawing of the connections, with the channels that are selected now."""

    def __init__(self) -> None:
        super().__init__()
        self._source, self._reference, self._output = "Sound output", "CH1", "CH2"
        self.setAccessibleName("Wiring sketch")

    def show_wiring(self, source: str, reference: str, output: str) -> None:
        self._source, self._reference, self._output = source, reference, output
        self.setAccessibleDescription(
            f"{source} drives the input of the device under test and {reference}; "
            f"the output of the device goes to {output}. All grounds are connected."
        )
        self.update()

    def sizeHint(self) -> QSize:
        em = self.fontMetrics().height()
        return QSize(34 * em, 9 * em)

    def minimumSizeHint(self) -> QSize:
        em = self.fontMetrics().height()
        return QSize(20 * em, int(6.7 * em))

    def paintEvent(self, event: QPaintEvent) -> None:
        with QPainter(self) as painter:
            self._paint(painter)

    def _paint(self, painter: QPainter) -> None:
        t = theme.current()
        em = self.fontMetrics().height()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = min(self.width() - 8, 44 * em)
        drop = min(5.1, max(3.6, self.height() / em - 3.1)) * em  # from the boxes to the inputs
        left, top = (self.width() - width) / 2, max(1.0, (self.height() - drop - 3.1 * em) / 2)
        box = QSize(int(0.27 * width), int(2.6 * em))
        wire_y, ground_y = top + 0.9 * em, top + 2.1 * em
        source = QRectF(left, top, box.width(), box.height())
        device = QRectF(left + 0.42 * width, top, box.width(), box.height())
        tap_in, tap_out = left + 0.345 * width, left + 0.84 * width
        jacks = [QRectF(x - 2.1 * em, top + drop, 4.2 * em, 1.9 * em) for x in (tap_in, tap_out)]

        painter.setPen(QPen(QColor(t.dim), 1.6))
        painter.drawLine(QPointF(source.right(), ground_y), QPointF(device.left(), ground_y))
        painter.drawLine(QPointF(device.right(), ground_y), QPointF(tap_out + 0.7 * em, ground_y))
        for x, jack in zip((tap_in, tap_out), jacks, strict=True):
            painter.drawLine(QPointF(x + 0.7 * em, ground_y), QPointF(x + 0.7 * em, jack.top()))
        painter.setPen(QPen(QColor(t.text), 2))
        painter.drawLine(QPointF(source.right(), wire_y), QPointF(device.left(), wire_y))
        painter.drawLine(QPointF(device.right(), wire_y), QPointF(tap_out, wire_y))
        for x, jack, channel in zip((tap_in, tap_out), jacks, (self._reference, self._output), strict=True):
            color = theme.trace_color(None, channel, t)
            painter.setPen(QPen(color, 2.4))
            painter.drawLine(QPointF(x, wire_y), QPointF(x, jack.top()))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(x, wire_y), 0.2 * em, 0.2 * em)
            painter.setBrush(QColor(t.panel))
            painter.drawRoundedRect(jack, 5, 5)
        self._draw_arrow(painter, QPointF(device.left(), wire_y), QColor(t.text), 0.4 * em)
        painter.setPen(QPen(QColor(t.border), 1.4))
        painter.setBrush(QColor(t.raised))
        painter.drawRoundedRect(source, 6, 6)
        painter.drawRoundedRect(device, 6, 6)

        painter.setPen(QColor(t.text))
        center = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
        painter.drawText(source, center, self._source)
        painter.drawText(device, center, "Device under test")
        bold = QFont(self.font())
        bold.setBold(True)
        painter.setFont(bold)
        for jack, channel in zip(jacks, (self._reference, self._output), strict=True):
            painter.setPen(theme.trace_color(None, channel, t))
            painter.drawText(jack, center, channel)
        painter.setFont(self.font())
        painter.setPen(QColor(t.dim))
        for jack, text in zip(jacks, ("Reference (input)", "Output"), strict=True):
            area = QRectF(jack.center().x() - 6 * em, jack.bottom(), 12 * em, 1.2 * em)
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, text)

    @staticmethod
    def _draw_arrow(painter: QPainter, tip: QPointF, color: QColor, size: float) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawPolygon(
            QPolygonF([tip, tip + QPointF(-1.8 * size, -size), tip + QPointF(-1.8 * size, size)])
        )


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------


class ResponsePlot(AnalysisPlot):
    """One quantity over frequency, with two markers and the corner frequencies."""

    marker_moved = Signal(int, float)  # number, frequency

    def __init__(self, unit: str, caption: str, key: str, tooltip: str) -> None:
        self._markers: list[pg.InfiniteLine] = []
        self._corners: list[pg.InfiniteLine] = []
        self._log = False
        super().__init__("Hz", unit, caption, tooltip)
        self._line = self.curve(key, 2.0, connect="finite")
        self._line.setClipToView(False)
        self._line.setDownsampling(auto=False)
        self._dots = pg.ScatterPlotItem(size=5, pen=None)
        self._key = key
        self.item.addItem(self._dots)
        for number, name in enumerate("AB"):
            options = {"position": 0.08, "movable": False}
            line = pg.InfiniteLine(angle=90, movable=True, label=name, labelOpts=options)
            line.setZValue(50)
            line.hide()
            line.sigPositionChanged.connect(partial(self._moved, number))
            self.item.addItem(line, ignoreBounds=True)
            self._markers.append(line)
        self.restyle(theme.current())

    def restyle(self, t: theme.Theme) -> None:
        super().restyle(t)
        if not self._markers:
            return
        self._dots.setBrush(theme.trace_color(None, self._key, t))
        for line in self._markers:
            line.setPen(pg.mkPen(t.cursor, width=1.4))
            line.setHoverPen(pg.mkPen(t.accent, width=3))
            line.label.setColor(t.cursor)
            line.label.fill = pg.mkBrush(t.screen)
        self._style_corners(t)

    def _style_corners(self, t: theme.Theme) -> None:
        for line in self._corners:
            line.setPen(pg.mkPen(t.warn, style=Qt.PenStyle.DashLine))
            for label in line.childItems():
                if isinstance(label, pg.InfLineLabel):
                    label.setColor(t.warn)
                    label.fill = pg.mkBrush(t.screen)

    def set_logarithmic(self, on: bool) -> None:
        if on != self._log:
            self._log = on
            self.item.setLogMode(x=on)

    def show_span(self, start: float, stop: float) -> None:
        """Make room for a whole sweep before its first point arrives."""
        self.item.setXRange(self._to_view(start), self._to_view(stop), padding=0.03)

    def _to_view(self, frequency: float) -> float:
        return math.log10(max(frequency, 1e-9)) if self._log else frequency

    def frequency_at(self, x: float) -> float:
        return 10**x if self._log else x

    def show_curve(self, frequency: np.ndarray, values: np.ndarray) -> None:
        self._line.setData(frequency, values)
        good = np.isfinite(values)
        x = np.log10(frequency[good]) if self._log else frequency[good]
        self._dots.setData(x, values[good])

    def show_corners(self, frequencies: list[float], *, labels: bool) -> None:
        for line in self._corners:
            self.item.removeItem(line)
        self._corners = []
        for f in frequencies[:4]:
            line = pg.InfiniteLine(self._to_view(f), angle=90)
            line.setZValue(60)
            if labels:
                text = f"\N{MINUS SIGN}3 dB {format_si(f, 'Hz')}"
                pg.InfLineLabel(line, text, position=0.9)
            self.item.addItem(line, ignoreBounds=True)
            self._corners.append(line)
        self._style_corners(theme.current())

    def set_marker(self, number: int, frequency: float | None) -> None:
        line = self._markers[number]
        line.setVisible(frequency is not None)
        if frequency is not None:
            line.blockSignals(True)
            line.setPos(self._to_view(frequency))
            line.blockSignals(False)

    def _moved(self, number: int, line: pg.InfiniteLine) -> None:
        self.marker_moved.emit(number, self.frequency_at(line.value()))


# --------------------------------------------------------------------------------------
# Panel
# --------------------------------------------------------------------------------------

_FACTS = (
    ("peak", "Highest gain", "Largest magnitude of the sweep"),
    ("corners", "\N{MINUS SIGN}3 dB at", "Where the gain is 3 dB below its maximum"),
    ("phase_margin", "Phase margin", "Distance to -180° where the gain falls through 0 dB"),
    ("gain_margin", "Gain margin", "Gain below 0 dB where the phase passes -180°"),
    ("a", "A", "Marker A. Drag the lines A and B in the plots"),
    ("b", "B", "Marker B. Drag the lines A and B in the plots"),
    ("delta", "B \N{MINUS SIGN} A", "Difference between the markers"),
)
_TABLE_TITLES = ("Frequency", "Gain", "Phase", "Group delay", "Input", "Output", "Remark")
_EXTERNAL, _DEMO = ("external", ""), ("demo", "")


class BodePanel(SidebarPanel):
    """Gain and phase over frequency of a device between two channels."""

    sweeping = Signal(bool)  # the scope settings change for every point while True

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self.result = BodeResult()
        self.through: BodeResult | None = None  # sweep with a wire instead of the device
        self._sweep: Sweep | None = None
        self._devices: list[audio.OutputDevice] | None = None  # None = not asked yet
        self._sound_problem = ""
        self._markers: list[float | None] = [None, None]
        self._build_sidebar()
        self._build_main()
        state.watch("bode", self._sync, now=False)
        state.device_changed.connect(self._sync)
        QCoreApplication.instance().aboutToQuit.connect(self.shutdown)
        self._sync()
        self._show_response()

    # -- building ----------------------------------------------------------------------

    def _build_sidebar(self) -> None:
        state = self.state
        section = self.section("Signal")
        self.source = ComboBox()
        self.source.setMinimumContentsLength(16)
        self.source.setSizeAdjustPolicy(ComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.source.setToolTip("What applies the sine to the device under test")
        self.source.picked.connect(self._pick_source)
        section.add("Source", self.source)
        self.rescan = action_button(
            "Find outputs again", "Look for newly connected sound outputs", self._scan_again
        )
        section.add_wide(self.rescan)
        self.level = NumberField("%", 1.0, 100.0, step=5.0)
        self.level.setToolTip(
            "Level of the sound output, 1 to 100 % of full scale. The volume setting of the PC also counts"
        )
        self.level.valueChanged.connect(lambda percent: state.set("bode.amplitude", percent / 100))
        section.add("Level", self.level)
        self.corner = NumberField("Hz", 1.0, 1e6)
        self.corner.setToolTip("Corner frequency of the simulated RC low pass, 1 Hz to 1 MHz")
        self.corner.setValue(state.preference("bode/demo_corner_hz", 1000.0))
        self.corner.valueChanged.connect(lambda f: state.preferences.setValue("bode/demo_corner_hz", f))
        section.add("Filter corner", self.corner)
        self.reference, self.output = (ComboBox([(c, c) for c in CHANNELS]) for _ in range(2))
        self.reference.setToolTip("Channel at the input of the device under test")
        self.output.setToolTip("Channel at the output of the device under test")
        self.reference.picked.connect(lambda c: self._wire(c, "CH2" if c == "CH1" else "CH1"))
        self.output.picked.connect(lambda c: self._wire("CH2" if c == "CH1" else "CH1", c))
        section.add("Reference", self.reference)
        section.add("Output", self.output)
        self.signal_section = section

        section = self.section("Sweep")
        self.start_hz, self.stop_hz = (NumberField("Hz", 0.1, 10e6) for _ in range(2))
        self.start_hz.setToolTip("Lowest frequency, 0.1 Hz to 10 MHz. Low frequencies take long")
        self.stop_hz.setToolTip("Highest frequency, 0.1 Hz to 10 MHz. A sound card ends near 20 kHz")
        self.points = CountField(2, 1000)
        self.points.setToolTip("Number of frequencies, 2 to 1000")
        self.spacing = Segmented([(True, "Log"), (False, "Linear")])
        self.spacing.setToolTip("Spacing of the frequencies and scale of the plot")
        state.bind(self.start_hz, "bode.start_hz")
        state.bind(self.stop_hz, "bode.stop_hz")
        state.bind(self.points, "bode.points")
        state.bind(self.spacing, "bode.logarithmic")
        section.add("Start", self.start_hz)
        section.add("Stop", self.stop_hz)
        section.add("Points", self.points)
        section.add("Spacing", self.spacing)
        self.duration = dim_label(wrap=True)
        section.add_wide(self.duration)
        self.sweep_section = section

        section = self.section("Evaluation")
        self.second = Segmented([("phase", "Phase"), ("delay", "Group delay")])
        self.second.setToolTip("What the second plot shows")
        self.second.set_data(state.preference("bode/second_plot", "phase"))
        self.second.picked.connect(self._pick_second)
        section.add("Second plot", self.second)
        self.inverted = QCheckBox()
        self.inverted.setToolTip(
            "Tick this if the loop was measured by injection into the closed loop: the phase then\n"
            "contains the sign change of the feedback, and margins count from 0°"
        )
        self.inverted.setChecked(state.preference("bode/inverted", False))
        self.inverted.clicked.connect(self._pick_inverted)
        section.add("Closed loop", self.inverted)
        self.keep = action_button(
            "Use as reference",
            "Replace the device by a wire, run a sweep, then press this. It removes the differences\n"
            "between probes and channels from later results",
            self.store_through,
        )
        section.add_wide(self.keep)
        self.normalise = QCheckBox()
        self.normalise.setToolTip("Divide by the reference sweep")
        self.normalise.toggled.connect(lambda _on: self._show_response())
        section.add("Normalise", self.normalise)

    def _build_main(self) -> None:
        self.run_button = QPushButton()
        self.run_button.clicked.connect(self.toggle)
        self.measure_button = action_button(
            "Measure", "The generator is set: measure this point", self._measure_now
        )
        self.skip_button = action_button("Skip", "Leave this frequency out", self._skip_point)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(140)
        self.progress.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.progress.setAccessibleName("Progress of the sweep")
        self.export_button = action_button(
            "Export\N{HORIZONTAL ELLIPSIS}", "Save frequency, gain and phase as a CSV file", self.export
        )
        self.clear_button = action_button("Clear", "Delete the measured points", self.clear)
        tools = FlowLayout()
        for widget in (
            self.run_button, self.export_button, self.clear_button, self.measure_button, self.skip_button,
            self.progress,
        ):  # fmt: skip
            tools.addWidget(widget)
        self.status = LineLabel()
        tools.addWidget(self.status)

        self.magnitude = ResponsePlot("dB", "Gain", "CH1", "Output relative to the reference")
        self.magnitude.item.vb.setLimits(minYRange=10)
        self.phase = ResponsePlot("", "Phase in degrees", "CH2", "Negative: the output lags")
        for plot in (self.magnitude, self.phase):
            plot.marker_moved.connect(self._marker_moved)
            plot.set_hover(partial(self._describe, plot))
        self.phase.item.setXLink(self.magnitude.item)
        self.facts = FactLine(_FACTS)
        plots = QWidget()
        column = QVBoxLayout(plots)
        column.setContentsMargins(0, 8, 0, 0)
        column.setSpacing(8)
        column.addWidget(AdaptiveSplitter((self.magnitude, 1), (self.phase, 1)), 1)
        column.addWidget(self.facts)

        self.table = TextTable(_TABLE_TITLES, words=("Remark",))
        view = DenseTable(self.table, "Measured points")
        view.horizontalHeader().setStretchLastSection(True)
        view.set_column_texts(("000.0 kHz", "-00.00 dB", "-000.0°", "000.0 µs", "000.0 mV", "000.0 mV", ""))
        table_page = QWidget()
        column = QVBoxLayout(table_page)
        column.setContentsMargins(0, 8, 0, 0)
        column.addWidget(view)

        self.sketch = WiringSketch()
        self.advice = dim_label(wrap=True)
        wiring = QWidget()
        column = QVBoxLayout(wiring)
        column.setContentsMargins(0, 8, 0, 0)
        column.addWidget(self.sketch, 1)
        column.addWidget(self.advice)

        self.tabs = bare_tabs()
        self.tabs.addTab(VerticalScroll(wiring), "Wiring")
        self.tabs.addTab(plots, "Plot")
        self.tabs.addTab(table_page, "Table")
        self.main_layout.addLayout(tools)
        self.main_layout.addWidget(self.tabs, 1)

    # -- signal source -----------------------------------------------------------------

    def activated(self) -> None:
        if self._devices is None and not self._is_demo:
            self._scan(rescan=False)

    @property
    def _is_demo(self) -> bool:
        info = self.state.instrument.device_info
        return info is not None and info.is_demo

    def _scan_again(self) -> None:
        self._scan(rescan=True)

    def _scan(self, *, rescan: bool) -> None:
        self.rescan.setEnabled(False)
        self.state.run_in_background(
            partial(audio.output_devices, rescan=rescan), self._devices_found, self._no_sound
        )

    def _devices_found(self, devices: list[audio.OutputDevice]) -> None:
        self._devices = devices
        self._sound_problem = "" if devices else "This PC has no sound output. Use an external generator."
        self._sync()

    def _no_sound(self, error: Exception) -> None:
        self._devices = []
        self._sound_problem = " ".join(filter(None, (str(error), getattr(error, "hint", ""))))
        self._sync()

    def _pick_source(self, choice: tuple[str, str]) -> None:
        kind, name = choice
        changes: dict[str, Any] = {"bode.external_source": kind == "external"}
        if kind == "sound":
            changes["bode.sound_device"] = name
        self.state.set_many(changes)

    def _wire(self, reference: str, output: str) -> None:
        self.state.set_many({"bode.reference": reference, "bode.output": output})

    def _fill_sources(self, s: BodeSettings) -> None:
        if self._is_demo:
            items = [(_DEMO, "Simulated RC low pass")]
        else:
            items = [(("sound", ""), "Sound output (default)")]
            items += [(("sound", d.name), d.name) for d in self._devices or ()]
            if s.sound_device and ("sound", s.sound_device) not in [data for data, _ in items]:
                items.append((("sound", s.sound_device), f"{s.sound_device} (not connected)"))
        self.source.set_items([*items, (_EXTERNAL, "External generator")])
        chosen = _DEMO if self._is_demo else ("sound", s.sound_device)
        self.source.set_data(_EXTERNAL if s.external_source else chosen)

    # -- settings ----------------------------------------------------------------------

    def _sync(self, *_: object) -> None:
        s = self.state.settings.bode
        busy = self._sweep is not None
        demo, external = self._is_demo, s.external_source
        self._fill_sources(s)
        self.level.setValue(100 * s.amplitude)
        self.reference.set_data(s.reference)
        self.output.set_data(s.output)
        section = self.signal_section
        section.set_row_visible(self.level, not external)
        section.set_row_visible(self.corner, demo and not external)
        section.set_row_visible(self.rescan, not demo and not external)
        self.rescan.setEnabled(not busy)
        for part in (self.signal_section.body, self.sweep_section.body):
            part.setEnabled(not busy)
        self._show_duration(s)
        name = "External generator" if external else "Simulated source" if demo else "Sound output of the PC"
        self.sketch.show_wiring(name, s.reference, s.output)
        self.advice.setText(self._advice(demo, external))
        for plot in (self.magnitude, self.phase):
            plot.set_logarithmic(s.logarithmic)
        self._show_controls()

    def _show_duration(self, s: BodeSettings) -> None:
        try:
            seconds = estimated_duration(s)
        except ValueError as error:
            set_role(self.duration, "error")
            self.duration.setText(str(error))
            return
        set_role(self.duration, "dim")
        minutes = f"{seconds / 60:.1f} minutes" if seconds > 90 else f"{seconds:.0f} seconds"
        self.duration.setText(f"Takes about {minutes}" + (" plus your settings" if s.external_source else ""))

    def _advice(self, demo: bool, external: bool) -> str:
        if external:
            return (
                "The program tells you every frequency; set it on your generator and press Measure. "
                "Use a sine of constant level. The real frequency is measured, small deviations do not matter."
            )
        if demo:
            return (
                "Try it without hardware: the demo device plays the generator and an RC low pass. "
                "With a real scope the sound output of the PC is the source."
            )
        text = (
            "Take the signal from the line or headphone jack: tip = signal, sleeve = ground. "
            "Switch sound effects and equalisers off. Never connect the sound output to mains circuits."
        )
        return f"{self._sound_problem} {text}" if self._sound_problem else text

    def _pick_second(self, which: str) -> None:
        self.state.preferences.setValue("bode/second_plot", which)
        self._show_response()

    def _pick_inverted(self, on: bool) -> None:
        self.state.preferences.setValue("bode/inverted", on)
        self._show_response()

    # -- sweep -------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._sweep is not None

    def toggle(self) -> None:
        """Start a sweep, or abort the one that is running."""
        if self._sweep is None:
            self.start_sweep()
        else:
            self._sweep.abort()
            self._say("Aborting\N{HORIZONTAL ELLIPSIS}")

    def start_sweep(self) -> None:
        settings = replace(self.state.settings.bode)
        try:
            plan = make_plan(settings)
        except ValueError as error:
            self._say(str(error), "error")
            return
        self.result = BodeResult()
        loan = borrow_settings(self.state)
        self._sweep = sweep = Sweep(self.state.instrument, settings, plan, self.corner.value(), loan)
        sweep.point_done.connect(self._point_done)
        sweep.generator_wanted.connect(self._generator_wanted)
        sweep.finished.connect(self._finished)
        sweep.failed.connect(self._failed)
        self.progress.setRange(0, len(plan))
        self.progress.setValue(0)
        self.tabs.setCurrentIndex(1)
        self.magnitude.show_span(settings.start_hz, settings.stop_hz)
        self._say("Measuring\N{HORIZONTAL ELLIPSIS}")
        self._show_response()
        self._sync()
        self.sweeping.emit(True)
        sweep.start()

    def shutdown(self) -> None:
        """Abort and give the settings of the scope back, before the program ends."""
        if self._sweep is not None:
            self._sweep.abort()
            self._sweep.wait()

    def _point_done(self, point: BodePoint, done: int, _total: int) -> None:
        self.result.add(point)
        self.progress.setValue(done)
        gain = f"{_fixed(point.magnitude_db, 2)} dB" if math.isfinite(point.magnitude_db) else "no result"
        remark = f"  {point.message}" if point.message else ""
        self._waiting(False)
        self._say(f"{format_si(point.frequency, 'Hz')}: {gain}{remark}", "warn" if remark else "")
        self._show_response()

    def _generator_wanted(self, frequency: float) -> None:
        self._waiting(True)
        self._say(f"Set your generator to {format_si(frequency, 'Hz')}, then press Measure.", "heading")
        self.measure_button.setFocus()

    def _waiting(self, on: bool) -> None:
        self.measure_button.setVisible(on)
        self.skip_button.setVisible(on)

    def _measure_now(self) -> None:
        self._waiting(False)
        self._say("Measuring\N{HORIZONTAL ELLIPSIS}")
        self._sweep.answer(True)

    def _skip_point(self) -> None:
        self._waiting(False)
        self._sweep.answer(False)

    def _finished(self, reason: str) -> None:
        self._ended()
        usable = int(np.isfinite(self.result.magnitude_db).sum())
        remarks = sorted({p.message for p in self.result.points if p.message})
        text = reason or f"{usable} of {self.progress.maximum()} points measured."
        self._say(" ".join([text, *remarks[:2]]), "warn" if remarks or reason else "ok")
        if not reason:
            self.progress.setValue(self.progress.maximum())

    def _failed(self, error: Exception) -> None:
        self._ended()
        known = isinstance(error, (audio.AudioError, DeviceError, ValueError))
        text = str(error)
        if isinstance(error, TimeoutError):
            text, known = "The scope delivered no data.", True
        hint = getattr(error, "hint", "") or ("" if known else "Start the sweep again.")
        self._say(f"{text} {hint}".strip(), "error")

    def _ended(self) -> None:
        self._sweep = None
        self._sync()
        self._show_response()
        self.sweeping.emit(False)

    def _say(self, text: str, role: str = "") -> None:
        set_role(self.status, role)
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def _show_controls(self) -> None:
        busy = self._sweep is not None
        self.run_button.setText("Abort" if busy else "Run sweep")
        self.run_button.setToolTip("End the sweep, keep the points" if busy else "Measure all frequencies")
        set_emphasis(self.run_button, "danger" if busy else "primary")
        self.progress.setVisible(busy)
        if not busy:
            self._waiting(False)
        elif not self.state.settings.bode.external_source:
            self._waiting(False)
        has_points = bool(self.result.points)
        for button in (self.export_button, self.clear_button, self.keep):
            button.setEnabled(has_points and not busy)
        self.normalise.setEnabled(self.through is not None)

    # -- response ----------------------------------------------------------------------

    def shown_result(self) -> BodeResult:
        """The sweep, normalised if the user wants it."""
        if self.normalise.isChecked() and self.through is not None and self.result.points:
            return self.result.normalised(self.through)
        return self.result

    def store_through(self) -> None:
        """Remember the present sweep as the response of a plain wire."""
        if np.isfinite(self.result.magnitude_db).any():
            self.through = BodeResult(list(self.result.points))
            self.normalise.setEnabled(True)
            self.normalise.setChecked(True)
            self._say(f"Reference stored ({len(self.through.points)} points). Now measure the device.", "ok")

    def clear(self) -> None:
        self.result = BodeResult()
        self._markers = [None, None]
        self._say("")
        self._show_response()
        self._show_controls()

    def _show_response(self) -> None:
        result = self.shown_result()
        frequency, magnitude = result.frequency, result.magnitude_db
        delay = self.state.preference("bode/second_plot", "phase") == "delay"
        self.magnitude.show_curve(frequency, magnitude)
        self.phase.set_y_unit("s" if delay else "")
        self.phase.set_caption("Group delay" if delay else "Phase in degrees")
        self.phase.item.vb.setLimits(minYRange=0 if delay else 20)
        self.phase.show_curve(frequency, result.group_delay if delay else result.phase_deg)
        message = "" if len(frequency) or self.running else "Press Run sweep to measure"
        self.magnitude.set_message(message)
        corners = [] if self.running else [c.frequency for c in result.corner_frequencies()]
        self.magnitude.show_corners(corners, labels=True)
        self.phase.show_corners(corners, labels=False)
        self._place_markers(result)
        self._show_facts(result, corners)
        self._show_table(result)

    def _place_markers(self, result: BodeResult) -> None:
        usable = result.frequency[np.isfinite(result.magnitude_db)]
        if len(usable) < 2 or self.running:
            shown: list[float | None] = [None, None]
        else:
            low, high = float(usable[0]), float(usable[-1])
            for number, share in enumerate((1 / 3, 2 / 3)):
                present = self._markers[number]
                if present is None or not low <= present <= high:
                    self._markers[number] = low * (high / low) ** share
            shown = list(self._markers)
        for number, frequency in enumerate(shown):
            for plot in (self.magnitude, self.phase):
                plot.set_marker(number, frequency)

    def _marker_moved(self, number: int, frequency: float) -> None:
        self._markers[number] = frequency
        for plot in (self.magnitude, self.phase):
            plot.set_marker(number, frequency)
        self._show_readings(self.shown_result())

    def _show_facts(self, result: BodeResult, corners: list[float]) -> None:
        self.facts.clear()
        level = result.magnitude_db
        amplifies = bool(np.nanmax(level, initial=-math.inf) > 0.5) if len(level) else False
        for key in ("phase_margin", "gain_margin"):
            self.facts.set_shown(key, amplifies)
        if not np.isfinite(level).any():
            return
        best = int(np.nanargmax(level))
        inverted = self.inverted.isChecked()
        # A device without gain has no crossover; noise around 0 dB must not look like one.
        nothing = (math.nan, math.nan)
        phase_margin = result.phase_margin(inverted=inverted) if amplifies else nothing
        gain_margin = result.gain_margin(inverted=inverted) if amplifies else nothing
        self.facts.show_values(
            {
                "peak": f"{_fixed(level[best], 2)} dB at {format_si(result.frequency[best], 'Hz')}",
                "corners": ", ".join(format_si(f, "Hz") for f in corners[:2]) or "outside the sweep",
                "phase_margin": _margin(*phase_margin, "°"),
                "gain_margin": _margin(*gain_margin, " dB"),
            }
        )
        self._show_readings(result)

    def _show_readings(self, result: BodeResult) -> None:
        """Values at the markers and their difference."""
        found = [
            response_at(result, f) if f is not None and not self.running else None for f in self._markers
        ]
        for name, frequency, reading in zip("ab", self._markers, found, strict=True):
            self.facts.show_values({name: _reading(frequency, *reading) if reading else "---"})
        a, b = found
        if a and b:
            self.facts.show_values({"delta": f"{_fixed(b[0] - a[0], 2)} dB  {_fixed(b[1] - a[1], 1)}°"})

    def _describe(self, plot: ResponsePlot, x: float) -> str:
        result = self.shown_result()
        reading = response_at(result, plot.frequency_at(x))
        return _reading(plot.frequency_at(x), *reading) if reading else ""

    def _show_table(self, result: BodeResult) -> None:
        rows, roles = [], []
        for p, phase, delay in zip(result.points, result.phase_deg, result.group_delay, strict=True):
            rows.append(
                [
                    format_si(p.frequency, "Hz"),
                    f"{_fixed(p.magnitude_db, 2)} dB",
                    f"{_fixed(phase, 1)}°",
                    format_si(float(delay), "s"),
                    format_si(p.input_amplitude, "V"),
                    format_si(p.output_amplitude, "V"),
                    p.message,
                ]
            )
            roles.append("warn" if p.message else "")
        self.table.show(rows, roles)

    def export(self) -> None:
        """Save the points as shown, normalised or not."""
        target = ask_save_path(self.state, self, "Export frequency response", "Bode.csv", "CSV text (*.csv)")
        if target is None:
            return
        from scopestudio.io.exporters import export_bode

        s = self.state.settings.bode
        note = f"{s.output} relative to {s.reference}"
        if self.normalise.isChecked():
            note += "\nNormalised with a reference sweep"
        save_in_background(self.state, partial(export_bode, target, self.shown_result(), note=note))


def response_at(result: BodeResult, frequency: float) -> tuple[float, float] | None:
    """(dB, degrees) between the measured points, None outside the sweep."""
    good = np.isfinite(result.magnitude_db)
    f = result.frequency[good]
    if len(f) < 2 or not f[0] <= frequency <= f[-1]:
        return None
    x = np.log(f)
    at = math.log(frequency)
    return (
        float(np.interp(at, x, result.magnitude_db[good])),
        float(np.interp(at, x, result.phase_deg[good])),
    )


def _reading(frequency: float, db: float, degrees: float) -> str:
    return f"{format_si(frequency, 'Hz')}  {_fixed(db, 2)} dB  {_fixed(degrees, 1)}°"


def _fixed(value: float, decimals: int) -> str:
    """Fixed number of decimals, without "-0.00"."""
    return f"{round(value, decimals) + 0.0:.{decimals}f}" if math.isfinite(value) else "---"


def _margin(value: float, frequency: float, unit: str) -> str:
    if not math.isfinite(value):
        return "none"
    return f"{_fixed(value, 1)}{unit} at {format_si(frequency, 'Hz')}"
