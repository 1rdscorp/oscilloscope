# SPDX-License-Identifier: GPL-3.0-or-later
"""Probe compensation: compares the edges of the test signal with a square and says what to do.

A x10 probe and the input of the scope form two RC pairs in series.  Only if their time constants are
equal does a step stay a step.  Otherwise its corner is too low (rounded) or too high (overshoot) and
settles within a few 100 µs.  The size of this error in the first part after the edge is what the
trimmer of the probe changes, so it is the reading of this window.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QHideEvent, QPainter, QPainterPath, QPaintEvent, QPen, QShowEvent
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from scopestudio.core.types import AcqMode, ScopeSettings, Trace
from scopestudio.dsp.measurements import edges, levels
from scopestudio.instrument import AnalysisResult
from scopestudio.ui import theme
from scopestudio.ui.dialogs.export import add_row, make_form
from scopestudio.ui.dialogs.help import Dialog, Notice, label, scrolled
from scopestudio.ui.plots import ThemedPlot
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import Segmented

TEST_FREQUENCY = 1000.0  # Hz
TEST_AMPLITUDE = 2.0  # V, of the test terminal
#: Largest error of the corner that counts as correct, as a share of the step.
GOOD = 0.02
_CORNER = (0.015, 0.08)  # part of the half period in which the corner is judged
_SETTLED = 0.75  # from here to the next edge the step has its final level
_BINS = 250
_SMOOTHING = 0.35  # weight of a new record


# --------------------------------------------------------------------------------------
# Measuring
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StepResponse:
    """Mean of all edges of a square wave, falling ones turned over."""

    time: np.ndarray  # s after the edge
    step: np.ndarray  # 0 = level before the edge, 1 = settled level after it
    low: float  # settled levels in units of the trace
    high: float
    half_period: float  # s
    edges: int

    @property
    def amplitude(self) -> float:
        return self.high - self.low

    @property
    def error(self) -> float:
        """Deviation of the corner from a square as a share of the step: < 0 rounded, > 0 overshoot."""
        start, stop = (f * self.half_period for f in _CORNER)
        corner = self.step[(self.time >= start) & (self.time <= stop)]
        corner = corner[np.isfinite(corner)]
        return float(corner.mean()) - 1.0 if len(corner) else math.nan


def step_response(trace: Trace) -> StepResponse | None:
    """Fold a square wave at its edges.  None if the trace does not show one."""
    y = np.asarray(trace.y, dtype=np.float64)
    if len(y) < 100 or not np.isfinite(y).all():
        return None
    base, top = levels(y)
    if not top - base > max(6 * trace.lsb, 1e-6):
        return None
    found = edges(y, trace.dt, trace.t0, level=(base + top) / 2, hysteresis=0.3 * (top - base))
    if len(found.t) < 3:
        return None
    lengths = np.diff(found.t)
    half = float(np.median(lengths))
    # Anything but a regular square wave would give a meaningless average.
    if half < 100 * trace.dt or np.abs(lengths - half).max() > 0.05 * half:
        return None

    since = (trace.t - found.t[0]) / half
    index = np.floor(since).astype(np.int64)
    inside = (index >= 0) & (index < len(lengths))
    y, index, phase = y[inside], index[inside], (since - index)[inside]
    high = found.is_rising[index]
    settled = phase >= _SETTLED
    if not (settled & high).any() or not (settled & ~high).any():
        return None
    top, base = float(y[settled & high].mean()), float(y[settled & ~high].mean())
    if top <= base:
        return None
    step = np.where(high, y - base, top - y) / (top - base)
    cell = np.minimum((phase * _BINS).astype(np.int64), _BINS - 1)
    count = np.bincount(cell, minlength=_BINS)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.bincount(cell, weights=step, minlength=_BINS) / count
    mean[-3:] = math.nan  # the next edge begins here, blurred by the averaging
    axis = (np.arange(_BINS) + 0.5) / _BINS * half
    return StepResponse(axis, mean, base, top, half, len(lengths))


@dataclass(frozen=True)
class Verdict:
    """What the user reads."""

    key: str  # good | under | over | none
    kind: str  # of the notice
    title: str
    hint: str


def judge(response: StepResponse | None, trace: Trace | None, trend: float = 0.0) -> Verdict:
    """Text for a measurement.  ``trend`` is the change of the size of the error over the last second."""
    if trace is not None and (trace.clipped_high or trace.clipped_low):
        return Verdict(
            "none", "warn", "The signal is too large.",
            "The switch on the probe is probably set to ×1. Set it to ×10: only then the probe has to be adjusted.",
        )  # fmt: skip
    if response is None or not math.isfinite(response.error):
        return Verdict(
            "none", "info", "Waiting for the test signal…",
            "Hold the tip of the probe to the test terminal of the scope and connect the ground clip.",
        )  # fmt: skip
    if response.amplitude < 0.25 * TEST_AMPLITUDE:
        return Verdict(
            "none", "warn", "The signal is much smaller than expected.",
            "Check the contact at the test terminal and at the ground clip.",
        )  # fmt: skip
    percent = abs(response.error) * 100
    if percent <= GOOD * 100:
        return Verdict(
            "good", "ok", "The probe is adjusted correctly.",
            "The edges are square. Do not move the trimmer any more, and repeat this with every other probe.",
        )  # fmt: skip
    if trend < -0.004:
        hint = "It is getting better: keep turning slowly in the same direction."
    elif trend > 0.004:
        hint = "It is getting worse: turn the trimmer the other way."
    else:
        hint = (
            "Turn the trimmer in the probe or in its plug with the small plastic screwdriver, a few degrees at a "
            "time. If the pointer moves away from the middle, turn the other way."
        )
    if response.error < 0:
        return Verdict("under", "warn", f"Under-compensated: the corner is {percent:.0f} % too low.", hint)
    return Verdict("over", "warn", f"Over-compensated: the corner is {percent:.0f} % too high.", hint)


# --------------------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------------------


class Gauge(QWidget):
    """Scale from "too low" to "too high" with the good range in the middle."""

    LIMIT = 0.25  # end of the scale

    def __init__(self) -> None:
        super().__init__()
        self._value = math.nan
        self.setAccessibleName("Error of the corner")
        self.setToolTip(f"Error of the corner after the edge. Good is within ±{100 * GOOD:.0f} %")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_value(self, value: float) -> None:
        self._value = value
        text = f"{100 * value:+.1f} %" if math.isfinite(value) else "no signal"
        self.setAccessibleDescription(text)
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(320, self.fontMetrics().height() * 2 + 34)

    def _x(self, value: float) -> float:
        # The square root spreads the middle, where the fine adjustment happens.
        share = math.copysign(math.sqrt(min(abs(value), self.LIMIT) / self.LIMIT), value)
        margin = 14
        return margin + (self.width() - 2 * margin) * (share + 1) / 2

    def paintEvent(self, event: QPaintEvent) -> None:
        with QPainter(self) as painter:
            self._paint(painter)

    def _paint(self, painter: QPainter) -> None:
        t = theme.current()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        line = self.fontMetrics().height()
        bar = QRectF(self._x(-self.LIMIT), line + 14, self._x(self.LIMIT) - self._x(-self.LIMIT), 10)
        painter.setPen(QPen(QColor(t.border), 1))
        painter.setBrush(QColor(t.raised))
        painter.drawRoundedRect(bar, 5, 5)
        good = QRectF(self._x(-GOOD), bar.top(), self._x(GOOD) - self._x(-GOOD), bar.height())
        painter.fillRect(good, QColor(t.ok))
        painter.setPen(QColor(t.dim))
        for value in (-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2):
            x = self._x(value)
            painter.drawLine(QPointF(x, bar.bottom() + 2), QPointF(x, bar.bottom() + 6))
            box = QRectF(x - 30, bar.bottom() + 6, 60, line)
            text = "good" if value == 0 else f"{100 * value:+.0f} %"
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        if math.isfinite(self._value):
            self._draw_pointer(painter, bar, line)

    def _draw_pointer(self, painter: QPainter, bar: QRectF, line: int) -> None:
        t = theme.current()
        x = self._x(self._value)
        color = QColor(t.ok if abs(self._value) <= GOOD else t.warn)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawPolygon([QPointF(x, bar.top() + 2), QPointF(x - 7, line + 3), QPointF(x + 7, line + 3)])
        painter.setPen(QColor(t.text))
        center = min(max(x, 40), self.width() - 40)
        painter.drawText(
            QRectF(center - 40, 0, 80, line), Qt.AlignmentFlag.AlignCenter, f"{100 * self._value:+.1f} %"
        )


class ShapeSample(QWidget):
    """Small picture of a square wave seen through a badly or a well adjusted probe."""

    def __init__(self, error: float, caption: str) -> None:
        super().__init__()
        self._error, self._caption = error, caption
        self._active = False
        self.setToolTip(caption)
        self.setAccessibleName(caption)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_active(self, active: bool) -> None:
        if active != self._active:
            self._active = active
            self.update()

    def sizeHint(self) -> QSize:
        line = self.fontMetrics().height()
        return QSize(self.fontMetrics().horizontalAdvance(self._caption) + 16, line * 4 + 12)

    def paintEvent(self, event: QPaintEvent) -> None:
        with QPainter(self) as painter:
            self._paint(painter)

    def _paint(self, painter: QPainter) -> None:
        t = theme.current()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        line = self.fontMetrics().height()
        area = QRectF(self.rect()).adjusted(1, 1, -1, -line - 4)
        painter.setPen(QPen(QColor(t.accent if self._active else t.border), 2 if self._active else 1))
        painter.setBrush(QColor(t.screen))
        painter.drawRoundedRect(area, 4, 4)
        path = QPainterPath()
        width, height = area.width() - 16, area.height() * 0.5
        middle = area.center().y()
        for i in range(121):
            position = i / 120 * 2.4  # half periods
            number = int(position)
            rest = 1 + self._error * math.exp(-(position - number) * 5)
            level = rest if number % 2 == 0 else -rest
            point = QPointF(area.left() + 8 + i / 120 * width, middle - level * height / 2)
            if i:
                path.lineTo(point)
            else:
                path.moveTo(point)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(theme.trace_color(None, "CH1"), 1.6))
        painter.drawPath(path)
        painter.setPen(QColor(t.text if self._active else t.dim))
        text = QRectF(0, self.height() - line - 1, self.width(), line)
        painter.drawText(text, Qt.AlignmentFlag.AlignCenter, self._caption)


# --------------------------------------------------------------------------------------
# Dialog
# --------------------------------------------------------------------------------------


def _connect_signals(device: Any, signals: dict[str, Any]) -> None:
    """Give the demo device the signals back that it had before."""
    for channel, signal in signals.items():
        if signal.pair:
            device.set_pair(signal.key, **signal.params)
            return
        device.set_signal(channel, signal.key, **signal.params)


class ProbeDialog(Dialog):
    """Live assistant for the trimmer of a x10 probe.

    While it is open the scope is set up for the test signal.  Closing it brings back all settings, and the
    demo device its signals.
    """

    help_anchor = "probe-compensation"

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, "Probe compensation", (820, 620), parent)
        self.setModal(True)  # changes made elsewhere would be lost when the settings are restored
        self._before: ScopeSettings | None = None  # settings to restore
        self._was_running = False
        self._demo_signals: dict[str, Any] = {}
        self._mean: np.ndarray | None = None
        self._errors: deque[tuple[float, float]] = deque()
        self.channel = "CH1"
        self.verdict: Verdict | None = None
        self.body.addWidget(
            label(
                "Hold the tip of the probe to the test terminal of the scope and its ground clip to the ground "
                "terminal. Set the switch on the probe to <b>×10</b>. Then turn the trimmer until the edge is square."
            )
        )
        self.channels = Segmented([("CH1", "CH1"), ("CH2", "CH2")])
        self.channels.setToolTip("Socket that the probe is plugged into")
        self.channels.set_data("CH1")
        self.channels.picked.connect(self.use_channel)
        form = make_form()
        add_row(form, "Channel", self.channels)
        self.body.addLayout(form)
        self.trimmer = self._make_trimmer(form)
        # The reading and the instruction stay in sight when the rest has to be scrolled.
        content = QWidget()
        column = QVBoxLayout(content)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(12)
        column.addWidget(self._make_plot(), 1)
        column.addLayout(self._make_samples())
        self.body.addWidget(scrolled(content), 1)
        self.gauge = Gauge()
        self.body.addWidget(self.gauge)
        self.notice = Notice()
        self.body.addWidget(self.notice)
        self.add_close_button("Finish")
        self._form = form
        state.result.connect(self._show_result)
        state.device_changed.connect(self._device_changed)

    # -- construction ------------------------------------------------------------------

    def _make_trimmer(self, form: QFormLayout) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(-300, 300)
        slider.setPageStep(20)
        slider.setToolTip("The demo device has no real probe: turn the simulated trimmer here")
        slider.setValue(-140)
        slider.valueChanged.connect(self._turn_trimmer)
        add_row(form, "Simulated trimmer", slider)
        return slider

    def _make_plot(self) -> ThemedPlot:
        plot = self.plot = ThemedPlot("s", "V")
        plot.setAccessibleName("Mean of all edges")
        plot.setToolTip("Mean of all edges of the test signal. The dashed line is the target")
        plot.setMouseEnabled(False, False)
        plot.setMinimumHeight(140)
        self.curve = plot.curve("CH1", 2.0)
        self.target = pg.InfiniteLine(angle=0, movable=False)
        plot.item.addItem(self.target, ignoreBounds=True)
        self._restyle(theme.current())
        theme.notifier.changed.connect(self._restyle)
        return plot

    def _restyle(self, t: theme.Theme) -> None:
        self.target.setPen(pg.mkPen(t.ok, width=1.5, style=Qt.PenStyle.DashLine))
        self.curve.setPen(pg.mkPen(theme.trace_color(self.state.settings, self.channel, t), width=2.0))

    def _make_samples(self) -> QHBoxLayout:
        self.samples = {
            "under": ShapeSample(-0.45, "Too low: under-compensated"),
            "good": ShapeSample(0.0, "Square: correct"),
            "over": ShapeSample(0.45, "Too high: over-compensated"),
        }
        row = QHBoxLayout()
        row.setSpacing(12)
        for sample in self.samples.values():
            row.addWidget(sample, 1)
        return row

    # -- the scope ---------------------------------------------------------------------

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if self._before is None:
            self._begin()

    def _begin(self) -> None:
        instrument = self.state.instrument
        demo = bool(instrument.device_info and instrument.device_info.is_demo)
        self._form.setRowVisible(self.trimmer, demo)
        if instrument.device is None:
            self._show_verdict(
                Verdict(
                    "none",
                    "warn",
                    "No oscilloscope is connected.",
                    "Connect one, then open this window again.",
                )
            )
            self.channels.setEnabled(False)
            return
        self._before = self.state.settings.copy()
        self._was_running = instrument.running
        if demo:
            self._demo_signals = {c: instrument.device.signal(c) for c in ("CH1", "CH2")}
        if not instrument.device.capabilities.cal_output:
            self._show_verdict(
                Verdict(
                    "none", "warn", "This device has no test signal.", "Use a generator with 1 kHz and 2 V."
                )
            )
        self.use_channel(self.channel)
        instrument.run()

    def use_channel(self, channel: str) -> None:
        """Set the scope up for the test signal on ``channel``."""
        self.channel = channel
        self.channels.set_data(channel)
        self._mean = None
        self._errors.clear()
        self._restyle(theme.current())
        demo = bool(self._demo_signals)
        if demo:
            self._turn_trimmer(self.trimmer.value())
        prefix = channel.lower()
        # The demo device already delivers what the scope would show through a x10 probe.
        probe, volts = (1.0, 0.5) if demo else (10.0, 0.05)
        changes = {
            f"{prefix}.enabled": True, f"{prefix}.probe": probe, f"{prefix}.volts_per_div": volts,
            f"{prefix}.position_div": -2.0, f"{prefix}.coupling": "DC", f"{prefix}.invert": False,
            f"{prefix}.unit": "V", f"{prefix}.unit_per_volt": 1.0, f"{prefix}.unit_offset": 0.0,
            f"{prefix}.filter.kind": "none", f"{prefix}.hw_range": 0,
            "timebase.seconds_per_div": 2e-4, "timebase.sample_rate": 0.0, "timebase.record_length": 0,
            "timebase.roll": "off", "timebase.zoom_enabled": False,
            "acquisition.mode": AcqMode.SAMPLE, "acquisition.segments": 1,
            "trigger.type": "edge", "trigger.mode": "auto", "trigger.source": channel,
            "trigger.slope": "rising", "trigger.level": TEST_AMPLITUDE / 2, "trigger.coupling": "DC",
            "trigger.position": 0.1, "trigger.delay_s": 0.0, "trigger.holdoff_s": 0.0,
            "device.cal_frequency_hz": TEST_FREQUENCY,
        }  # fmt: skip
        self.state.set_many(changes)

    def _turn_trimmer(self, value: int) -> None:
        device = self.state.instrument.device
        if self._demo_signals and device is not None:
            device.set_signal(self.channel, "probe_comp", frequency=TEST_FREQUENCY, compensation=value / 10)

    def _device_changed(self, info: object) -> None:
        if info is None and self._before is not None:
            self._show_verdict(
                Verdict("none", "warn", "The scope was disconnected.", "Plug it in again to go on.")
            )

    def hideEvent(self, event: QHideEvent) -> None:
        super().hideEvent(event)
        if not event.spontaneous():
            self._restore()

    def _restore(self) -> None:
        before, self._before = self._before, None
        if before is None:
            return
        instrument = self.state.instrument
        signals, self._demo_signals = self._demo_signals, {}
        if instrument.device is not None:
            _connect_signals(instrument.device, signals)
        if not self._was_running:
            instrument.stop()
        instrument.apply_settings(before)

    # -- results -----------------------------------------------------------------------

    def _show_result(self, result: AnalysisResult) -> None:
        if self._before is None or not self.isVisible():
            return
        trace = result.frame.get(self.channel)
        response = step_response(trace) if trace is not None else None
        if response is None:
            self._mean = None
            self._errors.clear()
            self.curve.setData([], [])
            self.gauge.set_value(math.nan)
            self._show_verdict(judge(None, trace))
            return
        if self._mean is None or len(self._mean) != len(response.step):
            self._mean = response.step
        else:
            fresh = np.where(np.isfinite(response.step), response.step, self._mean)
            self._mean = self._mean + _SMOOTHING * (fresh - self._mean)
        smooth = StepResponse(
            response.time, self._mean, response.low, response.high, response.half_period, response.edges
        )
        self._draw(smooth)
        self.gauge.set_value(smooth.error)
        self._show_verdict(judge(smooth, trace, self._trend(abs(smooth.error))))

    def _trend(self, size: float) -> float:
        """Change of the error over the last second."""
        now = time.monotonic()
        self._errors.append((now, size))
        while self._errors and now - self._errors[0][0] > 1.0:
            self._errors.popleft()
        return size - self._errors[0][1]

    def _draw(self, response: StepResponse) -> None:
        # Some flat line before the edge makes the corner recognisable.
        lead = response.half_period * 0.12
        t = np.concatenate(([-lead, 0.0], response.time))
        y = response.low + response.amplitude * np.concatenate(([0.0, 0.0], response.step))
        self.curve.setData(t, y, connect="finite")
        self.target.setValue(response.high)
        self.plot.setXRange(-lead, response.half_period, padding=0)
        margin = 0.35 * response.amplitude
        self.plot.setYRange(response.low - 0.1 * response.amplitude, response.high + margin, padding=0)

    def _show_verdict(self, verdict: Verdict) -> None:
        self.verdict = verdict
        if (self.notice.title.text(), self.notice.text.text()) != (verdict.title, verdict.hint):
            self.notice.show_message(verdict.kind, verdict.title, verdict.hint)
        for key, sample in self.samples.items():
            sample.set_active(key == verdict.key)
