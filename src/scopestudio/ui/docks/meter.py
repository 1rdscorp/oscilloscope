# SPDX-License-Identifier: GPL-3.0-or-later
"""Multimeter view, reciprocal frequency counter and totaliser.

All three work on the raw sample stream and not on the triggered records, so their readings do not
depend on the timebase and no event between two acquisitions is missed.  The stream arrives on the
thread that reads the USB device, which must not be held up: the tap only copies one channel into a
bounded queue, a worker thread does the arithmetic, and the panel polls the latest reading.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import numpy as np
from PySide6.QtCore import QEvent, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFontMetrics, QFontMetricsF, QPainter, QPaintEvent, QResizeEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from scopestudio.acquisition.planner import AcquisitionPlan
from scopestudio.acquisition.processing import ChannelScale
from scopestudio.core import types as T
from scopestudio.core.units import format_si, parse_si
from scopestudio.dsp.counter import FrequencyCounter
from scopestudio.instrument import Instrument
from scopestudio.ui import theme
from scopestudio.ui.docks.base import Panel
from scopestudio.ui.docks.common import (
    ToolRow,
    follow,
    is_low,
)
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    CountField,
    NumberField,
    Section,
    Segmented,
    dim_label,
    menu_button,
    set_role,
    tool_button,
)

log = logging.getLogger(__name__)
_NAN = math.nan

# --------------------------------------------------------------------------------------
# Measuring on the stream
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MeterConfig:
    """What the worker measures.  Replaced as a whole, so that it never sees a half-made change."""

    channel: str = "CH1"
    integration_s: float = 0.5
    gate_s: float = 1.0
    slope: str = "rising"
    level: float | None = None  # threshold in channel units, None = automatic


@dataclass(frozen=True)
class MeterReading:
    """Newest results in channel units; NaN = not measurable."""

    channel: str = ""
    unit: str = "V"
    scale: tuple = ()  # settings that turn volts into this unit; readings compare only if it is the same
    dc: float = _NAN
    ac: float = _NAN
    rms: float = _NAN
    low: float = _NAN
    high: float = _NAN
    clipped: bool = False
    step: float = _NAN  # channel units per ADC count
    window: tuple[float, float] = (_NAN, _NAN)  # what the ADC can measure at present
    voltage_count: int = 0  # number of voltage readings so far, to notice a new one
    frequency: float = _NAN  # by the scope's own crystal
    digits: int = 0
    duty: float = _NAN
    cycles: int = 0
    signal: bool = False  # the counter sees something to count
    total: int = 0
    gaps: int = 0  # interruptions since the total was reset
    sampled: bool = True  # the channel is part of the stream
    too_fast: bool = False  # for the sample rate
    burst: bool = False  # the stream consists of separate blocks


@dataclass
class _Block:
    channel: str
    samples: np.ndarray
    discontinuity: bool
    plan: AcquisitionPlan


class StreamMeter:
    """Voltmeter, counter and totaliser on the raw stream of an :class:`Instrument`."""

    QUEUE_BYTES = 48 << 20

    def __init__(self, instrument: Instrument) -> None:
        self._instrument = instrument
        self._wake = threading.Condition()
        self._queue: deque[_Block] = deque()
        self._queued = 0
        self._lost = False  # blocks had to be dropped, the next one does not follow the last one
        self._thread: threading.Thread | None = None
        self._remove_tap: Callable[[], None] | None = None
        self._config = MeterConfig()
        self._reset_total = False
        self.reading = MeterReading()  # replaced as a whole by the worker
        self._forget_stream()

    def _forget_stream(self) -> None:
        self._counter: FrequencyCounter | None = None
        self._key: tuple | None = None
        self._total_before = 0  # events counted by earlier counters
        self._gaps_before = 0
        self._counts = np.zeros(256, dtype=np.int64)

    # -- control, any thread -----------------------------------------------------------

    @property
    def config(self) -> MeterConfig:
        return self._config

    def configure(self, **changes: object) -> None:
        with self._wake:
            old, self._config = self._config, replace(self._config, **changes)
            if old.channel != self._config.channel or old.slope != self._config.slope:
                self._reset_total = True

    def reset_total(self) -> None:
        with self._wake:
            self._reset_total = True
            self.reading = replace(self.reading, total=0, gaps=0)

    @property
    def active(self) -> bool:
        return self._remove_tap is not None

    def start(self) -> None:
        """Listen to the stream until :meth:`stop`."""
        if self.active:
            return
        self._lost = True
        stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(stop,), name="meter", daemon=True)
        self._thread.start()
        remove = self._instrument.engine.add_stream_tap(self._tap)

        def end() -> None:
            remove()
            with self._wake:
                stop.set()
                self._wake.notify_all()

        self._remove_tap = end

    def stop(self) -> None:
        if self._remove_tap is None:
            return
        self._remove_tap()
        self._remove_tap = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    # -- device thread -----------------------------------------------------------------

    def _tap(self, samples: np.ndarray, discontinuity: bool, plan: AcquisitionPlan) -> None:
        channel = self._config.channel
        if channel in plan.channels:
            column = samples[:, plan.channels.index(channel)].copy()
        else:
            column = np.empty(0, np.uint8)
        with self._wake:
            if self._queued + column.nbytes > self.QUEUE_BYTES:
                self._lost = True
                return
            self._queue.append(_Block(channel, column, discontinuity or self._lost, plan))
            self._lost = False
            self._queued += column.nbytes
            self._wake.notify()

    # -- worker thread -----------------------------------------------------------------

    def _run(self, stop: threading.Event) -> None:
        while True:
            with self._wake:
                while not self._queue and not stop.is_set():
                    self._wake.wait()
                if stop.is_set():
                    self._queue.clear()
                    self._queued = 0
                    return
                block = self._queue.popleft()
                self._queued -= block.samples.nbytes
            try:
                self._process(block)
            except Exception:
                log.exception("a block of samples could not be measured")

    def _process(self, block: _Block) -> None:
        with self._wake:
            config, reset, self._reset_total = self._config, self._reset_total, False
        plan, channel = block.plan, config.channel
        if block.channel != channel:
            return  # from before the user chose another one
        if channel not in plan.channels:
            self.reading = MeterReading(channel=channel, sampled=False)
            return
        settings = self._instrument.settings.channel(channel)
        gain, offset = self._units(plan, channel, settings)
        code = None if config.level is None or not gain else (config.level - offset) / gain
        key = (channel, plan.sample_rate, plan.range_of(channel), gain < 0, config.gate_s, config.slope, code)
        if key != self._key:
            self._new_counter(key, plan, config, gain, code)
        if reset:
            self._total_before = self._gaps_before = 0
            self._counter.reset_total()
            self._counter.gaps = 0
        self._counter.feed(block.samples, discontinuity=block.discontinuity)
        self._counts += np.bincount(block.samples, minlength=256)
        self._publish(plan, config, settings, gain, offset)

    def _units(self, plan: AcquisitionPlan, channel: str, settings: T.ChannelSettings) -> tuple[float, float]:
        """(units per ADC code, value of code 0): the input itself, without coupling and filters."""
        scale = ChannelScale.of(
            self._instrument.engine.calibration, channel, plan.range_of(channel), plan.sample_rate
        )
        gain = scale.volts_per_count * settings.scale
        offset = (settings.user_offset_v - scale.zero * scale.volts_per_count) * settings.scale
        return gain, offset + settings.unit_offset

    def _new_counter(
        self, key: tuple, plan: AcquisitionPlan, config: MeterConfig, gain: float, code: float | None
    ) -> None:
        if self._counter is not None:
            self._total_before += self._counter.total
            self._gaps_before += self._counter.gaps
        slope = config.slope
        if gain < 0 and slope != "either":  # an inverted channel falls where the code rises
            slope = "falling" if slope == "rising" else "rising"
        self._counter = FrequencyCounter(
            plan.sample_rate, config.gate_s, level=code, hysteresis=None if code is None else 3.0, slope=slope
        )
        self._key = key
        self._counts[:] = 0

    def _publish(
        self,
        plan: AcquisitionPlan,
        config: MeterConfig,
        settings: T.ChannelSettings,
        gain: float,
        offset: float,
    ) -> None:
        """Put the counter's state into the reading, and new voltages when their time is over."""
        counter, old = self._counter, self.reading
        found = counter.reading or counter.partial  # long gates show what they have so far
        scale = (settings.unit, settings.scale, settings.unit_offset, settings.user_offset_v)
        changes: dict[str, object] = {
            "channel": config.channel,
            "unit": settings.unit,
            "scale": scale,
            "step": abs(gain),
            "window": tuple(sorted((offset + gain, offset + 254 * gain))),
            "sampled": True,
            "too_fast": counter.too_fast,
            "burst": plan.block > 0,
            "total": self._total_before + counter.total,
            "gaps": self._gaps_before + counter.gaps,
            "frequency": found.frequency if found else _NAN,
            "digits": found.digits if found else 0,
            "cycles": found.cycles if found else 0,
            "signal": math.isfinite(counter.level),
            "duty": _NAN if not found else 1 - found.duty if gain < 0 else found.duty,
        }
        n = int(self._counts.sum())
        if n >= config.integration_s * plan.sample_rate:
            changes |= voltages(self._counts, gain, offset)
            changes["voltage_count"] = old.voltage_count + 1
            self._counts[:] = 0
        elif (old.channel, old.scale) != (config.channel, scale):
            changes |= dict.fromkeys(("dc", "ac", "rms", "low", "high"), _NAN)
        with self._wake:
            if not self._reset_total:
                self.reading = replace(old, **changes)


def voltages(counts: np.ndarray, gain: float, offset: float) -> dict[str, object]:
    """DC, AC, RMS and extremes from a histogram of ADC codes; exact and independent of the length."""
    codes = np.arange(256.0)
    n = counts.sum()
    mean = float(counts @ codes) / n
    deviation = math.sqrt(max(0.0, float(counts @ (codes - mean) ** 2) / n))
    used = np.flatnonzero(counts)
    dc, ac = offset + gain * mean, abs(gain) * deviation
    ends = sorted((offset + gain * float(used[0]), offset + gain * float(used[-1])))
    return {
        "dc": dc,
        "ac": ac,
        "rms": math.hypot(dc, ac),
        "low": ends[0],
        "high": ends[1],
        "clipped": bool(counts[0] or counts[255]),
    }


# --------------------------------------------------------------------------------------
# Widgets
# --------------------------------------------------------------------------------------


class Digits(QWidget):
    """One line of figures, as large as fits.  The size depends on a sample text, so it does not jump."""

    def __init__(self, sample: str, name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._sample = sample
        self._text = "---"
        self._color = ""
        self._quiet = False
        self.setAccessibleName(name)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(round(1.6 * self.fontMetrics().height()))
        follow(theme.notifier.changed, self, self._refit)
        self._refit()

    def text(self) -> str:
        return self._text

    def set_text(self, text: str, color: str = "", *, quiet: bool = False) -> None:
        """``quiet`` draws a held value that is no longer measured in the secondary colour."""
        if (text, color, quiet) != (self._text, self._color, self._quiet):
            self._text, self._color, self._quiet = text, color, quiet
            self.setAccessibleDescription(text)
            self.update()

    def sizeHint(self) -> QSize:
        return QSize(260, self.fontMetrics().height() * 4)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._refit()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._refit()

    def _refit(self) -> None:
        font = theme.mono_font(100.0, bold=True)
        size = QFontMetricsF(font).boundingRect(self._sample)
        fit = min(self.width() / max(size.width(), 1.0), 0.95 * self.height() / max(size.height(), 1.0))
        self._font = theme.mono_font(min(72.0, max(6.0, 97.0 * fit)), bold=True)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        t = theme.current()
        with QPainter(self) as painter:
            painter.setFont(self._font)
            painter.setPen(QColor(t.dim if self._quiet else self._color or t.text))
            right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            painter.drawText(self.rect(), right, self._text)


class InputBar(QWidget):
    """Where the signal lies inside the range of the converter."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._reading = MeterReading()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Use of the input range")

    def show_reading(self, reading: MeterReading) -> None:
        self._reading = reading
        low, high = reading.window
        if math.isfinite(low):
            self.setToolTip(
                f"Input range {format_si(low, reading.unit, 3)} to {format_si(high, reading.unit, 3)}.\n"
                "The bar goes from the lowest to the highest value, the line marks DC."
            )
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(200, 10)

    def paintEvent(self, event: QPaintEvent) -> None:
        with QPainter(self) as painter:
            self._paint(painter)

    def _paint(self, painter: QPainter) -> None:
        t, reading = theme.current(), self._reading
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(self.rect()).adjusted(0.5, 2.5, -0.5, -2.5)
        painter.setPen(QColor(t.border))
        painter.setBrush(QColor(t.raised))
        painter.drawRoundedRect(area, 2, 2)
        low, high = reading.window
        if not (math.isfinite(reading.low) and high > low):
            return

        def x(value: float) -> float:
            return area.left() + area.width() * min(max((value - low) / (high - low), 0.0), 1.0)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.error if reading.clipped else t.accent))
        left, right = x(reading.low), x(reading.high)
        painter.drawRect(QRectF(left, area.top() + 1, max(2.0, right - left), area.height() - 2))
        painter.setBrush(QColor(t.text))
        painter.drawRect(QRectF(x(reading.dc) - 1, area.top() - 2, 2, area.height() + 4))


class Tiles(QWidget):
    """Row of buttons that show a caption with a value and choose what the large figures show."""

    def __init__(self, items: dict[str, tuple[str, str]], chosen: Callable[[str], None]) -> None:
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(1)
        self._group = QButtonGroup(self)
        self.buttons: dict[str, QToolButton] = {}
        for key, (caption, tooltip) in items.items():
            button = tool_button(caption, tooltip, partial(chosen, key), checkable=True)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._group.addButton(button)
            row.addWidget(button)
            self.buttons[key] = button
            self.set_value(key, caption, "---")
        self._restyle()
        follow(theme.notifier.changed, self, self._restyle)

    def _restyle(self) -> None:
        for button in self.buttons.values():
            button.setMinimumWidth(button.fontMetrics().horizontalAdvance("-000.0 mV") + 15)

    def set_value(self, key: str, caption: str, value: str) -> None:
        text = f"{caption}\n{value}"
        if self.buttons[key].text() != text:
            self.buttons[key].setText(text)


class Card(QFrame):
    """Framed group on the background of the instrument screen."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("card")
        self.column = QVBoxLayout(self)
        self.column.setContentsMargins(6, 8, 6, 8)
        self.column.setSpacing(6)
        theme.notifier.changed.connect(self._restyle)
        self._restyle(theme.current())

    def _restyle(self, t: theme.Theme) -> None:
        self.setStyleSheet(
            f"#card {{ background: {t.screen}; border: 1px solid {t.border}; border-radius: 6px; }}"
        )


def format_grouped(value: float, unit: str, digits: int) -> str:
    """Many digits in groups of three: ``1.000 002 35 kHz``."""
    text = format_si(value, unit, digits)
    number, _, suffix = text.partition(" ")
    whole, point, decimals = number.partition(".")
    groups = " ".join(decimals[i : i + 3] for i in range(0, len(decimals), 3))
    return f"{whole}{point}{groups} {suffix}".strip()


# --------------------------------------------------------------------------------------
# Panel
# --------------------------------------------------------------------------------------

VOLT_MODES = {
    "dc": ("DC", "Mean value"),
    "ac": ("AC", "RMS value without DC"),
    "rms": ("AC+DC", "RMS value including DC"),
    "vpp": ("p-p", "Highest minus lowest value, noise included"),
}
COUNT_MODES = {
    "frequency": ("Freq.", "Whole periods per time (reciprocal counter)"),
    "period": ("Period", "Duration of one period"),
    "duty": ("Duty", "High time in percent of the period"),
    "rpm": ("rpm", "Revolutions per minute, see the options for the pulses per revolution"),
}


class MeterPanel(Panel):
    POLL_MS = 100

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self.meter = StreamMeter(state.instrument)
        self._volt_mode = self._load("volt_mode", "dc")
        self._count_mode = self._load("count_mode", "frequency")
        self._null: float | None = None
        self._extremes: dict[str, tuple[float, float]] = {}
        self._scale: tuple = ()  # of the readings that both of them come from
        self._seen = -1
        self._ppm = 0.0
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 8, 6, 8)
        layout.setSpacing(6)
        layout.addWidget(self._build_voltmeter(), 1)
        layout.addWidget(self._build_counter(), 1)
        self.volt_tiles.buttons[self._volt_mode if self._volt_mode in VOLT_MODES else "dc"].click()
        self.count_tiles.buttons[self._count_mode if self._count_mode in COUNT_MODES else "frequency"].click()
        self._timer = QTimer(self)
        self._timer.setInterval(self.POLL_MS)
        self._timer.timeout.connect(self.refresh)
        follow(state.device_changed, self, self._load_correction)
        self._load_correction()
        self.destroyed.connect(self.meter.stop)

    def _load(self, name: str, default: Any) -> Any:
        return self.state.preference(f"meter/{name}", default)

    def _save(self, name: str, value: object) -> None:
        self.state.preferences.setValue(f"meter/{name}", value)

    # -- construction ------------------------------------------------------------------

    def _build_voltmeter(self) -> QWidget:
        card = Card()
        self.source = Segmented([(key, key) for key in T.CHANNELS])
        for key in T.CHANNELS:
            self.source.button(key).setToolTip(f"Measure {key}. The coupling setting has no influence.")
        channel = self._load("channel", "CH1")
        self.source.set_data(channel)
        self.source.picked.connect(self._choose_channel)
        self.integration = ComboBox([(0.2, "Fast"), (0.5, "Normal"), (2.0, "Slow")])
        self.integration.setToolTip(
            "Averaging of a voltage reading: 0.2 s (fast), 0.5 s (normal) or 2 s (slow)"
        )
        self.integration.setAccessibleName("Speed")
        self.integration.set_data(self._load("integration", 0.5))
        self.integration.picked.connect(
            lambda s: (self._save("integration", s), self.meter.configure(integration_s=s))
        )
        self.null_button = tool_button("Null", "Show the difference to the present value", checkable=True)
        self.null_button.toggled.connect(self._toggle_null)
        row = ToolRow(self.source)
        row.add(self.integration)
        row.add(self.null_button)
        row.add(tool_button("Reset", "Start the lowest and highest reading again", self.reset_extremes))
        self.volts = Digits("-000.00 mV", "Voltage")
        self.bar = InputBar()
        self.extremes = dim_label()
        self.volt_tiles = Tiles(VOLT_MODES, self._choose_volts)
        self.volt_note = dim_label(wrap=True)
        card.column.addWidget(row)
        card.column.addWidget(self.volts, 1)
        card.column.addWidget(self.extremes, 0, Qt.AlignmentFlag.AlignRight)
        card.column.addWidget(self.bar)
        card.column.addWidget(self.volt_tiles)
        card.column.addWidget(self.volt_note)
        self.meter.configure(channel=channel, integration_s=self.integration.currentData())
        return card

    def _build_counter(self) -> QWidget:
        card = Card()
        self.gate = ComboBox([(0.1, "0.1 s"), (1.0, "1 s"), (10.0, "10 s")])
        self.gate.setToolTip("Gate time: longer gates give more digits")
        self.gate.set_data(self._load("gate", 1.0))
        self.gate.picked.connect(lambda s: (self._save("gate", s), self.meter.configure(gate_s=s)))
        self.slope = ComboBox(
            [("rising", "Rising edges"), ("falling", "Falling edges"), ("either", "Both edges")]
        )
        self.slope.setToolTip("What the totaliser counts")
        self.slope.setAccessibleName("Counted edges")
        self.slope.set_data(self._load("slope", "rising"))
        self.slope.picked.connect(lambda s: (self._save("slope", s), self.meter.configure(slope=s)))
        row = ToolRow()
        row.add(self.gate, "Gate")
        row.add(self.slope)
        row.add(
            menu_button(
                "Options", "Threshold, crystal correction, pulses per revolution", self._build_options()
            )
        )
        self.count = Digits("000.000 000 0 kHz", "Counter")
        self.total = QLabel("0")
        self.total.setAccessibleName("Number of events")
        self.total.setToolTip("Events since the last reset, counted without gaps between acquisitions")
        self.total_note = dim_label()
        total_row = QHBoxLayout()
        total_row.setSpacing(8)
        total_row.addWidget(dim_label("Total"))
        total_row.addWidget(self.total)
        total_row.addWidget(self.total_note, 1)
        total_row.addWidget(tool_button("Reset total", "Start counting from zero", self.meter.reset_total))
        self.count_tiles = Tiles(COUNT_MODES, self._choose_count)
        self.count_note = dim_label(wrap=True)
        card.column.addWidget(row)
        card.column.addWidget(self.count, 1)
        card.column.addLayout(total_row)
        card.column.addWidget(self.count_tiles)
        card.column.addWidget(self.count_note)
        follow(theme.notifier.changed, self, self._style_total)
        self._style_total()
        self.meter.configure(gate_s=self.gate.currentData(), slope=self.slope.currentData())
        return card

    def _style_total(self) -> None:
        font = theme.mono_font(1.4 * self.font().pointSizeF(), bold=True)
        self.total.setFont(font)
        self.total.setMinimumWidth(QFontMetrics(font).horizontalAdvance("000 000 000"))

    def _build_options(self) -> QMenu:
        section = Section("Options")
        section.header.hide()
        self.auto_level = QCheckBox("Automatic threshold")
        self.auto_level.setToolTip(
            "Middle of the signal. Choose a fixed threshold if every event has to be counted."
        )
        self.auto_level.setChecked(self._load("auto_level", True))
        self.auto_level.toggled.connect(self._level_changed)
        section.add_wide(self.auto_level)
        self.level = NumberField("V", -10_000.0, 10_000.0)
        self.level.setToolTip("Threshold for the counter in units of the channel")
        self.level.setValue(self._load("level", 1.5))
        self.level.valueChanged.connect(self._level_changed)
        section.add("Threshold", self.level)
        self.ppm = NumberField("ppm", -1000.0, 1000.0, step=0.1)
        self.ppm.setToolTip("Error of the crystal in this scope, -1000 to 1000 ppm; stored per serial number")
        self.ppm.valueChanged.connect(self._ppm_changed)
        section.add("Crystal", self.ppm)
        section.add_wide(
            tool_button(
                "Calibrate…", "Work out the crystal error from a signal of known frequency", self.calibrate
            )
        )
        self.pulses = CountField(1, 10_000)
        self.pulses.setValue(self._load("pulses", 1))
        self.pulses.setToolTip("Pulses per revolution for the speed, 1 to 10 000")
        self.pulses.valueChanged.connect(partial(self._save, "pulses"))
        section.add("Pulses/rev.", self.pulses)
        self.keep_counting = QCheckBox("Count while this panel is hidden")
        self.keep_counting.setToolTip("Otherwise the total stands still while another tab is in front")
        self.keep_counting.setChecked(self._load("keep_counting", False))
        self.keep_counting.toggled.connect(partial(self._save, "keep_counting"))
        section.add_wide(self.keep_counting)
        self._level_changed()
        menu = QMenu()
        action = QWidgetAction(menu)
        action.setDefaultWidget(section)
        menu.addAction(action)
        return menu

    # -- listening only while visible --------------------------------------------------

    def activated(self) -> None:
        self.meter.start()
        self._timer.start()
        self.refresh()

    def deactivated(self) -> None:
        self._timer.stop()
        if not self.keep_counting.isChecked():
            self.meter.stop()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        low = is_low(self)
        self.extremes.setHidden(low)
        self.bar.setHidden(low)
        self.refresh()

    # -- choices -----------------------------------------------------------------------

    def _choose_channel(self, key: str) -> None:
        self._save("channel", key)
        self.meter.configure(channel=key)
        self.null_button.setChecked(False)
        self.reset_extremes()

    def _choose_volts(self, mode: str) -> None:
        self._volt_mode = mode
        self._save("volt_mode", mode)
        self.null_button.setChecked(False)
        self.refresh()

    def _choose_count(self, mode: str) -> None:
        self._count_mode = mode
        self._save("count_mode", mode)
        self.refresh()

    def _level_changed(self, *_: object) -> None:
        automatic = self.auto_level.isChecked()
        self.level.setEnabled(not automatic)
        self._save("auto_level", automatic)
        self._save("level", self.level.value())
        self.meter.configure(level=None if automatic else self.level.value())

    def _toggle_null(self, on: bool) -> None:
        value = self._voltage(self._volt_mode)
        self._null = value if on and math.isfinite(value) else None
        if on and self._null is None:
            self.null_button.setChecked(False)
            self.state.message.emit("There is no reading to use as the reference yet.", 4000)
        self.refresh()

    def reset_extremes(self) -> None:
        self._extremes.clear()
        self.refresh()

    # -- crystal correction ------------------------------------------------------------

    def _ppm_key(self) -> str:
        info = self.state.instrument.device_info
        return f"ppm/{info.serial if info is not None and info.serial else 'default'}"

    def _load_correction(self) -> None:
        self._ppm = self._load(self._ppm_key(), 0.0)
        self.ppm.setValue(self._ppm)

    def _ppm_changed(self, ppm: float) -> None:
        self._ppm = ppm
        self._save(self._ppm_key(), ppm)
        self.refresh()

    def calibrate(self) -> None:
        """Ask for the true frequency of the connected signal and derive the crystal error."""
        measured = self.meter.reading.frequency
        if not measured > 0:
            self.state.message.emit("Connect a signal of known frequency first.", 5000)
            return
        text, ok = QInputDialog.getText(
            self, "Calibrate the counter", "True frequency of the connected signal, for example 10 MHz:"
        )
        if not ok:
            return
        try:
            self.calibrate_to(parse_si(text, "Hz"))
        except ValueError:
            self.state.message.emit(f"“{text}” is not a frequency. Type a number such as 10 MHz.", 6000)

    def calibrate_to(self, true_hz: float) -> None:
        ppm = (true_hz / self.meter.reading.frequency - 1) * 1e6
        if not abs(ppm) <= 1000:
            shown = format_si(self.meter.reading.frequency, "Hz", 6)
            self.state.message.emit(f"The counter reads {shown}; that cannot be the same signal.", 6000)
            return
        self.ppm.setValue(ppm)
        self._ppm_changed(ppm)

    # -- display -----------------------------------------------------------------------

    def _voltage(self, mode: str) -> float:
        reading = self.meter.reading
        return reading.high - reading.low if mode == "vpp" else getattr(reading, mode)

    def refresh(self) -> None:
        """Show the newest reading.  Cheap: nothing is repainted unless a text changed."""
        reading = self.meter.reading
        if reading.channel != self.meter.config.channel:
            reading = MeterReading(channel=self.meter.config.channel)
        if reading.scale and reading.scale != self._scale:
            self._scale_changed(reading.scale)
        self._show_voltages(reading)
        self._show_counter(reading)

    def _scale_changed(self, scale: tuple) -> None:
        """Another probe factor, unit or offset: earlier values cannot be compared with those from now on."""
        self._scale = scale
        self._extremes.clear()
        if self._null is not None:
            self.null_button.setChecked(False)
            self.state.message.emit(
                "The scale of the channel has changed. Press Null again to set a new reference.", 6000
            )

    def _show_voltages(self, reading: MeterReading) -> None:
        live = self.state.instrument.running and reading.sampled
        color = theme.trace_color(self.state.settings, reading.channel or "CH1").name()
        if reading.voltage_count != self._seen:
            self._seen = reading.voltage_count
            self._remember_extremes()
            self.bar.show_reading(reading)
        value = self._voltage(self._volt_mode) if reading.channel else _NAN
        shown = value - self._null if self._null is not None else value
        self.volts.set_text(format_si(shown, reading.unit, 4), color, quiet=not live)
        for mode, (caption, _) in VOLT_MODES.items():
            self.volt_tiles.set_value(mode, caption, format_si(self._voltage(mode), reading.unit, 4))
        low, high = self._extremes.get(self._volt_mode, (_NAN, _NAN))
        text = f"min {format_si(low, reading.unit)}   max {format_si(high, reading.unit)}"
        if self._null is not None:
            text = f"Δ to {format_si(self._null, reading.unit)}   {text}"
        self.extremes.setText(text)
        self.volts.setToolTip(text)
        self._explain(self.volt_note, *self._volt_state(reading, live))

    def _remember_extremes(self) -> None:
        for mode in VOLT_MODES:
            value = self._voltage(mode)
            if math.isfinite(value):
                low, high = self._extremes.get(mode, (value, value))
                self._extremes[mode] = (min(low, value), max(high, value))

    def _volt_state(self, reading: MeterReading, live: bool) -> tuple[str, str]:
        """(text, role) of the line below the voltmeter."""
        if not reading.sampled:
            return f"{reading.channel} is off. Switch it on to measure it.", "warn"
        if not math.isfinite(reading.dc):
            return "Waiting for the first reading." if live else "No reading yet. Press Run.", "dim"
        if reading.clipped:
            return "Clipped: the signal exceeds the input range. Choose more V/div or a ×10 probe.", "error"
        if not live:
            return "Stopped. The last reading is held.", "dim"
        return f"1 ADC step is {format_si(reading.step, reading.unit, 3)}", "dim"

    def _show_counter(self, reading: MeterReading) -> None:
        live = self.state.instrument.running and reading.sampled
        texts = self._count_texts(reading)
        color = theme.trace_color(self.state.settings, reading.channel or "CH1").name()
        self.count.set_text(texts[self._count_mode][1], color, quiet=not live)
        for mode, (short, _) in texts.items():
            self.count_tiles.set_value(mode, COUNT_MODES[mode][0], short)
        self.total.setText(f"{reading.total:,}".replace(",", " "))
        gaps = reading.gaps
        self.total_note.setText(f"{gaps} gap{'s' if gaps != 1 else ''}" if gaps else "")
        self.total_note.setToolTip(
            "The stream was interrupted, for example by a change of range or rate: events may be missing."
        )
        text, role = self._count_state(reading, live)
        self._explain(self.count_note, text, role)
        self.count_note.setHidden(role == "dim" and is_low(self))
        self.count.setToolTip(text)

    def _count_texts(self, reading: MeterReading) -> dict[str, tuple[str, str]]:
        """Mode -> (short text for the tile, full text for the large figures)."""
        frequency = reading.frequency * (1 + self._ppm * 1e-6)
        digits = min(max(reading.digits, 4), 10)
        period = 1 / frequency if frequency > 0 else _NAN
        speed = 60 * frequency / self.pulses.value()
        duty = f"{100 * reading.duty:.2f} %" if math.isfinite(reading.duty) else "---"
        rpm = "---"
        if math.isfinite(speed):
            rpm = f"{speed:,.0f}".replace(",", " ") if speed >= 10_000 else f"{speed:.5g}"
        return {
            "frequency": (format_si(frequency, "Hz"), format_grouped(frequency, "Hz", digits)),
            "period": (format_si(period, "s"), format_grouped(period, "s", digits)),
            "duty": (duty, duty),
            "rpm": (rpm, f"{rpm} rpm"),
        }

    def _count_state(self, reading: MeterReading, live: bool) -> tuple[str, str]:
        """(text, role) of the line below the counter."""
        if reading.burst:
            return "The counter needs a continuous stream. Choose a sample rate of at most 24 MS/s.", "warn"
        if not math.isfinite(reading.frequency):
            return self._why_no_frequency(reading, live), "dim"
        if not live:
            return "Stopped. The last reading is held.", "dim"
        resolution = f"{reading.digits} digits from {reading.cycles:,} periods".replace(",", " ")
        crystal = f"crystal corrected by {self._ppm:+.2f} ppm" if self._ppm else "crystal not calibrated"
        return f"{resolution}, {crystal}", "dim"

    @staticmethod
    def _why_no_frequency(reading: MeterReading, live: bool) -> str:
        if not live:
            return "No reading yet. Press Run."
        if reading.too_fast:
            return "Too fast for this sample rate. Choose a higher one."
        if reading.signal:
            return "Measuring. Slow signals need at least two periods."
        return "Waiting for a signal of at least 5 ADC steps."

    @staticmethod
    def _explain(label: QLabel, text: str, role: str) -> None:
        label.setText(text)
        set_role(label, role)
