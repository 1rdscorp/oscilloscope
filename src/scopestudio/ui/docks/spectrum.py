# SPDX-License-Identifier: GPL-3.0-or-later
"""Spectrum analyser: curves, peak and harmonic markers, distortion figures.

The instrument computes the spectra.  This panel asks for them while it is visible and only draws; the
reduction to screen resolution runs on a thread because a record may hold millions of bins.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import ClassVar

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QResizeEvent, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QSizePolicy,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from scopestudio.core.units import format_compact, format_si
from scopestudio.dsp import spectrum as S
from scopestudio.instrument import AnalysisResult
from scopestudio.io import exporters
from scopestudio.ui import theme
from scopestudio.ui.docks.base import Panel, in_front
from scopestudio.ui.docks.common import (
    AdaptiveSplitter,
    CornerText,
    FigureTable,
    Hint,
    LatestJob,
    Throttle,
    ToolRow,
    VerticalScroll,
    available_traces,
    bare_tabs,
    follow,
    is_low,
    missing_trace,
    trace_icon,
    trace_label,
)
from scopestudio.ui.files import (
    ask_save_path,
    save_in_background,
)
from scopestudio.ui.plots import ThemedPlot
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    CountField,
    NumberField,
    Section,
    SiSpinBox,
    dim_label,
    set_role,
    tool_button,
)

AVERAGES = (
    ("off", "Off"),
    ("rms", "RMS average"),
    ("exponential", "Exponential"),
    ("peak_hold", "Peak hold"),
)
FFT_SIZES = ((0, "Whole record"), *((1 << n, f"{1 << n:,}".replace(",", " ")) for n in range(8, 23)))
DB_STEPS = (1.0, 2.0, 5.0, 10.0, 15.0, 20.0)
UNIT_NAMES = {
    "dBV": "dBV (1 V rms)", "dBu": "dBu (0.775 V rms)", "dBm": "dBm (1 mW)", "dBc": "dBc (strongest line)",
    "Vrms": "V rms", "Vpk": "V peak", "dBV/rtHz": "dBV/√Hz (noise density)", "V/rtHz": "V/√Hz (noise density)",
}  # fmt: skip


def format_level(value: float, unit: str) -> str:
    """Level with 0.1 dB or 4 digits of resolution."""
    if not math.isfinite(value):
        return "---"
    return f"{value:.1f} {unit}" if unit.startswith("dB") else format_si(value, unit)


class TraceChecks(QWidget):
    """One toggle button per available trace, for views that show several at once."""

    changed = Signal(list)

    def __init__(self, state: AppState, tooltip: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self._tooltip = tooltip
        self._checked: list[str] = []
        self._buttons: dict[str, QToolButton] = {}
        self._signature: list | None = None
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        state.watch("", self.refresh)
        follow(state.references_changed, self, self.refresh)
        follow(theme.notifier.changed, self, self.refresh)

    def refresh(self) -> None:
        keys = list(dict.fromkeys(("CH1", "CH2", *available_traces(self._state), *self._checked)))
        colours = [theme.trace_color(self._state.settings, key).name() for key in keys]
        signature = [(key, trace_label(self._state, key)) for key in keys] + colours
        if signature != self._signature:
            self._signature = signature
            self._rebuild(keys)

    def _rebuild(self, keys: list[str]) -> None:
        for button in self._buttons.values():
            button.hide()
            button.deleteLater()
        self._buttons = {}
        for key in keys:
            button = tool_button(trace_label(self._state, key), f"{self._tooltip}: {key}", checkable=True)
            button.setIcon(trace_icon(self._state, key))
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setChecked(key in self._checked)
            button.clicked.connect(self._clicked)
            self.layout().addWidget(button)
            self._buttons[key] = button
        self.updateGeometry()

    def _clicked(self) -> None:
        self._checked = [key for key, button in self._buttons.items() if button.isChecked()]
        self.changed.emit(list(self._checked))

    def button(self, key: str) -> QToolButton:
        return self._buttons[key]

    def checked(self) -> list[str]:
        return list(self._checked)

    def set_checked(self, keys: Sequence[str]) -> None:
        self._checked = list(keys)
        self.refresh()
        for key, button in self._buttons.items():
            button.setChecked(key in self._checked)


# --------------------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------------------


def _away_from_neighbour(x: float, others: Sequence[float], close: float) -> float:
    """Horizontal anchor of a label: beside its mark if the next mark is so near that they would overlap."""
    near = min((other for other in others if other != x), key=lambda other: abs(other - x), default=math.inf)
    if abs(near - x) >= close:
        return 0.5
    return 1.0 if near > x else 0.0


class SpectrumPlot(ThemedPlot):
    """Level over frequency.

    The wheel zooms the frequency at the pointer and dragging pans.  Over the level axis the wheel moves
    the reference level, with Ctrl it changes the scale.  A click puts a marker on the nearest line; the
    readout then shows the distance to it.
    """

    span_changed = Signal(float, float)  # Hz, chosen with the mouse
    view_changed = Signal()  # the visible range moved, curves have to be reduced again
    level_stepped = Signal(int, bool)  # wheel steps over the level axis, Ctrl

    SNAP_PIXELS = 6

    def __init__(self, parent: QWidget | None = None) -> None:
        self._texts: list[pg.TextItem] = []
        super().__init__("Hz", "dBV", parent)
        self.setMinimumSize(200, 60)
        self.setAccessibleName("Spectrum")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.log_x = False
        self.nyquist = 0.0
        self._lowest = 1.0  # left end of a logarithmic axis
        self._shown: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._items: dict[str, pg.PlotDataItem] = {}
        self._focus = ""
        self._unit = "dBV"
        self._marker: tuple[float, float] | None = None
        self._pointer: QPointF | None = None
        self.box: pg.ViewBox = self.item.getViewBox()
        self.box.setMouseEnabled(x=True, y=False)
        self.box.setDefaultPadding(0.0)
        self.box.sigRangeChangedManually.connect(self._moved_by_user)
        self.box.sigXRangeChanged.connect(lambda *_: self.view_changed.emit())
        self._lines = pg.PlotCurveItem(connect="pairs")
        self._lines.setZValue(-5)
        self._peaks = pg.ScatterPlotItem(symbol="t", size=9, pxMode=True)
        self._cross = pg.ScatterPlotItem(symbol="+", size=15, pxMode=True)
        self.caption = pg.TextItem(anchor=(0, 0))
        self.caption.hide()
        for entry in (self._lines, self._peaks, self._cross, self.caption):
            self.item.addItem(entry, ignoreBounds=True)
        self.readout = CornerText(self)
        self.scene().sigMouseMoved.connect(self._hover)
        self.scene().sigMouseClicked.connect(self._clicked)
        self.restyle(theme.current())

    def restyle(self, t: theme.Theme) -> None:
        super().restyle(t)
        if not hasattr(self, "_cross"):
            return  # called by the base class before our items exist
        self._lines.setPen(pg.mkPen(t.axis, style=Qt.PenStyle.DotLine))
        self._cross.setPen(pg.mkPen(t.cursor, width=1.5))
        self._peaks.setPen(pg.mkPen(t.screen_text))
        self._peaks.setBrush(pg.mkBrush(t.screen_text))
        for text in self._texts:
            text.setColor(QColor(t.screen_text))
        self.caption.fill = pg.mkBrush(QColor(t.screen))
        self.caption.setColor(QColor(t.screen_text))

    # -- ranges ------------------------------------------------------------------------

    def to_axis(self, frequency: np.ndarray | float) -> np.ndarray | float:
        """Position on the x axis; its logarithm in log mode."""
        return np.log10(np.maximum(frequency, 1e-6)) if self.log_x else frequency

    def visible_span(self) -> tuple[float, float]:
        """Shown frequency range in Hz."""
        low, high = self.box.viewRange()[0]
        return (10.0**low, 10.0**high) if self.log_x else (low, high)

    def set_log(self, log_x: bool) -> None:
        if log_x != self.log_x:
            self.log_x = log_x
            self.x_axis.setLogMode(x=log_x, y=False)
            self._shown.clear()

    def set_span(self, start: float, stop: float, nyquist: float, lowest: float) -> None:
        """Show ``start`` ... ``stop`` (0 = Nyquist).  ``lowest`` is where a logarithmic axis begins."""
        self.nyquist, self._lowest = nyquist, lowest
        stop = stop if stop > 0 else nyquist
        if not stop > 0:
            return
        start = max(start, lowest) if self.log_x else start
        if start >= stop:
            start = stop / 10 if self.log_x else 0.0
        low, high = float(self.to_axis(start)), float(self.to_axis(stop))
        limits = float(self.to_axis(lowest)) if self.log_x else 0.0, max(high, float(self.to_axis(nyquist)))
        before = self.box.viewRange()[0]
        self.box.blockSignals(True)  # new limits may move the view for a moment
        self.box.setLimits(xMin=limits[0], xMax=limits[1], minXRange=(limits[1] - limits[0]) * 1e-5)
        self.box.setXRange(low, high, padding=0)
        self.box.blockSignals(False)
        if max(abs(before[0] - low), abs(before[1] - high)) > 1e-6 * (high - low):
            self.box.sigXRangeChanged.emit(self.box, (low, high))
            self.box.sigRangeChanged.emit(self.box, self.box.viewRange(), [True, False])

    def set_levels(self, bottom: float, top: float, per_div: float = 0.0) -> None:
        """Vertical range; ``per_div`` > 0 puts the grid on the divisions."""
        self.box.setYRange(bottom, top, padding=0)
        if per_div > 0:
            room = self.box.height() * per_div / (top - bottom)
            major = per_div * (1 if room > 1.5 * self.fontMetrics().height() else 2)
            self.y_axis.setTickSpacing(major=major, minor=per_div)
        else:
            self.y_axis.setTickSpacing()
        self._place_caption()

    def _moved_by_user(self, *_: object) -> None:
        self.span_changed.emit(*self.visible_span())

    # -- content -----------------------------------------------------------------------

    def set_unit(self, unit: str) -> None:
        self._unit = unit
        self.y_axis.set_unit(unit if unit.startswith("dB") else unit.split()[0])

    def set_curve(self, key: str, color: QColor, f: np.ndarray, level: np.ndarray) -> None:
        if key not in self._items:
            self._items[key] = item = self.curve(key, width=1.0)
            item.setDownsampling(auto=False)
            item.setClipToView(False)
        self._items[key].setPen(pg.mkPen(color, width=1))
        self._items[key].setData(self.to_axis(f), level)
        self._shown[key] = (f, level)

    def keep_curves(self, keys: Sequence[str]) -> None:
        """Blank all curves except ``keys``."""
        for key in set(self._items) - set(keys):
            self._items[key].setData(np.empty(0), np.empty(0))
            self._shown.pop(key, None)

    def set_focus_curve(self, key: str) -> None:
        """Curve that markers and the readout follow."""
        if key != self._focus:
            self._focus, self._marker = key, None
            self._cross.setData([], [])

    def set_annotations(self, peaks: Sequence[S.SpectralPeak], harmonics: Sequence[S.Harmonic]) -> None:
        """Numbered triangles on the peaks and dotted lines with "H2", "H3" ... at the harmonics."""
        bottom, top = height = self.box.viewRange()[1]
        lift = 0.035 * (top - bottom)
        x = [float(self.to_axis(p.frequency)) for p in peaks]
        self._peaks.setData(x, [p.level + lift for p in peaks])
        pixel = self.box.viewPixelSize()[0]
        close = self.fontMetrics().horizontalAdvance("00") * pixel
        labels = [
            (at, p.level + 1.4 * lift, str(i + 1), (_away_from_neighbour(at, x, close), 1.0))
            for i, (at, p) in enumerate(zip(x, peaks, strict=True))
        ]
        lines = [float(self.to_axis(h.frequency)) for h in harmonics]
        self._lines.setData(np.repeat(lines, 2), np.tile(height, len(lines)))
        # The names stand where the curve is not: below the noise, or above it on a linear scale.
        place = (bottom, 1.0) if self._unit.startswith("dB") else (top, 0.0)
        room = 1.6 * self.fontMetrics().horizontalAdvance("H10") * pixel
        free = -math.inf
        for at, h in sorted(zip(lines, harmonics, strict=True), key=lambda pair: pair[0]):
            if at >= free:
                labels.append((at, place[0], f"H{h.order}" + ("*" if h.aliased else ""), (0.5, place[1])))
                free = at + room
        self._write(labels)

    def _write(self, labels: list[tuple[float, float, str, tuple[float, float]]]) -> None:
        """Show texts given as (x, y, words, anchor), reusing the items of earlier calls."""
        while len(self._texts) < len(labels):
            text = pg.TextItem(color=theme.current().screen_text)
            self.item.addItem(text, ignoreBounds=True)
            self._texts.append(text)
        low, high = self.box.viewRange()[0]
        edge = high - 0.03 * (high - low)
        for text in self._texts[len(labels) :]:
            text.setVisible(False)
        for text, (x, y, words, anchor) in zip(self._texts, labels, strict=False):
            text.setVisible(low <= x <= high)
            text.setAnchor((1.0, anchor[1]) if x > edge else anchor)  # never cut off at the right border
            text.setText(words)
            text.setPos(x, y)

    # -- pointer -----------------------------------------------------------------------

    def _value_near(self, scene: QPointF) -> tuple[float, float] | None:
        """Strongest point of the focused curve within a few pixels of the pointer."""
        curve = self._shown.get(self._focus)
        if curve is None or not len(curve[0]) or not self.box.sceneBoundingRect().contains(scene):
            return None
        f, level = curve
        x = self.box.mapSceneToView(scene).x()
        reach = self.SNAP_PIXELS * self.box.viewPixelSize()[0]
        at = self.to_axis(f)
        i0, i1 = np.searchsorted(at, [x - reach, x + reach])
        if i1 > i0:
            i0 += int(np.argmax(level[i0:i1]))
        return float(f[min(i0, len(f) - 1)]), float(level[min(i0, len(f) - 1)])

    def _hover(self, scene: QPointF) -> None:
        self._pointer = scene
        self.refresh_readout()

    def refresh_readout(self) -> None:
        """Show the value under the pointer, or that of the marker."""
        near = self._value_near(self._pointer) if self._pointer is not None else None
        self._crosshair.setVisible(near is not None)
        if near is not None:
            self._crosshair.setValue(float(self.to_axis(near[0])))
        point = near or self._marker
        if point is None:
            self.readout.show_text("")
            return
        text = f"{format_si(point[0], 'Hz', 5)}   {format_level(point[1], self._unit)}"
        if near is not None and self._marker is not None:
            text += f"\nΔ {format_si(near[0] - self._marker[0], 'Hz', 5)}   {self._difference(near[1])}"
        self.readout.show_text(text)

    def _difference(self, level: float) -> str:
        assert self._marker is not None
        if self._unit.startswith("dB"):
            return f"{level - self._marker[1]:+.1f} dB"
        return format_si(level - self._marker[1], self._unit)

    def _place_caption(self) -> None:
        (left, _), (_, top) = self.box.viewRange()
        self.caption.setPos(left, top)

    def _clicked(self, event: object) -> None:
        if event.button() != Qt.MouseButton.LeftButton or event.double():
            self.set_marker(None)
        else:
            self.set_marker(self._value_near(event.scenePos()))

    def set_marker(self, point: tuple[float, float] | None) -> None:
        self._marker = point
        self._cross.setData(
            [] if point is None else [float(self.to_axis(point[0]))], [] if point is None else [point[1]]
        )
        self.refresh_readout()

    def leaveEvent(self, event: QEvent) -> None:
        super().leaveEvent(event)
        self._pointer = None
        self.refresh_readout()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape and self._marker is not None:
            self.set_marker(None)
        elif event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Plus, Qt.Key.Key_Minus):
            self._move_with_keys(event.key())
        else:
            super().keyPressEvent(event)

    def _move_with_keys(self, key: int) -> None:
        low, high = self.box.viewRange()[0]
        width = high - low
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            step = 0.1 * width * (1 if key == Qt.Key.Key_Right else -1)
            low, high = low + step, high + step
        else:
            change = 0.1 * width * (1 if key == Qt.Key.Key_Plus else -1)
            low, high = low + change, high - change
        self.box.setXRange(low, high, padding=0)
        self._moved_by_user()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.position().x() < self.box.sceneBoundingRect().left():
            steps = round(event.angleDelta().y() / 120)
            if steps:
                self.level_stepped.emit(steps, bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier))
            event.accept()
        else:
            super().wheelEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        super().mouseDoubleClickEvent(event)
        self.span_changed.emit(0.0, self.nyquist)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if hasattr(self, "_cross"):
            self.view_changed.emit()


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------


QUALITY_HELP = {
    "Fundamental": "Strongest line and its RMS value",
    "THD": "Total harmonic distortion: harmonics 2 to 10 relative to the fundamental",
    "THD+N": "Everything except the fundamental and DC, relative to the fundamental",
    "SNR": "Fundamental relative to the noise without harmonics",
    "SINAD": "Fundamental relative to noise and distortion",
    "SFDR": "Distance from the fundamental to the strongest other line",
    "ENOB": "Effective number of bits at this signal level.\nAn ideal 8-bit converter reaches 8.0 only at full scale.",
    "Noise": "RMS noise from DC to half the sample rate, and its density",
}


def quality_rows(q: S.SpectralQuality, unit: str) -> list[tuple[str, str, str]]:
    def db(value: float) -> str:
        return f"{value:.1f} dB" if math.isfinite(value) else "---"

    def percent(value: float) -> str:
        return f"{value:.3g} %" if math.isfinite(value) else "---"

    rows = [
        ("Fundamental", format_si(q.fundamental_hz, "Hz", 5), format_si(q.fundamental_rms, unit)),
        ("THD", db(q.thd_db), percent(q.thd_percent)),
        ("THD+N", db(q.thd_n_db), percent(q.thd_n_percent)),
        ("SNR", db(q.snr_db), ""),
        ("SINAD", db(q.sinad_db), ""),
        ("SFDR", db(q.sfdr_db), f"at {format_si(q.spur_hz, 'Hz')}" if math.isfinite(q.spur_hz) else ""),
        ("ENOB", f"{q.enob:.2f} bit" if math.isfinite(q.enob) else "---", ""),
        ("Noise", format_si(q.noise_rms, unit), format_si(q.noise_density, f"{unit}/√Hz")),
    ]
    for h in q.harmonics[1:]:
        name = f"H{h.order}" + ("*" if h.aliased else "")
        rows.append((name, f"{h.level_dbc:.1f} dBc", percent(h.percent)))
    return rows


# --------------------------------------------------------------------------------------
# Panel
# --------------------------------------------------------------------------------------


@dataclass
class _View:
    """What a background job prepared for drawing."""

    curves: dict[str, tuple[np.ndarray, np.ndarray]]
    peaks: list[S.SpectralPeak] = field(default_factory=list)
    top: float = math.nan
    floor: float = math.nan
    aliasing: bool = False


def _prepare(
    spectra: dict[str, S.Spectrum],
    focus: str,
    width: int,
    span: tuple[float, float],
    log_x: bool,
    peak_count: int,
    threshold: float,
) -> _View:
    curves = {
        key: S.display_curve(s, width, f_start=span[0], f_stop=span[1], log_x=log_x)
        for key, s in spectra.items()
    }
    view = _View(curves)
    # Without DC the first bin holds the floor value; it says nothing about the noise.
    levels = [level[level > S.FLOOR_DB + 1] for _, level in curves.values()]
    levels = [level for level in levels if len(level)]
    if levels:
        view.top = max(float(np.max(level)) for level in levels)
        view.floor = min(float(np.percentile(level, 10)) for level in levels)
    chosen = spectra.get(focus)
    if chosen is not None:
        view.peaks = S.find_peaks(chosen, peak_count, threshold, f_min=span[0], f_max=span[1])
        view.aliasing = near_nyquist(chosen)
    return view


def near_nyquist(spectrum: S.Spectrum) -> bool:
    """Strong components close to half the sample rate usually mean that more of them are folded back."""
    rms = spectrum.rms
    if len(rms) < 200:
        return False
    edge = float(rms[int(0.95 * len(rms)) :].max())
    noise = float(np.median(rms))
    return edge > 0.1 * float(rms.max()) and edge > 20 * noise


class SpectrumPanel(Panel):
    TABLE_MS: ClassVar[int] = 150
    COMMIT_MS: ClassVar[int] = 200  # a zoom becomes a setting when the wheel rests this long

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self._job = LatestJob(state, self)
        self._result: AnalysisResult | None = None  # the one on display; stays during a hold
        self._view: _View | None = None
        self._linear_top = 0.0
        self.plot = SpectrumPlot()
        self.hint = Hint(self.plot)
        self._build_toolbar()
        self.info = dim_label()
        self.warning = dim_label(wrap=True)
        set_role(self.warning, "warn")
        self.tabs = self._build_tabs()
        self._build_layout()
        self._commit = QTimer(self)
        self._commit.setSingleShot(True)
        self._commit.setInterval(self.COMMIT_MS)
        self._commit.timeout.connect(self._commit_span)
        self._wanted_span = (0.0, 0.0)
        self.plot.span_changed.connect(self._span_dragged)
        self.plot.view_changed.connect(self._submit)
        self.plot.level_stepped.connect(self._level_wheel)
        self._tables = Throttle(self, self.TABLE_MS, self._fill_tables)
        state.watch("spectrum", self._settings_changed)
        follow(theme.notifier.changed, self, self._submit)

    # -- construction ------------------------------------------------------------------

    def _build_toolbar(self) -> None:
        state = self.state
        self.toolbar = ToolRow()
        self.sources = TraceChecks(state, "Show the spectrum of")
        self.sources.changed.connect(lambda keys: state.set("spectrum.sources", keys))
        state.watch("spectrum.sources", lambda: self.sources.set_checked(state.settings.spectrum.sources))
        self.toolbar.add(self.sources)

        average = ComboBox(AVERAGES)
        average.setToolTip("Combine successive spectra: averages lower the scatter of the noise")
        self.average = self.toolbar.add(state.bind(average, "spectrum.average"), "Average")

        self.hold = tool_button("Hold", "Freeze this display while the scope runs on", checkable=True)
        self.hold.toggled.connect(self._hold_toggled)
        self.toolbar.add(self.hold)
        self.clear_button = tool_button("Clear", "Start averages and peak hold again", self.clear_averages)
        self.toolbar.add(self.clear_button)
        self.toolbar.add(
            tool_button("Auto scale", "Fit reference level and dB/div to the spectrum", self.auto_scale)
        )
        self.toolbar.add(
            tool_button(
                "Full span", "Show 0 Hz to half the sample rate (double-click the plot)", self.full_span
            )
        )
        self.harmonics = tool_button(
            "Harmonics", "Mark harmonics 2 to 10 of the strongest line", checkable=True
        )
        self.harmonics.toggled.connect(lambda _: self._annotate())
        self.toolbar.add(self.harmonics)
        self.toolbar.add(tool_button("Export…", "Save the spectra as CSV", self.export))

    def _build_tabs(self) -> QTabWidget:
        tabs = bare_tabs()
        self.peak_table = FigureTable(("#", "Frequency", "Level", "Relative"), "Peaks", ("0", "000.00 kHz", "000.0 mV rms", "-00.0 dB"))  # fmt: skip
        self.peak_table.setToolTip("The strongest lines in the shown span. Select one to mark it.")
        self.peak_table.itemSelectionChanged.connect(self._peak_selected)
        self.quality_table = FigureTable(("Figure", "Value", ""), "Quality", ("Fundamental", "000.00 kHz", "00.00 mV/√Hz"))  # fmt: skip
        self.quality_reason = dim_label(wrap=True)
        self.quality_reason.setContentsMargins(6, 4, 6, 2)
        quality = QWidget()
        column = QVBoxLayout(quality)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.quality_reason)
        column.addWidget(self.quality_table, 1)
        tabs.addTab(self.peak_table, "Peaks")
        tabs.addTab(quality, "Quality")
        tabs.addTab(VerticalScroll(self._build_settings()), "Settings")
        tabs.setTabToolTip(0, "Frequency and level of the strongest lines")
        tabs.setTabToolTip(1, "Distortion, noise and effective bits")
        tabs.setTabToolTip(2, "Units, FFT size, span, scale and peak search")
        self.focus = ComboBox()
        self.focus.setToolTip("Curve for the tables, markers and the pointer readout")
        self.focus.setAccessibleName("Curve for the tables")
        self.focus.picked.connect(lambda _: self._submit())
        tabs.setCornerWidget(self.focus)
        self.focus.hide()
        return tabs

    def _build_settings(self) -> QWidget:
        state = self.state
        section = Section("Spectrum")
        section.header.hide()

        def number(label: str, path: str, box: SiSpinBox, tooltip: str) -> SiSpinBox:
            box.setToolTip(tooltip)
            return section.add(label, state.bind(box, path))

        def choice(label: str, path: str, items: Sequence[tuple], tooltip: str) -> ComboBox:
            box = ComboBox(items)
            box.setToolTip(tooltip)
            return section.add(label, state.bind(box, path))

        def check(label: str, path: str, tooltip: str) -> QCheckBox:
            box = QCheckBox(label)
            box.setToolTip(tooltip)
            return section.add_wide(state.bind(box, path))

        self.window_box = choice(
            "Window", "spectrum.window", [(key, info.label) for key, info in S.WINDOWS.items()],
            "Window function: how the record is weighted before the transform",
        )  # fmt: skip
        for index, info in enumerate(S.WINDOWS.values()):
            self.window_box.setItemData(index, info.hint, Qt.ItemDataRole.ToolTipRole)
        self.average_count = CountField(2, 1024)
        self.average_count.setToolTip("Number of spectra in the average, 2 to 1024")
        section.add("Averages", state.bind(self.average_count, "spectrum.average_count"))
        self.units = choice(
            "Units", "spectrum.units", [(u, UNIT_NAMES[u]) for u in S.UNITS], "Unit of the level axis"
        )
        self.load = number("Load", "spectrum.dbm_ohms", SiSpinBox("Ω", 1.0, 1e6), "Load for dBm, 1 Ω to 1 MΩ")
        self.fft_size = choice(
            "FFT size", "spectrum.fft_size", FFT_SIZES,
            "Samples per transform. Smaller than the record: the average of overlapping parts.\n"
            "Larger: interpolated, not better resolved.",
        )  # fmt: skip
        self.start = section.add("Start", NumberField("Hz", 0.0, 24e6))
        self.stop = section.add("Stop", NumberField("Hz", 0.0, 24e6))
        self.center = section.add("Centre", NumberField("Hz", 0.0, 24e6))
        self.span = section.add("Span", NumberField("Hz", 1.0, 24e6))
        for box, tooltip in (
            (self.start, "Lowest frequency shown, from 0 Hz"),
            (self.stop, "Highest frequency shown, up to half the sample rate"),
            (self.center, "Middle of the shown range"),
            (self.span, "Width of the shown range"),
        ):
            box.setToolTip(tooltip)
        self.start.valueChanged.connect(lambda _: self._set_edges(self.start.value(), self.stop.value()))
        self.stop.valueChanged.connect(lambda _: self._set_edges(self.start.value(), self.stop.value()))
        self.center.valueChanged.connect(lambda _: self._set_center())
        self.span.valueChanged.connect(lambda _: self._set_center())
        self.log_axis = check(
            "Logarithmic frequency axis", "spectrum.log_frequency", "Equal distances per decade"
        )
        self.reference = number(
            "Ref. level", "spectrum.ref_level_db", SiSpinBox("dB", -300.0, 300.0, step=5.0),
            "Level of the top line (wheel over the level axis)",
        )  # fmt: skip
        self.scale = number(
            "Scale", "spectrum.db_per_div", SiSpinBox("dB/div", 0.1, 50.0, sequence=DB_STEPS),
            "Level per division, 0.1 to 50 dB (Ctrl+wheel over the level axis)",
        )  # fmt: skip
        self.peak_count = CountField(0, 50)
        self.peak_count.setToolTip("Number of lines in the peak table, 0 to 50")
        section.add("Peaks", state.bind(self.peak_count, "spectrum.peak_count"))
        self.threshold = number(
            "Threshold", "spectrum.peak_threshold_db", SiSpinBox("dB", -300.0, 300.0, step=5.0),
            "Weaker lines are not listed; in dBV if the display unit is linear",
        )  # fmt: skip
        self.remove_dc = check("Remove DC", "spectrum.remove_dc", "Subtract the mean before the transform")
        self.settings_section = section
        return section

    def _build_layout(self) -> None:
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)
        column.addWidget(self.plot, 1)
        column.addWidget(self.info)
        column.addWidget(self.warning)
        self.warning.hide()
        self.info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.splitter = AdaptiveSplitter((left, 5), (self.tabs, 3))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.splitter, 1)

    # -- switching the analysis on and off ---------------------------------------------

    def activated(self) -> None:
        self.state.set("spectrum.enabled", True)

    def deactivated(self) -> None:
        # Nobody else shows the spectrum, but a running average must not be lost.
        if self.state.settings.spectrum.average == "off":
            self.state.set("spectrum.enabled", False)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        low = is_low(self)
        self.info.setHidden(low)
        self.plot.caption.setVisible(low)  # the resolution has to be visible in any case

    # -- actions -----------------------------------------------------------------------

    def clear_averages(self) -> None:
        self.state.instrument.reset_spectrum_averages()
        if not self.state.instrument.running:
            self.state.instrument.reprocess()

    def full_span(self) -> None:
        self.state.set_many({"spectrum.start_hz": 0.0, "spectrum.stop_hz": 0.0})

    def auto_scale(self) -> None:
        """Strongest line below the top, noise floor at the bottom."""
        view = self._view
        if view is None or not math.isfinite(view.top):
            self.state.message.emit("There is no spectrum to scale yet.", 4000)
            return
        if not self.state.settings.spectrum.units.startswith("dB"):
            self._linear_top = 0.0
            self._draw_levels()
            return
        floor = view.floor if math.isfinite(view.floor) else view.top - 80
        # Room for the triangle and number above the strongest line and for "H2" below the noise.
        line = (view.top - floor) * min(0.2, self.fontMetrics().height() / max(self.plot.box.height(), 1.0))
        reference = 5.0 * math.ceil((view.top + max(3.0, 2.2 * line)) / 5)
        height = reference - floor + 1.8 * line
        scale = next((step for step in DB_STEPS if 10 * step >= height), DB_STEPS[-1])
        self.state.set_many({"spectrum.ref_level_db": reference, "spectrum.db_per_div": scale})

    def export(self) -> None:
        if self._result is None or not self._result.spectra:
            self.state.message.emit("There is no spectrum to export yet.", 5000)
            return
        path = ask_save_path(self.state, self, "Export spectrum", "Spectrum.csv", "CSV text (*.csv)")
        if path is not None:
            save_in_background(
                self.state, partial(exporters.export_spectrum, path, dict(self._result.spectra))
            )

    def _hold_toggled(self, hold: bool) -> None:
        self.hold.setText("Held" if hold else "Hold")
        if not hold and self.state.latest is not None:
            self.show_result(self.state.latest)

    # -- span and scale ----------------------------------------------------------------

    def _span_dragged(self, start: float, stop: float) -> None:
        self._wanted_span = (start, stop)
        self._commit.start()

    def _commit_span(self) -> None:
        self._set_edges(*self._wanted_span)

    def _set_edges(self, start: float, stop: float) -> None:
        """Store a range; its natural ends are stored as 0, so that they follow the sample rate."""
        nyquist = self.plot.nyquist
        start, stop = sorted((max(0.0, start), max(0.0, stop)))
        lowest = self._lowest_shown() if self.plot.log_x else 0.0
        if start <= 1.001 * lowest:
            start = 0.0
        if nyquist and stop >= 0.999 * nyquist:
            stop = 0.0
        self.state.set_many({"spectrum.start_hz": start, "spectrum.stop_hz": stop})
        self._apply_span()

    def _set_center(self) -> None:
        half = self.span.value() / 2
        center = max(self.center.value(), 0.0)
        self._set_edges(max(0.0, center - half), center + half)

    def _level_wheel(self, steps: int, scale: bool) -> None:
        if not self.state.settings.spectrum.units.startswith("dB"):
            return
        if scale:
            self.scale.stepBy(-steps)
        else:
            s = self.state.settings.spectrum
            self.state.set("spectrum.ref_level_db", s.ref_level_db + steps * s.db_per_div / 2)

    def _lowest_shown(self) -> float:
        """Left end of a logarithmic axis: the first bin, at most four decades below the end."""
        spectrum = self._focused_spectrum()
        df = spectrum.df if spectrum is not None else 1.0
        return max(df, self.plot.nyquist * 1e-4)

    def _apply_span(self) -> None:
        s = self.state.settings.spectrum
        nyquist = self.plot.nyquist
        self.plot.set_span(s.start_hz, s.stop_hz, nyquist, self._lowest_shown())
        stop = s.stop_hz or nyquist
        self.start.setValue(s.start_hz)
        self.stop.setValue(stop)
        self.center.setValue((s.start_hz + stop) / 2)
        self.span.setValue(max(stop - s.start_hz, 0.0))

    def _settings_changed(self) -> None:
        if in_front(self):
            self.activated()  # a preset or a demo scenario may have switched the analysis off
        s = self.state.settings.spectrum
        in_db = s.units.startswith("dB")
        section = self.settings_section
        section.set_row_visible(self.load, s.units == "dBm")
        section.set_row_visible(self.reference, in_db)
        section.set_row_visible(self.scale, in_db)
        self.average_count.setEnabled(s.average in ("rms", "exponential"))
        self.clear_button.setEnabled(s.average != "off")
        self.plot.set_log(s.log_frequency)
        self._linear_top = 0.0
        if self.hold.isChecked() and self._result is not None:
            # No new result will come for the held spectra, so they change over to the new unit here.
            held = {k: replace(v, units=s.units, ohms=s.dbm_ohms) for k, v in self._result.spectra.items()}
            self._result = replace(self._result, spectra=held)
        self._apply_span()
        self._draw_levels()
        self._submit()
        self._explain()

    # -- drawing -----------------------------------------------------------------------

    def _focused_spectrum(self) -> S.Spectrum | None:
        if self._result is None:
            return None
        spectra = self._result.spectra
        return spectra.get(self.focus.currentData()) or next(iter(spectra.values()), None)

    def show_result(self, result: AnalysisResult) -> None:
        if self.hold.isChecked() and self._result is not None and self._result.spectra:
            return
        if self.state.settings.spectrum.enabled and not result.settings.spectrum.enabled:
            return  # from before the panel came to the front; the next one has a spectrum
        self._result = result
        keys = list(result.spectra)
        if [self.focus.itemData(i) for i in range(self.focus.count())] != keys:
            self.focus.set_items([(key, key) for key in keys])
        self.focus.setVisible(len(keys) > 1)
        nyquist = max((s.nyquist for s in result.spectra.values()), default=0.0)
        if nyquist and nyquist != self.plot.nyquist:
            self.plot.nyquist = nyquist
            self._apply_span()
        self._explain()
        self._submit()

    def _explain(self) -> None:
        """Say why there is no curve and what to do."""
        result, s = self._result, self.state.settings.spectrum
        if result is not None and result.spectra:
            self.hint.show_text("")
            return
        if not s.sources:
            text = "Choose a trace above."
        elif problem := missing_trace(self.state, s.sources[0]):
            text = problem
        elif result is not None and "spectrum" in result.errors:
            text = result.errors["spectrum"]
        elif result is not None and s.enabled and s.sources[0] in result.frame.traces:
            text = "The record is too short for a spectrum. Choose a longer record or a slower timebase."
        else:
            text = "No data yet. Press Run."
        self.hint.show_text(text)
        self.plot.keep_curves(())
        self.plot.set_annotations((), ())
        self.info.clear()
        self.plot.caption.setText("")
        self.peak_table.fill(())
        self.quality_table.fill(())

    def _submit(self) -> None:
        """Reduce the spectra to the pixels of the plot on a thread."""
        result = self._result
        if result is None or not result.spectra or not self.seen:
            return
        s = self.state.settings.spectrum
        focus = self.focus.currentData() or next(iter(result.spectra))
        width = max(100, int(self.plot.box.width()))
        spectra = dict(result.spectra)
        span = self.plot.visible_span()
        work = partial(
            _prepare, spectra, focus, width, span, s.log_frequency, s.peak_count, s.peak_threshold_db
        )
        self._job.submit(work, partial(self._draw, result, focus, s.log_frequency))

    def _draw(self, result: AnalysisResult, focus: str, log_x: bool, view: _View) -> None:
        if log_x != self.plot.log_x or self._result is None or not self._result.spectra:
            return
        self._view = view
        for key, (f, level) in view.curves.items():
            self.plot.set_curve(key, theme.trace_color(self.state.settings, key), f, level)
        self.plot.keep_curves(list(view.curves))
        self.plot.set_focus_curve(focus)
        self.plot.set_unit(result.spectra[focus].label)
        self._draw_levels()
        self._annotate()
        self.plot.refresh_readout()
        self._tables()

    def _draw_levels(self) -> None:
        s = self.state.settings.spectrum
        if s.units.startswith("dB"):
            self.plot.set_levels(s.ref_level_db - 10 * s.db_per_div, s.ref_level_db, s.db_per_div)
            return
        peak = self._view.top if self._view is not None and math.isfinite(self._view.top) else 1.0
        if not 0.35 * self._linear_top < peak <= 0.95 * self._linear_top:  # follow, but do not breathe
            self._linear_top = 1.35 * peak if peak > 0 else 1.0
        self.plot.set_levels(0.0, self._linear_top)

    def _annotate(self) -> None:
        if self._view is None or self._result is None:
            return
        quality = self._result.quality.get(self.focus.currentData() or "")
        harmonics = quality.harmonics if quality is not None and self.harmonics.isChecked() else ()
        self.plot.set_annotations(self._view.peaks, harmonics)

    def _fill_tables(self) -> None:
        spectrum, view = self._focused_spectrum(), self._view
        if spectrum is None or view is None or self._result is None:
            return
        reference = view.peaks[0].rms if view.peaks else math.nan
        self.peak_table.fill(
            [
                (
                    str(i + 1),
                    format_si(p.frequency, "Hz", 5),
                    format_level(p.level, spectrum.label),
                    f"{round(20 * math.log10(p.rms / reference), 1) + 0.0:.1f} dB" if p.rms > 0 else "---",
                )
                for i, p in enumerate(view.peaks)
            ]
        )
        self._fill_quality(self._result.quality.get(spectrum.name), spectrum)
        self._describe(spectrum, view)

    def _fill_quality(self, quality: S.SpectralQuality | None, spectrum: S.Spectrum) -> None:
        if quality is None:
            return
        rows = quality_rows(quality, spectrum.unit)
        self.quality_table.fill(rows)
        self.quality_table.set_help(
            [QUALITY_HELP.get(row[0], "Harmonic; * = folded back at half the sample rate") for row in rows]
        )
        self.quality_reason.setText(quality.reason)
        self.quality_reason.setVisible(bool(quality.reason))

    def _describe(self, s: S.Spectrum, view: _View) -> None:
        """Resolution and length of the transform, and whatever makes the picture doubtful."""
        parts = [
            f"RBW {format_si(s.enbw_hz, 'Hz', 3)} ({s.info.label})",
            f"bin {format_si(s.df, 'Hz', 3)}",
            f"{s.n_data:,} samples at {format_compact(s.sample_rate, 'S/s')}".replace(",", " "),
        ]
        if s.segments > 1:
            parts.append(f"{s.segments} parts averaged")
        if s.averages > 1:
            parts.append(f"{s.averages} spectra")
        self.info.setText("  ·  ".join(parts))
        self.plot.caption.setText(f"RBW {format_si(s.enbw_hz, 'Hz', 3)}")
        self.info.setToolTip(
            f"{self.info.text()}\nRBW is the noise bandwidth: lines closer than about "
            f"{format_si(2 * s.info.main_lobe_half_bins * s.padding * s.df, 'Hz', 2)} run together."
        )
        trace = self._result.frame.traces.get(s.name) if self._result is not None else None
        warnings = []
        if trace is not None and (trace.clipped_low or trace.clipped_high):
            warnings.append(f"{s.name} is clipped: harmonics and distortion are those of the clipped signal.")
        if view.aliasing:
            warnings.append(
                "Strong lines near half the sample rate: some may be aliases. Lines that move when you change "
                "the sample rate are not real."
            )
        self.warning.setText(" ".join(warnings))
        self.warning.setVisible(bool(warnings))

    def _peak_selected(self) -> None:
        rows = self.peak_table.selectionModel().selectedRows()
        if rows and self._view is not None and rows[0].row() < len(self._view.peaks):
            peak = self._view.peaks[rows[0].row()]
            self.plot.set_marker((peak.frequency, peak.level))
