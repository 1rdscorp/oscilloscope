# SPDX-License-Identifier: GPL-3.0-or-later
"""Spectrogram: how the spectrum changes from acquisition to acquisition, or inside one record.

Everything except the final blit runs on a thread.  The picture is an array of palette indices, so a new
palette costs nothing and Qt draws it as an 8-bit image.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize
from PySide6.QtGui import QColor, QImage, QPainter, QPaintEvent, QResizeEvent
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from scopestudio.core import types as T
from scopestudio.core.units import format_si
from scopestudio.dsp import spectrum as S
from scopestudio.dsp.persistence import PALETTES
from scopestudio.instrument import AnalysisResult
from scopestudio.ui import theme
from scopestudio.ui.docks.base import Panel
from scopestudio.ui.docks.common import (
    CornerText,
    Hint,
    LatestJob,
    ToolRow,
    TraceCombo,
    is_low,
    trace_problem,
)
from scopestudio.ui.plots import ThemedPlot
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    Segmented,
    SiSpinBox,
    dim_label,
    tool_button,
)

PALETTE_NAMES = {
    "viridis": "Viridis", "heat": "Heat", "spectral": "Spectral", "green": "Green", "amber": "Amber", "gray": "Grey",
}  # fmt: skip
MAX_ROWS = 512  # frequency rows of the picture; more than a dock ever has pixels
MAX_POINTS = 1 << 23  # transformed per picture, keeps the job below about 0.2 s
VIEW_ROWS = (20, 50, 100, 200, 300)  # the waterfall grows in these steps until it is full


def image_palette(name: str) -> np.ndarray:
    """RGBA table for indices 1 ... 255; index 0 stays transparent and means "no data"."""
    table = PALETTES[name].copy()
    table[1:, 3] = 255
    return table


def waterfall_fft_size(rate: float, f_max: float, bins: int) -> int:
    """Transform length that gives every column of the waterfall at least one line."""
    band = f_max if 0 < f_max < rate / 2 else rate / 2
    return 1 << math.ceil(math.log2(min(max(2.0 * bins * rate / (2 * band), 4096.0), 1 << 18)))


def record_fft_size(samples: int, rate: float, f_max: float) -> int:
    """Transform length with about as many cells in time as in frequency inside the shown band."""
    share = min(1.0, 2 * f_max / rate) if f_max > 0 else 1.0
    cells = 2 ** round(math.log2(max(16.0, min(4096.0, math.sqrt(4.0 * samples * share)))))
    return max(16, min(samples, round(cells / share)))


@dataclass
class _Picture:
    """What a background job hands to the GUI."""

    index: np.ndarray  # uint8 palette index
    levels: np.ndarray  # the same in dB, NaN = no data
    rect: QRectF
    top: float
    span: float
    unit: str
    note: str = ""


@dataclass
class _Request:
    trace: T.Trace
    record: bool  # inside one record instead of over acquisitions
    fft_size: int
    window: str
    f_max: float
    auto: bool
    top: float
    span: float
    columns: int
    seq: int  # number of the frame, so that none is added twice
    wall_time: float


class _Engine:
    """The history of the waterfall.  Only touched by the one background job at a time."""

    ROWS, BINS = 300, 800

    def __init__(self) -> None:
        self.waterfall = S.Waterfall(self.ROWS, self.BINS)
        self.source = ""
        self.clear_wanted = False
        self.times: deque[float] = deque(maxlen=self.ROWS)  # of the rows, newest first
        self._added = -1  # frame of the newest row

    def render(self, request: _Request) -> _Picture | None:
        return self._record(request) if request.record else self._history(request)

    def _history(self, request: _Request) -> _Picture | None:
        trace = request.trace
        if self.clear_wanted or trace.name != self.source:
            self.waterfall.clear()
            self.times.clear()
            self.source, self.clear_wanted = trace.name, False
        if request.seq != self._added or not len(self.waterfall):
            self._added = request.seq
            self.times.appendleft(request.wall_time)
            size = request.fft_size or waterfall_fft_size(trace.sample_rate, request.f_max, self.BINS)
            settings = T.SpectrumSettings(window=request.window, units="dBV", fft_size=size)
            self.waterfall.add(S.compute_spectrum(trace, settings), 0.0, request.f_max)
        if not len(self.waterfall):
            return None
        low, high = self.waterfall.frequency_range
        rows = next(n for n in VIEW_ROWS if n >= len(self.waterfall))
        rect = QRectF(low, 0.0, high - low, float(rows))
        return _colourise(self.waterfall.image[:rows], rect, request)

    def _record(self, request: _Request) -> _Picture | None:
        trace = request.trace
        size = request.fft_size or record_fft_size(len(trace.y), trace.sample_rate, request.f_max)
        columns = max(2, min(request.columns, MAX_POINTS // size))
        found = S.spectrogram(trace, size, window_key=request.window, max_columns=columns)
        if not found.rms.size:
            return None
        rows = len(found.freq)
        if request.f_max > 0:
            rows = max(2, min(rows, int(np.searchsorted(found.freq, request.f_max)) + 1))
        levels = found.db()[:rows]
        group = math.ceil(rows / MAX_ROWS)
        if group > 1:
            levels = np.maximum.reduceat(levels, np.arange(0, rows, group), axis=0)
        times = found.times
        step = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else trace.duration
        rect = QRectF(times[0] - step / 2, 0.0, step * len(times), rows * float(found.freq[1]))
        n = 2 * (len(found.freq) - 1)
        note = f"{len(times)} spectra of {n} samples, {format_si(n * trace.dt, 's', 3)} each"
        return _colourise(levels, rect, request, note)


def auto_range(levels: np.ndarray) -> tuple[float, float]:
    """(top, span) in steps of 5 dB, so that the colours do not flicker with the noise."""
    good = levels[np.isfinite(levels) & (levels > S.FLOOR_DB + 1)]
    if not good.size:
        return 0.0, 80.0
    low, high = np.percentile(good, (20, 99.99))
    top = 5.0 * math.ceil(high / 5)
    return top, float(np.clip(5.0 * math.ceil((top - low) / 5), 30.0, 140.0))


def _colourise(levels: np.ndarray, rect: QRectF, request: _Request, note: str = "") -> _Picture:
    top, span = auto_range(levels) if request.auto else (request.top, request.span)
    with np.errstate(invalid="ignore"):
        scaled = (levels - (top - span)) * (254.0 / span) + 1.0
    index = np.clip(np.nan_to_num(scaled, nan=0.0), 1.0, 255.0).astype(np.uint8)
    index[~np.isfinite(levels)] = 0
    return _Picture(index, levels, rect, top, span, f"dB{request.trace.unit}", note)


class ColorScale(QWidget):
    """Vertical colour bar with the levels it stands for."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._table = image_palette("viridis")
        self._top, self._span, self._unit = 0.0, 80.0, "dBV"
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self.setToolTip("Colours of the levels")
        self.setAccessibleName("Colour scale")

    def set_scale(self, table: np.ndarray, top: float, span: float, unit: str) -> None:
        if (top, span, unit) != (self._top, self._span, self._unit) or table is not self._table:
            self._table, self._top, self._span, self._unit = table, top, span, unit
            self.updateGeometry()
            self.update()

    def sizeHint(self) -> QSize:
        return QSize(24 + self.fontMetrics().horizontalAdvance(f"-000 {self._unit}"), 80)

    minimumSizeHint = sizeHint

    def paintEvent(self, event: QPaintEvent) -> None:
        with QPainter(self) as painter:
            self._paint(painter)

    def _paint(self, painter: QPainter) -> None:
        line = self.fontMetrics().height()
        area = self.rect().adjusted(6, line // 2 + 2, 0, -line // 2 - 2)
        column = np.ascontiguousarray(self._table[:0:-1])  # brightest at the top
        image = QImage(column.data, 1, len(column), 4, QImage.Format.Format_RGBA8888)
        painter.drawImage(QRectF(area.x(), area.y(), 12, area.height()), image, QRectF(0, 0, 1, len(column)))
        painter.setPen(QColor(theme.current().text))
        room = 1.6 * line * self._span / max(area.height(), 1)
        step = next((n for n in (5, 10, 20, 50) if n >= room), 100)
        for level in range(step * math.floor(self._top / step), round(self._top - self._span) - 1, -step):
            y = area.y() + area.height() * (self._top - level) / self._span
            painter.drawText(
                QPointF(area.x() + 17, y + self.fontMetrics().ascent() / 2 - 1), f"{level} {self._unit}"
            )


class SpectrogramPanel(Panel):
    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self._job = LatestJob(state, self)
        self._engine = _Engine()
        self._picture: _Picture | None = None
        self._palettes: dict[str, np.ndarray] = {}

        self._pointer: QPointF | None = None
        self._build_plot()
        self._build_toolbar()
        self.info = dim_label()
        self.info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row = QHBoxLayout()
        row.setSpacing(4)
        row.addWidget(self.plot, 1)
        row.addWidget(self.scale)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        layout.addWidget(self.toolbar)
        layout.addLayout(row, 1)
        layout.addWidget(self.info)
        self._mode_changed()

    # -- construction ------------------------------------------------------------------

    def _build_plot(self) -> None:
        self.plot = ThemedPlot("Hz", "")
        self.plot.setMinimumSize(200, 60)
        self.plot.setAccessibleName("Spectrogram")
        self.plot.item.showGrid(x=False, y=False)
        self.box: pg.ViewBox = self.plot.item.getViewBox()
        self.box.setDefaultPadding(0.0)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.plot.item.addItem(self.image)
        self.hint = Hint(self.plot)
        self.readout = CornerText(self.plot)
        self.scale = ColorScale()
        self.plot.scene().sigMouseMoved.connect(self._hover)
        self.plot.scene().sigMouseClicked.connect(lambda event: event.double() and self.full_view())

    def _build_toolbar(self) -> None:
        preference = self.state.preference
        self.toolbar = ToolRow()
        self.source = TraceCombo(self.state, "Trace to analyse")
        self.source.set_data(preference("spectrogram/source", "CH1"))
        self.source.picked.connect(partial(self._remember, "source"))
        self.toolbar.add(self.source, "Source")
        self.mode = Segmented([("history", "Over time"), ("record", "In the record")])
        self.mode.button("history").setToolTip("One line per acquisition, the newest at the top")
        self.mode.button("record").setToolTip(
            "Short-time transform along the record: time to the right, frequency up"
        )
        self.mode.set_data(preference("spectrogram/mode", "history"))
        self.mode.picked.connect(partial(self._remember, "mode"))
        self.toolbar.add(self.mode)
        sizes = [(0, "Automatic"), *((1 << n, str(1 << n)) for n in range(6, 17))]
        self.fft_size = ComboBox(sizes)
        self.fft_size.setToolTip(
            "Samples per spectrum. Long ones separate close frequencies, short ones show quick changes."
        )
        self.fft_size.set_data(preference("spectrogram/fft_size", 0))
        self.fft_size.picked.connect(partial(self._remember, "fft_size"))
        self.toolbar.add(self.fft_size, "FFT size")
        self.limit = SiSpinBox("Hz", 0.0, 24e6, special={0.0: "All"})
        self.limit.setToolTip("Highest frequency shown; 0 or “All” = half the sample rate")
        self.limit.setValue(preference("spectrogram/limit", 0.0))
        self.limit.valueChanged.connect(partial(self._remember, "limit"))
        self.toolbar.add(self.limit, "Up to")
        self.palette_box = ComboBox(list(PALETTE_NAMES.items()))
        self.palette_box.setToolTip("Colours for the levels")
        self.palette_box.set_data(preference("spectrogram/palette", "viridis"))
        self.palette_box.picked.connect(partial(self._remember, "palette"))
        self.toolbar.add(self.palette_box, "Colours")
        self.auto = QCheckBox("Auto range")
        self.auto.setToolTip("Fit the colours to the strongest line and the noise floor")
        self.auto.setChecked(preference("spectrogram/auto", True))
        self.auto.toggled.connect(partial(self._remember, "auto"))
        self.toolbar.add(self.auto)
        self.top = SiSpinBox("dB", -300.0, 300.0, step=5.0)
        self.top.setToolTip("Level of the brightest colour, in dB relative to 1 unit RMS")
        self.top.setValue(preference("spectrogram/top", 0.0))
        self.top.valueChanged.connect(partial(self._remember, "top"))
        self.toolbar.add(self.top, "Top")
        self.span = SiSpinBox("dB", 5.0, 200.0, step=5.0)
        self.span.setToolTip("Distance from the brightest to the darkest colour, 5 to 200 dB")
        self.span.setValue(preference("spectrogram/span", 80.0))
        self.span.valueChanged.connect(partial(self._remember, "span"))
        self.toolbar.add(self.span, "Range")
        self._show_manual_range()
        self.clear_button = tool_button("Clear", "Forget the acquisitions so far", self.clear)
        self.toolbar.add(self.clear_button)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.info.setHidden(is_low(self))

    # -- actions -----------------------------------------------------------------------

    def _remember(self, name: str, value: object) -> None:
        self.state.preferences.setValue(f"spectrogram/{name}", value)
        if name in ("source", "mode", "limit", "fft_size"):
            self._mode_changed()
        self._show_manual_range()
        self._submit()

    def _show_manual_range(self) -> None:
        for box in (self.top, self.span):
            box.parentWidget().setVisible(not self.auto.isChecked())

    def _in_record(self) -> bool:
        return self.mode.button("record").isChecked()

    def _mode_changed(self) -> None:
        """Start the picture again.  Frequency runs to the right in the waterfall and up in the record view."""
        self._engine.clear_wanted = True
        record = self._in_record()
        self.plot.x_axis.set_unit("s" if record else "Hz")
        self.plot.y_axis.set_unit("Hz" if record else "")
        self.plot.y_axis.setLabel("" if record else "Acquisitions ago")
        self.plot.y_axis.showLabel(not record)
        self.box.invertY(not record)
        self.clear_button.setEnabled(not record)
        self._picture = None
        self.image.clear()
        self.full_view()
        self._submit()

    def clear(self) -> None:
        self._engine.clear_wanted = True
        self._submit()

    def full_view(self) -> None:
        """Show the whole picture again after zooming."""
        if self._picture is not None:
            rect = QRectF(self._picture.rect)
            if self._in_record() and 0 < self.limit.value() < rect.height():
                rect.setHeight(self.limit.value())
            self.box.setRange(rect, padding=0)

    # -- data --------------------------------------------------------------------------

    def show_result(self, result: AnalysisResult) -> None:
        self._submit()

    def _submit(self) -> None:
        latest, key = self.state.latest, self.source.currentData()
        trace = latest.frame.traces.get(key) if latest is not None else None
        if problem := trace_problem(self.state, key, trace, 64):
            self._job.cancel()
            self.hint.show_text(problem)
            self.image.clear()
            self._picture = None
            return
        request = _Request(
            trace=replace(trace, name=key),
            record=self._in_record(),
            fft_size=self.fft_size.currentData(),
            window=self.state.settings.spectrum.window,
            f_max=self.limit.value(),
            auto=self.auto.isChecked(),
            top=self.top.value(),
            span=self.span.value(),
            columns=max(100, min(1000, int(self.box.width()))),
            seq=latest.frame.seq,
            wall_time=latest.frame.wall_time,
        )
        self._job.submit(partial(self._engine.render, request), partial(self._show, request))

    def _show(self, request: _Request, picture: _Picture | None) -> None:
        if request.record != self._in_record():
            return  # finished after the view had been switched
        self.hint.show_text("" if picture is not None else "The record is too short.")
        if picture is None:
            return

        moved = self._picture is None or picture.rect != self._picture.rect
        self._picture = picture
        table = self._table()
        self.image.setImage(picture.index, autoLevels=False, levels=(0, 255), lut=table)
        self.image.setRect(picture.rect)
        self.scale.set_scale(table, picture.top, picture.span, picture.unit)
        for box, value in ((self.top, picture.top), (self.span, picture.span)):
            if request.auto:
                box.setValue(value)
        if moved:
            self._limit_view(picture.rect)
        self._describe()

    def _table(self) -> np.ndarray:
        name = self.palette_box.currentData()
        if name not in self._palettes:
            self._palettes[name] = image_palette(name)
        return self._palettes[name]

    def _limit_view(self, rect: QRectF) -> None:
        self.box.setLimits(
            xMin=rect.left(), xMax=rect.right(), yMin=rect.top(), yMax=rect.bottom(),
            minXRange=rect.width() * 1e-3, minYRange=rect.height() * 1e-2,
        )  # fmt: skip
        self.full_view()

    # -- readout -----------------------------------------------------------------------

    def _hover(self, scene: QPointF) -> None:
        self._pointer = scene
        self._describe()

    def leaveEvent(self, event: QEvent) -> None:
        super().leaveEvent(event)
        self._pointer = None
        self._describe()

    def _describe(self) -> None:
        """Level under the pointer, and in the line below what the picture shows."""
        picture = self._picture
        self.readout.show_text("" if picture is None else self._value_at(picture))
        if picture is None:
            self.info.clear()
            return
        if self._in_record():
            text = picture.note
        else:
            count = int(np.isfinite(picture.levels[:, 0]).sum())
            text = f"{count} acquisition{'s' if count != 1 else ''}. Point at the picture to read a level."
        self.info.setText(text)

    def _value_at(self, picture: _Picture) -> str:
        if self._pointer is None or not self.box.sceneBoundingRect().contains(self._pointer):
            return ""
        point, rect = self.box.mapSceneToView(self._pointer), picture.rect
        rows, columns = picture.levels.shape
        column = int((point.x() - rect.left()) / rect.width() * columns)
        row = int((point.y() - rect.top()) / rect.height() * rows)
        if not (0 <= row < rows and 0 <= column < columns) or not np.isfinite(picture.levels[row, column]):
            return ""
        level = f"{picture.levels[row, column]:.1f} {picture.unit}"
        if self._in_record():
            return f"{format_si(point.x(), 's')}   {format_si(point.y(), 'Hz')}   {level}"
        text = f"{format_si(point.x(), 'Hz')}   {level}   {row} acquisitions ago"
        times = tuple(self._engine.times)
        if row < len(times):
            text += time.strftime("   %H:%M:%S", time.localtime(times[row]))
        return text
