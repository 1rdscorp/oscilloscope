# SPDX-License-Identifier: GPL-3.0-or-later
"""XY view: one trace against another, with phase readout and component I-V curves."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import partial

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, QRectF
from PySide6.QtWidgets import QVBoxLayout, QWidget

from scopestudio.core import types as T
from scopestudio.core.units import format_si
from scopestudio.dsp.math_channels import MathError, align_traces
from scopestudio.dsp.persistence import PersistenceMap, color_palette
from scopestudio.dsp.phase import PhaseResult, lissajous, phase_by_spectrum
from scopestudio.instrument import AnalysisResult
from scopestudio.ui import theme
from scopestudio.ui.docks.base import Panel
from scopestudio.ui.docks.common import (
    AdaptiveSplitter,
    CornerText,
    FigureTable,
    Hint,
    LatestJob,
    Throttle,
    ToolRow,
    TraceCombo,
    screen_window,
    trace_problem,
)
from scopestudio.ui.plots import ThemedPlot
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    NumberField,
    Segmented,
    dim_label,
    tool_button,
)

LINE_POINTS = 20_000  # what the line view draws; the density view takes far more
DENSITY_POINTS = 400_000

PERSISTENCE = (
    (0.0, "None"),
    (0.3, "0.3 s"),
    (1.0, "1 s"),
    (3.0, "3 s"),
    (10.0, "10 s"),
    (math.inf, "Infinite"),
)

#: Where the series resistor sits.  Both scope grounds are the same wire, which rules out other circuits.
WIRINGS = {
    "low": (
        "Resistor to ground",
        "X on top of the part, Y across the resistor to ground:\nI = Y / R, V = X - Y",
    ),
    "high": (
        "Resistor to the source",
        "X at the source before the resistor, Y at the part:\nI = (X - Y) / R, V = Y",
    ),
    "direct": (
        "Y is the drop",
        "X is the voltage of the part, Y the drop over the resistor:\nI = Y / R, V = X",
    ),
}


@dataclass
class _Request:
    x: T.Trace
    y: T.Trace
    window: tuple[float, float] | None  # part of the record, None = all of it
    curve: str  # key of WIRINGS, "" = plain XY
    resistor: float
    density: bool
    persistence: float
    size: tuple[int, int]  # pixels of the plot
    view: tuple[tuple[float, float], tuple[float, float]] | None
    color: str
    seq: int  # number of the frame, so that none is added twice to the density picture


@dataclass
class _Figure:
    x: np.ndarray
    y: np.ndarray
    bounds: tuple[float, float, float, float]  # x0, x1, y0, y1
    image: np.ndarray | None
    view: tuple[tuple[float, float], tuple[float, float]] | None
    phase: PhaseResult
    clean: bool  # the figure is an ellipse, so there is one phase
    ratio: float  # RMS of y / RMS of x without DC
    correlation: float
    size: tuple[float, float]  # peak-peak
    resistance: float  # NaN if the curve is not a straight line
    note: str = ""


def current_voltage(
    x: np.ndarray, y: np.ndarray, wiring: str, resistor: float
) -> tuple[np.ndarray, np.ndarray]:
    """(voltage of the part, current through it) from the two measured voltages."""
    if wiring == "low":
        return x - y, y / resistor
    if wiring == "high":
        return y, (x - y) / resistor
    return x, y / resistor


def thin_path(x: np.ndarray, y: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """At most ``limit`` points that still show the figure; the flag tells whether all of the time is covered.

    Every k-th point is enough while the path moves little in k samples.  Otherwise that would invent
    chords across the figure, and the first part of the record is shown at full resolution instead.
    """
    n = len(x)
    if n <= limit:
        return x, y, True
    k = math.ceil(n / limit)
    probe = slice(0, None, max(1, n // 5000))
    moves = [np.abs(v[k:][probe] - v[:-k][probe]) for v in (x, y)]
    spans = [float(np.ptp(v[probe])) for v in (x, y)]
    steps = [float(np.median(m)) / span for m, span in zip(moves, spans, strict=True) if span > 0]
    if max(steps, default=0.0) < 0.05:
        return x[::k], y[::k], True
    return x[:limit], y[:limit], False


def compare(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(RMS of y / RMS of x, correlation -1 ... 1), both without DC."""
    dx, dy = x - x.mean(), y - y.mean()
    xx, yy = float(dx @ dx), float(dy @ dy)
    if not (xx > 0 and yy > 0):
        return math.nan, math.nan
    return math.sqrt(yy / xx), float(dx @ dy) / math.sqrt(xx * yy)


def straight_line(v: np.ndarray, i: np.ndarray) -> float:
    """Resistance of a linear part, NaN if voltage and current are not proportional."""
    if len(v) < 8:
        return math.nan
    dv, di = v - v.mean(), i - i.mean()
    vv, ii, vi = float(dv @ dv), float(di @ di), float(dv @ di)
    if not (vv > 0 and ii > 0) or vi * vi < 0.98 * vv * ii:
        return math.nan
    return vv / vi


class _Engine:
    """Turns two traces into a figure.  Used by one background job at a time."""

    def __init__(self) -> None:
        self.map = PersistenceMap(400, 400)
        self.clear_wanted = False
        self._added = -1  # frame drawn last
        self._last = 0.0

    def render(self, request: _Request) -> _Figure:
        x_trace, y_trace = request.x, request.y
        if request.window is not None:
            x_trace, y_trace = (tr.slice(*request.window) for tr in (x_trace, y_trace))
        grid = align_traces({"x": x_trace, "y": y_trace})
        x, y = grid.y["x"], grid.y["y"]
        good = np.isfinite(x) & np.isfinite(y)
        if not good.all():
            x, y = x[good], y[good]
        if len(x) < 2:
            raise MathError("There is no valid data in this part of the record.")
        clean = lissajous(x, y).roundness > 0.95
        ratio, correlation = compare(x, y)
        if request.curve:
            x, y = current_voltage(x, y, request.curve, request.resistor)
        bounds = (float(x.min()), float(x.max()), float(y.min()), float(y.max()))
        points = DENSITY_POINTS if request.density else LINE_POINTS
        px, py, complete = thin_path(x, y, points)
        image = self._accumulate(px, py, request) if request.density and request.view else None
        return _Figure(
            x=px,
            y=py,
            bounds=bounds,
            image=image,
            view=request.view,
            # The figure alone gives the phase only roughly; with the time axis it is exact.
            phase=phase_by_spectrum(x_trace, y_trace),
            clean=clean,
            ratio=ratio,
            correlation=correlation,
            size=(bounds[1] - bounds[0], bounds[3] - bounds[2]),
            resistance=straight_line(px, py) if request.curve else math.nan,
            note="" if complete else f"Shows the first {points:,} of {len(x):,} points.".replace(",", " "),
        )

    def _accumulate(self, x: np.ndarray, y: np.ndarray, request: _Request) -> np.ndarray:
        assert request.view is not None
        screen, now = self.map, time.perf_counter()
        screen.resize(*request.size)
        screen.set_view(*request.view)
        screen.palette = color_palette(request.color)
        screen.time_constant = request.persistence or 1.0
        if self.clear_wanted or not request.persistence:
            screen.clear()
            self.clear_wanted = False
        screen.decay(now - self._last)
        self._last = now
        if request.seq != self._added or not screen.traces:
            self._added = request.seq
            screen.add(x, y)
        return screen.image


def fit_view(
    bounds: tuple[float, float, float, float], pixels: tuple[int, int], square: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Ranges with a margin around ``bounds``.  ``square`` > 0 are the Y units that look as long as one X unit."""
    x0, x1, y0, y1 = bounds
    width, height = (1.12 * (hi - lo) for lo, hi in ((x0, x1), (y0, y1)))
    width = width or max(abs(x0), 1e-3)
    height = height or max(abs(y0), 1e-3)
    if square > 0:
        scale = max(width / pixels[0], height / square / pixels[1])  # X units per pixel
        width, height = scale * pixels[0], scale * pixels[1] * square
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    return (x - width / 2, x + width / 2), (y - height / 2, y + height / 2)


class XyPanel(Panel):
    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self._job = LatestJob(state, self)
        self._engine = _Engine()
        self._figure: _Figure | None = None

        self._auto_fit = True
        self._pointer: QPointF | None = None
        self._build_plot()
        self._build_toolbar()
        self.table = FigureTable(("Figure", "Value"), "XY readout", ("Correlation", "-000.0 kHz"))
        self.table.setToolTip("Phase is that of Y against X: negative if Y lags")
        self.note = dim_label(wrap=True)
        side = QWidget()
        column = QVBoxLayout(side)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)
        column.addWidget(self.table, 1)
        column.addWidget(self.note)

        splitter = AdaptiveSplitter((self.plot, 5), (side, 3))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.curve_row)
        layout.addWidget(splitter, 1)
        self._show_figures = Throttle(self, 150, self._fill_table)
        state.watch("xy", self._sources_changed)
        theme.notifier.changed.connect(self._restyle)

    # -- construction ------------------------------------------------------------------

    def _build_plot(self) -> None:
        self.plot = ThemedPlot("V", "V")
        self.plot.setMinimumSize(200, 60)
        self.plot.setToolTip("Wheel zooms, dragging moves, a double-click fits the figure")
        self.plot.setAccessibleName("XY plot")
        self.box: pg.ViewBox = self.plot.item.getViewBox()
        self.box.setDefaultPadding(0.0)
        self.box.disableAutoRange()
        self.box.sigRangeChangedManually.connect(self._zoomed)
        self.box.sigResized.connect(lambda _: self._resized())
        self.image = pg.ImageItem(axisOrder="row-major")
        self.plot.item.addItem(self.image, ignoreBounds=True)
        self.curve = pg.PlotCurveItem()
        self.plot.item.addItem(self.curve)
        self.hint = Hint(self.plot)
        self.readout = CornerText(self.plot)
        self.plot.scene().sigMouseMoved.connect(self._hover)
        self.plot.scene().sigMouseClicked.connect(lambda event: event.double() and self.fit())

    def _build_toolbar(self) -> None:
        state, preference = self.state, self.state.preference
        self.toolbar = ToolRow()
        self.x = self.toolbar.add(state.bind(TraceCombo(state, "Trace for the horizontal axis"), "xy.x"), "X")
        self.y = self.toolbar.add(state.bind(TraceCombo(state, "Trace for the vertical axis"), "xy.y"), "Y")
        self.swap_button = tool_button("Swap", "Exchange X and Y", self._swap)
        self.toolbar.add(self.swap_button)
        self.view = Segmented([("line", "Line"), ("density", "Density")])
        self.view.button("line").setToolTip("The newest acquisition as a line")
        self.view.button("density").setToolTip("Brightness shows how long the figure stays at a point")
        self.view.set_data(preference("xy/view", "line"))
        self.view.picked.connect(partial(self._remember, "view"))
        self.toolbar.add(self.view)
        self.persistence = ComboBox(PERSISTENCE)
        self.persistence.setToolTip("How long older acquisitions stay visible in the density view")
        self.persistence.set_data(preference("xy/persistence", 1.0))
        self.persistence.picked.connect(partial(self._remember, "persistence"))
        self.toolbar.add(self.persistence, "Persistence")
        self.part = ComboBox([("screen", "Screen"), ("record", "Whole record")])
        self.part.setToolTip("Part of the acquisition that is drawn")
        self.part.set_data(preference("xy/part", "screen"))
        self.part.picked.connect(partial(self._remember, "part"))
        self.toolbar.add(self.part, "Show")
        self.square = tool_button(
            "1:1",
            "Same scale on both axes, or the same size of a division if the units differ",
            checkable=True,
        )
        self.square.setChecked(preference("xy/square", True))
        self.square.toggled.connect(partial(self._remember, "square"))
        self.toolbar.add(self.square)
        self.toolbar.add(
            tool_button("Fit", "Scale to the figure and follow it (double-click the plot)", self.fit)
        )
        self.clear_button = tool_button("Clear", "Erase the density picture", self.clear)
        self.toolbar.add(self.clear_button)
        self.iv = tool_button(
            "I-V curve",
            "Component tester: convert the voltages at a series resistor to a current",
            checkable=True,
        )
        self.iv.setChecked(preference("xy/iv", False))
        self.iv.toggled.connect(partial(self._remember, "iv"))
        self.toolbar.add(self.iv)
        self._build_curve_row()

    def _build_curve_row(self) -> None:
        preference = self.state.preference
        self.curve_row = ToolRow()
        self.wiring = ComboBox([(key, label) for key, (label, _) in WIRINGS.items()])
        self.wiring.set_data(preference("xy/wiring", "low"))
        self.wiring.picked.connect(partial(self._remember, "wiring"))
        self.curve_row.add(self.wiring, "Circuit")
        self.resistor = NumberField("Ω", 0.001, 1e9)
        self.resistor.setValue(preference("xy/resistor", 1000.0))
        self.resistor.setToolTip("Series resistor, 1 mΩ to 1 GΩ. Its tolerance is that of the current.")
        self.resistor.valueChanged.connect(partial(self._remember, "resistor"))
        self.curve_row.add(self.resistor, "Resistor")
        self.formula = self.curve_row.add(dim_label())
        self._show_controls()

    def _show_controls(self) -> None:
        """Enable what has an effect in the present view."""
        density = self.view.button("density").isChecked()
        self.persistence.setEnabled(density)
        self.clear_button.setEnabled(density)
        self.square.setEnabled(not self.iv.isChecked())
        self.curve_row.setVisible(self.iv.isChecked())
        text = WIRINGS[self.wiring.currentData()][1]
        self.wiring.setToolTip(text)
        self.formula.setText(text.partition("\n")[2])

    # -- actions -----------------------------------------------------------------------

    def _remember(self, name: str, value: object) -> None:
        self.state.preferences.setValue(f"xy/{name}", value)
        self._show_controls()
        if name in ("wiring", "iv", "resistor"):
            self._restart()
        elif name == "square":
            self._auto_fit = True
            self._restart()
        self._submit()

    def _swap(self) -> None:
        xy = self.state.settings.xy
        self.state.set_many({"xy.x": xy.y, "xy.y": xy.x})

    def _sources_changed(self) -> None:
        self._restart()
        self._submit()

    def _restart(self) -> None:
        """The axes mean something else now: forget the picture and the scale."""
        self._engine.clear_wanted = True
        self._figure = None
        self._auto_fit = True

    def _restyle(self, _: theme.Theme) -> None:
        self._submit()

    def clear(self) -> None:
        self._engine.clear_wanted = True
        self._submit()

    def fit(self) -> None:
        self._auto_fit = True
        if self._figure is not None:
            self._apply_fit(self._figure, force=True)
            self._submit()

    def _zoomed(self, *_: object) -> None:
        self._auto_fit = False
        self._submit()

    def _resized(self) -> None:
        """The plot area changes with the window and with the width of the axis labels."""
        if self._auto_fit and self._figure is not None:
            self._apply_fit(self._figure, force=True)
        if self.view.button("density").isChecked():
            self._submit()

    # -- data --------------------------------------------------------------------------

    def show_result(self, result: AnalysisResult) -> None:
        self._submit()

    def _submit(self) -> None:
        latest, xy = self.state.latest, self.state.settings.xy
        traces = latest.frame.traces if latest is not None else {}
        x, y = traces.get(xy.x), traces.get(xy.y)
        problem = trace_problem(self.state, xy.x, x) or trace_problem(self.state, xy.y, y)
        if problem or not self.isVisible():
            self._explain(problem or "Waiting for data.")
            return
        whole = self.part.currentData() == "record" or latest.frame.roll
        request = _Request(
            x=x,
            y=y,
            window=None if whole else screen_window(self.state.settings),
            curve=self.wiring.currentData() if self._converts(y) else "",
            resistor=self.resistor.value(),
            density=self.view.button("density").isChecked(),
            persistence=self.persistence.currentData(),
            size=self._pixels(),
            view=tuple(map(tuple, self.box.viewRange())) if self._figure is not None else None,
            color=theme.trace_color(self.state.settings, xy.y).name(),
            seq=latest.frame.seq,
        )
        self._job.submit(partial(self._engine.render, request), partial(self._draw, request), self._failed)

    def _converts(self, y: T.Trace) -> bool:
        """A trace that is a current already (current probe, unit A) needs no resistor."""
        return self.iv.isChecked() and y.unit != "A"

    def _pixels(self) -> tuple[int, int]:
        return max(50, int(self.box.width())), max(50, int(self.box.height()))

    def _failed(self, error: Exception) -> None:
        self._explain(str(error))

    def _explain(self, text: str) -> None:
        self.hint.show_text(text)
        self.curve.setData([], [])
        self.image.clear()
        self.table.fill(())
        self.note.clear()
        self._figure = None

    # -- drawing -----------------------------------------------------------------------

    def _draw(self, request: _Request, figure: _Figure) -> None:
        self.hint.show_text("")
        first = self._figure is None
        self._figure = figure
        self._set_units(request)
        if self._auto_fit:
            self._apply_fit(figure, force=first)
        if request.density:
            self.curve.setData([], [])
            if figure.image is not None and figure.view is not None:
                (x0, x1), (y0, y1) = figure.view
                self.image.setImage(figure.image[::-1], autoLevels=False, levels=(0, 255))
                self.image.setRect(QRectF(x0, y0, x1 - x0, y1 - y0))
            elif first:
                self._submit()  # now that the scale is known
        else:
            self.image.clear()
            self.curve.setPen(pg.mkPen(request.color, width=1))
            self.curve.setData(figure.x, figure.y)
        self._show_figures()
        self._show_pointer()

    def _set_units(self, request: _Request) -> None:
        x_unit, y_unit = request.x.unit, "A" if self.iv.isChecked() else request.y.unit
        if self.plot.x_axis.unit != x_unit:
            self.plot.x_axis.set_unit(x_unit)
        if self.plot.y_axis.unit != y_unit:
            self.plot.y_axis.set_unit(y_unit)

    def _square_ratio(self) -> float:
        """Y units per X unit at equal length; 0 = free scaling."""
        if not self.square.isChecked():
            return 0.0
        if self.plot.x_axis.unit == self.plot.y_axis.unit:
            return 1.0
        if self.iv.isChecked():
            return 0.0  # volts and amperes have no natural ratio
        xy, units = self.state.settings.xy, self.state.instrument.units_per_div
        return units(xy.y) / units(xy.x)

    def _apply_fit(self, figure: _Figure, *, force: bool) -> None:
        """Follow the figure, but only when it leaves the view or gets small in it."""
        (x0, x1), (y0, y1) = self.box.viewRange()
        left, right, bottom, top = figure.bounds
        outside = left < x0 or right > x1 or bottom < y0 or top > y1
        small = right - left < 0.5 * (x1 - x0) and top - bottom < 0.5 * (y1 - y0)
        if force or outside or small:
            view = fit_view(figure.bounds, self._pixels(), self._square_ratio())
            self.box.setRange(xRange=view[0], yRange=view[1], padding=0)

    # -- readout -----------------------------------------------------------------------

    def _fill_table(self) -> None:
        figure = self._figure
        if figure is None:
            return
        x_unit, y_unit = self.plot.x_axis.unit, self.plot.y_axis.unit
        if self.iv.isChecked():
            x0, x1, y0, y1 = figure.bounds
            power = float(np.max(np.abs(figure.x * figure.y)))
            rows = [
                ("V max", format_si(x1, x_unit)),
                ("V min", format_si(x0, x_unit)),
                ("I max", format_si(y1, "A")),
                ("I min", format_si(y0, "A")),
                (
                    "Resistance",
                    format_si(figure.resistance, "Ω") if math.isfinite(figure.resistance) else "not linear",
                ),
                ("Power max", format_si(power, "W")),
            ]
            note = figure.note
        else:
            clean = figure.clean and math.isfinite(figure.phase.phase_deg)
            rows = [
                ("Phase", f"{figure.phase.phase_deg:.1f} °" if clean else "---"),
                ("Y / X", f"{figure.ratio:.4g}" if math.isfinite(figure.ratio) else "---"),
                ("Gain", f"{20 * math.log10(figure.ratio):.2f} dB" if figure.ratio > 0 else "---"),
                ("Correlation", f"{figure.correlation:.3f}" if math.isfinite(figure.correlation) else "---"),
                ("Frequency X", format_si(figure.phase.frequency, "Hz")),
                ("X p-p", format_si(figure.size[0], x_unit)),
                ("Y p-p", format_si(figure.size[1], y_unit)),
            ]
            note = (
                figure.note if clean else f"No phase: X and Y are not sines of one frequency. {figure.note}"
            )
        self.table.fill(rows)
        self.note.setText(note.strip())
        self.note.setVisible(bool(note.strip()))

    def _hover(self, scene: QPointF) -> None:
        self._pointer = scene
        self._show_pointer()

    def leaveEvent(self, event: QEvent) -> None:
        super().leaveEvent(event)
        self._pointer = None
        self._show_pointer()

    def _show_pointer(self) -> None:
        inside = self._pointer is not None and self.box.sceneBoundingRect().contains(self._pointer)
        if not inside or self._figure is None:
            self.readout.show_text("")
            return
        point = self.box.mapSceneToView(self._pointer)
        x_unit, y_unit = self.plot.x_axis.unit, self.plot.y_axis.unit
        self.readout.show_text(f"X {format_si(point.x(), x_unit)}   Y {format_si(point.y(), y_unit)}")
