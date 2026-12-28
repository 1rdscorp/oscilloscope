# SPDX-License-Identifier: GPL-3.0-or-later
"""pyqtgraph set-up shared by every plot, so that they look like one instrument."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from itertools import pairwise

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QWidget

from scopestudio.core.units import format_compact, step_125
from scopestudio.ui import theme

pg.setConfigOptions(antialias=True, useOpenGL=False)


class SiAxis(pg.AxisItem):
    """Axis whose tick labels carry SI prefixes: "250 µs" instead of "0.00025".

    Neighbouring labels always differ, also when a small span sits on a large value: all labels share one
    prefix and get as many decimals as the tick spacing needs (1.0132 V, 1.0134 V).
    """

    def __init__(self, orientation: str, unit: str = "", **kwargs: object) -> None:
        super().__init__(orientation, **kwargs)
        self.unit = unit
        self._texts: Callable[[list[float], float], list[str]] | None = None
        self.enableAutoSIPrefix(False)

    def set_texts(self, texts: Callable[[list[float], float], list[str]]) -> None:
        """Own labels, ``texts(values, spacing)``, e.g. clock times.  Ticks keep the distance they need."""
        self._texts = texts

    def set_unit(self, unit: str) -> None:
        self.unit = unit
        self.picture = None
        self.update()

    def tickSpacing(self, minVal: float, maxVal: float, size: float) -> list[tuple[float, float]]:
        """Wide labels below a narrow plot, or many in a low one, need fewer ticks than the default gives."""
        levels = super().tickSpacing(minVal, maxVal, size)
        fixed = self._tickSpacing is not None  # chosen by the plot, e.g. one line per division
        if self.logMode or fixed or not maxVal > minVal or size <= 0:
            return levels
        metrics, upright = QFontMetrics(self.font()), self.orientation in ("left", "right")
        major = levels[0][0]
        for _ in range(9):
            labels = self.tickStrings([minVal, maxVal], 1.0, major)
            width = max(metrics.horizontalAdvance(label) for label in labels) + 12
            if major * size / (maxVal - minVal) >= (1.3 * metrics.height() if upright else width):
                break
            major = step_125(major, 1)
        return [(major, 0.0), (major / 5, 0.0)]

    def tickValues(self, minVal: float, maxVal: float, size: float) -> list[tuple[float, list[float]]]:
        """On a logarithmic axis: 1-2-5 per decade as far as there is room, linear steps when zoomed in."""
        if not self.logMode or not maxVal > minVal or size <= 0:
            return super().tickValues(minVal, maxVal, size)
        metrics, upright = QFontMetrics(self.font()), self.orientation in ("left", "right")
        width = 1.3 * metrics.height() if upright else metrics.horizontalAdvance("000.0 kHz")
        decade = size / (maxVal - minVal)
        if maxVal - minVal < 0.8:
            low, high = 10.0**minVal, 10.0**maxVal
            step = step_125((high - low) * width / size, 1)
            at = np.arange(math.ceil(low / step), math.floor(high / step) + 1) * step
            return [(1.0, list(np.log10(at)))]

        def fits(mantissas: Sequence[int]) -> bool:
            return decade * min(math.log10(b / a) for a, b in pairwise((*mantissas, 10))) > width

        chosen = next((m for m in ((1, 2, 3, 5, 7), (1, 2, 5), (1, 3)) if fits(m)), (1,))
        decades = range(math.floor(minVal), math.ceil(maxVal) + 1)

        def ticks(mantissas: Iterable[int], every: int = 1) -> list[float]:
            marks = [d + math.log10(m) for d in decades if d % every == 0 for m in mantissas]
            return [v for v in marks if minVal <= v <= maxVal]

        every = max(1, math.ceil(width / decade))  # in a low plot not even every decade gets a label
        labelled = ticks(chosen, every)
        return [(1.0, labelled), (0.0, sorted(set(ticks(range(1, 10))) - set(labelled)))]

    def tickStrings(self, values: list[float], scale: float, spacing: float) -> list[str]:
        if self.logMode:
            return [format_compact(10.0**v, self.unit) if spacing else "" for v in values]
        if not values:
            return []
        if self._texts is not None:
            return self._texts(values, spacing)
        largest = max(spacing, *(abs(v) for v in values))  # the spacing counts if only 0 has a label
        exponent = 0
        if largest > 0 and self.unit != "%" and not self.unit.startswith(("dB", "\N{DEGREE SIGN}")):
            exponent = max(-15, min(12, 3 * math.floor(math.log10(largest) / 3 + 1e-9)))
        decimals = max(0, min(9, math.ceil(exponent - math.log10(spacing) - 1e-6)))
        suffix = format_compact(10.0**exponent, self.unit)[1:]
        # Adding 0.0 turns -0.0 into 0.0.
        return [f"{round(v / 10.0**exponent, decimals) + 0.0:.{decimals}f}{suffix}" for v in values]


class ThemedPlot(pg.PlotWidget):
    """Plot with theme colours, SI axes, grid, and a vertical line to mark the pointer.

    ``plot.item`` is the PlotItem.  Curves are created with :meth:`curve` and keep a trace key, so that a
    theme change recolours them.
    """

    def __init__(self, x_unit: str = "s", y_unit: str = "V", parent: QWidget | None = None) -> None:
        self.x_axis = SiAxis("bottom", x_unit)
        self.y_axis = SiAxis("left", y_unit)
        super().__init__(parent, axisItems={"bottom": self.x_axis, "left": self.y_axis})
        self.item: pg.PlotItem = self.getPlotItem()
        self.item.setMenuEnabled(False)
        self.item.hideButtons()
        self.item.showGrid(x=True, y=True, alpha=0.35)
        self.item.layout.setContentsMargins(2, 6, 10, 2)
        self._curves: list[tuple[pg.PlotDataItem, str, float]] = []
        self._crosshair = pg.InfiniteLine(angle=90, movable=False)
        self._crosshair.setZValue(90)
        self._crosshair.hide()
        self.item.addItem(self._crosshair, ignoreBounds=True)
        theme.notifier.changed.connect(self.restyle)
        self.restyle(theme.current())

    def restyle(self, t: theme.Theme) -> None:
        self.setBackground(t.screen)
        for axis in (self.x_axis, self.y_axis):
            axis.setPen(pg.mkPen(t.axis))
            axis.setTextPen(pg.mkPen(t.screen_text))
        self._crosshair.setPen(pg.mkPen(t.cursor, style=Qt.PenStyle.DashLine))
        for curve, key, width in self._curves:
            curve.setPen(pg.mkPen(theme.trace_color(None, key, t), width=width))

    def curve(self, key: str, width: float = 1.0, **options: object) -> pg.PlotDataItem:
        """New curve in the colour of trace ``key`` ("CH1", "MATH2", ...).

        A width of 1.0 paints about a hundred times faster than 1.4 when the curve is noisy.
        """
        curve = pg.PlotDataItem(pen=pg.mkPen(theme.trace_color(None, key), width=width), **options)
        curve.setDownsampling(auto=True, method="peak")
        curve.setClipToView(True)
        self.item.addItem(curve)
        self._curves.append((curve, key, width))
        return curve

    def set_y_unit(self, unit: str) -> None:
        self.y_axis.set_unit(unit)

    def empty(self) -> None:
        for curve, _, _ in self._curves:
            curve.setData(np.empty(0), np.empty(0))
