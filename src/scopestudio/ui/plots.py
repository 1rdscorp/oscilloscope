# SPDX-License-Identifier: GPL-3.0-or-later
"""pyqtgraph set-up shared by every plot, so that they look like one instrument."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QWidget

from scopestudio.core.units import format_compact
from scopestudio.ui import theme

pg.setConfigOptions(antialias=True, useOpenGL=False)


class SiAxis(pg.AxisItem):
    """Axis whose tick labels carry SI prefixes: "250 µs" instead of "0.00025"."""

    def __init__(self, orientation: str, unit: str = "", **kwargs: object) -> None:
        super().__init__(orientation, **kwargs)
        self.unit = unit
        self.enableAutoSIPrefix(False)

    def set_unit(self, unit: str) -> None:
        self.unit = unit
        self.picture = None
        self.update()

    def tickStrings(self, values: list[float], scale: float, spacing: float) -> list[str]:
        if self.logMode:
            return [format_compact(10.0**v, self.unit) for v in values]
        return [
            format_compact(0.0 if abs(v) < spacing * 1e-6 else float(f"{v:.9g}"), self.unit) for v in values
        ]


class ThemedPlot(pg.PlotWidget):
    """Plot with theme colours, SI axes, grid, and a hover readout.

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
        self.readout = pg.TextItem(anchor=(1, 0))
        self.readout.setZValue(100)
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
        self.readout.setColor(QColor(t.screen_text))
        for curve, key, width in self._curves:
            curve.setPen(pg.mkPen(theme.trace_color(None, key, t), width=width))

    def curve(self, key: str, width: float = 1.4, **options: object) -> pg.PlotDataItem:
        """New curve in the colour of trace ``key`` ("CH1", "MATH2", ...)."""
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
