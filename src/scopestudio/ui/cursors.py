# SPDX-License-Identifier: GPL-3.0-or-later
"""Measuring cursors: where they are, what they read, how they snap, and how they look.

``CursorSettings.mode``:

* ``time``: two vertical lines; the readout shows every visible trace at both of them.
* ``voltage``: two horizontal lines in units of the source trace.
* ``both``: all four lines, independent of each other.
* ``track``: two vertical lines whose levels follow the source trace.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen

from scopestudio.core.types import CursorSettings, Interpolation, ScopeSettings, Trace
from scopestudio.core.units import format_si
from scopestudio.dsp.interpolation import linear_resample, sinc_resample
from scopestudio.dsp.measurements import edges, levels
from scopestudio.trigger.engine import level_50_percent
from scopestudio.ui import theme
from scopestudio.ui.docks.common import shown_window
from scopestudio.ui.scope_items import Fonts, TraceItem, Viewport, faded, tidy

TIME_CURSORS, LEVEL_CURSORS = ("t1", "t2"), ("y1", "y2")
MODES = {"off": "Off", "time": "Time", "voltage": "Level", "both": "Time and level", "track": "Track"}


def visible_cursors(mode: str) -> tuple[str, ...]:
    return {
        "time": TIME_CURSORS,
        "track": TIME_CURSORS,
        "voltage": LEVEL_CURSORS,
        "both": TIME_CURSORS + LEVEL_CURSORS,
    }.get(mode, ())


def standard_times(settings: ScopeSettings) -> dict[str, float]:
    """Settings that put the time cursors at a quarter and three quarters of the screen as it is now."""
    t0, t1 = shown_window(settings)
    step = (t1 - t0) / 1000
    return {
        "cursors.t1": tidy(0.75 * t0 + 0.25 * t1, step),
        "cursors.t2": tidy(0.25 * t0 + 0.75 * t1, step),
    }


# --------------------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------------------


def value_at(trace: Trace, t: float, interpolation: Interpolation = Interpolation.SINC) -> float:
    """Reading of the trace at ``t`` as it is drawn; NaN outside the record."""
    at = np.array([t])
    if not len(trace.y):
        return math.nan
    if interpolation is Interpolation.SINC and len(trace.y) >= 4:
        return float(sinc_resample(trace.y, trace.t0, trace.dt, at, fill=math.nan)[0])
    if interpolation is Interpolation.LINEAR:
        return float(linear_resample(trace.y, trace.t0, trace.dt, at, fill=math.nan)[0])
    position = (t - trace.t0) / trace.dt
    index = math.floor(position + 1e-6) if interpolation is Interpolation.STEP else round(position)
    return float(trace.y[index]) if 0 <= index < len(trace.y) else math.nan


@dataclass(frozen=True)
class CursorRow:
    """One line of the readout: values at cursor 1 and 2 and their difference, as text."""

    label: str
    first: str = ""
    second: str = ""
    delta: str = ""
    key: str = ""  # trace whose colour the row has


def cursor_table(
    cursors: CursorSettings, traces: Mapping[str, Trace], interpolation: Interpolation = Interpolation.SINC
) -> list[CursorRow]:
    """What the cursors read.  ``traces`` are the ones to list in time mode, in this order."""
    rows = []
    shown = visible_cursors(cursors.mode)
    dt = cursors.t2 - cursors.t1
    source = traces.get(cursors.source)
    unit = source.unit if source is not None else ""
    change = math.nan
    if "t1" in shown:
        rows.append(CursorRow("t", *(format_si(v, "s") for v in (cursors.t1, cursors.t2, dt))))
        rows.append(CursorRow("1/Δt", delta=format_si(1 / abs(dt), "Hz") if dt else "---"))
    if cursors.mode in ("time", "track"):
        listed = [cursors.source] if cursors.mode == "track" else list(traces)
        for key in listed:
            trace = traces.get(key)
            if trace is None:
                rows.append(CursorRow(key, "off", "off", "---", key))
                continue
            a, b = (value_at(trace, t, interpolation) for t in (cursors.t1, cursors.t2))
            rows.append(CursorRow(key, *(format_si(v, trace.unit) for v in (a, b, b - a)), key=key))
            if key == cursors.source:
                change = b - a
    elif "y1" in shown:
        change = cursors.y2 - cursors.y1
        values = (cursors.y1, cursors.y2, change)
        rows.append(CursorRow(cursors.source, *(format_si(v, unit) for v in values), key=cursors.source))
    if cursors.mode in ("track", "both"):
        slope = change / dt if dt else math.nan
        rows.append(CursorRow("Δy/Δt", delta=format_si(slope, f"{unit}/s")))
    return rows


# --------------------------------------------------------------------------------------
# Snapping
# --------------------------------------------------------------------------------------


class Snapper:
    """Finds the edges and levels of one trace that a cursor can lock on to."""

    def __init__(self, trace: Trace) -> None:
        self._trace = trace
        self._middle = level_50_percent(trace.y)
        base, top = levels(trace.y[:: max(1, len(trace.y) // 200_000)])
        with np.errstate(invalid="ignore"):
            self._levels = [v for v in (base, top, 0.5 * (base + top)) if math.isfinite(v)]
        self._swing = abs(top - base) if len(self._levels) == 3 else 0.0

    def time(self, t: float, reach: float) -> float:
        """The nearest edge within ``reach`` seconds, else ``t`` itself."""
        if not (self._swing > 0 and math.isfinite(self._middle)):
            return t
        part = self._trace.slice(t - reach, t + reach)
        if len(part.y) < 2:
            # Fewer than two samples nearby: look at the interval around t.
            part = self._trace.slice(t - 2 * part.dt, t + 2 * part.dt)
            if len(part.y) < 2:
                return t
        found = edges(part.y, part.dt, part.t0, level=self._middle, hysteresis=0.2 * self._swing).t
        if not len(found):
            return t
        nearest = float(found[np.argmin(np.abs(found - t))])
        return nearest if abs(nearest - t) <= max(reach, part.dt) else t

    def level(self, y: float, reach: float) -> float:
        """Base, middle or top of the signal, or zero, if within ``reach``."""
        nearest = min([*self._levels, 0.0], key=lambda v: abs(v - y))
        return nearest if abs(nearest - y) <= reach else y


# --------------------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------------------


def cursor_position(name: str, cursors: CursorSettings, view: Viewport, source: TraceItem | None) -> float:
    """Pixel x of a time cursor or y of a level cursor; NaN if the source trace is not there."""
    value = getattr(cursors, name)
    if name in TIME_CURSORS:
        return view.x(value)
    return view.y(source.div(value)) if source is not None else math.nan


def draw_cursors(
    painter: QPainter,
    view: Viewport,
    cursors: CursorSettings,
    source: TraceItem | None,
    fonts: Fonts,
    colors: theme.Theme,
    interpolation: Interpolation,
    held: str = "",
) -> None:
    """The lines with their tags; ``held`` is the cursor under the pointer and gets a solid line."""
    painter.save()
    painter.setClipRect(view.rect)
    color = QColor(colors.cursor)
    for name in visible_cursors(cursors.mode):
        at = cursor_position(name, cursors, view, source)
        upright = name in TIME_CURSORS
        low, high = (view.left, view.right) if upright else (view.top, view.bottom)
        if not low - 1 <= at <= high + 1:
            continue
        pen = QPen(color, 1.6 if name == held else 1.0)
        # Cursor 1 is dashed, cursor 2 dotted, so that they can be told apart without the tags.
        pen.setDashPattern([6, 4] if name[1] == "1" else [2, 3])
        if name == held:
            pen.setStyle(Qt.PenStyle.SolidLine)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, name == held)
        painter.setPen(pen)
        start = QPointF(at, view.top) if upright else QPointF(view.left, at)
        painter.drawLine(start, QPointF(at, view.bottom) if upright else QPointF(view.right, at))
        _draw_name(painter, view, name, at, fonts, color)
        if cursors.mode == "track" and source is not None:
            _draw_cross(painter, view, source, getattr(cursors, name), interpolation, colors)
    painter.restore()


def name_box(view: Viewport, name: str, at: float, fonts: Fonts) -> QRectF:
    """Place of the small tag with the number of a cursor whose line is at pixel ``at``."""
    box = QRectF(0, 0, fonts.width(name[1], bold=True) + 8, fonts.line + 1)
    if name in TIME_CURSORS:
        box.moveCenter(QPointF(at, view.bottom - box.height() / 2 - 7))
        box.moveLeft(min(max(box.left(), view.left + 1), view.right - box.width() - 1))
    else:
        box.moveCenter(QPointF(view.left + box.width() / 2 + 8, at))
        box.moveTop(min(max(box.top(), view.top + 1), view.bottom - box.height() - 1))
    return box


def _draw_name(painter: QPainter, view: Viewport, name: str, at: float, fonts: Fonts, color: QColor) -> None:
    box = name_box(view, name, at, fonts)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawRoundedRect(box, 3, 3)
    painter.setPen(theme.ink_on(color))
    painter.setFont(fonts.bold)
    painter.drawText(box, Qt.AlignmentFlag.AlignCenter, name[1])
    painter.setBrush(Qt.BrushStyle.NoBrush)


def _draw_cross(
    painter: QPainter, view: Viewport, source: TraceItem, t: float, kind: Interpolation, colors: theme.Theme
) -> None:
    value = value_at(source.trace, t, kind)
    if not math.isfinite(value):
        return
    at = QPointF(view.x(t), view.y(source.div(value)))
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(faded(colors.cursor, 0.45), 1, Qt.PenStyle.DashLine))
    painter.drawLine(QPointF(view.left, at.y()), QPointF(view.right, at.y()))
    painter.setPen(QPen(QColor(colors.cursor), 1.5))
    painter.setBrush(QColor(colors.screen))
    painter.drawEllipse(at, 4, 4)
    painter.setBrush(Qt.BrushStyle.NoBrush)


#: Widest value the columns are made for, so that the box does not change its size while numbers run.
_WIDEST = "-000.0 mV/s"
_HEADINGS = ("", "1", "2", "Δ")


def readout_size(rows: Sequence[CursorRow], fonts: Fonts) -> tuple[float, float]:
    columns = _column_widths(rows, fonts)
    return sum(columns) + 12, (len(rows) + 1) * (fonts.line + 2) + 10


def _column_widths(rows: Sequence[CursorRow], fonts: Fonts) -> list[float]:
    label = max((fonts.width(row.label, bold=True) for row in rows), default=0.0) + 10
    widths = [label]
    for texts in ([r.first for r in rows], [r.second for r in rows], [r.delta for r in rows]):
        used = any(texts)
        widths.append(max(fonts.width(_WIDEST), *(fonts.width(t) for t in texts)) + 10 if used else 0.0)
    return widths


def draw_readout(
    painter: QPainter,
    box: QRectF,
    rows: Sequence[CursorRow],
    fonts: Fonts,
    colors: theme.Theme,
    trace_colors: Mapping[str, QColor],
) -> None:
    """The table of cursor values."""
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor(colors.border), 1))
    painter.setBrush(faded(colors.panel, 0.97))
    painter.drawRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    widths, height = _column_widths(rows, fonts), fonts.line + 2
    right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
    left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
    y = box.top() + 5
    for index in range(len(rows) + 1):
        row = rows[index - 1] if index else None
        texts = _HEADINGS if row is None else (row.label, row.first, row.second, row.delta)
        x = box.left() + 6
        for column, (text, width) in enumerate(zip(texts, widths, strict=True)):
            if text and width:
                heading = row is None or column == 0
                painter.setFont(fonts.bold if heading else fonts.small)
                ink = QColor(colors.dim if heading else colors.text)
                if row is not None and row.key and column == 0:
                    ink = trace_colors.get(row.key, ink)
                painter.setPen(ink)
                cell = QRectF(x, y, width - (0 if column == 0 else 4), height)
                painter.drawText(cell, left if column == 0 else right, text)
            x += width
        y += height
