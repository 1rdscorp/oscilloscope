# SPDX-License-Identifier: GPL-3.0-or-later
"""The oscilloscope screen: overview strip, main view and zoom view.

* :class:`Screen` paints one view of a :class:`Scene`.  It knows nothing about widgets, so the same code
  makes the live picture, screenshots and SVG files.
* :class:`ScopeView` is the widget around it: mouse, wheel, markers, cursors.
* :class:`ScopeArea` holds what both views share: the visible time window, the active channel, gestures that
  are under way and the image export.

A picture has two layers.  The *picture* (graticule, traces, decoder lanes, measurements) is painted once per
record into a :class:`Canvas`; markers, cursors and the pointer readout are painted over it, so moving the
mouse costs nothing even with sixteen million samples on the screen.
"""

from __future__ import annotations

import copy
import math
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import (
    QBuffer,
    QEvent,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QContextMenuEvent,
    QFocusEvent,
    QGuiApplication,
    QHelpEvent,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import QApplication, QMenu, QSplitter, QToolTip, QVBoxLayout, QWidget

from scopestudio.core.types import (
    CHANNELS,
    H_DIVS,
    SECONDS_PER_DIV,
    V_DIVS,
    VOLTS_PER_DIV,
    AcqMode,
    Coupling,
    Frame,
    Interpolation,
    MeasurementRequest,
    RunState,
    ScopeSettings,
    TriggerCoupling,
    TriggerMode,
    TriggerType,
)
from scopestudio.core.units import format_compact, format_si, step_125
from scopestudio.dsp.mask import Mask
from scopestudio.dsp.measurements import REGISTRY, format_value, levels
from scopestudio.instrument import AnalysisResult
from scopestudio.io import paths
from scopestudio.trigger.engine import describe, level_50_percent
from scopestudio.ui import cursors as C
from scopestudio.ui import theme
from scopestudio.ui.annotations import AnnotationLanes, annotation_hint
from scopestudio.ui.docks.common import shown_window
from scopestudio.ui.files import ask_save_path, timestamp
from scopestudio.ui.overview import OverviewStrip
from scopestudio.ui.scope_items import (
    Canvas,
    ExtremeCache,
    Fonts,
    Phosphor,
    PhosphorSetup,
    Same,
    ScaleLookup,
    Shape,
    TraceItem,
    TraceStyle,
    Viewport,
    chip_box,
    draw_bar_as_vectors,
    draw_chip,
    draw_graticule,
    draw_input_limits,
    draw_mask_limits,
    draw_shape_as_vectors,
    draw_tag,
    faded,
    mix,
    position_path,
    scale_path,
    shape_trace,
    shown_keys,
    spread,
    tag_text,
    tick_text,
    tidy,
    trace_items,
    trace_label,
    trace_position,
)
from scopestudio.ui.state import AppState

FULL_HEIGHT = (-V_DIVS / 2, V_DIVS / 2)
TWO_LEVELS = (TriggerType.RUNT, TriggerType.WINDOW, TriggerType.SLOPE)
NO_LEVEL = (TriggerType.SERIAL, TriggerType.VIDEO)
CORNERS = ("top-right", "top-left", "bottom-left", "bottom-right")
GRAB = 6.0  # pixels around a line that catch the mouse
MAX_STRIP_ROWS = 2
#: Settings that choose what part of the record is shown; the record itself stays the same.
VIEW_PATHS = ("timebase.view_offset_s", "timebase.zoom_")


# --------------------------------------------------------------------------------------
# What is on the screen
# --------------------------------------------------------------------------------------


@dataclass
class Scene:
    """Everything one picture depends on."""

    settings: ScopeSettings
    colors: theme.Theme
    items: list[TraceItem]
    window: tuple[float, float]  # seconds
    result: AnalysisResult | None = None
    divs: tuple[float, float] = FULL_HEIGHT
    active: str = "CH1"
    scale: Callable[[str], float] = lambda key: 1.0  # units per division of any trace
    keys: tuple[str, ...] = ()  # traces that are switched on, also those without data
    mask: Mask | None = None
    lanes: bool = True  # decoder lanes, measurements and cursor readout belong to this view
    axis_labels: bool = True
    phosphor: tuple[QImage, ...] = ()
    zoom: tuple[float, float] | None = None  # time range to mark
    zoom_divs: tuple[float, float] = FULL_HEIGHT  # and the part of the height that the zoom view shows
    corner: str = CORNERS[0]  # of the cursor readout

    def item(self, key: str) -> TraceItem | None:
        return next((item for item in self.items if item.key == key), None)


@dataclass
class Layout:
    view: Viewport  # the graticule
    lanes_top: float
    lanes_height: float
    axis_top: float
    strip: QRectF  # on-screen measurements, may be empty
    strip_rows: int
    per_row: int


@dataclass
class Marker:
    """A handle on the border of the graticule."""

    name: str
    tip: QPointF
    text: str
    point: str  # direction the tip looks in
    color: QColor
    hint: str
    hollow: bool = False
    shift: float = 0.0
    area: QRectF = field(default_factory=QRectF)


@dataclass(frozen=True)
class TriggerLevel:
    """A level of the trigger on the scale of its source."""

    name: str
    path: str
    source: str
    value: float
    text: str


def trigger_levels(settings: ScopeSettings) -> list[TriggerLevel]:
    """The levels the present trigger type uses."""
    t = settings.trigger
    if t.mode is TriggerMode.FREE or t.type in NO_LEVEL:
        return []
    if t.type is TriggerType.PATTERN:
        return [
            TriggerLevel(f"level_ch{n}", f"trigger.level_ch{n}", f"CH{n}", value, f"{n}")
            for n, term, value in ((1, t.pattern_ch1, t.level_ch1), (2, t.pattern_ch2, t.level_ch2))
            if term.upper() != "X"
        ]
    if t.type in TWO_LEVELS:
        return [
            TriggerLevel("level", "trigger.level", t.source, t.level, "T1"),
            TriggerLevel("level2", "trigger.level2", t.source, t.level2, "T2"),
        ]
    return [TriggerLevel("level", "trigger.level", t.source, t.level, "T")]


class Screen:
    """Paints a scene.  Keeps the parts that do not change from one record to the next."""

    def __init__(self, extremes: ExtremeCache) -> None:
        self.extremes = extremes
        self.lanes = AnnotationLanes()
        self._fonts: tuple[str, Fonts] | None = None
        self._still: Canvas | None = None
        self._still_key: Any = None
        self._picture: Canvas | None = None
        self._picture_key: Any = None
        self._mean: tuple[Any, float] = (None, 0.0)

    @property
    def fonts(self) -> Fonts:
        """Made anew when the application font changes."""
        key = QApplication.font().toString()
        if self._fonts is None or self._fonts[0] != key:
            self._fonts = key, Fonts()
        return self._fonts[1]

    # -- layout ------------------------------------------------------------------------

    def margins(self, scene: Scene, width: float) -> tuple[float, float]:
        """Space left and right of the graticule."""
        fonts = self.fonts
        tag = fonts.width("M4", bold=True) + 16
        labels = fonts.width("-0.000 mV") + 8 if scene.axis_labels and width >= 560 else 4
        return math.ceil(labels + tag), math.ceil(tag)

    def layout(self, scene: Scene, width: float, height: float) -> Layout:
        fonts = self.fonts
        left, right = self.margins(scene, width)
        top = fonts.line + 11
        axis = fonts.line + 5 if scene.axis_labels else 6
        requests = strip_requests(scene) if scene.lanes else []
        rows, per_row = self._strip_rows(requests, width - 8)
        pitch = fonts.line + 6
        strip = QRectF(4, height - rows * pitch - 2, width - 8, rows * pitch) if rows else QRectF()
        room = height - top - axis - (strip.height() + 4 if rows else 0)
        lanes = 0.0
        if scene.lanes:
            self.lanes.update(scene.result, scene.settings.decoders)
            lanes = self.lanes.choose(fonts, room)
        view = Viewport(left, top, max(40.0, width - left - right), max(40.0, room - (lanes + 9 if lanes else 0)), *scene.window, *scene.divs)  # fmt: skip
        return Layout(
            view, view.bottom + 9, lanes, view.bottom + (lanes + 10 if lanes else 0), strip, rows, per_row
        )

    def _strip_rows(self, requests: list[MeasurementRequest], width: float) -> tuple[int, int]:
        if not requests:
            return 0, 1
        fonts = self.fonts
        widest = max(fonts.width(_strip_label(r)) for r in requests)
        cell = widest + fonts.width("-000.0 MHz", bold=True) + 30
        per_row = max(1, int(width // cell))
        return min(MAX_STRIP_ROWS, math.ceil(len(requests) / per_row)), per_row

    # -- picture -----------------------------------------------------------------------

    def picture(self, scene: Scene, layout: Layout, size: QSize, ratio: float) -> Canvas:
        """Graticule, traces, lanes and measurements in device pixels."""
        pixels = round(size.width() * ratio), round(size.height() * ratio)
        if self._picture is None or (self._picture.width, self._picture.height) != pixels:
            self._still, self._picture = Canvas(*pixels), Canvas(*pixels)
            self._still_key = self._picture_key = None
        still_key = self._key_of_still(scene, layout, ratio)
        if still_key != self._still_key:
            self._still_key, self._picture_key = still_key, None
            self._still.image.setDevicePixelRatio(ratio)
            self._still.image.fill(QColor(scene.colors.window))
            with QPainter(self._still.image) as painter:
                self._draw_still(painter, scene, layout)
        key = self._key_of_picture(scene)
        if key != self._picture_key:
            self._picture_key = key
            self._picture.load(self._still)
            self._draw_moving(scene, layout, ratio)
        return self._picture

    @staticmethod
    def _key_of_still(scene: Scene, layout: Layout, ratio: float) -> tuple:
        display, active = scene.settings.display, scene.item(scene.active)
        return (
            layout.view.rect, scene.divs, layout.lanes_height, layout.strip_rows, ratio, scene.colors.name,
            display.grid, display.grid_intensity, scene.axis_labels, scene.active, Same(scene.mask),
            scene.scale(scene.active), trace_position(scene.active, scene.settings),
            active.trace.unit if active else "", active.color.rgb() if active else 0,
            tuple(
                (i.key, i.limits, i.units_per_div, i.position, i.color.rgb(), i.trace.clipped_low, i.trace.clipped_high)
                for i in scene.items
                if i.limits
            ),
            (scene.settings.mask.source, scene.window) if scene.mask else (),
            QApplication.font().key(),
        )  # fmt: skip

    @staticmethod
    def _key_of_picture(scene: Scene) -> tuple:
        display = scene.settings.display
        return (
            Same(scene.result), scene.window, tuple(Same(image) for image in scene.phosphor),
            tuple((i.key, i.units_per_div, i.position, i.color.rgb()) for i in scene.items),
            display.interpolation, display.intensity, display.line_width, display.dots, display.antialias,
            display.persistence, display.show_measurements, repr(scene.settings.decoders) if scene.lanes else "",
        )  # fmt: skip

    def _draw_still(self, painter: QPainter, scene: Scene, layout: Layout) -> None:
        view, colors = layout.view, scene.colors
        display = scene.settings.display
        painter.fillRect(view.rect, QColor(colors.screen))
        draw_graticule(painter, view, colors, display.grid, display.grid_intensity)
        draw_input_limits(painter, view, scene.items, scene.active, self.fonts, colors)
        source = scene.item(scene.settings.mask.source)
        if scene.mask is not None and source is not None:
            draw_mask_limits(painter, view, scene.mask, source, colors)
        if scene.axis_labels:
            self._draw_value_axis(painter, scene, layout)

    def _draw_time_axis(self, painter: QPainter, scene: Scene, layout: Layout) -> None:
        view, fonts = layout.view, self.fonts
        step = view.duration / H_DIVS
        texts = [tick_text(view.t_start + i * step, step, "s") for i in range(H_DIVS + 1)]
        room = view.width / H_DIVS
        widest = max(fonts.width(text) for text in texts) + 10
        every = next((n for n in (1, 2, 5) if n * room >= widest), 5)
        painter.setFont(fonts.small)
        painter.setPen(QColor(scene.colors.dim))
        for index in range(0, H_DIVS + 1, every):
            x = view.left + index * room
            size = fonts.width(texts[index])
            left = min(max(x - size / 2, 2), view.right + 22 - size)
            painter.drawText(QPointF(left, layout.axis_top + fonts.small_metrics.ascent() + 1), texts[index])

    def _draw_value_axis(self, painter: QPainter, scene: Scene, layout: Layout) -> None:
        """Values of the active trace at the horizontal lines."""
        view, fonts, active = layout.view, self.fonts, scene.item(scene.active)
        if active is None or view.left < fonts.width("-0.000 mV"):
            return
        span = view.high - view.low
        every = 1 if view.height / V_DIVS > 1.3 * fonts.line else 2
        painter.setFont(fonts.small)
        painter.setPen(mix(scene.colors.window, active.color, 0.85))
        right = view.left - (fonts.width("M4", bold=True) + 16)
        for index in range(0, V_DIVS + 1, every):
            div = view.high - span * index / V_DIVS
            text = tick_text(active.value(div), active.units_per_div * span / V_DIVS, active.trace.unit)
            y = view.y(div) + 0.36 * fonts.small_metrics.ascent()
            painter.drawText(QPointF(max(1.0, right - fonts.width(text)), y), text)

    def _draw_moving(self, scene: Scene, layout: Layout, ratio: float) -> None:
        canvas, colors = self._picture, scene.colors
        view = layout.view.in_device_pixels(ratio)
        style = TraceStyle.of(scene.settings.display, ratio)
        canvas.image.setDevicePixelRatio(1.0)
        with QPainter(canvas.image) as painter:
            painter.setClipRect(QRect(int(view.left), int(view.top), int(view.width), int(view.height)))
            if scene.phosphor:
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                for image in scene.phosphor:
                    painter.drawImage(view.rect, image)
            else:
                for item in scene.items:
                    shape = shape_trace(item, view, style, self.extremes)
                    canvas.trace(painter, shape, style.shade(item.color, colors.screen), style, view)
                    for columns, y in shape.clipped:
                        canvas.bar(painter, columns, y, 3 * ratio, QColor(colors.error), view)
            self._draw_mask_failures(painter, canvas, scene, view, ratio)
        canvas.image.setDevicePixelRatio(ratio)
        with QPainter(canvas.image) as painter:
            self._draw_details(painter, scene, layout)

    def _draw_mask_failures(
        self, painter: QPainter, canvas: Canvas, scene: Scene, view: Viewport, ratio: float
    ) -> None:
        """Paint the failing part of the trace red and mark its columns at the upper border."""
        found = self._mask_failures(scene, view, ratio)
        if found is not None:
            shape, columns, style = found
            canvas.trace(painter, shape, QColor(scene.colors.error), style, view)
            canvas.bar(painter, columns, view.top + 2 * ratio, 4 * ratio, QColor(scene.colors.error), view)

    def _mask_failures(self, scene: Scene, view: Viewport, ratio: float) -> tuple[Shape, np.ndarray, TraceStyle] | None:  # fmt: skip
        """The failing part of the trace, its pixel columns and how to draw it.  ``view`` is in pixels."""
        columns = failing_columns(scene, view)
        item = scene.item(scene.settings.mask.source)
        if columns is None or item is None:
            return None
        style = TraceStyle(Interpolation.LINEAR, False, 2.5 * ratio, 1.0, True, ratio)
        shape = shape_trace(item, view, style, self.extremes)
        shape.dots = None
        shape.clipped = []
        for name in ("band", "envelope"):
            if getattr(shape, name) is not None:
                setattr(shape, name, tuple(np.where(columns, edge, np.nan) for edge in getattr(shape, name)))
        if shape.line is not None:
            x, y = shape.line
            index = np.clip(np.floor(x - view.left), 0, len(columns) - 1).astype(np.int64)
            shape.line = x, np.where(columns[index], y, np.nan)
        return shape, columns, style

    def _draw_details(self, painter: QPainter, scene: Scene, layout: Layout, *, clipped: bool = True) -> None:  # fmt: skip
        """Text that changes with the record or its place: time axis, decoder lanes, measurements."""
        if scene.axis_labels:
            self._draw_time_axis(painter, scene, layout)
        if layout.lanes_height:
            lanes_view = Viewport(layout.view.left, 0, layout.view.width, 1, *scene.window)
            self.lanes.draw(painter, lanes_view, layout.lanes_top, self.fonts, scene.colors, clipped=clipped)
        if layout.strip_rows:
            self._draw_measurements(painter, scene, layout)

    def _draw_measurements(self, painter: QPainter, scene: Scene, layout: Layout) -> None:
        fonts, colors, strip = self.fonts, scene.colors, layout.strip
        requests = strip_requests(scene)
        values = {}
        if scene.result is not None:
            for entry in scene.result.measurements:
                r = entry.request
                values[r.kind, r.source, r.source2] = entry.value
        capacity = layout.per_row * layout.strip_rows
        shown = requests if len(requests) <= capacity else requests[: capacity - 1]
        pitch = strip.height() / layout.strip_rows
        cell = strip.width() / layout.per_row
        middle = Qt.AlignmentFlag.AlignVCenter
        for index, request in enumerate(shown):
            row, column = divmod(index, layout.per_row)
            box = QRectF(strip.left() + column * cell, strip.top() + row * pitch, cell - 4, pitch - 2)
            painter.fillRect(box, QColor(colors.panel))
            color = theme.trace_color(scene.settings, request.source, colors)
            painter.fillRect(QRectF(box.left(), box.top(), 3, box.height()), color)
            painter.setFont(fonts.small)
            painter.setPen(QColor(colors.dim))
            label = _strip_label(request)
            painter.drawText(box.adjusted(9, 0, -4, 0), middle, label)
            item = scene.item(request.source)
            value = values.get((request.kind, request.source, request.source2), math.nan)
            painter.setFont(fonts.bold)
            painter.setPen(QColor(colors.text))
            text = format_value(request.kind, value, item.trace.unit if item else "V")
            painter.drawText(box.adjusted(9, 0, -8, 0), middle | Qt.AlignmentFlag.AlignRight, text)
        if len(shown) < len(requests):
            row, column = divmod(len(shown), layout.per_row)
            box = QRectF(strip.left() + column * cell, strip.top() + row * pitch, cell - 4, pitch - 2)
            painter.setFont(fonts.small)
            painter.setPen(QColor(colors.dim))
            painter.drawText(box.adjusted(9, 0, 0, 0), middle, f"+{len(requests) - len(shown)} more")

    # -- over the picture --------------------------------------------------------------

    def baseline(self, scene: Scene, source: str) -> float:
        """What a trigger level of zero means on the scale of the source.

        With AC coupling the comparator sees the signal without its mean, so the level counts from there.
        """
        item = scene.item(source)
        if item is None or scene.settings.trigger.coupling not in (
            TriggerCoupling.AC,
            TriggerCoupling.LF_REJECT,
        ):
            return 0.0
        y = item.trace.y
        if self._mean[0] is not y:
            part = y[:: max(1, len(y) // 100_000)]
            with np.errstate(invalid="ignore"):
                finite = part[np.isfinite(part)]
            self._mean = y, float(np.mean(finite)) if len(finite) else 0.0
        return self._mean[1]

    def level_div(self, scene: Scene, level: TriggerLevel) -> float:
        value = level.value + self.baseline(scene, level.source)
        return value / scene.scale(level.source) + trace_position(level.source, scene.settings)

    def markers(self, scene: Scene, layout: Layout) -> list[Marker]:
        """Handles on the border in drawing order: the active channel lies on top of the others."""
        view, colors = layout.view, scene.colors
        size = self.fonts.width("M4", bold=True) + 8, self.fonts.line + 1
        zero = []
        for key in scene.keys:
            name = "zero:" + key
            div = trace_position(key, scene.settings)
            color = theme.trace_color(scene.settings, key, colors)
            y, text = self._on_border(view, div, tag_text(key))
            hint = f"Zero line of {key}. Drag to move it, Ctrl: half divisions, double-click: centre."
            zero.append(Marker(name, QPointF(view.left, y), text, "right", color, hint, key != scene.active))
        self._separate(zero, view, size)
        zero.sort(key=lambda marker: not marker.hollow)
        right = []
        for level in trigger_levels(scene.settings):
            y, text = self._on_border(view, self.level_div(scene, level), level.text)
            hint = f"Trigger level on {level.source}. Drag to change it, double-click: middle of the signal."
            color = QColor(colors.trigger)
            if level.name.startswith("level_ch"):
                color = theme.trace_color(scene.settings, level.source, colors)
            right.append(Marker(level.name, QPointF(view.right, y), text, "left", color, hint))
        self._separate(right, view, size)
        markers = zero
        rolling = scene.result is not None and scene.result.frame.roll  # there is no trigger then
        if scene.settings.display.show_trigger_marker and not rolling:
            markers = zero + right + self._time_markers(scene, view, size)
        return markers

    @staticmethod
    def _on_border(view: Viewport, div: float, text: str) -> tuple[float, str]:
        """Row of a marker; one that is off the screen stays at the border with an arrow."""
        if div > view.high:
            return view.top, "▲"
        if div < view.low:
            return view.bottom, "▼"
        return view.y(div), text

    @staticmethod
    def _separate(markers: list[Marker], view: Viewport, size: tuple[float, float]) -> None:
        width, height = size
        half = height / 2
        ys = spread([m.tip.y() for m in markers], height + 1, view.top - half, view.bottom + half)
        for marker, y in zip(markers, ys, strict=True):
            marker.shift = y - marker.tip.y()
            left = marker.tip.x() - width - 6 if marker.point == "right" else marker.tip.x()
            marker.area = QRectF(left, y - half, width + 6, height)

    def _time_markers(self, scene: Scene, view: Viewport, size: tuple[float, float]) -> list[Marker]:
        """The trigger position and, if a delay moves it away from there, the trigger event itself."""
        color, found = QColor(scene.colors.trigger), []
        delay = scene.settings.trigger.delay_s
        width, height = size
        hint = "Trigger position. Drag to choose how much is shown before the trigger, double-click: centre."
        entries = [("position", 0.0, "D" if delay else "T", hint, bool(delay))]
        if delay:
            entries.append(("event", -delay, "T", f"The trigger event; t = 0 is {format_si(delay, 's')} later.", False))  # fmt: skip
        for name, t, text, tip, hollow in entries:
            x = view.x(t)
            if not view.left <= x <= view.right:
                if name == "event":
                    continue
                text = "◀" if x < view.left else "▶"
                x = min(view.right, max(view.left, x))
            marker = Marker(name, QPointF(x, view.top), text, "down", color, tip, hollow)
            marker.area = QRectF(x - width / 2, view.top - 6 - height, width, height + 6)
            found.append(marker)
        return found

    def draw_over(
        self, painter: QPainter, scene: Scene, layout: Layout, *, held: str = "", taken: Iterable[QRectF] = ()
    ) -> None:
        """Markers, trace names, cursors and the marks of the zoom range.

        ``held`` is what the pointer is on, ``taken`` are areas that something else will be drawn over.
        """
        view, colors = layout.view, scene.colors
        if scene.zoom is not None:
            self._draw_zoom_range(painter, scene, view, held)
        for level in trigger_levels(scene.settings):
            if level.name == held:
                self._draw_level_line(painter, scene, view, level)
        if held in ("position", "event"):
            painter.setPen(QPen(QColor(colors.trigger), 1, Qt.PenStyle.DashLine))
            x = view.x(0.0 if held == "position" else -scene.settings.trigger.delay_s)
            painter.drawLine(QPointF(x, view.top), QPointF(x, view.bottom))
        size = self.fonts.width("M4", bold=True) + 8, self.fonts.line + 1
        markers = self.markers(scene, layout)
        self._draw_labels(painter, scene, layout, markers, taken)
        for marker in markers:
            if marker.name == held and held.startswith("zero:"):
                painter.setPen(QPen(marker.color, 1, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(view.left, marker.tip.y()), QPointF(view.right, marker.tip.y()))
            draw_tag(painter, marker.tip, marker.text, size, marker.point, marker.color, self.fonts,
                     shift=marker.shift, hollow=colors.window if marker.hollow else "")  # fmt: skip
        if scene.settings.cursors.mode != "off":
            source = scene.item(scene.settings.cursors.source)
            C.draw_cursors(painter, view, scene.settings.cursors, source, self.fonts, colors,
                           scene.settings.display.interpolation, held)  # fmt: skip

    def _draw_labels(
        self, painter: QPainter, scene: Scene, layout: Layout, markers: list[Marker], taken: Iterable[QRectF]
    ) -> None:
        """The names of the traces beside their zero markers.

        They stand on the zero line, so that they do not cover a signal that rests there.
        """
        view, fonts, screen = layout.view, self.fonts, faded(scene.colors.screen, 0.7)
        cursors = scene.settings.cursors
        taken = [*taken]
        if scene.corner.endswith("left"):
            taken.append(self.readout_box(scene, layout))
        for name in C.visible_cursors(cursors.mode):
            at = C.cursor_position(name, cursors, view, scene.item(cursors.source))
            if name in C.LEVEL_CURSORS and view.top <= at <= view.bottom:
                taken.append(C.name_box(view, name, at, fonts))
        taken.sort(key=QRectF.right)
        painter.setFont(fonts.small)
        for marker in markers:
            kind, _, key = marker.name.partition(":")
            text = trace_label(key, scene.settings) if kind == "zero" else ""
            if not text:
                continue
            text = fonts.small_metrics.elidedText(text, Qt.TextElideMode.ElideRight, 0.4 * view.width)
            row = marker.area.center().y()
            box = QRectF(view.left + 7, row - fonts.line - 1, fonts.width(text) + 6, fonts.line)
            if box.top() < view.top + 1:
                box.moveTop(row + 2)
            for other in taken:
                if other.intersects(box):
                    box.moveLeft(other.right() + 5)
            painter.fillRect(box, screen)
            painter.setPen(marker.color)
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_level_line(self, painter: QPainter, scene: Scene, view: Viewport, level: TriggerLevel) -> None:
        colors, div = scene.colors, self.level_div(scene, level)
        if not view.low <= div <= view.high:
            return
        y = view.y(div)
        painter.setPen(QPen(QColor(colors.trigger), 1, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(view.left, y), QPointF(view.right, y))
        item = scene.item(level.source)
        text = f"{level.text} {format_si(level.value, item.trace.unit if item else 'V')}"
        if self.baseline(scene, level.source):
            text += " from the mean"
        width = self.fonts.width(text) + 14
        height = self.fonts.line + 6
        above = y - height - 4 >= view.top
        draw_chip(painter, view.right - width - 8, y - height - 4 if above else y + 4, text, self.fonts,
                  QColor(colors.trigger), QColor(colors.screen), QColor(colors.trigger))  # fmt: skip

    def _draw_zoom_range(self, painter: QPainter, scene: Scene, view: Viewport, held: str) -> None:
        colors = scene.colors
        x0, x1 = (min(max(view.x(t), view.left), view.right) for t in scene.zoom)
        shade = faded(colors.window, 0.5)
        painter.fillRect(QRectF(view.left, view.top, x0 - view.left, view.height), shade)
        painter.fillRect(QRectF(x1, view.top, view.right - x1, view.height), shade)
        color = QColor(colors.accent)
        painter.fillRect(QRectF(x0, view.top, max(1.0, x1 - x0), view.height), faded(color, 0.07))
        for div in scene.zoom_divs:
            if FULL_HEIGHT[0] < div < FULL_HEIGHT[1]:
                painter.setPen(QPen(color, 1.0, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(x0, view.y(div)), QPointF(x1, view.y(div)))
        for name, x in (("zoom:left", x0), ("zoom:right", x1)):
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(color, 2.0 if held == name else 1.2))
            painter.drawLine(QPointF(x, view.top), QPointF(x, view.bottom))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(x - 2, view.rect.center().y() - 10, 4, 20), 2, 2)
            painter.setBrush(Qt.BrushStyle.NoBrush)

    # -- cursor readout ----------------------------------------------------------------

    def cursor_rows(self, scene: Scene) -> list[C.CursorRow]:
        found = (scene.item(key) for key in scene.keys)
        traces = {item.key: item.trace for item in found if item is not None}
        source = scene.settings.cursors.source
        if scene.result is not None and source in scene.result.frame.traces:
            traces.setdefault(source, scene.result.frame.traces[source])
        return C.cursor_table(scene.settings.cursors, traces, scene.settings.display.interpolation)

    def readout_box(self, scene: Scene, layout: Layout) -> QRectF:
        """Place of the cursor readout, empty if there is none."""
        if scene.settings.cursors.mode == "off" or not scene.lanes:
            return QRectF()
        width, height = C.readout_size(self.cursor_rows(scene), self.fonts)
        view = layout.view
        box = QRectF(view.right - width - 8, view.top + 8, width, height)
        if scene.corner.endswith("left"):
            box.moveLeft(view.left + 8)
        if scene.corner.startswith("bottom"):
            box.moveBottom(view.bottom - 8)
        return box

    def draw_readout(self, painter: QPainter, scene: Scene, box: QRectF) -> None:
        colors = {key: theme.trace_color(scene.settings, key, scene.colors) for key in scene.colors.traces}
        C.draw_readout(painter, box, self.cursor_rows(scene), self.fonts, scene.colors, colors)

    # -- without pixels ----------------------------------------------------------------

    def draw_vectors(self, painter: QPainter, scene: Scene, layout: Layout) -> None:
        """The whole picture as vector graphics."""
        view, colors = layout.view, scene.colors
        self._draw_still(painter, scene, layout)
        style = TraceStyle.of(scene.settings.display, 1.0)
        painter.save()
        painter.setClipRect(view.rect)
        pixels, error = view.in_device_pixels(1.0), QColor(colors.error)
        for image in scene.phosphor:
            painter.drawImage(view.rect, image)
        for item in scene.items if not scene.phosphor else []:
            shape = shape_trace(item, pixels, style, self.extremes)
            draw_shape_as_vectors(painter, shape, style.shade(item.color, colors.screen), style, view)
            for columns, y in shape.clipped:
                draw_bar_as_vectors(painter, columns, y, 3, error, view)
        failures = self._mask_failures(scene, pixels, 1.0)
        if failures is not None:
            shape, columns, thick = failures
            draw_shape_as_vectors(painter, shape, error, thick, view)
            draw_bar_as_vectors(painter, columns, view.top + 2, 4, error, view)
        painter.restore()
        self._draw_details(painter, scene, layout, clipped=False)
        self.draw_over(painter, scene, layout)


def failing_columns(scene: Scene, view: Viewport) -> np.ndarray | None:
    """Pixel columns in which the mask test failed, or None if it passed."""
    outcome = scene.result.mask if scene.result is not None else None
    if scene.mask is None or outcome is None or not outcome.valid or outcome.passed:
        return None
    columns = np.zeros(int(view.width) + 1, np.int32)
    x = np.clip(view.x(np.asarray(outcome.times, dtype=np.float64)) - view.left, -1, view.width)
    seen = (x[:, 1] >= 0) & (x[:, 0] < view.width)
    first = np.clip(np.floor(x[seen, 0]) - 1, 0, view.width - 1).astype(np.int64)
    last = np.clip(np.floor(x[seen, 1]) + 2, 1, view.width).astype(np.int64)
    np.add.at(columns, first, 1)
    np.add.at(columns, last, -1)
    return np.cumsum(columns)[:-1] > 0


def strip_requests(scene: Scene) -> list[MeasurementRequest]:
    if not scene.settings.display.show_measurements:
        return []
    return [r for r in scene.settings.measurements if r.enabled and r.kind in REGISTRY]


def _strip_label(request: MeasurementRequest) -> str:
    definition = REGISTRY[request.kind]
    if definition.two_channel:
        other = request.source2 or ("CH1" if request.source == "CH2" else "CH2")
        return f"{request.source}→{other} {definition.label}"
    return f"{request.source} {definition.label}"


# --------------------------------------------------------------------------------------
# Gestures
# --------------------------------------------------------------------------------------


class Drafts(QObject):
    """Settings that a gesture is changing.

    The views draw with the wanted values at once.  The instrument gets them at most once per frame; if it
    is stopped and has to compute a long record again for every change, only when the gesture rests.
    """

    changed = Signal()

    PACE, REST = 0.012, 0.12  # s
    SLOW = 0.015  # s; a stopped record that takes longer is not computed during a gesture

    def __init__(self, state: AppState, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self._pending: dict[str, Any] = {}
        self._patched: tuple[ScopeSettings, ScopeSettings] | None = None
        self._cost = 0.0
        self._committed = 0.0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.flush)

    @property
    def settings(self) -> ScopeSettings:
        """The instrument's settings with the wanted changes."""
        live = self._state.settings
        if not self._pending:
            return live
        if self._patched is None or self._patched[0] is not live:
            self._patched = live, _with_changes(live, self._pending)
        return self._patched[1]

    def put(self, changes: dict[str, Any]) -> None:
        self._pending.update(changes)
        self._patched = None
        slow = self._cost > self.SLOW and not self._state.instrument.running
        if slow:
            self._timer.start(round(1000 * self.REST))
        elif time.perf_counter() - self._committed >= self.PACE:
            self.flush()
        elif not self._timer.isActive():
            self._timer.start(round(1000 * self.PACE))
        self.changed.emit()

    @Slot()
    def flush(self) -> None:
        """Hand everything to the instrument now."""
        self._timer.stop()
        changes, self._pending, self._patched = self._pending, {}, None
        if not changes:
            return
        started = time.perf_counter()
        self._state.set_many(changes)
        self._committed = time.perf_counter()
        self._cost = self._committed - started

    def forget(self, paths: set[str]) -> None:
        """Give up wishes for settings that somebody else has just changed: the newer value counts."""
        if self._pending and paths & {"*", *self._pending}:
            self._pending = {} if "*" in paths else {k: v for k, v in self._pending.items() if k not in paths}
            self._patched = None


def _with_changes(settings: ScopeSettings, changes: dict[str, Any]) -> ScopeSettings:
    """A copy with other values at some paths.  It shares all other parts: gestures make one per step."""
    wanted = copy.copy(settings)
    own: dict[str, Any] = {}  # path -> part that was copied
    for path, value in changes.items():
        *parents, name = path.split(".")
        target: Any = wanted
        for depth, part in enumerate(parents, 1):
            place = ".".join(parents[:depth])
            if place not in own:
                if isinstance(target, list):
                    own[place] = target[int(part)] = copy.copy(target[int(part)])
                else:
                    own[place] = copy.copy(getattr(target, part))
                    setattr(target, part, own[place])
            target = own[place]
        setattr(target, name, value)
    return wanted


@dataclass
class Drag:
    name: str  # of a marker or cursor, or "pan", "box", "readout"
    start: QPointF
    offset: QPointF  # from the pointer to the thing it holds
    at: QPointF
    window: tuple[float, float]
    position: float  # trigger position at the start
    snapper: C.Snapper | None = None
    moved: bool = False


# --------------------------------------------------------------------------------------
# The view widget
# --------------------------------------------------------------------------------------


class ScopeView(QWidget):
    """One screen: ``role`` is "main" or "zoom"."""

    def __init__(self, area: ScopeArea, role: str) -> None:
        super().__init__(area)
        self.area = area
        self.role = role
        self.screen_painter = Screen(area.extremes)
        self.phosphor = Phosphor(self)
        self.phosphor.updated.connect(self.update)
        self._drag: Drag | None = None
        self._pointer: QPointF | None = None
        self._held = ""
        self._flash = ""
        self._wheel_rest = 0.0
        self._reached_by_key = False  # show the focus only to those who use the keyboard
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._end_flash)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setMinimumSize(320, 160)
        name = "Oscilloscope screen" if role == "main" else "Zoom view"
        self.setAccessibleName(name)
        self.setAccessibleDescription(
            "Wheel: time per division. Ctrl and wheel: scale of the active channel. Shift and drag: zoom window."
        )

    def sizeHint(self) -> QSize:
        return QSize(960, 560) if self.role == "main" else QSize(960, 300)

    # -- scene -------------------------------------------------------------------------

    def scene(self) -> Scene:
        return self.area.scene(self.role, phosphor=tuple(self.phosphor.images))

    def geometry_of(self, scene: Scene) -> Layout:
        return self.screen_painter.layout(scene, self.width(), self.height())

    def margins(self) -> tuple[float, float]:
        """Space beside the graticule, so that the overview lines up with it."""
        return self.screen_painter.margins(self.scene(), self.width())

    def viewport(self) -> Viewport:
        return self.geometry_of(self.scene()).view

    def flash(self, name: str) -> None:
        """Show the line of a trigger level for a moment, because it was changed elsewhere."""
        self._flash = name
        self._flash_timer.start(1300)
        self.update()

    def _end_flash(self) -> None:
        self._flash = ""
        self.update()

    # -- painting ----------------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        with QPainter(self) as painter:
            self._paint(painter)

    def _paint(self, painter: QPainter) -> None:
        self._set_up_phosphor()
        scene = self.scene()
        layout = self.geometry_of(scene)
        screen = self.screen_painter
        ratio = self.devicePixelRatioF()
        screen.picture(scene, layout, self.size(), ratio).show(painter, ratio)
        held = self._drag.name if self._drag else self._held or self._flash
        notes = self._place_notes(scene, layout)
        screen.draw_over(painter, scene, layout, held=held, taken=[box for box, _, _ in notes])
        self._draw_notes(painter, scene, notes)
        self._draw_pointer(painter, scene, layout)
        box = self._readout_box(scene, layout)
        if not box.isEmpty():
            screen.draw_readout(painter, scene, box)
        if self._drag is not None and self._drag.name == "box" and self._drag.moved:
            self._draw_zoom_box(painter, scene, layout.view)
        self._draw_message(painter, scene, layout)
        if self._reached_by_key and self.hasFocus():
            painter.setPen(QPen(QColor(scene.colors.accent), 2))
            painter.drawRect(layout.view.rect.adjusted(-1, -1, 1, 1))

    def _set_up_phosphor(self) -> None:
        settings, frame = self.area.settings, self.area.frame
        display = settings.display
        if display.persistence == "off" or (frame is not None and frame.roll):
            self.phosphor.configure(None, False)
            return
        scene = self.area.scene(self.role)
        view = self.geometry_of(scene).view
        columns = min(Phosphor.MAX_COLUMNS, int(view.width))
        rows = min(Phosphor.MAX_ROWS, int(view.height))
        colors = scene.colors
        setup = PhosphorSetup(
            Viewport(0, 0, columns, rows, view.t_start, view.t_stop, view.low, view.high),
            tuple((i.key, i.units_per_div, i.position, i.color.name()) for i in sorted(scene.items, key=lambda i: i.key)),
            display.interpolation,
            display.persistence == "infinite",
            max(0.02, display.persistence_seconds),
            display.color_grade,
            colors.dark,
            self.area.generation,
        )  # fmt: skip
        self.phosphor.configure(setup, self.area.running and not setup.infinite)

    def _place_notes(self, scene: Scene, layout: Layout) -> list[tuple[QRectF, str, QColor]]:
        """Small labels in the upper left corner: state, clipping, errors."""
        x, y = layout.view.left + 8, layout.view.top + 8
        box = self._readout_box(scene, layout)
        if box.isValid() and scene.corner == "top-left":
            y = box.bottom() + 8
        placed = []
        for text, color in self.area.notes(scene, self.role):
            box = chip_box(x, y, text, self.screen_painter.fonts)
            placed.append((box, text, QColor(color)))
            y = box.bottom() + 4
        return placed

    def _draw_notes(self, painter: QPainter, scene: Scene, notes: list[tuple[QRectF, str, QColor]]) -> None:
        screen = scene.colors.screen
        for box, text, ink in notes:
            draw_chip(painter, box.left(), box.top(), text, self.screen_painter.fonts, ink, faded(screen, 0.85),
                      mix(screen, ink, 0.6))  # fmt: skip

    def _draw_pointer(self, painter: QPainter, scene: Scene, layout: Layout) -> None:
        """Time and level under the pointer and the value of the active trace there."""
        view = layout.view
        if self._pointer is None or self._drag is not None or not view.rect.contains(self._pointer):
            return
        fonts, colors = self.screen_painter.fonts, scene.colors
        t = view.time(self._pointer.x())
        item = scene.item(scene.active)
        parts = [(format_si(t, "s"), QColor(colors.screen_text))]
        if item is not None:
            pointer = item.value(view.div(self._pointer.y()))
            value = C.value_at(item.trace, t, scene.settings.display.interpolation)
            parts.append((format_si(pointer, item.trace.unit), QColor(colors.screen_text)))
            parts.append((f"{item.key} {format_si(value, item.trace.unit)}", item.color))
            row = view.y(item.div(value)) if math.isfinite(value) else math.nan
            if view.top <= row <= view.bottom:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                painter.setPen(QPen(QColor(colors.cursor), 1.3))
                painter.drawEllipse(QPointF(self._pointer.x(), row), 3.5, 3.5)
        gap = 16
        cells = [max(fonts.width(text), fonts.width("-000.0 mV")) for text, _ in parts]
        x = view.right - sum(cells) - gap * (len(cells) - 1)
        area = QRectF(x - 8, 1, view.right - x + 8, fonts.line + 4)
        painter.fillRect(area, QColor(colors.window))
        painter.setFont(fonts.small)
        for (text, color), width in zip(parts, cells, strict=True):
            painter.setPen(color)
            painter.drawText(QRectF(x, area.top(), width, area.height()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, text)  # fmt: skip
            x += width + gap

    def _draw_message(self, painter: QPainter, scene: Scene, layout: Layout) -> None:
        """Large text in the middle when there is nothing to see."""
        message = self.area.message(scene) if self.role == "main" else None
        if message is None:
            return
        title, hint = message
        fonts, colors, view = self.screen_painter.fonts, scene.colors, layout.view
        heading = QGuiApplication.font()
        heading.setPointSizeF(heading.pointSizeF() * 1.5)
        heading.setBold(True)
        lines = hint.split("\n")
        width = min(view.width - 16, max(fonts.text_metrics.horizontalAdvance(line) for line in [*lines, title * 2]) + 48)  # fmt: skip
        step = fonts.text_metrics.height() + 3
        height = 2 * step + step * len(lines) + 28
        box = QRectF(0, 0, width, height)
        box.moveCenter(view.rect.center())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(colors.border), 1))
        painter.setBrush(faded(colors.panel, 0.94))
        painter.drawRoundedRect(box, 8, 8)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QColor(colors.text))
        painter.setFont(heading)
        painter.drawText(
            QRectF(box.left(), box.top() + 12, width, 2 * step), Qt.AlignmentFlag.AlignCenter, title
        )
        painter.setPen(QColor(colors.dim))
        painter.setFont(fonts.text)
        for index, line in enumerate(lines):
            row = QRectF(box.left(), box.top() + 14 + 2 * step + index * step, width, step)
            painter.drawText(row, Qt.AlignmentFlag.AlignCenter, line)

    def _draw_zoom_box(self, painter: QPainter, scene: Scene, view: Viewport) -> None:
        box = self._zoom_box(view)
        color = QColor(scene.colors.accent)
        painter.setPen(QPen(color, 1.2))
        painter.setBrush(faded(color, 0.15))
        painter.drawRect(box)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        text = f"{format_si(box.width() / view.width * view.duration, 's', 3)} wide"
        draw_chip(painter, box.left() + 4, box.top() + 4, text, self.screen_painter.fonts, color,
                  QColor(scene.colors.screen), color)  # fmt: skip

    def _zoom_box(self, view: Viewport) -> QRectF:
        """The drawn rectangle; a flat one stands for the full height."""
        box = QRectF(self._drag.start, self._drag.at).normalized().intersected(view.rect)
        if box.height() < 16:
            box.setTop(view.top)
            box.setBottom(view.bottom)
        return box

    def _readout_box(self, scene: Scene, layout: Layout) -> QRectF:
        box = self.screen_painter.readout_box(scene, layout)
        if self._drag is not None and self._drag.name == "readout" and not box.isEmpty():
            box.moveTopLeft(self._drag.at + self._drag.offset)
        return box

    # -- what is under the pointer -----------------------------------------------------

    def handle_position(self, name: str) -> QPointF:
        """Where a marker or cursor can be grabbed; tests and tutorials use it."""
        scene = self.scene()
        layout = self.geometry_of(scene)
        view = layout.view
        for marker in self.screen_painter.markers(scene, layout):
            if marker.name == name:
                return marker.area.center()
        if name in C.TIME_CURSORS + C.LEVEL_CURSORS:
            settings = scene.settings.cursors
            at = C.cursor_position(name, settings, view, scene.item(settings.source))
            middle = view.rect.center()
            return QPointF(at, middle.y() + 31) if name in C.TIME_CURSORS else QPointF(middle.x() + 31, at)
        if name.startswith("zoom:") and scene.zoom is not None:
            t = {"zoom:left": scene.zoom[0], "zoom:right": scene.zoom[1]}.get(name, sum(scene.zoom) / 2)
            return QPointF(view.x(t), view.rect.center().y())
        if name == "readout":
            return self._readout_box(scene, layout).center()
        raise KeyError(name)

    def handle_at(self, position: QPointF) -> tuple[str, str]:
        """Name and hint of what can be grabbed at ``position``, ("", "") for the background."""
        scene = self.scene()
        layout = self.geometry_of(scene)
        view = layout.view
        box = self._readout_box(scene, layout)
        if not box.isEmpty() and box.contains(position):
            return "readout", "Cursor readout. Drag it to another corner."
        for marker in reversed(self.screen_painter.markers(scene, layout)):
            if marker.area.adjusted(-2, -2, 2, 2).contains(position):
                if marker.name == "position" and self.role == "zoom":
                    return marker.name, "Trigger. Drag it to move the zoom window, double-click: centre."
                return "" if marker.name == "event" else marker.name, marker.hint
        if not view.rect.adjusted(-GRAB, 0, GRAB, 0).contains(position):
            return "", ""
        cursor = self._cursor_at(position, scene, view)
        if cursor:
            return cursor, "Cursor. Drag it; Ctrl: snap to edges and levels, Shift: move both."
        if scene.zoom is not None:
            x0, x1 = (view.x(t) for t in scene.zoom)
            for name, x in (("zoom:left", x0), ("zoom:right", x1)):
                if abs(position.x() - x) <= GRAB:
                    return name, "Border of the zoom window. Drag to change its width."
            if x0 < position.x() < x1:
                return "zoom:move", "Zoom window. Drag to move it."
        return "", ""

    @staticmethod
    def _cursor_at(position: QPointF, scene: Scene, view: Viewport) -> str:
        settings = scene.settings.cursors
        best, distance = "", GRAB
        for name in C.visible_cursors(settings.mode):
            at = C.cursor_position(name, settings, view, scene.item(settings.source))
            away = abs(at - (position.x() if name in C.TIME_CURSORS else position.y()))
            if away <= distance:
                best, distance = name, away
        return best

    def _trace_at(self, position: QPointF) -> str:
        """Key of the trace that is drawn within a few pixels of ``position``."""
        scene, view = self.scene(), self.viewport()
        reach = 6.0
        near = Viewport(0, view.top, 2 * reach, view.height, view.time(position.x() - reach),
                        view.time(position.x() + reach), view.low, view.high)  # fmt: skip
        best, distance = "", 8.0
        for item in scene.items:
            shape = shape_trace(item, near, TraceStyle(Interpolation.LINEAR), self.area.extremes)
            ys = [a for a in (shape.band or ()) if len(a)] + ([shape.line[1]] if shape.line else [])
            if not ys or not np.isfinite(np.concatenate(ys)).any():
                continue
            top, bottom = float(np.nanmin(np.concatenate(ys))), float(np.nanmax(np.concatenate(ys)))
            away = max(top - position.y(), position.y() - bottom, 0.0)
            if away < distance:
                best, distance = item.key, away
        return best

    # -- mouse -------------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        at = event.position()
        if event.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            return
        name, _ = self.handle_at(at)
        if event.button() == Qt.MouseButton.MiddleButton:
            name = ""
        if name.startswith("zero:"):
            self.area.active_channel = name[5:]
        inside = self.viewport().rect.contains(at)
        if not name:
            if not inside:
                return
            wants_box = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            name = "box" if wants_box and event.button() == Qt.MouseButton.LeftButton else "pan"
        self._start_drag(name, at)

    def _start_drag(self, name: str, at: QPointF) -> None:
        offset = QPointF()
        if name == "readout":
            scene = self.scene()
            offset = self._readout_box(scene, self.geometry_of(scene)).topLeft() - at
        elif name not in ("box", "pan", "zoom:move"):
            offset = self._tip(name) - at
        settings = self.area.settings
        window = self.area.zoom_window() if self.role == "zoom" or name.startswith("zoom:") else self.area.main_window()  # fmt: skip
        self._drag = Drag(name, at, offset, at, window, settings.trigger.position)
        if name in ("pan", "zoom:move"):
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.update()

    def _tip(self, name: str) -> QPointF:
        """The exact place a handle stands for, not where it was grabbed."""
        scene = self.scene()
        layout = self.geometry_of(scene)
        for marker in self.screen_painter.markers(scene, layout):
            if marker.name == name:
                return marker.tip
        return self.handle_position(name)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        at = event.position()
        if self._drag is not None and event.buttons() == Qt.MouseButton.NoButton:
            self.mouseReleaseEvent(event)  # the release went elsewhere, e.g. to a window that popped up
        if self._drag is None:
            self._pointer = at
            name, _ = self.handle_at(at)
            self._held = name if name != "zoom:move" else ""
            self.setCursor(self._cursor_shape(name, at))
            self.update()
            return
        drag = self._drag
        drag.at = at
        if not drag.moved and (at - drag.start).manhattanLength() < 3:
            return
        drag.moved = True
        self._drag_to(drag, at + drag.offset, event.modifiers())
        self.update()

    def _cursor_shape(self, name: str, at: QPointF) -> Qt.CursorShape:
        if name in C.TIME_CURSORS or name in ("position", "zoom:left", "zoom:right"):
            return Qt.CursorShape.SizeHorCursor
        if name in C.LEVEL_CURSORS or name.startswith(("zero:", "level")):
            return Qt.CursorShape.SizeVerCursor
        if name in ("zoom:move", "readout"):
            return Qt.CursorShape.OpenHandCursor
        return Qt.CursorShape.CrossCursor if self.viewport().rect.contains(at) else Qt.CursorShape.ArrowCursor

    def _drag_to(self, drag: Drag, at: QPointF, modifiers: Qt.KeyboardModifier) -> None:
        view, area = self.viewport(), self.area
        control = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        moved = (drag.at.x() - drag.start.x()) / view.width
        if drag.name == "pan":
            if self.role == "zoom":
                self._pan_zoom_view(drag, view)
            elif area.running:
                area.drafts.put({"trigger.position": min(1.0, max(0.0, round(drag.position + moved, 4)))})
            else:
                area.move_window(drag.window[0] - moved * view.duration)
        elif drag.name == "position":
            fraction = (at.x() - view.left) / view.width
            if self.role == "zoom":
                area.set_zoom_center((0.5 - fraction) * view.duration)
            elif not area.running:
                # The record stays where it is and the marker keeps to the trigger in it.
                area.move_window(-fraction * view.duration)
            else:
                fraction += area.settings.timebase.view_offset_s / view.duration
                area.drafts.put({"trigger.position": min(1.0, max(0.0, round(fraction, 4)))})
        elif drag.name.startswith("zero:"):
            div = min(FULL_HEIGHT[1], max(FULL_HEIGHT[0], view.div(at.y())))
            if control:
                div = round(2 * div) / 2
            elif abs(div) * view.pixels_per_div < 3:
                div = 0.0  # the centre line attracts
            else:
                div = round(div, 2)
            area.drafts.put({position_path(drag.name[5:]): div})
        elif drag.name.startswith("level"):
            self._drag_level(drag.name, view, at.y())
        elif drag.name in C.TIME_CURSORS + C.LEVEL_CURSORS:
            self._drag_cursor(drag, view, at, control, shift)
        elif drag.name.startswith("zoom:"):
            self._drag_zoom_range(drag, view, at, moved)

    def _pan_zoom_view(self, drag: Drag, view: Viewport) -> None:
        width = drag.window[1] - drag.window[0]
        moved = (drag.at.x() - drag.start.x()) / view.width
        self.area.set_zoom_center(sum(drag.window) / 2 - moved * width)
        low, high = self.area.zoom_divs
        if high - low < V_DIVS:
            step = (drag.at.y() - drag.start.y()) / view.pixels_per_div
            self.area.zoom_divs = _limited_divs(low + step, high + step)
            drag.start = QPointF(drag.start.x(), drag.at.y())

    def _drag_level(self, name: str, view: Viewport, y: float) -> None:
        scene = self.scene()
        for level in trigger_levels(scene.settings):
            if level.name == name:
                scale = scene.scale(level.source)
                div = min(view.high, max(view.low, view.div(y)))
                value = (div - trace_position(level.source, scene.settings)) * scale
                value -= self.screen_painter.baseline(scene, level.source)
                self.area.drafts.put({level.path: tidy(value, scale / view.pixels_per_div)})

    def _drag_cursor(self, drag: Drag, view: Viewport, at: QPointF, snap: bool, both: bool) -> None:
        scene = self.scene()
        cursors = scene.settings.cursors
        source = scene.item(cursors.source) or scene.item(scene.active)
        name, upright = drag.name, drag.name in C.TIME_CURSORS
        if upright:
            step = view.duration / view.width
            value = tidy(view.time(min(view.right, max(view.left, at.x()))), step)
        else:
            if source is None:
                return
            step = source.units_per_div / view.pixels_per_div
            value = tidy(source.value(view.div(min(view.bottom, max(view.top, at.y())))), step)
        if snap and source is not None:
            if drag.snapper is None:
                drag.snapper = C.Snapper(source.trace)
            value = drag.snapper.time(value, 16 * step) if upright else drag.snapper.level(value, 12 * step)
        changes = {f"cursors.{name}": value}
        if both:
            other = name[0] + ("2" if name[1] == "1" else "1")
            changes[f"cursors.{other}"] = getattr(cursors, other) + value - getattr(cursors, name)
        self.area.drafts.put(changes)

    def _drag_zoom_range(self, drag: Drag, view: Viewport, at: QPointF, moved: float) -> None:
        t0, t1 = drag.window
        if drag.name == "zoom:move":
            self.area.set_zoom_center(0.5 * (t0 + t1) + moved * view.duration)
            return
        t = view.time(min(view.right, max(view.left, at.x())))
        least = 4 * view.duration / view.width
        t0, t1 = (min(t, t1 - least), t1) if drag.name == "zoom:left" else (t0, max(t, t0 + least))
        self.area.set_zoom_window(t0, t1)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        drag, self._drag = self._drag, None
        if drag is None:
            return
        if drag.name == "box" and drag.moved:
            self._drag = drag
            view = self.viewport()
            box = self._zoom_box(view)
            self._drag = None
            if box.width() >= 8:
                self.area.zoom_to(view.time(box.left()), view.time(box.right()), view.div(box.bottom()), view.div(box.top()))  # fmt: skip
        elif drag.name == "readout" and drag.moved:
            self._drop_readout(drag)
        elif drag.name == "pan" and not drag.moved:
            key = self._trace_at(event.position())
            if key:
                self.area.active_channel = key
        self.area.drafts.flush()
        self.setCursor(self._cursor_shape(self.handle_at(event.position())[0], event.position()))
        self.update()

    def _drop_readout(self, drag: Drag) -> None:
        """Keep the readout in the corner next to where it was dropped."""
        scene = self.scene()
        box = self.screen_painter.readout_box(scene, self.geometry_of(scene))
        box.moveTopLeft(drag.at + drag.offset)
        middle, center = self.viewport().rect.center(), box.center()
        self.area.set_readout_corner(
            ("top" if center.y() < middle.y() else "bottom")
            + ("-left" if center.x() < middle.x() else "-right")
        )

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._drag = None
        name, _ = self.handle_at(event.position())
        lane = self.screen_painter.lanes.at(event.position()) if not name else None
        if name.startswith("zero:"):
            self.area.state.set(position_path(name[5:]), 0.0)
        elif name.startswith("level"):
            self.area.trigger_level_to_half()
        elif name == "position" and self.role == "zoom":
            self.area.set_zoom_center(0.0)
            self.area.drafts.flush()
        elif name == "position":
            self.area.trigger_to_center()
        elif name in C.TIME_CURSORS + C.LEVEL_CURSORS:
            self.area.place_cursors()
        elif lane is not None:
            half = 5 * max(lane.t_stop - lane.t_start, 1e-12)
            middle = 0.5 * (lane.t_start + lane.t_stop)
            self.area.zoom_to(middle - half, middle + half)
        elif not name or name == "zoom:move":
            self.area.reset_view(self.role)

    def wheelEvent(self, event: QWheelEvent) -> None:
        event.accept()
        delta, modifiers = event.angleDelta(), event.modifiers()
        view = self.viewport()
        sideways = delta.x() and abs(delta.x()) > abs(delta.y())
        if sideways or modifiers & Qt.KeyboardModifier.ShiftModifier:
            turned = delta.x() if sideways else delta.y()
            self.area.scroll(self.role, -turned / 120 * 0.5 * view.duration / H_DIVS)
            return
        self._wheel_rest += delta.y()
        steps = int(self._wheel_rest / 120)
        self._wheel_rest -= 120 * steps
        if not steps:
            return
        at = event.position()
        if modifiers & Qt.KeyboardModifier.ControlModifier:
            if self.role == "zoom":
                self.area.step_zoom_height(-steps, view.div(at.y()))
            else:
                self.area.step_vertical(-steps)
        elif self.role == "zoom":
            self.area.step_zoom(-steps, view.time(at.x()))
        else:
            self.area.step_timebase(-steps, anchor=view.time(at.x()))

    def leaveEvent(self, event: QEvent) -> None:
        self._pointer, self._held = None, ""
        self.update()

    def focusInEvent(self, event: QFocusEvent) -> None:
        self._reached_by_key = event.reason() in (
            Qt.FocusReason.TabFocusReason,
            Qt.FocusReason.BacktabFocusReason,
        )
        super().focusInEvent(event)
        self.update()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape and self._drag is not None:
            self._drag = None
            self.update()
        elif event.key() == Qt.Key.Key_Home:
            self.area.reset_view(self.role)
        elif event.key() in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            view = self.viewport()
            self.area.scroll(self.role, view.duration * (0.8 if event.key() == Qt.Key.Key_PageDown else -0.8))
        else:
            super().keyPressEvent(event)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        self._drag = None
        menu = self.area.context_menu(self, QPointF(event.pos()))
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.popup(event.globalPos())

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip and isinstance(event, QHelpEvent):
            at = QPointF(event.pos())
            hint = self.handle_at(at)[1]
            if not hint:
                found = self.screen_painter.lanes.at(at)
                hint = annotation_hint(found) if found is not None else ""
            if hint:
                QToolTip.showText(
                    event.globalPos(), hint, self, QRect(event.pos() - QPoint(6, 6), QSize(12, 12))
                )
            else:
                QToolTip.hideText()
            return True
        return super().event(event)


def _limited_divs(low: float, high: float) -> tuple[float, float]:
    """A vertical zoom range moved back onto the screen."""
    span = min(high - low, V_DIVS)
    low = min(max(low, FULL_HEIGHT[0]), FULL_HEIGHT[1] - span)
    return low, low + span


# --------------------------------------------------------------------------------------
# The whole area
# --------------------------------------------------------------------------------------


class ScopeArea(QWidget):
    """Centre of the main window: overview strip, main view and, if switched on, the zoom view."""

    active_channel_changed = Signal(str)
    auto_set_wanted = Signal()  # chosen in the context menu

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.extremes = ExtremeCache()
        self.drafts = Drafts(state, self)
        self.generation = 0  # of the persistence picture
        self._active = "CH1"
        self._zoom_divs = FULL_HEIGHT
        self._zoom_was_on = False
        self._items: tuple[tuple, tuple[str, ...], list[TraceItem]] | None = None
        self._scales = ScaleLookup(state.instrument)
        self._tapped = -1  # number of the last frame that came through the tap
        self._waiting_since: float | None = None
        self._corner = state.preference("scope/cursor_corner", CORNERS[0])
        self._axis_labels = state.preference("scope/axis_labels", True)

        self.main = ScopeView(self, "main")
        self.zoom = ScopeView(self, "zoom")
        self.overview = OverviewStrip(self)
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(5)
        self.splitter.addWidget(self.main)
        self.splitter.addWidget(self.zoom)
        self.splitter.setStretchFactor(0, 4)
        self.splitter.setStretchFactor(1, 5)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.overview)
        layout.addWidget(self.splitter, 1)

        self._wait_timer = QTimer(self)
        self._wait_timer.setSingleShot(True)
        self._wait_timer.timeout.connect(self.refresh)
        self.drafts.changed.connect(self.refresh)
        state.result.connect(self._show_result)
        state.run_state.connect(self._run_state_changed)
        state.settings_changed.connect(self._settings_changed)
        state.references_changed.connect(self._references_changed)
        state.mask_changed.connect(self._mask_changed)
        state.device_changed.connect(self.refresh)
        theme.notifier.changed.connect(self.refresh)
        self._workers = _Workers((self.main.phosphor, self.zoom.phosphor), self.extremes)
        self.destroyed.connect(self._workers.release)
        QApplication.instance().aboutToQuit.connect(self._workers.release)
        self._known_mask = state.instrument.mask
        self._settings_changed({"*"})

    # -- state -------------------------------------------------------------------------

    @property
    def settings(self) -> ScopeSettings:
        return self.drafts.settings

    @property
    def result(self) -> AnalysisResult | None:
        return self.state.latest

    @property
    def frame(self) -> Frame | None:
        return self.state.latest.frame if self.state.latest else None

    @property
    def running(self) -> bool:
        return self.state.instrument.running

    @property
    def active_channel(self) -> str:
        """The trace that Ctrl+wheel, the value axis and the pointer readout refer to."""
        return self._active

    @active_channel.setter
    def active_channel(self, key: str) -> None:
        if key != self._active and key in theme.current().traces:
            self._active = key
            self.active_channel_changed.emit(key)
            self.refresh()

    @property
    def zoom_divs(self) -> tuple[float, float]:
        """Vertical part of the screen that the zoom view shows, in divisions."""
        return self._zoom_divs

    @zoom_divs.setter
    def zoom_divs(self, value: tuple[float, float]) -> None:
        self._zoom_divs = value
        self.refresh()

    @property
    def keys(self) -> tuple[str, ...]:
        """Traces that are switched on, also those without data."""
        return tuple(shown_keys(self.settings, self.state.instrument.references))

    def items(
        self, colors: theme.Theme | None = None, keys: tuple[str, ...] | None = None
    ) -> list[TraceItem]:
        """The traces of the newest record with their present scale; at most one evaluation per change."""
        colors, keys = colors or theme.current(), self.keys if keys is None else keys
        parts = (self.result, self.settings, self._active, colors)
        known = self._items
        if known is None or known[1] != keys or any(a is not b for a, b in zip(known[0], parts, strict=True)):
            found = trace_items(self.result, self.settings, self.state.instrument, self._scales, self._active, colors, keys)  # fmt: skip
            self._items = known = parts, keys, found
        return known[2]

    def scene(self, role: str, *, colors: theme.Theme | None = None, phosphor: tuple[QImage, ...] = ()) -> Scene:  # fmt: skip
        settings, keys = self.settings, self.keys
        zoomed = settings.timebase.zoom_enabled
        return Scene(
            settings=settings,
            colors=colors or theme.current(),
            items=self.items(colors, keys),
            window=self.main_window() if role == "main" else self.zoom_window(),
            result=self.result,
            divs=FULL_HEIGHT if role == "main" else self._zoom_divs,
            active=self._active,
            scale=lambda key: self._scales(key, settings),
            keys=keys,
            mask=self.state.instrument.mask if settings.mask.enabled else None,
            lanes=(role == "zoom") == zoomed,
            axis_labels=self._axis_labels,
            phosphor=phosphor,
            zoom=self.zoom_window() if role == "main" and zoomed else None,
            zoom_divs=self._zoom_divs,
            corner=self._corner,
        )

    @Slot()
    def refresh(self, *_: object) -> None:
        for widget in (self.overview, self.main, self.zoom):
            widget.update()

    # -- events ------------------------------------------------------------------------

    def _show_result(self, result: AnalysisResult) -> None:
        self._return_to_record()
        self._feed_result(result)
        self.refresh()

    def _run_state_changed(self, state: RunState) -> None:
        if state is RunState.ARMED:
            # Triggers that come regularly also pass through ARMED; only a real wait is worth a message.
            self._waiting_since = self._waiting_since or time.monotonic()
            self._wait_timer.start(450)
        else:
            self._waiting_since = None
            self._wait_timer.stop()
        self.refresh()

    def _mask_changed(self, _: object) -> None:
        """Counters change with every record; only a new mask needs painting."""
        if self.state.instrument.mask is not self._known_mask:
            self._known_mask = self.state.instrument.mask
            self.refresh()

    def _references_changed(self, _: str) -> None:
        self._check_active()
        self.refresh()

    def _check_active(self) -> None:
        """The active trace has to be one of those on the screen."""
        keys = self.keys
        if keys and self._active not in keys:
            self.active_channel = keys[0]

    def _settings_changed(self, changed: set[str]) -> None:
        self.drafts.forget(changed)
        prefixes = {path.partition(".")[0] for path in changed if not path.startswith(VIEW_PATHS)}
        if prefixes & {"*", "ch1", "ch2", "timebase", "trigger", "acquisition", "math"}:
            self.generation += 1
        if prefixes & {"*", "display"}:
            self._watch_records()
        self._check_zoom(bool(changed & {"*", "timebase.seconds_per_div"}))
        if any(path.startswith("timebase.zoom") for path in changed):
            self._follow_zoom()
        for path in changed:
            if path.startswith("trigger.level") and self.isVisible():
                self.main.flash(path.partition(".")[2])
        if "cursors.mode" in changed:
            self._bring_cursors_into_view()
        self._check_active()
        self.refresh()

    def _check_zoom(self, rescaled: bool) -> None:
        """Show or hide the zoom view; give it a useful range when it opens or the time per division changes."""
        zoomed = self.settings.timebase.zoom_enabled
        self.zoom.setVisible(zoomed)
        if zoomed and (rescaled or not self._zoom_was_on):
            t0, t1 = self.main_window()
            first, last = (t0, t1) if self.running else self.overview_span()
            a, b = self.zoom_window()
            half = 0.5 * (b - a)
            changes: dict[str, float] = {}
            if b <= first or a >= last or b - a >= t1 - t0:
                # The stored range has nothing to do with this record: take a tenth around the trigger.
                changes["timebase.zoom_center"] = 0.0 if t0 < 0.0 < t1 else 0.5 * (t0 + t1)
                changes["timebase.zoom_seconds_per_div"] = step_125((t1 - t0) / H_DIVS / 10, 0)
            elif a < first or b > last:
                center = min(max(0.5 * (a + b), first + half), last - half)
                changes["timebase.zoom_center"] = tidy(center, half / 1000)
            if changes:
                self._zoom_was_on = True
                self.state.set_many(changes)
        if not zoomed:
            self._zoom_divs = FULL_HEIGHT
        self._zoom_was_on = zoomed

    def _bring_cursors_into_view(self) -> None:
        """Cursors that were switched on far outside the screen would seem to be missing."""
        settings = self.settings
        t0, t1 = self.main_window()
        cursors = settings.cursors
        changes: dict[str, Any] = {}
        if cursors.mode != "off" and cursors.source not in self.keys:
            changes["cursors.source"] = self._active
        shown = C.visible_cursors(cursors.mode)
        margin = 0.01 * (t1 - t0)  # a line on the frame cannot be seen
        if "t1" in shown and not all(t0 + margin <= t <= t1 - margin for t in (cursors.t1, cursors.t2)):
            changes |= C.standard_times(settings)
        if "y1" in shown:
            source = changes.get("cursors.source", cursors.source)
            scale, position = self._scales(source, settings), trace_position(source, settings)
            divs = [y / scale + position for y in (cursors.y1, cursors.y2)]
            if not all(FULL_HEIGHT[0] <= d <= FULL_HEIGHT[1] for d in divs):
                changes |= self._default_levels(source)
        if changes:
            self.state.set_many(changes)

    def _default_levels(self, source: str) -> dict[str, float]:
        scale, position = self._scales(source, self.settings), trace_position(source, self.settings)
        return {
            "cursors.y1": tidy((-2 - position) * scale, scale / 100),
            "cursors.y2": tidy((2 - position) * scale, scale / 100),
        }

    # -- persistence -------------------------------------------------------------------

    def _watch_records(self) -> None:
        """Persistence collects every trigger, not only the records that reach the screen."""
        wanted, workers = self.settings.display.persistence != "off", self._workers
        if wanted and workers.remove_tap is None:
            workers.remove_tap = self.state.instrument.engine.add_frame_tap(self._feed_frame)
        elif not wanted and workers.remove_tap is not None:
            workers.remove_tap()
            workers.remove_tap = None
            self.main.phosphor.configure(None, False)
            self.zoom.phosphor.configure(None, False)

    def _feed_frame(self, frame: Frame) -> None:
        """Runs on the engine thread."""
        self._tapped = frame.seq
        for view in (self.main, self.zoom):
            view.phosphor.feed(frame.traces)

    def _feed_result(self, result: AnalysisResult) -> None:
        """Math traces exist only here, and so does everything that is shown from the history or a file."""
        if self.settings.display.persistence == "off":
            return
        traces = result.frame.traces
        if result.frame.seq <= self._tapped and self.running:
            traces = {key: trace for key, trace in traces.items() if key not in CHANNELS}
        for view in (self.main, self.zoom):
            view.phosphor.feed(traces, result.frame.seq)  # a stopped record comes again and again

    def clear_persistence(self) -> None:
        """Start the persistence picture anew."""
        self.generation += 1
        self.refresh()

    # -- time window -------------------------------------------------------------------

    def main_window(self) -> tuple[float, float]:
        """Time range of the main view in seconds."""
        return shown_window(self.settings)

    def zoom_window(self) -> tuple[float, float]:
        timebase = self.settings.timebase
        half = 0.5 * H_DIVS * timebase.zoom_seconds_per_div
        return timebase.zoom_center - half, timebase.zoom_center + half

    def record_span(self) -> tuple[float, float] | None:
        """Time range for which there are data."""
        frame = self.frame
        traces = [t for t in frame.traces.values() if len(t.y)] if frame else []
        traces = [t for t in traces if t.name in CHANNELS] or traces
        if not traces:
            return None
        return min(t.t0 for t in traces), max(t.t0 + len(t.y) * t.dt for t in traces)

    def overview_span(self) -> tuple[float, float]:
        """What the overview strip shows: the record and the present window."""
        t0, t1 = self.main_window()
        span = self.record_span()
        return (min(t0, span[0]), max(t1, span[1])) if span else (t0, t1)

    @property
    def view_moved(self) -> bool:
        """The main view was moved away from the trigger position."""
        timebase = self.settings.timebase
        return abs(timebase.view_offset_s) > 1e-9 * timebase.seconds_per_div

    def _offset_at(self, t_start: float, seconds_per_div: float) -> float:
        """View offset with which the main view begins at ``t_start``, or as near to it as there are data."""
        span, duration = self.record_span(), H_DIVS * seconds_per_div
        if span is None:
            return 0.0
        home = -duration * self.settings.trigger.position  # the border while the view is not moved
        ends = span[0] - home, span[1] - (home + duration)
        # A record that fits the screen has a few samples more.  They are nothing to scroll to.
        low, high = (0.0 if abs(end) < 0.01 * duration else end for end in (min(0.0, *ends), max(0.0, *ends)))
        # Stopped, half a screen beyond the ends is allowed, so that every sample can be centred.
        spare = 0.0 if self.running else 0.5 * duration
        return tidy(min(max(t_start - home, low - spare), high + spare), 1e-7 * duration)

    def _return_to_record(self) -> None:
        """Move the main view back if it is beside the newest record, because that is shorter, say.

        Records of the same length differ by parts of a sample.  That is no reason to change a setting.
        """
        timebase = self.settings.timebase
        offset = self._offset_at(self.main_window()[0], timebase.seconds_per_div)
        if abs(offset - timebase.view_offset_s) > 0.1 * timebase.seconds_per_div:
            self.drafts.put({"timebase.view_offset_s": offset})

    def move_window(self, t_start: float) -> None:
        """Let the main view begin at ``t_start``, as far as there are data."""
        offset = self._offset_at(t_start, self.settings.timebase.seconds_per_div)
        self.drafts.put({"timebase.view_offset_s": offset})

    def center_on(self, t: float) -> None:
        """Show the instant ``t`` in the middle of the main view."""
        self.move_window(t - 0.5 * H_DIVS * self.settings.timebase.seconds_per_div)

    def scroll(self, role: str, seconds: float) -> None:
        """Move a view by ``seconds``.  While running, the main view can only move within a long record."""
        if role == "zoom":
            self.set_zoom_center(self.settings.timebase.zoom_center + seconds)
        else:
            self.move_window(self.main_window()[0] + seconds)

    def show_range(self, t_start: float, t_stop: float, *, snap: bool = False) -> None:
        """Fill the main view with a time range.  ``snap`` rounds to a 1-2-5 step that holds it."""
        scale = max(SECONDS_PER_DIV[0], min(SECONDS_PER_DIV[-1], (t_stop - t_start) / H_DIVS))
        if snap:
            scale = next((s for s in SECONDS_PER_DIV if s >= scale * 0.999), SECONDS_PER_DIV[-1])
        else:
            scale = float(f"{scale:.4g}")
        if not self.running:
            self.drafts.put({"timebase.seconds_per_div": scale, "timebase.view_offset_s": self._offset_at(t_start, scale)})  # fmt: skip
            return
        duration = scale * H_DIVS
        changes = {
            "timebase.seconds_per_div": scale,
            "trigger.position": min(1.0, max(0.0, round(-t_start / duration, 4))),
            "timebase.view_offset_s": 0.0,
        }
        if not -duration <= t_start <= 0.0:  # with the trigger off the screen, the view itself has to move
            changes["timebase.view_offset_s"] = tidy(
                t_start + changes["trigger.position"] * duration, 1e-7 * duration
            )
        self.drafts.put(changes)

    def show_whole_record(self) -> None:
        span = self.record_span()
        if self.running or span is None:
            self.reset_view()
            return
        self.show_range(*span)

    def reset_view(self, role: str = "main") -> None:
        """Back to the trigger; in the zoom view also back to the full height."""
        if role == "zoom":
            self._zoom_divs = FULL_HEIGHT
            self.set_zoom_center(0.0)
        self.drafts.put({"timebase.view_offset_s": 0.0})
        self.drafts.flush()

    # -- scales ------------------------------------------------------------------------

    def step_timebase(self, steps: int, *, fine: bool = False, anchor: float | None = None) -> None:
        """Change the time per division; positive steps show more time.

        ``anchor`` is an instant that keeps its place on the screen.  While running this is always the
        trigger, because the next record is taken around it.
        """
        settings = self.settings
        old = settings.timebase.seconds_per_div
        new = _stepped(old, steps, SECONDS_PER_DIV, fine)
        if new == old:
            return
        if self.running:
            self.drafts.put({"timebase.seconds_per_div": new})
            return
        t0, t1 = self.main_window()
        if anchor is None:
            anchor = 0.0 if t0 <= 0.0 <= t1 else 0.5 * (t0 + t1)
        share = (anchor - t0) / (t1 - t0)
        offset = self._offset_at(anchor - share * new * H_DIVS, new)
        self.drafts.put({"timebase.seconds_per_div": new, "timebase.view_offset_s": offset})

    def step_vertical(self, steps: int, *, fine: bool = False, key: str = "") -> None:
        """Change the scale of a trace, by default the active one; positive steps show more volts."""
        key = key or self._active
        old = self.settings.channel(key).volts_per_div if key in CHANNELS else self._scales(key, self.settings)  # fmt: skip
        sequence = VOLTS_PER_DIV if key in CHANNELS else tuple(
            float(f"{m}e{e}") for e in range(-12, 13) for m in (1, 2, 5)
        )  # fmt: skip
        self.drafts.put({scale_path(key): _stepped(old, steps, sequence, fine)})

    def trigger_to_center(self) -> None:
        """As much time before the trigger as after it."""
        self.drafts.put({"trigger.position": 0.5, "trigger.delay_s": 0.0, "timebase.view_offset_s": 0.0})
        self.drafts.flush()

    def trigger_level_to_half(self) -> None:
        """Trigger level to the middle of the signal; two levels go to a quarter and three quarters."""
        scene = self.scene("main")
        changes = {}
        wanted = trigger_levels(scene.settings)
        for level in wanted:
            trace = self.frame.traces.get(level.source) if self.frame else None
            if trace is None or not np.isfinite(trace.y).any():
                text = f"There is no waveform of {level.source} to find the middle of."
                self.state.message.emit(text, 5000)
                return
            shown = trace.slice(*self.main_window())  # a stopped record goes far beyond the screen
            trace = shown if np.isfinite(shown.y).any() else trace
            value = level_50_percent(trace.y)
            if len(wanted) == 2 and scene.settings.trigger.type in TWO_LEVELS:
                base, top = levels(trace.y[:: max(1, len(trace.y) // 200_000)])
                value = base + (0.75 if level.name == "level" else 0.25) * (top - base)
            if math.isfinite(value):
                value -= self.main.screen_painter.baseline(scene, level.source)
                changes[level.path] = tidy(value, scene.scale(level.source) / 100)
        self.state.set_many(changes)

    # -- zoom --------------------------------------------------------------------------

    def toggle_zoom(self) -> None:
        self.state.set("timebase.zoom_enabled", not self.settings.timebase.zoom_enabled)

    def set_zoom_center(self, t: float) -> None:
        """Move the zoom window within the record."""
        width = H_DIVS * self.settings.timebase.zoom_seconds_per_div
        t0, t1 = self.overview_span()
        self.drafts.put({"timebase.zoom_center": tidy(min(max(t, t0), t1), width / 2000)})
        self._follow_zoom()

    def _follow_zoom(self) -> None:
        """Take the main view of a stopped record along when the zoom window leaves it."""
        if self.running or not self.settings.timebase.zoom_enabled:
            return
        t0, t1 = self.main_window()
        a, b = self.zoom_window()
        if b - a > t1 - t0:
            return
        if a < t0:
            self.move_window(a)
        elif b > t1:
            self.move_window(b - (t1 - t0))

    def set_zoom_window(self, t_start: float, t_stop: float) -> None:
        scale = max(1e-10, float(f"{(t_stop - t_start) / H_DIVS:.4g}"))
        center = tidy(0.5 * (t_start + t_stop), scale / 200)
        self.drafts.put({"timebase.zoom_center": center, "timebase.zoom_seconds_per_div": scale})

    def zoom_to(
        self, t_start: float, t_stop: float, low: float = FULL_HEIGHT[0], high: float = FULL_HEIGHT[1]
    ) -> None:
        """Open the zoom view on a part of the screen, given in seconds and divisions."""
        self._zoom_was_on = True  # the range is chosen, do not replace it
        self.drafts.put({"timebase.zoom_enabled": True})
        self.set_zoom_window(t_start, t_stop)
        self.drafts.flush()
        self.zoom_divs = _limited_divs(low, high)

    def step_zoom(self, steps: int, anchor: float) -> None:
        """Change the scale of the zoom view around the instant ``anchor``."""
        settings = self.settings
        old = settings.timebase.zoom_seconds_per_div
        sequence = tuple(float(f"{m}e{e}") for e in range(-10, 4) for m in (1, 2, 5))
        new = min(_stepped(old, steps, sequence, False), settings.timebase.seconds_per_div)
        center = anchor + (settings.timebase.zoom_center - anchor) * new / old
        self.drafts.put(
            {"timebase.zoom_seconds_per_div": new, "timebase.zoom_center": tidy(center, new / 200)}
        )

    def step_zoom_height(self, steps: int, anchor: float) -> None:
        """Magnify the zoom view vertically around the division ``anchor``."""
        low, high = self._zoom_divs
        old = high - low
        new = min(float(V_DIVS), max(0.08, V_DIVS * step_125(old / V_DIVS, steps)))
        share = (anchor - low) / old
        self.zoom_divs = _limited_divs(anchor - share * new, anchor + (1 - share) * new)

    # -- cursors -----------------------------------------------------------------------

    def place_cursors(self) -> None:
        """Bring the cursors back to their standard places on the screen."""
        settings = self.settings
        source = settings.cursors.source if settings.cursors.source in self.keys else self._active
        self.state.set_many(
            {"cursors.source": source} | C.standard_times(settings) | self._default_levels(source)
        )

    def set_readout_corner(self, corner: str) -> None:
        self._corner = corner if corner in CORNERS else CORNERS[0]
        self.state.preferences.setValue("scope/cursor_corner", self._corner)
        self.refresh()

    def set_axis_labels(self, on: bool) -> None:
        self._axis_labels = on
        self.state.preferences.setValue("scope/axis_labels", on)
        self.refresh()

    # -- texts on the screen -----------------------------------------------------------

    def message(self, scene: Scene) -> tuple[str, str] | None:
        """Title and hint for an empty screen."""
        state = self.state.state
        if scene.result is None or not scene.result.frame.traces:
            if self.state.instrument.reconnecting:
                return "Scope unplugged", "Plug it in again to go on, all settings are kept."
            if self.state.instrument.device is None:
                return "No signal source", "Connect the scope, or choose the demo device in the device menu."
            if state is RunState.STOPPED:
                return "Ready", "Press Space to run or Enter for a single record."
        if not scene.keys:
            return "All channels are off", "Press 1 or 2 to switch a channel on."
        return None

    def notes(self, scene: Scene, role: str) -> list[tuple[str, str]]:
        """Short remarks with their colours, most important first."""
        colors, found = scene.colors, []
        if role == "zoom":
            timebase = scene.settings.timebase
            factor = timebase.seconds_per_div / timebase.zoom_seconds_per_div
            text = f"Zoom ×{factor:.3g}, {format_compact(timebase.zoom_seconds_per_div, 's')}/div"
            span = scene.divs[1] - scene.divs[0]
            if span < V_DIVS:
                item = scene.item(scene.active)
                scale = scene.scale(scene.active) * span / V_DIVS
                text += f", {format_compact(float(f'{scale:.3g}'), item.trace.unit if item else 'V')}/div"
            return [(text, colors.accent)]
        state = self.state.state
        if self.state.instrument.reconnecting and scene.result is not None:
            found.append(("Scope unplugged, waiting for it to come back", colors.error))
        elif state is RunState.DISCONNECTED and scene.result is not None:
            found.append(("No signal source", colors.dim))
        elif state is RunState.ERROR:
            found.append(("! Stopped by an error. Press Space to try again", colors.error))
        elif state is RunState.STOPPED and scene.result is not None:
            found.append(("Stopped", colors.error))
        elif self._waiting_since is not None and time.monotonic() - self._waiting_since > 0.4:
            found.append(("Waiting for trigger. T forces one, Ctrl+T sets the level to 50 %", colors.trigger))
        if self.view_moved and scene.result is not None:
            away = 0.5 * sum(self.main_window())
            found.append((f"Centre at {format_si(away, 's')}, double-click to go back", colors.accent))
        for item in scene.items:
            if item.trace.clipped_low or item.trace.clipped_high:
                found.append((f"! {item.key} clipped, the input range is exceeded", colors.error))
        if scene.result is not None:
            if scene.result.frame.overrun:
                found.append(("! Samples were lost in this record", colors.warn))
            for key in scene.keys:
                if key in scene.result.errors:
                    found.append((f"! {key}: {scene.result.errors[key]}", colors.warn))
            if scene.mask is not None and scene.result.mask is not None and scene.result.mask.valid:
                outcome = scene.result.mask
                if not outcome.passed:
                    places = len(outcome.ranges)
                    found.append(
                        (f"✕ Mask violated in {places} place{'s' if places != 1 else ''}", colors.error)
                    )
                else:
                    found.append(("✓ Mask passed", colors.ok))
        return found

    # -- context menu ------------------------------------------------------------------

    def context_menu(self, view: ScopeView, at: QPointF) -> QMenu:
        """The menu for a point on one of the views."""
        settings, menu = self.settings, QMenu(self)
        menu.setToolTipsVisible(True)
        state, scope = self.state, self.state.instrument

        def add(parent: QMenu, text: str, action: Callable[[], object], hint: str, *, on: bool | None = None, enabled: bool = True) -> QAction:  # fmt: skip
            entry = parent.addAction(text)
            entry.setToolTip(hint)
            entry.setEnabled(enabled)
            if on is not None:
                entry.setCheckable(True)
                entry.setChecked(on)
            entry.triggered.connect(lambda _=False: action())
            return entry

        def choice(title: str, hint: str, path: str, entries: dict[Any, str]) -> QMenu:
            sub = menu.addMenu(title)
            sub.setToolTipsVisible(True)
            group = QActionGroup(sub)
            for value, text in entries.items():
                group.addAction(
                    add(sub, text, partial(state.set, path, value), f"{hint}: {text.lower()}", on=state.get(path) == value)
                )  # fmt: skip
            return sub

        connected = scope.device is not None
        port = view.viewport()
        if self.running:
            add(menu, "Stop", scope.stop, "Freeze the record (Space)")
        else:
            add(menu, "Run", scope.run, "Acquire continuously (Space)", enabled=connected)
        add(menu, "Single", scope.single, "Acquire one record (Enter)", enabled=connected)
        add(menu, "Force trigger", scope.force_trigger, "Take a record now (T)", enabled=connected)
        add(
            menu,
            "Auto set",
            self.auto_set_wanted.emit,
            "Find a useful set-up for the signals (Ctrl+A)",
            enabled=connected,
        )
        menu.addSeparator()
        if port.rect.contains(at):
            t, div = port.time(at.x()), port.div(at.y())
            here = menu.addMenu("Put here")
            here.setToolTipsVisible(True)
            for level in trigger_levels(settings):
                add(here, f"Trigger level {level.text if level.text != 'T' else ''}".strip(),
                    partial(self._level_here, level, div), f"Trigger where the pointer is, on {level.source}")  # fmt: skip
            for name in ("1", "2"):
                add(here, f"Cursor {name}", partial(self._cursor_here, name, t, div),
                    f"Move cursor {name} to the pointer and switch the cursors on")  # fmt: skip
            add(here, "Centre of the view", partial(self.center_on, t), "Show this instant in the middle",
                enabled=not self.running)  # fmt: skip
        add(menu, "Trigger level to 50 %", self.trigger_level_to_half, "Middle of the signal (Ctrl+T)")
        add(menu, "Trigger to centre", self.trigger_to_center, "Equal time before and after the trigger (Ctrl+H)")  # fmt: skip
        add(menu, "Show the whole record", self.show_whole_record, "Fit the stopped record to the screen",
            enabled=not self.running and self.record_span() is not None)  # fmt: skip
        add(menu, "Reset the view", partial(self.reset_view, view.role), "Back to the trigger (Home)")
        menu.addSeparator()
        choice("Cursors", "Cursors (C)", "cursors.mode", C.MODES)
        add(menu, "Zoom view", self.toggle_zoom, "Magnify a part of the record (Z). Shift+drag chooses it.",
            on=settings.timebase.zoom_enabled)  # fmt: skip
        choice("Curve", "Draw between samples", "display.interpolation",
               {Interpolation.SINC: "Sin(x)/x", Interpolation.LINEAR: "Lines", Interpolation.STEP: "Steps",
                Interpolation.DOTS: "Dots"})  # fmt: skip
        fading = choice("Persistence", "Persistence (F9)", "display.persistence",
                        {"off": "Off", "phosphor": "Phosphor", "infinite": "Infinite"})  # fmt: skip
        fading.addSeparator()
        add(fading, "Clear", self.clear_persistence, "Forget the older traces",
            enabled=settings.display.persistence != "off")  # fmt: skip
        choice("Grid", "Grid", "display.grid", {"full": "Full", "half": "Marks", "cross": "Axes", "none": "Frame only"})  # fmt: skip
        add(menu, "Axis labels", partial(self.set_axis_labels, not self._axis_labels),
            "Numbers beside and below the grid", on=self._axis_labels)  # fmt: skip
        shown = settings.display.show_measurements
        add(menu, "Measurements on the screen", partial(state.set, "display.show_measurements", not shown),
            "Strip below the grid", on=shown)  # fmt: skip
        menu.addSeparator()
        stores = menu.addMenu(f"Store {self._active} as reference")
        stores.setToolTipsVisible(True)
        trace = self.frame.traces.get(self._active) if self.frame else None
        stores.setEnabled(trace is not None)
        for n in range(1, 5):
            text = f"REF{n}" + (", replaces the present one" if f"REF{n}" in scope.references else "")
            add(
                stores,
                text,
                partial(self._store_reference, f"REF{n}"),
                "Keep a copy of this trace on the screen",
            )
        add(menu, "Copy image", self.copy_image, "Picture with all scales to the clipboard")
        add(menu, "Save image…", self.save_image, "PNG or SVG file (F12)")
        return menu

    def _level_here(self, level: TriggerLevel, div: float) -> None:
        scene = self.scene("main")
        scale = scene.scale(level.source)
        value = (div - trace_position(level.source, scene.settings)) * scale
        value -= self.main.screen_painter.baseline(scene, level.source)
        self.state.set(level.path, tidy(value, scale / 100))

    def _cursor_here(self, name: str, t: float, div: float) -> None:
        settings = self.settings
        mode = settings.cursors.mode
        t0, t1 = self.main_window()
        source = settings.cursors.source
        scale = self._scales(source, settings)
        value = (div - trace_position(source, settings)) * scale
        changes: dict[str, Any] = {
            f"cursors.t{name}": tidy(t, (t1 - t0) / 1000),
            f"cursors.y{name}": tidy(value, scale / 100),
        }
        if mode == "off":
            changes["cursors.mode"] = "time"
        self.state.set_many(changes)

    def _store_reference(self, key: str) -> None:
        trace = self.frame.traces.get(self._active) if self.frame else None
        if trace is None:
            return
        index = int(key[3:]) - 1
        self.state.instrument.store_reference(key, trace)
        self.state.set_many(
            {
                f"references.{index}.visible": True,
                f"references.{index}.units_per_div": self._scales(self._active, self.settings),
                f"references.{index}.position_div": trace_position(self._active, self.settings),
                f"references.{index}.time_offset_s": 0.0,
            }
        )

    # -- images ------------------------------------------------------------------------

    def copy_image(self) -> None:
        QGuiApplication.clipboard().setImage(self.render_image(1280, 800, scale=1.5))
        self.state.message.emit("Image copied", 3000)

    def save_image(self) -> None:
        """Ask for a file name and save a picture with all scales."""
        filters = "PNG image (*.png);;SVG drawing (*.svg)"
        path = ask_save_path(self.state, self, "Save image", f"Scope {timestamp()}.png", filters)
        if path is None:
            return
        if path.suffix.lower() not in (".png", ".svg"):
            path = path.with_name(path.name + ".png")
        try:
            if path.suffix.lower() == ".svg":
                self.render_svg(path)
            elif not self.render_image(1280, 800, scale=2.0).save(str(path)):
                raise OSError(f"{path} could not be written.")
        except OSError as error:
            self.state.error.emit(
                paths.FileError(str(error), "Choose another folder or check the free space.")
            )
            return
        self.state.message.emit(f"Saved {path}", 6000)

    def render_image(self, width: int, height: int, theme_name: str | None = None, scale: float = 1.0) -> QImage:  # fmt: skip
        """Picture of ``width`` x ``height`` units with a caption that states all scales.

        ``scale`` multiplies the resolution (2.0 for print), not the size of the text relative to the picture.
        ``theme_name`` "print" gives a white background.
        """
        colors = theme.THEMES.get(theme_name or "", theme.current())
        image = QImage(
            max(1, round(width * scale)), max(1, round(height * scale)), QImage.Format.Format_RGB32
        )
        image.fill(QColor(colors.window))
        image.setDevicePixelRatio(scale)
        with QPainter(image) as painter:
            for screen, scene, area in self._export_parts(colors, width, height, painter):
                layout = screen.layout(scene, area.width(), area.height())
                size = QSize(math.ceil(area.width()), math.ceil(area.height()))
                painter.save()
                painter.translate(area.topLeft())
                screen.picture(scene, layout, size, scale).show(painter, scale)
                screen.draw_over(painter, scene, layout)
                self._draw_export_readout(painter, screen, scene, layout)
                painter.restore()
        image.setDevicePixelRatio(1.0)
        return image

    def render_svg(self, path: str | Path, width: int = 1280, height: int = 800, theme_name: str | None = None) -> None:  # fmt: skip
        """The same picture as an SVG file."""
        from PySide6.QtSvg import QSvgGenerator  # rarely needed, and it pulls in another library

        colors = theme.THEMES.get(theme_name or "", theme.current())
        generator, buffer = QSvgGenerator(), QBuffer()
        generator.setOutputDevice(buffer)
        generator.setSize(QSize(width, height))
        generator.setResolution(self.logicalDpiY())  # that of the font metrics, or texts get another size
        generator.setViewBox(QRect(0, 0, width, height))
        generator.setTitle("Oscilloscope screen")
        with QPainter(generator) as painter:
            painter.fillRect(QRectF(0, 0, width, height), QColor(colors.window))
            for screen, scene, area in self._export_parts(colors, width, height, painter):
                layout = screen.layout(scene, area.width(), area.height())
                painter.save()
                painter.translate(area.topLeft())
                screen.draw_vectors(painter, scene, layout)
                self._draw_export_readout(painter, screen, scene, layout)
                painter.restore()
        # The file names the fonts of this computer; elsewhere any font of fixed width will do.
        text = bytes(buffer.data().data()).decode("utf-8")
        text = re.sub(r'font-family="([^"]*Mono[^"]*)"', r'font-family="\1,monospace"', text)
        Path(path).write_text(text, encoding="utf-8")

    def _export_parts(
        self, colors: theme.Theme, width: float, height: float, painter: QPainter
    ) -> list[tuple[Screen, Scene, QRectF]]:
        """Paint the caption and divide the rest among the views."""
        main = self.scene("main", colors=colors, phosphor=self._phosphor_images(self.main, colors))
        caption = self._draw_caption(painter, main, width, height)
        room = height - caption
        if not self.settings.timebase.zoom_enabled:
            return [(Screen(self.extremes), main, QRectF(0, 0, width, room))]
        zoom = self.scene("zoom", colors=colors, phosphor=self._phosphor_images(self.zoom, colors))
        upper = math.floor(0.45 * room)
        return [
            (Screen(self.extremes), main, QRectF(0, 0, width, upper)),
            (Screen(self.extremes), zoom, QRectF(0, upper, width, room - upper)),
        ]

    def _phosphor_images(self, view: ScopeView, colors: theme.Theme) -> tuple[QImage, ...]:
        """The persistence picture of a view in the colours of ``colors``: those of the screen end in white."""
        if colors is theme.current():
            return tuple(view.phosphor.images)
        names = {key: theme.trace_color(self.settings, key, colors).name() for key in colors.traces}
        return tuple(view.phosphor.images_in(names, colors.dark))

    @staticmethod
    def _draw_export_readout(painter: QPainter, screen: Screen, scene: Scene, layout: Layout) -> None:
        box = screen.readout_box(scene, layout)
        if not box.isEmpty():
            screen.draw_readout(painter, scene, box)

    def _draw_caption(self, painter: QPainter, scene: Scene, width: float, height: float) -> float:
        """Lines with all scales at the lower border; returns their height."""
        fonts, colors = Fonts(), scene.colors
        entries = caption_entries(scene)
        gap, limit = 18, width - 16
        lines: list[list[tuple[str, str, float]]] = [[]]
        used = 0.0
        for text, key in entries:
            size = fonts.width(text) + (12 if key else 0)
            if lines[-1] and used + size > limit:
                lines.append([])
                used = 0.0
            lines[-1].append((text, key, size))
            used += size + gap
        pitch = fonts.line + 4
        total = pitch * len(lines) + 10
        top = height - total
        painter.fillRect(QRectF(0, top, width, total), QColor(colors.panel))
        painter.fillRect(QRectF(0, top, width, 1), QColor(colors.border))
        painter.setFont(fonts.small)
        for row, line in enumerate(lines):
            x, y = 8.0, top + 6 + row * pitch
            for text, key, size in line:
                if key:
                    painter.fillRect(QRectF(x, y + 0.5 * fonts.line - 4, 8, 8), theme.trace_color(scene.settings, key, colors))  # fmt: skip
                painter.setPen(QColor(colors.text))
                painter.drawText(QPointF(x + (12 if key else 0), y + fonts.small_metrics.ascent()), text)
                x += size + gap
        return total


class _Workers:
    """Threads and callbacks outside the widget tree.

    They have to end with the widget and before the application does, or they would talk to deleted objects.
    """

    def __init__(self, phosphors: tuple[Phosphor, ...], extremes: ExtremeCache) -> None:
        self.remove_tap: Callable[[], None] | None = None
        self._phosphors = phosphors
        self._extremes = extremes

    def release(self, *_: object) -> None:
        if self.remove_tap is not None:
            self.remove_tap()
            self.remove_tap = None
        for phosphor in self._phosphors:
            phosphor.close()
        self._extremes.close()


def _stepped(value: float, steps: int, sequence: tuple[float, ...], fine: bool) -> float:
    """Next value of a 1-2-5 sequence, or a change of about a tenth per step."""
    if not fine:
        # From a value between two steps the first one leads to the neighbour in that direction.
        closest = step_125(value, 0, sequence)
        if steps > 0 and closest > value * 1.001:
            steps -= 1
        elif steps < 0 and closest < value * 0.999:
            steps += 1
        return step_125(value, steps, sequence)
    return min(sequence[-1], max(sequence[0], float(f"{value * 1.1**steps:.3g}")))


def caption_entries(scene: Scene) -> list[tuple[str, str]]:
    """(text, trace key) for the caption of exported pictures."""
    settings, frame = scene.settings, scene.result.frame if scene.result else None
    entries = []
    for key in scene.keys:
        item = scene.item(key)
        unit = item.trace.unit if item else "V"
        text = f"{key} {format_compact(float(f'{scene.scale(key):.4g}'), unit)}/div"
        if key in CHANNELS:
            channel = settings.channel(key)
            text += f" {channel.coupling}"
            if channel.probe != 1:
                text += f" ×{channel.probe:g}"
            if channel.invert and channel.coupling is not Coupling.GND:
                text += " inverted"
        position = trace_position(key, settings)
        if position:
            text += f" {position:+.4g} div"
        name = trace_label(key, settings) or (item.trace.label if item is not None else "")
        if name:
            text += f" “{name}”"
        entries.append((text, key))
    entries.append((f"{format_compact(settings.timebase.seconds_per_div, 's')}/div", ""))
    if settings.timebase.zoom_enabled:
        entries.append((f"Zoom {format_compact(settings.timebase.zoom_seconds_per_div, 's')}/div", ""))
    if frame is not None:
        samples = max((len(t.y) for t in frame.traces.values()), default=0)
        entries.append((f"{format_compact(frame.sample_rate, 'S/s')}, {format_compact(samples, 'S')}", ""))
        mode = settings.acquisition.mode
        if mode is not AcqMode.SAMPLE:
            text = f"{mode.value.capitalize()}" + (f" {frame.averages}×" if frame.averages > 1 else "")
            entries.append((text, ""))
    source = scene.item(settings.trigger.source)
    entries.append((f"Trigger: {describe(settings.trigger, source.trace.unit if source else 'V')}", ""))
    if frame is not None:
        entries.append((f"{datetime.fromtimestamp(frame.wall_time):%Y-%m-%d %H:%M:%S}", ""))
    return entries
