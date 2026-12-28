# SPDX-License-Identifier: GPL-3.0-or-later
"""Strip with the whole record and a window that shows which part is on the main screen."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPaintEvent, QPen, QPolygonF, QWheelEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

from scopestudio.core.types import Interpolation, Trace
from scopestudio.core.units import format_compact
from scopestudio.ui import theme
from scopestudio.ui.scope_items import (
    Canvas,
    Fonts,
    Same,
    TraceItem,
    TraceStyle,
    Viewport,
    draw_hatching,
    faded,
    mix,
    shape_trace,
)

if TYPE_CHECKING:
    from scopestudio.ui.scope_view import ScopeArea

GRIP = 7.0  # pixels around the window border that resize it


def gaps(trace: Trace, limit: int = 200) -> list[tuple[float, float]]:
    """Time spans without data (NaN) inside a record."""
    with np.errstate(invalid="ignore", over="ignore"):
        if math.isfinite(float(np.add.reduce(trace.y))):
            return []
    missing = np.concatenate(([False], np.isnan(trace.y), [False]))
    edges = np.flatnonzero(missing[1:] != missing[:-1])
    pairs = zip(edges[0::2][:limit].tolist(), edges[1::2][:limit].tolist(), strict=True)
    return [(trace.t0 + a * trace.dt, trace.t0 + b * trace.dt) for a, b in pairs]


class OverviewStrip(QWidget):
    """Shows the record from end to end.

    Drag the window to move through the record, drag its borders to change the time per division, click
    beside it to jump there, double-click to see everything.
    """

    PACE = 0.05  # s between pictures while running; the strip need not be as smooth as the screen

    def __init__(self, area: ScopeArea) -> None:
        super().__init__(area)
        self._area = area
        self._canvas: Canvas | None = None
        self._picture_key: tuple | None = None
        self._painted = 0.0  # when the picture was made
        self._gaps: tuple[Same, list[tuple[float, float]]] = (Same(None), [])
        self._later = QTimer(self)
        self._later.setSingleShot(True)
        self._later.timeout.connect(self.update)
        self._drag = ""
        self._grab = 0.0
        self._span: tuple[float, float] | None = None  # frozen while dragging
        self._asked: tuple[float, float] | None = None  # window wanted by a resize that is under way
        self._wheel_rest = 0
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setAccessibleName("Overview of the whole record")
        self.setToolTip(
            "The whole record. Drag the window to move, drag its borders to change the time per division,\n"
            "click beside it to jump there, double-click to show everything."
        )

    def sizeHint(self) -> QSize:
        return QSize(600, 34 + self.fontMetrics().height())

    def changeEvent(self, event: QEvent) -> None:
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.ApplicationFontChange):
            self.updateGeometry()
        super().changeEvent(event)

    # -- geometry ----------------------------------------------------------------------

    def view(self) -> Viewport:
        left, right = self._area.main.margins()
        t0, t1 = self._span or self._area.overview_span()
        width = max(10.0, self.width() - left - right)
        return Viewport(left, 5, width, self.height() - 10, t0, t1)

    def window_rect(self) -> QRectF:
        """The part on the main screen, in pixels."""
        view = self.view()
        t0, t1 = self._asked or self._area.main_window()
        x0, x1 = max(view.left, view.x(t0)), min(view.right, view.x(t1))
        if x1 - x0 < 4:  # keep it visible and easy to grab
            middle = min(max(0.5 * (x0 + x1), view.left + 2), view.right - 2)
            x0, x1 = middle - 2, middle + 2
        return QRectF(x0, 2, x1 - x0, self.height() - 4)

    def _part(self, x: float) -> str:
        box = self.window_rect()
        grip = GRIP if box.width() > 4 * GRIP else GRIP if not box.left() <= x <= box.right() else 1.0
        if abs(x - box.left()) <= grip:
            return "left"
        if abs(x - box.right()) <= grip:
            return "right"
        return "window" if box.left() < x < box.right() else ""

    # -- painting ----------------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        with QPainter(self) as painter:
            self._draw(painter)

    def _draw(self, painter: QPainter) -> None:
        colors, view = theme.current(), self.view()
        ratio = self.devicePixelRatioF()
        items = self._area.items()
        self._update_picture(items, view, ratio, colors)
        self._canvas.show(painter, ratio)
        self._draw_trigger(painter, view, colors)
        self._draw_window(painter, view, colors)
        self._draw_caption(painter, view, colors)

    def _update_picture(self, items: list[TraceItem], view: Viewport, ratio: float, colors: theme.Theme) -> None:  # fmt: skip
        """Traces of the whole record; painted again only when something changed."""
        size = round(self.width() * ratio), round(self.height() * ratio)
        display = self._area.settings.display
        key = (
            size, view, colors.name, display.intensity,
            tuple((i.key, Same(i.trace.y), i.trace.t0, i.units_per_div, i.position, i.color.rgb()) for i in items),
        )  # fmt: skip
        if key == self._picture_key and self._canvas is not None:
            return
        wait = self.PACE - (time.perf_counter() - self._painted)
        if self._area.running and wait > 0 and self._canvas is not None and self._picture_key[0] == size:
            self._later.start(math.ceil(1000 * wait))
            return
        self._picture_key, self._painted = key, time.perf_counter()
        if self._canvas is None or (self._canvas.width, self._canvas.height) != size:
            self._canvas = Canvas(*size)
        canvas, pixels = self._canvas, view.in_device_pixels(ratio)
        canvas.image.fill(QColor(colors.window))
        with QPainter(canvas.image) as painter:
            painter.fillRect(pixels.rect, QColor(colors.screen))
            painter.setClipRect(pixels.rect)
            style = TraceStyle(Interpolation.LINEAR, False, max(1.0, ratio), display.intensity, True, ratio)
            for item in items:
                shape = shape_trace(item, pixels, style, self._area.extremes)
                shape.dots = None
                canvas.trace(painter, shape, style.shade(item.color, colors.screen), style, pixels)
                for columns, _ in shape.clipped:
                    edge = (
                        pixels.top
                        if columns is shape.clipped[0][0] and item.trace.clipped_high
                        else pixels.bottom
                    )
                    canvas.bar(painter, columns, edge, 3 * ratio, QColor(colors.error), pixels)
            channel = next((item for item in items if item.key.startswith("CH")), None)
            if channel is not None and self._gaps[0] != Same(channel.trace.y):
                self._gaps = Same(channel.trace.y), gaps(channel.trace)
            for start, stop in self._gaps[1] if channel else ():
                x0, x1 = pixels.x(start), pixels.x(stop)
                box = QRectF(x0, pixels.top, max(3.0 * ratio, x1 - x0), pixels.height)
                painter.fillRect(box, mix(colors.screen, colors.warn, 0.25))
                draw_hatching(painter, box, QColor(colors.warn), 6 * ratio, rising=True)

    def _draw_trigger(self, painter: QPainter, view: Viewport, colors: theme.Theme) -> None:
        """Mark the trigger instant."""
        x = view.x(0.0)
        if not view.left <= x <= view.right or self._area.record_span() is None:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors.trigger))
        top = view.top - 3
        painter.drawPolygon(QPolygonF([QPointF(x - 5, top), QPointF(x + 5, top), QPointF(x, top + 8)]))
        painter.fillRect(QRectF(x - 0.5, top + 6, 1, view.height - 3), faded(colors.trigger, 0.6))

    def _draw_window(self, painter: QPainter, view: Viewport, colors: theme.Theme) -> None:
        box = self.window_rect()
        shade = faded(colors.window, 0.62)
        painter.fillRect(QRectF(view.left, view.top, max(0.0, box.left() - view.left), view.height), shade)
        painter.fillRect(
            QRectF(box.right(), view.top, max(0.0, view.right - box.right()), view.height), shade
        )
        zoom = self._area.zoom_window() if self._area.settings.timebase.zoom_enabled else None
        if zoom is not None:
            x0, x1 = (min(max(view.x(t), view.left), view.right) for t in zoom)
            painter.fillRect(QRectF(x0, view.top, max(2.0, x1 - x0), view.height), faded(colors.accent, 0.28))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(colors.accent)
        painter.setPen(QPen(color, 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(box.adjusted(0.75, 0.75, -0.75, -0.75), 3, 3)
        if box.width() > 24:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            for x in (box.left(), box.right() - 4):
                painter.drawRoundedRect(QRectF(x, box.center().y() - 8, 4, 16), 2, 2)

    def _draw_caption(self, painter: QPainter, view: Viewport, colors: theme.Theme) -> None:
        """Length of the record in the left margin."""
        fonts = Fonts()
        painter.setFont(QFont(fonts.small))
        painter.setPen(QColor(colors.dim))
        span = self._area.record_span()
        if span is None:
            text = "Record"
        else:
            text = f"{format_compact(float(f'{span[1] - span[0]:.3g}'), 's')}"
        painter.drawText(
            QRectF(2, 0, view.left - 8, self.height()),
            # Two lines in a narrow margin: a number cut off at the left would read as another one.
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
            text,
        )

    # -- input -------------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        view, x = self.view(), event.position().x()
        self._drag = self._part(x)
        if not self._drag:
            self._area.center_on(view.time(min(max(x, view.left), view.right)))
            view = self.view()
            self._drag = "window"
        # The strip must not slide away under the pointer when the window leaves the record.
        self._span = view.t_start, view.t_stop
        t0, t1 = self._area.main_window()
        self._grab = view.time(x) - {"left": t0, "right": t1}.get(self._drag, t0)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        x = event.position().x()
        if not self._drag:
            shapes = {"left": Qt.CursorShape.SizeHorCursor, "right": Qt.CursorShape.SizeHorCursor}
            self.setCursor(shapes.get(self._part(x), Qt.CursorShape.PointingHandCursor))
            return
        t = self.view().time(x) - self._grab
        t0, t1 = self._area.main_window()
        if self._drag == "window":
            self._area.move_window(t)
            return
        view = self.view()
        least = 3 * view.duration / view.width
        t0, t1 = self._asked or (t0, t1)
        self._asked = (min(t, t1 - least), t1) if self._drag == "left" else (t0, max(t, t0 + least))
        if self._area.running:
            self.update()  # another time per division means another record, so wait for the release
        else:
            self._area.show_range(*self._asked)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._asked is not None:
            self._area.show_range(*self._asked, snap=self._area.running)
        self._drag, self._span, self._asked = "", None, None
        self._area.drafts.flush()
        self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag, self._span, self._asked = "", None, None
            self._area.show_whole_record()

    def wheelEvent(self, event: QWheelEvent) -> None:
        self._wheel_rest += event.angleDelta().y()
        steps = int(self._wheel_rest / 120)
        self._wheel_rest -= steps * 120
        if steps:
            self._area.step_timebase(-steps, anchor=self.view().time(event.position().x()))
        event.accept()
