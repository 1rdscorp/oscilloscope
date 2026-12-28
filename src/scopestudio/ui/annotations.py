# SPDX-License-Identifier: GPL-3.0-or-later
"""Decoder results as lanes under the traces.

Every lane is one row of one decoder (bits, data, frames, warnings).  Annotations in a lane are sorted
and do not overlap, so the visible ones are found by bisection.  Those too narrow for a box are merged into
one mark per pixel column; the cost of drawing therefore depends on the width of the screen and not on
the number of annotations.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF

from scopestudio.core.types import DecoderSettings
from scopestudio.core.units import format_si
from scopestudio.decoders import REGISTRY, annotation_rows
from scopestudio.decoders.base import Annotation
from scopestudio.instrument import AnalysisResult
from scopestudio.ui import theme
from scopestudio.ui.scope_items import Fonts, Viewport, mix

#: Boxes get their pointed ends from this width on, and a plain bar from the second one.
BOX_WIDTH, BAR_WIDTH = 11.0, 3.0
#: Lanes never take more than this part of the graticule height.
MAX_SHARE = 0.42

_ROLES = {
    **dict.fromkeys(("start", "restart", "stop", "sof", "eof", "ack", "sync", "leader", "preamble"), "ok"),
    **dict.fromkeys(("reset", "presence", "break", "mab"), "ok"),
    **dict.fromkeys(("nack", "no_ack", "stretch", "glitch"), "warn"),
    **dict.fromkeys(("address", "id", "id_base", "rom", "command", "function", "status"), "MATH1"),
    **dict.fromkeys(("rom_command", "start_code", "register"), "MATH1"),
    **dict.fromkeys(("crc", "checksum", "parity", "stuff_bit"), "MATH2"),
}


def annotation_color(annotation: Annotation, colors: theme.Theme) -> QColor:
    """Colour by meaning: framing, address, data, check sum, error."""
    if annotation.error:
        return QColor(colors.error)
    color = annotation.detail.get("color")
    if isinstance(color, str) and QColor.isValidColorName(color):
        return QColor(color)  # the light an LED will really show
    role = _ROLES.get(annotation.kind)
    if role is None:
        base = annotation.row.partition("/")[0]
        role = {"bits": "dim", "frame": "screen_text", "warning": "warn"}.get(base, "accent")
    return QColor(colors.traces[role] if role in colors.traces else getattr(colors, role))


def decoder_title(settings: DecoderSettings) -> str:
    """The user's name for the decoder, else the short name of the protocol: "UART", not "UART / RS-232"."""
    known = REGISTRY.get(settings.protocol)
    name = known.name if known else settings.protocol.upper()
    return settings.label or re.split(r" \(| / ", name)[0]


@dataclass
class Lane:
    decoder: int
    title: str
    row: str
    items: list[Annotation] = field(default_factory=list)
    message: str = ""  # shown instead of items
    failed: bool = False

    def __post_init__(self) -> None:
        count = len(self.items)
        self.starts = np.fromiter((a.t_start for a in self.items), np.float64, count)
        self.stops = np.fromiter((a.t_stop for a in self.items), np.float64, count)
        self.errors = np.fromiter((a.error for a in self.items), np.bool_, count)

    def visible(self, t_start: float, t_stop: float) -> slice:
        return slice(
            int(np.searchsorted(self.stops, t_start, "right")),
            int(np.searchsorted(self.starts, t_stop, "left")),
        )

    def at(self, t: float, reach: float) -> Annotation | None:
        """The annotation at time ``t``, or the nearest within ``reach`` seconds."""
        found = self.visible(t - reach, t + reach)
        candidates = self.items[found]
        if not candidates:
            return None
        return min(candidates[:1000], key=lambda a: max(a.t_start - t, t - a.t_stop, 0.0))


class AnnotationLanes:
    """All lanes of one screen."""

    def __init__(self) -> None:
        self.lanes: list[Lane] = []
        self._annotations: list | None = None
        self._decoders: list[DecoderSettings] | None = None
        self._rows: dict[int, tuple[DecoderSettings, list[str]]] = {}
        self._view: Viewport | None = None
        self._top = 0.0
        self._pitch = 1.0
        self._shown: list[Lane] = []
        self._overhang = 0.0

    def update(self, result: AnalysisResult | None, decoders: Sequence[DecoderSettings]) -> None:
        """Take over the annotations of a result."""
        annotations = result.annotations if result else None
        if annotations is self._annotations and decoders == self._decoders:
            return
        self._annotations, self._decoders = annotations, list(decoders)
        self.lanes = []
        for index, settings in enumerate(decoders):
            if settings.enabled:
                self.lanes += self._decoder_lanes(index, settings, result)
        self._rows = {i: rows for i, rows in self._rows.items() if i < len(decoders)}

    def _decoder_lanes(self, index: int, settings: DecoderSettings, result: AnalysisResult | None) -> list[Lane]:  # fmt: skip
        title = decoder_title(settings)
        items = result.annotations[index] if result and index < len(result.annotations) else []
        known = self._rows.get(index)
        rows = known[1] if known is not None and known[0] == settings else []
        # A row that was there once stays, or the screen would jump whenever a frame has no warning.
        rows = annotation_rows([*items, *(Annotation(0, 0, "", "", row=r) for r in rows)])
        self._rows[index] = settings, rows
        error = result.errors.get(f"decoder{index}", "") if result else ""
        if error:
            return [Lane(index, title, "", message=error, failed=True)]
        if not rows:
            waiting = "Nothing decoded in this record" if result else "Waiting for a record"
            return [Lane(index, title, "", message=waiting)]
        sorted_items: dict[str, list[Annotation]] = {row: [] for row in rows}
        for item in items:
            sorted_items[item.row].append(item)
        return [Lane(index, title, row, sorted_items[row]) for row in rows]

    # -- layout ------------------------------------------------------------------------

    def choose(self, fonts: Fonts, room: float) -> float:
        """Decide which lanes are shown in ``room`` pixels of screen height; returns their height."""
        self._pitch = fonts.line + 6
        capacity = max(1, int(room * MAX_SHARE / self._pitch))
        shown = list(self.lanes)
        for base in ("bits", "frame"):  # the least interesting ones go first
            for lane in [x for x in shown if x.row.partition("/")[0] == base]:
                if len(shown) > capacity:
                    shown.remove(lane)
        self._shown = shown[:capacity]
        return len(self._shown) * self._pitch

    def _labels(self) -> list[tuple[str, bool]]:
        """Text in the margin per shown lane: the decoder's name first, then the names of its rows."""
        labels, previous = [], -1
        for lane in self._shown:
            first = lane.decoder != previous
            labels.append((lane.title if first else lane.row, first))
            previous = lane.decoder
        return labels

    def at(self, position: QPointF) -> Annotation | None:
        """The annotation under a point, for tool tips and clicks."""
        view = self._view
        if view is None or not view.left <= position.x() <= view.right:
            return None
        index = int((position.y() - self._top) // self._pitch)
        if position.y() < self._top or index >= len(self._shown):
            return None
        return self._shown[index].at(view.time(position.x()), 2 * view.duration / view.width)

    # -- drawing -----------------------------------------------------------------------

    def draw(
        self, painter: QPainter, view: Viewport, top: float, fonts: Fonts, colors: theme.Theme, *, clipped: bool = True
    ) -> None:  # fmt: skip
        """Paint the lanes chosen before.  ``view`` gives the horizontal scale.

        ``clipped`` False is for devices without clipping (SVG): boxes then end at the border instead of
        running beyond it.
        """
        self._view, self._top = view, top
        self._overhang = 8.0 if clipped else 0.0
        ground = mix(colors.screen, colors.grid, 0.35)
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for index, (lane, (label, bold)) in enumerate(zip(self._shown, self._labels(), strict=True)):
            area = QRectF(view.left, top + index * self._pitch + 1.5, view.width, self._pitch - 3)
            painter.fillRect(area, ground)
            painter.setFont(fonts.bold if bold else fonts.small)
            painter.setPen(QColor(colors.screen_text if bold else colors.dim))
            margin = QRectF(4, area.top(), view.left - 10, area.height())
            metrics = fonts.bold_metrics if bold else fonts.small_metrics
            painter.drawText(margin, right, metrics.elidedText(label, Qt.TextElideMode.ElideRight, margin.width()))  # fmt: skip
            painter.save()
            painter.setClipRect(area.adjusted(0, -1, 0, 1), Qt.ClipOperation.IntersectClip)
            if lane.message:
                color = colors.warn if lane.failed else colors.dim
                painter.setFont(fonts.small)
                painter.setPen(QColor(color))
                text = f"! {lane.message}" if lane.failed else lane.message
                painter.drawText(area.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter, text)
            else:
                self._draw_items(painter, lane, view, area, fonts, colors)
            painter.restore()

    def _draw_items(
        self, painter: QPainter, lane: Lane, view: Viewport, area: QRectF, fonts: Fonts, colors: theme.Theme
    ) -> None:
        seen = lane.visible(view.t_start, view.t_stop)
        x0 = np.clip(view.x(lane.starts[seen]), view.left - self._overhang, view.right + self._overhang)
        x1 = np.clip(view.x(lane.stops[seen]), view.left - self._overhang, view.right + self._overhang)
        width = x1 - x0
        narrow = width < BAR_WIDTH
        if narrow.any():
            self._draw_dense(painter, lane, seen, x0, narrow, area, fonts, colors)
        for index in np.flatnonzero(~narrow).tolist():
            item = lane.items[seen.start + index]
            color = annotation_color(item, colors)
            if width[index] < BOX_WIDTH:
                painter.fillRect(QRectF(x0[index] + 0.5, area.top() + 1, width[index] - 1, area.height() - 2), mix(colors.screen, color, 1.0 if item.error else 0.6))  # fmt: skip
            else:
                _draw_box(painter, item, x0[index], x1[index], area, color, fonts, colors)

    def _draw_dense(
        self,
        painter: QPainter,
        lane: Lane,
        seen: slice,
        x0: np.ndarray,
        narrow: np.ndarray,
        area: QRectF,
        fonts: Fonts,
        colors: theme.Theme,
    ) -> None:
        """One mark per pixel column that holds at least one narrow annotation; errors on top."""
        base = {"bits": "dim", "frame": "screen_text", "warning": "warn"}.get(lane.row.partition("/")[0], "accent")  # fmt: skip
        errors = narrow & lane.errors[seen]
        longest = 0
        for chosen, color, inset in (
            (narrow & ~errors, mix(colors.screen, getattr(colors, base), 0.5), 2.5),
            (errors, QColor(colors.error), 0.0),
        ):
            if not chosen.any():
                continue
            columns = np.unique(np.floor(x0[chosen]).astype(np.int64))
            breaks = np.flatnonzero(np.diff(columns) > 1)
            first = columns[np.concatenate(([0], breaks + 1))]
            last = columns[np.concatenate((breaks, [len(columns) - 1]))]
            for a, b in zip(first.tolist(), last.tolist(), strict=True):
                painter.fillRect(QRectF(a, area.top() + inset, b - a + 1, area.height() - 2 * inset), color)
            longest = max(longest, int((last - first).max()))
        count = int(narrow.sum())
        text = f"{count} × {lane.row.partition('/')[0]}, zoom in to read"
        size = fonts.width(text) + 16
        if longest > size + 20 and count > 0.9 * len(narrow):
            box = QRectF(area.center().x() - size / 2, area.top() + 1, size, area.height() - 2)
            painter.fillRect(box, QColor(colors.screen))
            painter.setFont(fonts.small)
            painter.setPen(QColor(colors.screen_text))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)


def _draw_box(
    painter: QPainter,
    item: Annotation,
    x0: float,
    x1: float,
    area: QRectF,
    color: QColor,
    fonts: Fonts,
    colors: theme.Theme,
) -> None:
    """A box with pointed ends, as logic analysers draw them, and as much text as fits."""
    top, bottom, middle = area.top() + 0.5, area.bottom() - 0.5, area.center().y()
    nose = min(5.0, 0.3 * (x1 - x0))
    x0, x1 = x0 + 0.75, x1 - 0.75
    swatch = isinstance(item.detail.get("color"), str) and not item.error
    fill = color if swatch else mix(colors.screen, color, 0.42 if item.error else 0.22)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(mix(colors.screen, colors.screen_text, 0.6) if swatch else color, 1))
    painter.setBrush(fill)
    painter.drawPolygon(
        QPolygonF(
            [
                QPointF(x0, middle),
                QPointF(x0 + nose, top),
                QPointF(x1 - nose, top),
                QPointF(x1, middle),
                QPointF(x1 - nose, bottom),
                QPointF(x0 + nose, bottom),
            ]
        )
    )
    # The text stays in the visible part of a long box.
    left, right = max(x0, area.left()) + 3, min(x1, area.right()) - 3
    text = _fitting_text(item, right - left, fonts)
    if text:
        painter.setPen(theme.ink_on(fill) if swatch else QColor(colors.text))
        painter.setFont(fonts.small)
        y = middle + 0.5 * (fonts.small_metrics.ascent() - fonts.small_metrics.descent())
        painter.drawText(QPointF(0.5 * (left + right - fonts.width(text)), y), text)


def _fitting_text(item: Annotation, room: float, fonts: Fonts) -> str:
    """The full text, else the short one, else its beginning if that still says something."""
    full = f"! {item.text}" if item.error else item.text
    for text in (full, item.short):
        if text and fonts.width(text) <= room:
            return text
    if room < 6 * fonts.width("0"):
        return ""
    return fonts.small_metrics.elidedText(item.short or full, Qt.TextElideMode.ElideRight, room)


def annotation_hint(item: Annotation) -> str:
    """Tool tip: the full text with its time and length."""
    times = f"{format_si(item.t_start, 's')}, {format_si(item.t_stop - item.t_start, 's')} long"
    return f"{item.text}\n{times}" + ("\nError reported by the decoder" if item.error else "")
