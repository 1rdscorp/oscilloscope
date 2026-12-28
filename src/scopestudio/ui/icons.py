# SPDX-License-Identifier: GPL-3.0-or-later
"""Line icons drawn from SVG paths in the colours of the current theme.

An icon is rendered at the size and pixel ratio that is asked for, so it is crisp at any DPI, and it looks
up its colour while painting, so it follows a theme change without being replaced.
"""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QIconEngine, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from scopestudio.ui import theme

#: name -> SVG elements in a 24 x 24 box.  ``class="f"`` fills a shape instead of stroking it.
SHAPES: dict[str, str] = {
    "run": '<path class="f" d="M7 4.5v15l12.5-7.5z"/>',
    "stop": '<rect class="f" x="5.5" y="5.5" width="13" height="13" rx="1.5"/>',
    "single": '<path class="f" d="M5 5v14l10-7z"/><path d="M18.5 5v14"/>',
    "force": '<path d="M13 2.8 5.5 13.5h5.2L9.8 21.2 18 10h-5.6z"/>',
    "autoset": (
        '<path d="M4 20 14.5 9.5M12.8 7.8l3.4 3.4"/>'
        '<path d="M18 2.8v4.4M15.8 5h4.4M7 3.5v3.4M5.3 5.2h3.4M20 13.5v3M18.5 15h3"/>'
    ),
    "open": '<path d="M3 18.5V5.5h6l2 2.5h8v3M3 18.5l3-7.5h15.5l-3 7.5z"/>',
    "import": '<path d="M12 3v11M7.5 9.5 12 14l4.5-4.5M4 15v5h16v-5"/>',
    "export": '<path d="M12 14V3M7.5 7.5 12 3l4.5 4.5M4 15v5h16v-5"/>',
    "save": '<path d="M4 4h12.5L20 7.5V20H4zM8 4v5h7V4M7.5 20v-7h9v7"/>',
    "camera": '<path d="M3 7.5h4.2L9 5h6l1.8 2.5H21V19H3z"/><circle cx="12" cy="13" r="3.6"/>',
    "report": '<path d="M6 3h8.5L19 7.5V21H6zM14 3v5h5M9 12.5h7M9 16.5h7"/>',
    "cursors": '<path stroke-dasharray="3 2.4" d="M7.5 3v18M16.5 3v18"/><path d="M9.8 12h4.4"/>',
    "zoom": '<circle cx="10.5" cy="10.5" r="6.3"/><path d="m15.3 15.3 5.2 5.2M7.8 10.5h5.4M10.5 7.8v5.4"/>',
    "xy": '<path d="M4 3v17h17"/><ellipse cx="13" cy="10.5" rx="6.8" ry="3.6" transform="rotate(-35 13 10.5)"/>',
    "persistence": (
        '<path d="M2.5 13c2.5-8 5-8 7.5 0s5 8 7.5 0"/>'
        '<path opacity=".55" d="M4.5 13c2.5-8 5-8 7.5 0s5 8 7.5 0"/>'
        '<path opacity=".3" d="M6.5 13c2.5-8 5-8 7.5 0s5 8 7.5 0"/>'
    ),
    "measure": '<path d="M2.5 8h19v8h-19zM6.5 8v3.5M10.2 8v5M13.8 8v3.5M17.5 8v5"/>',
    "spectrum": '<path d="M3 20.5h18M5 20V13M8.5 20V4M12 20v-9M15.5 20V8.5M19 20v-5"/>',
    "spectrogram": (
        '<path d="M3.5 3.5h17v17h-17zM3.5 9.2h17M3.5 14.8h17"/>'
        '<path class="f" d="M8 4h3v5H8zM10.5 10h3v4.3h-3zM13.5 15.5h3V20h-3z"/>'
    ),
    "decode": '<path d="M2 12 5 6.5h14L22 12l-3 5.5H5zM9 9.5v5M13 14.5v-5h2.5v5z"/>',
    "math": '<path d="M17.5 7V4.5H6L12.5 12 6 19.5h11.5V17"/>',
    "history": '<path d="M4 12a8 8 0 1 0 2.6-5.9L4 8.5M4 4v4.5h4.5M12 7.5V12l3.2 2"/>',
    "mask": (
        '<path d="M3 8c4 0 4.5-4 9-4s5 4 9 4M3 20c4 0 4.5-4 9-4s5 4 9 4"/>'
        '<path stroke-dasharray="2.4 2" d="M3 14c4 0 4.5-4 9-4s5 4 9 4"/>'
    ),
    "power": '<path d="M8 3v5M16 3v5M5.5 8h13v3.5a6.5 6.5 0 0 1-13 0zM12 18v3.5"/>',
    "jitter": '<path d="M2 6c5 0 5 12 10 12S17 6 22 6M2 18C7 18 7 6 12 6s5 12 10 12"/>',
    "bode": '<path d="M4 3v17h17M4 8h7c3 0 4 8 9 8.5"/>',
    "recorder": '<circle cx="12" cy="12" r="8.5"/><circle class="f" cx="12" cy="12" r="4"/>',
    "generator": '<circle cx="12" cy="12" r="9"/><path d="M6 12c2-5.5 4-5.5 6 0s4 5.5 6 0"/>',
    "meter": '<path d="M3 16.5a9 9 0 0 1 18 0M12 16.5l4-6"/><circle class="f" cx="12" cy="16.5" r="1.8"/>',
    "script": '<path d="M3 4h18v16H3zM7 9l3 3-3 3M12.5 15.5H17"/>',
    "device": '<path d="M8 3h8v6H8zM6 9h12v6a6 6 0 0 1-12 0zM10.5 5.5v1M13.5 5.5v1M12 21v1.5"/>',
    "controls": '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
    "warning": '<path d="M12 3.5 22 20.5H2zM12 10v5"/><circle class="f" cx="12" cy="17.7" r="1.1"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6"/><circle class="f" cx="12" cy="7.5" r="1.2"/>',
    "error": '<circle cx="12" cy="12" r="9"/><path d="m8.5 8.5 7 7M15.5 8.5l-7 7"/>',
    "wait": '<circle cx="12" cy="12" r="9"/><path d="M12 6.5V12l3.8 2.4"/>',
    "undo": '<path d="M8 4 3.5 8.5 8 13M3.5 8.5H15a5.5 5.5 0 0 1 0 11H8"/>',
    "redo": '<path d="M16 4l4.5 4.5L16 13M20.5 8.5H9a5.5 5.5 0 0 0 0 11h7"/>',
    "close": '<path d="m6 6 12 12M18 6 6 18"/>',
    "float": '<path d="M9 5H4.5v14.5H19V15M13 4h7v7M20 4l-9 9"/>',
    "dock": '<path d="M4 4h16v16H4zM4 14h16"/>',
    "rising": '<path d="M3 19h7V5h11M7 11l3-3 3 3"/>',
    "falling": '<path d="M3 5h7v14h11M7 13l3 3 3-3"/>',
    "either": '<path d="M3 19h6V5h6v14h6M6.5 11 9 8.5l2.5 2.5M12.5 13l2.5 2.5 2.5-2.5"/>',
    "center": '<path d="M12 3v18M3 12h5.5M6 9.5 8.5 12 6 14.5M21 12h-5.5M18 9.5 15.5 12l2.5 2.5"/>',
    "play": '<path class="f" d="M6.5 4v16L20 12z"/>',
    "pause": '<path class="f" d="M6 4.5h4.2v15H6zM13.8 4.5H18v15h-4.2z"/>',
    "next": '<path class="f" d="M4.5 4.5h1.8v15H4.5zM8.5 4.5v15L19.5 12z"/>',
    "previous": '<path class="f" d="M19.5 4.5h-1.8v15h1.8zM15.5 4.5v15L4.5 12z"/>',
    "last": '<path class="f" d="M5 4.5v15L16 12zM16.5 4.5h3v15h-3z"/>',
    "first": '<path class="f" d="M19 4.5v15L8 12zM7.5 4.5h-3v15h3z"/>',
    "help": (
        '<circle cx="12" cy="12" r="9"/><path d="M9.3 9.5a2.7 2.7 0 1 1 4 2.3c-1 .6-1.3 1-1.3 2.2"/>'
        '<circle class="f" cx="12" cy="17" r="1.1"/>'
    ),
}

_TEMPLATE = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><g fill="none" stroke="{color}" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{shapes}</g></svg>'
)


def svg(name: str, color: str) -> bytes:
    """The icon as a stand-alone SVG document.  Raises KeyError for an unknown name."""
    shapes = SHAPES[name].replace('class="f"', f'fill="{color}" stroke="none"')
    return _TEMPLATE.format(color=color, shapes=shapes).encode()


@lru_cache(maxsize=512)
def _render(name: str, color: str, width: int, height: int) -> QImage:
    image = QImage(max(width, 1), max(height, 1), QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    side = min(width, height)
    renderer = QSvgRenderer(QByteArray(svg(name, color)))
    with QPainter(image) as painter:
        renderer.render(painter, QRectF((width - side) / 2, (height - side) / 2, side, side))
    return image


class _ThemedEngine(QIconEngine):
    """Paints one shape; ``role`` is a colour field of the theme."""

    def __init__(self, name: str, role: str) -> None:
        super().__init__()
        self._name, self._role = name, role

    def _color(self, mode: QIcon.Mode, state: QIcon.State) -> str:
        t = theme.current()
        if mode == QIcon.Mode.Disabled:
            return t.dim
        # Checked buttons and selected menu rows are drawn on the accent colour.
        if state == QIcon.State.On or mode == QIcon.Mode.Selected:
            return t.accent_text
        return getattr(t, self._role)

    def pixmap(self, size: QSize, mode: QIcon.Mode, state: QIcon.State) -> QPixmap:
        return QPixmap.fromImage(_render(self._name, self._color(mode, state), size.width(), size.height()))

    def paint(self, painter: QPainter, rect: QRect, mode: QIcon.Mode, state: QIcon.State) -> None:
        ratio = painter.device().devicePixelRatioF()
        size = QSize(round(rect.width() * ratio), round(rect.height() * ratio))
        painter.drawImage(rect, _render(self._name, self._color(mode, state), size.width(), size.height()))

    def clone(self) -> QIconEngine:
        return _ThemedEngine(self._name, self._role)


def icon(name: str, role: str = "text") -> QIcon:
    """Themed icon.  ``role`` names the colour, e.g. ``"text"``, ``"accent"`` or ``"error"``."""
    if name not in SHAPES:
        raise KeyError(f"no icon {name!r}")
    return QIcon(_ThemedEngine(name, role))


def pixmap(name: str, color: str, size: int, ratio: float = 1.0) -> QPixmap:
    """The icon in a fixed colour, for labels and custom painting."""
    pixels = max(1, round(size * ratio))
    result = QPixmap.fromImage(_render(name, color, pixels, pixels))
    result.setDevicePixelRatio(ratio)
    return result
