# SPDX-License-Identifier: GPL-3.0-or-later
"""Render ui/resources/icon.svg to scopestudio.ico (run only when the SVG changes)."""

import struct
import sys
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def main() -> None:
    here = Path(__file__).resolve().parent
    app = QGuiApplication(sys.argv)
    renderer = QSvgRenderer(str(here.parents[1] / "src/scopestudio/ui/resources/icon.svg"))
    pngs = []
    for size in SIZES:
        image = QImage(size, size, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        renderer.render(painter)
        painter.end()
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        image.save(buffer, "PNG")
        pngs.append(bytes(buffer.data()))
    offset = 6 + 16 * len(SIZES)
    header, body = struct.pack("<HHH", 0, 1, len(SIZES)), b""
    for size, png in zip(SIZES, pngs, strict=True):
        header += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(png), offset + len(body))
        body += png
    (here / "scopestudio.ico").write_bytes(header + body)
    del app


if __name__ == "__main__":
    main()
