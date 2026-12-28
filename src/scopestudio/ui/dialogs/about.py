# SPDX-License-Identifier: GPL-3.0-or-later
"""Version, licence, components, and the system information that a bug report needs."""

from __future__ import annotations

import importlib
import logging
import platform
import sys
from importlib import metadata

from PySide6 import __version__ as pyside_version
from PySide6.QtCore import QSize, Qt, qVersion
from PySide6.QtGui import QGuiApplication, QIcon
from PySide6.QtWidgets import (
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from scopestudio import APP_NAME, __version__
from scopestudio.device.discovery import default_backend
from scopestudio.io import paths
from scopestudio.ui import theme
from scopestudio.ui.dialogs.help import (
    Dialog,
    Notice,
    find_document,
    label,
    scrolled,
    show_markdown,
)
from scopestudio.ui.docks.common import bare_tabs
from scopestudio.ui.files import open_path
from scopestudio.ui.state import AppState

log = logging.getLogger(__name__)

PROJECT_URL = "https://github.com/1rdscorp/oscilloscope"
#: Name of the package -> name of its module
_PACKAGES = {
    "numpy": "numpy", "scipy": "scipy", "pyqtgraph": "pyqtgraph", "libusb1": "usb1", "reportlab": "reportlab",
    "sounddevice": "sounddevice",
}  # fmt: skip
UNKNOWN = "version unknown"

_LICENCE = f"""{APP_NAME} is free software: you can redistribute it and change it under the terms of the
GNU General Public License, version 3 or (at your option) any later version. It comes without any warranty."""


def component_versions() -> dict[str, str]:
    """Versions of the libraries by package name; :data:`UNKNOWN` instead of leaving one out."""
    return {package: _version(package, module) for package, module in _PACKAGES.items()}


def _version(package: str, module: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        pass  # a packaged program does not always keep these data
    try:
        loaded = importlib.import_module(module)
    except Exception as error:  # e.g. OSError: sounddevice without its library
        log.warning("%s cannot be loaded: %s", package, error)
        return "missing"
    return str(getattr(loaded, "__version__", "") or UNKNOWN)


def system_info(state: AppState) -> list[tuple[str, str]]:
    """Facts for a bug report.  Leaves out folders, because they contain the user's name."""
    rows = [
        ("Program", f"{APP_NAME} {__version__}{'' if getattr(sys, 'frozen', False) else ' (from source)'}")
    ]
    rows.append(("System", f"{platform.platform()}, {platform.machine()}"))
    rows.append(("Python", platform.python_version()))
    rows.append(("Qt / PySide6", f"{qVersion()} / {pyside_version}"))
    rows += component_versions().items()
    rows.append(("libusb", str(getattr(default_backend(), "version", "")) or "not found"))
    for screen in QGuiApplication.screens():
        size = screen.size()
        rows.append(
            ("Screen", f"{size.width()} x {size.height()} at {screen.devicePixelRatio() * 100:.0f} %")
        )
    info = state.instrument.device_info
    if info is None:
        rows.append(("Device", "none"))
    else:
        rows.append(("Device", f"{info.model}, serial {info.serial or 'unknown'}, firmware {info.firmware}"))
    return rows


def as_text(rows: list[tuple[str, str]]) -> str:
    width = max(len(name) for name, _ in rows) + 2
    return "\n".join(f"{name + ':':<{width}}{value}" for name, value in rows)


class AboutDialog(Dialog):
    help_anchor = "about-this-program"

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, f"About {APP_NAME}", (640, 520), parent)
        self.body.addLayout(self._make_header())
        self.tabs = bare_tabs()
        self.tabs.addTab(self._make_system_page(), "System")
        self.components = QTextBrowser()
        self.components.setOpenExternalLinks(True)
        self.components.setFrameShape(QFrame.Shape.NoFrame)
        self.components.setAccessibleName("Third-party components")
        self.tabs.addTab(self.components, "Third-party components")
        self.tabs.addTab(self._make_licence_page(), "Licence")
        self.body.addWidget(self.tabs, 1)
        self.notice = Notice()
        self.body.addWidget(self.notice)
        action = QDialogButtonBox.ButtonRole.ActionRole
        self.copy_button = self.add_button("Copy system info", action, "Copy the facts of the System page")
        self.copy_button.clicked.connect(self.copy_system_info)
        self.log_button = self.add_button("Open log folder", action, "Show the folder with the log files")
        self.log_button.clicked.connect(self.open_logs)
        self.add_close_button().setDefault(True)
        theme.notifier.changed.connect(self._render_components)
        self._render_components()

    def _make_header(self) -> QHBoxLayout:
        icon = QLabel()
        icon.setPixmap(QIcon(str(theme.RESOURCES / "icon.svg")).pixmap(QSize(56, 56)))
        texts = QVBoxLayout()
        texts.setSpacing(2)
        texts.addWidget(label(APP_NAME, "heading"))
        texts.addWidget(label(f"Version {__version__}", "dim"))
        link = f'Oscilloscope software for the Hantek 6022BE. <a href="{PROJECT_URL}">Project page</a>'
        texts.addWidget(label(link))
        row = QHBoxLayout()
        row.setSpacing(16)
        row.addWidget(icon, 0, Qt.AlignmentFlag.AlignTop)
        row.addLayout(texts, 1)
        return row

    def _make_system_page(self) -> QWidget:
        self.system_text = QPlainTextEdit(as_text(system_info(self.state)))
        self.system_text.setReadOnly(True)
        self.system_text.setFont(theme.mono_font())
        self.system_text.setFrameShape(QFrame.Shape.NoFrame)
        self.system_text.setAccessibleName("System information")
        return self.system_text

    def _make_licence_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.addWidget(label(_LICENCE.replace("\n", " ")))
        layout.addWidget(
            label("Hantek is a trademark of its owner. This project is not affiliated with Hantek.", "dim")
        )
        path = find_document("LICENSE")
        if path is None:
            layout.addWidget(label('<a href="https://www.gnu.org/licenses/gpl-3.0.html">Licence text</a>'))
            layout.addStretch(1)
            return scrolled(page)
        text = QPlainTextEdit(path.read_text(encoding="utf-8", errors="replace"))
        text.setReadOnly(True)
        text.setFont(theme.mono_font())
        text.setAccessibleName("Text of the licence")
        layout.addWidget(text, 1)
        return page

    def _render_components(self, *_: object) -> None:
        path = find_document("THIRD-PARTY.md")
        text = path.read_text(encoding="utf-8") if path is not None else f"See <{PROJECT_URL}>."
        show_markdown(self.components, text)

    def copy_system_info(self) -> None:
        QGuiApplication.clipboard().setText(self.system_text.toPlainText())
        self.notice.show_message("ok", "The system information is in the clipboard.")

    def open_logs(self) -> None:
        try:
            folder = paths.log_dir()
        except paths.FileError as error:
            self.notice.show_error(error)
            return
        if not open_path(folder):
            self.notice.show_message(
                "info", "The folder could not be opened. This is where the logs are:", str(folder)
            )
