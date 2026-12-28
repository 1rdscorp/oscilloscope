# SPDX-License-Identifier: GPL-3.0-or-later
"""File dialogs that remember their folder, and small helpers around files.

There are few folders to remember, and each has one preference:

* ``folders/export``: exports, reports, pictures, masks, presets.  Preferences > Files edits it.
* ``folders/sessions``, ``folders/recordings`` and ``folders/scripts`` for files that people keep apart.

A folder that is not set, or does not exist any more, falls back to the one for exports.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QWidget

from scopestudio.core.units import format_si
from scopestudio.io import paths
from scopestudio.ui.state import AppState

EXPORT_FOLDER = "folders/export"
SESSION_FOLDER = "folders/sessions"
RECORDING_FOLDER = "folders/recordings"
SCRIPT_FOLDER = "folders/scripts"


def folder(state: AppState, key: str = EXPORT_FOLDER) -> Path:
    """Folder that a file dialog should open in: the one used last if it still exists."""
    for name in dict.fromkeys((key, EXPORT_FOLDER)):
        stored = state.preference(name, "")
        if stored and Path(stored).is_dir():
            return Path(stored)
    try:
        return paths.export_dir()
    except paths.FileError:
        return Path.home()


def remember_folder(state: AppState, path: Path, key: str = EXPORT_FOLDER) -> None:
    """Offer the folder of the file ``path`` next time."""
    state.preferences.setValue(key, str(path.parent))


def ask_save_path(
    state: AppState, parent: QWidget, title: str, name: str, file_filter: str, key: str = EXPORT_FOLDER
) -> Path | None:
    """Dialog for a new file that proposes a free name; None if the user cancelled.

    The suffix of ``name`` is added if the user types none.
    """
    proposal = paths.unique_path(folder(state, key) / name)
    chosen, _ = QFileDialog.getSaveFileName(parent, title, str(proposal), file_filter)
    if not chosen:
        return None
    path = Path(chosen)
    remember_folder(state, path, key)
    return path if path.suffix else path.with_name(path.name + proposal.suffix)


def ask_open_path(
    state: AppState, parent: QWidget, title: str, file_filter: str, key: str = EXPORT_FOLDER
) -> Path | None:
    """Dialog for an existing file; None if the user cancelled."""
    chosen, _ = QFileDialog.getOpenFileName(parent, title, str(folder(state, key)), file_filter)
    if not chosen:
        return None
    remember_folder(state, Path(chosen), key)
    return Path(chosen)


def save_in_background(state: AppState, work: Callable[[], Path]) -> None:
    """Write a file on a thread; success goes to the status bar, a failure to the error handler."""
    state.run_in_background(work, lambda path: state.message.emit(f"Saved {path}", 6000))


def open_path(path: Path) -> bool:
    """Show a file or folder with the program that the system uses for it."""
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def timestamp(wall_time: float | None = None) -> str:
    """Local time for file names; sorts by age."""
    return time.strftime("%Y-%m-%d %H-%M-%S", time.localtime(wall_time))


def size_text(count: float) -> str:
    """Bytes with decimal prefixes, as drive manufacturers use them."""
    return format_si(count, "B", 3) if count >= 1000 else f"{count:.0f} B"
