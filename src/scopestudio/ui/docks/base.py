# SPDX-License-Identifier: GPL-3.0-or-later
"""Base class of all dockable panels."""

from __future__ import annotations

from typing import ClassVar

from PySide6.QtCore import QSize
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import QWidget

from scopestudio.instrument import AnalysisResult
from scopestudio.ui.state import AppState


class Panel(QWidget):
    """A panel that shows analysis results.

    Subclasses build their widgets in ``__init__`` and implement :meth:`show_result`.  It is called on
    the GUI thread for every new result while the panel is visible, and once with the latest result when
    it becomes visible, so hidden panels cost nothing.  Expensive work belongs into
    ``state.run_in_background``.
    """

    key: ClassVar[str]  # stable id, used for saving the window layout
    title: ClassVar[str]
    tooltip: ClassVar[str] = ""

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        state.result.connect(self._result_arrived)

    def sizeHint(self) -> QSize:
        return QSize(640, 260)

    def _result_arrived(self, result: AnalysisResult) -> None:
        if self.isVisible():
            self.show_result(result)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.activated()
        if self.state.latest is not None:
            self.show_result(self.state.latest)

    def activated(self) -> None:
        """Hook: the panel becomes visible."""

    def show_result(self, result: AnalysisResult) -> None:
        """Hook: display ``result``."""
