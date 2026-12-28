# SPDX-License-Identifier: GPL-3.0-or-later
"""Base class of all dockable panels: who works when, so that panels cost nothing while nobody sees them."""

from __future__ import annotations

import time
import weakref

import shiboken6
from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer
from PySide6.QtGui import QHideEvent, QResizeEvent, QShowEvent
from PySide6.QtWidgets import QWidget

from scopestudio.instrument import AnalysisResult
from scopestudio.ui.state import AppState


def in_front(widget: QWidget) -> bool:
    """Whether ``widget`` is open and no other tab covers it.

    Qt does not hide a dock that lies behind another tab, it only moves it out of the window, and
    ``isVisible()`` stays true.  ``visibleRegion()`` leaves out what opaque children cover, which may be all of a
    panel, so this looks at the edges of the parents only.
    """
    if not widget.isVisible():
        return False
    part = widget.rect()
    while not part.isEmpty() and not widget.isWindow() and (parent := widget.parentWidget()) is not None:
        part = part.translated(widget.pos()) & parent.rect()
        widget = parent
    return not part.isEmpty()


def is_seen(widget: QWidget) -> bool:
    """Whether the user can see ``widget``, so that it is worth drawing."""
    return in_front(widget) and not widget.window().isMinimized()


class _WindowWatcher(QObject):
    """Tells the panels in a window that it was minimised or restored.  Only the window itself gets that event."""

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        window.installEventFilter(self)

    @staticmethod
    def attach(window: QWidget) -> None:
        if window.findChild(_WindowWatcher, options=Qt.FindChildOption.FindDirectChildrenOnly) is None:
            _WindowWatcher(window)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.WindowStateChange:
            for panel in watched.findChildren(Panel):
                panel.check_view()
        return False


class Panel(QWidget):
    """A panel that shows analysis results.

    Subclasses build their widgets in ``__init__`` and implement :meth:`show_result`.  It is called on
    the GUI thread for new results while the user can see the panel, and once with the latest result when it
    comes into view, so panels that are closed or behind another tab cost nothing.  Expensive work belongs into
    :class:`~scopestudio.ui.docks.common.LatestJob`.  Name, icon and explanation of a panel are in
    :mod:`.registry`.

    The live display comes first: after every update a panel rests, see :func:`pause_after`.  Of the results that
    come meanwhile it shows the newest one.
    """

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self._was_open = False  # what activated() and deactivated() have been told
        self._was_seen = False
        self._has_newer = False  # a result came while the panel was resting
        self._pause = QTimer(self)
        self._pause.setSingleShot(True)
        self._pause.timeout.connect(self._rested)
        state.result.connect(self._result_arrived)

    def sizeHint(self) -> QSize:
        return QSize(640, 260)

    # -- in view or not ----------------------------------------------------------------

    @property
    def seen(self) -> bool:
        """The user can see the panel."""
        return is_seen(self)

    def check_view(self) -> None:
        """Notice that the panel has come into view or gone out of it.

        The dock calls this when it is moved, which is all that happens when another tab is chosen.
        """
        is_open, seen = in_front(self), is_seen(self)
        if is_open != self._was_open:
            self._was_open = is_open
            if is_open:
                self.activated()
            else:
                self.deactivated()
        if seen != self._was_seen:
            self._was_seen = seen
            if type(self).show_result is not Panel.show_result:
                (_in_view.add if seen else _in_view.discard)(self)
            if seen:
                self._show_newest()
            for inner in self.findChildren(Panel):
                inner.check_view()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        _WindowWatcher.attach(self.window())
        self.check_view()

    def hideEvent(self, event: QHideEvent) -> None:
        super().hideEvent(event)
        self.check_view()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.check_view()

    # -- results -----------------------------------------------------------------------

    def _result_arrived(self, result: AnalysisResult) -> None:
        self.check_view()
        if not self._was_seen:
            return
        if self._pause.isActive():
            self._has_newer = True
        else:
            self._show_newest()

    def _rested(self) -> None:
        if self._has_newer and self.seen:
            self._show_newest()

    def _show_newest(self) -> None:
        self._has_newer = False
        if self.state.latest is None:
            return
        began = time.perf_counter()
        try:
            self.show_result(self.state.latest)
        finally:
            self._pause.start(round(1000 * pause_after(self.state, time.perf_counter() - began)))

    # -- hooks -------------------------------------------------------------------------

    def activated(self) -> None:
        """Hook: the panel was opened, or its tab has come to the front."""

    def deactivated(self) -> None:
        """Hook: the panel was closed, or another tab covers it.  Not called when the window is minimised."""

    def show_result(self, result: AnalysisResult) -> None:
        """Hook: display ``result``."""


_in_view: weakref.WeakSet[Panel] = weakref.WeakSet()  # panels that are seen and show results


def pause_after(state: AppState, worked: float) -> float:
    """Seconds that a panel has to rest after it has worked for ``worked`` seconds.

    The panels in view share what the live display leaves them.  One alone may work half of the time.  Several take
    turns: each one rests the longer the more there are, and all together get about 25 updates a second.
    """
    others = sum(shiboken6.isValid(panel) and panel.state is state for panel in tuple(_in_view)) - 1
    return max(worked * (1 + 2 * max(0, others)), 0.04 * others)
