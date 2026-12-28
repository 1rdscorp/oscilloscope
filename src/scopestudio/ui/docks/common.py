# SPDX-License-Identifier: GPL-3.0-or-later
"""Building blocks of the dockable panels.

Layout, trace selection, forms made from option metadata, plots, result fields, tables, and work that must
not pile up.  Every helper that more than one panel needs is here and nowhere else.  Controls without
knowledge of the instrument are in :mod:`scopestudio.ui.widgets`, file dialogs in
:mod:`scopestudio.ui.files`.
"""

from __future__ import annotations

import html
import logging
import math
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import pyqtgraph as pg
import shiboken6
from PySide6.QtCore import (
    QAbstractTableModel,
    QEvent,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QIcon,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPixmap,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLayout,
    QLayoutItem,
    QLineEdit,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from scopestudio.core.types import CHANNELS, H_DIVS, ScopeSettings, Trace
from scopestudio.decoders.base import Option
from scopestudio.ui import theme
from scopestudio.ui.docks.base import Panel, pause_after
from scopestudio.ui.plots import ThemedPlot
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import ComboBox, CountField, NumberField, Section, compact, dim_label, set_role

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------------------


class FlowLayout(QLayout):
    """Row of controls that wraps, so that nothing is cut off in a narrow dock or with a large font.

    Widgets with the size policy Expanding, such as sliders, share what is left of their line.
    """

    def __init__(self, parent: QWidget | None = None, spacing: int = 8) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self.setSpacing(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation.Horizontal

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._arrange(QRect(0, 0, width, 0), apply=False)

    def sizeHint(self) -> QSize:
        hints = [item.sizeHint() for item in self._visible()]
        width = sum(h.width() for h in hints) + self.spacing() * max(0, len(hints) - 1)
        return QSize(width, max((h.height() for h in hints), default=0))

    def minimumSize(self) -> QSize:
        sizes = [item.minimumSize() for item in self._visible()]
        return QSize(max((s.width() for s in sizes), default=0), max((s.height() for s in sizes), default=0))

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._arrange(rect, apply=True)

    def _visible(self) -> list[QLayoutItem]:
        return [item for item in self._items if not item.isEmpty()]

    def _arrange(self, rect: QRect, *, apply: bool) -> int:
        """Place the items; returns the height they need."""
        lines: list[list[QLayoutItem]] = [[]]
        used = 0
        for item in self._visible():
            width = min(item.sizeHint().width(), rect.width())
            if lines[-1] and used + self.spacing() + width > rect.width():
                lines.append([])
            used = width if not lines[-1] else used + self.spacing() + width
            lines[-1].append(item)
        y = rect.y()
        for line in lines:
            height = max(
                (_height(item, min(item.sizeHint().width(), rect.width())) for item in line), default=0
            )
            if apply:
                self._place(line, rect, y, height)
            y += height + self.spacing()
        return max(0, y - self.spacing() - rect.y())

    def _place(self, line: list[QLayoutItem], rect: QRect, y: int, height: int) -> None:
        widths = [min(item.sizeHint().width(), rect.width()) for item in line]
        growing = [i for i, item in enumerate(line) if _expands(item)]
        rest = rect.width() - sum(widths) - self.spacing() * (len(line) - 1)
        for i in growing:
            widths[i] += rest // len(growing)
        x = rect.x()
        for item, width in zip(line, widths, strict=True):
            own = min(height, _height(item, width))
            item.setGeometry(QRect(QPoint(x, y + (height - own) // 2), QSize(width, own)))
            x += width + self.spacing()


def _height(item: QLayoutItem, width: int) -> int:
    return item.heightForWidth(width) if item.hasHeightForWidth() else item.sizeHint().height()


def _expands(item: QLayoutItem) -> bool:
    # The policy of the widget itself: QLayoutItem would also count what is inside of it.
    widget = item.widget()
    return widget is not None and bool(widget.sizePolicy().expandingDirections() & Qt.Orientation.Horizontal)


class ToolRow(QWidget):
    """A wrapping row of labelled controls."""

    def __init__(self, *widgets: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._flow = FlowLayout(self, 6)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        for widget in widgets:
            self._flow.addWidget(widget)

    def add(self, widget: QWidget, label: str = "") -> QWidget:
        """Add a control, with its caption if it has one, and return the control."""
        self._flow.addWidget(labelled(label, widget) if label else widget)
        return widget


def labelled(label: str, widget: QWidget) -> QWidget:
    """``widget`` behind its caption; both wrap together."""
    box = QWidget()
    row = QHBoxLayout(box)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(5)
    caption = dim_label(label)
    caption.setBuddy(widget)
    row.addWidget(caption)
    row.addWidget(widget)
    if not widget.accessibleName():
        widget.setAccessibleName(label)
    return box


class VerticalScroll(QScrollArea):
    """Vertical scroll area that is always wide enough for its content."""

    width_changed = Signal()  # the content needs another width

    def __init__(self, content: QWidget, *, widest: int = 0) -> None:
        """``widest`` limits the width, for content that may be scrolled sideways in a narrow dock."""
        super().__init__()
        self._widest = widest
        self.setFrameShape(QFrame.Shape.NoFrame)
        if not widest:
            self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWidgetResizable(True)
        self.setWidget(content)
        content.setAutoFillBackground(False)
        self.viewport().setAutoFillBackground(False)
        content.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() in (QEvent.Type.LayoutRequest, QEvent.Type.FontChange, QEvent.Type.Show):
            self._fit()
        return super().eventFilter(watched, event)

    def _fit(self) -> None:
        width = self.widget().minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width()
        width = min(width, self._widest) if self._widest else width
        if width != self.minimumWidth():
            self.setMinimumWidth(width)
            self.width_changed.emit()

    def sizeHint(self) -> QSize:
        return QSize(self.minimumWidth(), 240)

    def minimumSizeHint(self) -> QSize:
        return QSize(self.minimumWidth(), 72)


def bare_tabs() -> QTabWidget:
    """Tab widget without a frame, for pages inside a panel."""
    tabs = QTabWidget()
    tabs.setDocumentMode(True)
    tabs.tabBar().setDrawBase(False)
    return tabs


class AdaptiveSplitter(QSplitter):
    """Parts side by side in a wide dock, on top of each other in a tall or narrow one."""

    def __init__(self, *parts: tuple[QWidget, int]) -> None:
        """``parts`` are widgets with their share of the space."""
        super().__init__(Qt.Orientation.Horizontal)
        self.setChildrenCollapsible(False)
        for index, (widget, share) in enumerate(parts):
            self.addWidget(widget)
            self.setStretchFactor(index, share)
        self._shares = [share for _, share in parts]
        self._share_out()

    def _share_out(self) -> None:
        self.setSizes([1000 * share for share in self._shares])

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        needed = sum(size.width() for size in self._smallest())
        stacked = self.width() < needed or self.height() > 0.9 * self.width()
        wanted = Qt.Orientation.Vertical if stacked else Qt.Orientation.Horizontal
        if wanted != self.orientation():
            self.setOrientation(wanted)
            QTimer.singleShot(0, self, self._share_out)  # sizes only count after the new layout

    def minimumSizeHint(self) -> QSize:
        # As small as the stacked form allows; otherwise the parts could never get stacked.
        sizes = self._smallest()
        return QSize(max(s.width() for s in sizes), max(s.height() for s in sizes))

    def _smallest(self) -> list[QSize]:
        parts = (self.widget(i) for i in range(self.count()))
        return [part.minimumSizeHint().expandedTo(part.minimumSize()) for part in parts]


class SidebarPanel(Panel):
    """Panel with collapsible settings beside the result, or above it when the dock is narrow."""

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self.sidebar = QWidget()
        self._column = QVBoxLayout(self.sidebar)
        self._column.setContentsMargins(8, 8, 4, 8)
        self._column.setSpacing(8)
        self._column.addStretch(1)
        self.main = QWidget()
        self.main_layout = QVBoxLayout(self.main)
        self.main_layout.setContentsMargins(4, 8, 8, 8)
        self.main_layout.setSpacing(8)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self._scroll = VerticalScroll(self.sidebar)
        self._scroll.width_changed.connect(self._fit_orientation)
        self.splitter.addWidget(self._scroll)
        self.splitter.addWidget(self.main)
        self.splitter.setStretchFactor(1, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.splitter)

    def add_to_sidebar(self, widget: QWidget) -> QWidget:
        self._column.insertWidget(self._column.count() - 1, widget)
        return widget

    def section(self, title: str) -> Section:
        section = Section(title)
        section.layout().setContentsMargins(0, 0, 0, 0)
        self.add_to_sidebar(section)
        return section

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit_orientation()

    def _fit_orientation(self) -> None:
        sidebar = self._scroll.minimumWidth()
        narrow = self.width() < sidebar + 34 * self.fontMetrics().averageCharWidth()
        wanted = Qt.Orientation.Vertical if narrow else Qt.Orientation.Horizontal
        if wanted != self.splitter.orientation():
            self.splitter.setOrientation(wanted)
            height = self.height()
            sizes = [height * 2 // 5, height * 3 // 5] if narrow else [sidebar, self.width() - sidebar]
            self.splitter.setSizes(sizes)

    def minimumSizeHint(self) -> QSize:
        # The width of the wider half: the halves are stacked when there is no room side by side.
        width = max(self._scroll.minimumWidth(), self.main.minimumSizeHint().width())
        return QSize(width, 160)


def is_low(widget: QWidget) -> bool:
    """True if ``widget`` has the height of a bottom dock in a small window (1280 x 720).

    Lines of secondary importance are hidden then, to leave the room to the plot.
    """
    return widget.height() < 14 * widget.fontMetrics().height()


# --------------------------------------------------------------------------------------
# Texts for something that is not there, and readouts
# --------------------------------------------------------------------------------------


class Hint(QLabel):
    """Message in the middle of a plot or list that is empty."""

    def __init__(self, over: QWidget) -> None:
        super().__init__(over)
        self.setProperty("role", "dim")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        over.installEventFilter(self)
        self._empty = False
        self.hide()

    def show_text(self, text: str) -> None:
        """Show ``text``, or nothing if it is empty.  An empty plot shows no numbers on its axes."""
        if text != self.text():
            self.setText(text)
            self._place()
        self.setVisible(bool(text))
        if isinstance(self.parentWidget(), ThemedPlot) and self._empty != bool(text):
            self._empty = bool(text)
            for axis in (self.parentWidget().x_axis, self.parentWidget().y_axis):
                axis.setStyle(showValues=not text)

    def _place(self) -> None:
        area = self.parentWidget().rect()
        width = max(80, min(area.width() - 24, 420))
        height = min(area.height(), self.heightForWidth(width) + 4)
        self.setGeometry((area.width() - width) // 2, (area.height() - height) // 2, width, height)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self._place()
        return False


class EmptyPage(QWidget):
    """Centred text for a panel that has nothing to show yet, with the buttons that change that."""

    def __init__(self, title: str, text: str, *buttons: QWidget) -> None:
        super().__init__()
        self.title, self.text = QLabel(title), dim_label(text)
        set_role(self.title, "heading")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 8, 16, 8)
        layout.setSpacing(8)
        layout.addStretch(1)
        for label in (self.title, self.text):
            label.setWordWrap(True)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label)
        if buttons:
            row = QHBoxLayout()
            row.addStretch(1)
            for button in buttons:
                row.addWidget(button)
            row.addStretch(1)
            layout.addLayout(row)
        layout.addStretch(2)

    def set_texts(self, title: str, text: str) -> None:
        self.title.setText(title)
        self.text.setText(text)


class CornerText(QLabel):
    """Pointer readout in the upper right corner of a plot."""

    def __init__(self, over: QWidget) -> None:
        super().__init__(over)
        self._over = over
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAutoFillBackground(True)
        self.setContentsMargins(6, 2, 6, 2)
        self.setAccessibleName("Value at the pointer")
        theme.notifier.changed.connect(self._restyle)
        self._restyle(theme.current())
        self.hide()

    def _restyle(self, t: theme.Theme) -> None:
        palette = self.palette()
        palette.setColor(self.backgroundRole(), QColor(t.panel))
        palette.setColor(self.foregroundRole(), QColor(t.text))
        self.setPalette(palette)
        self.setFont(theme.mono_font())

    def show_text(self, text: str) -> None:
        self.setText(text)
        self.adjustSize()
        self.move(self._over.width() - self.width() - 12, 8)
        self.setVisible(bool(text))


# --------------------------------------------------------------------------------------
# Work that must not pile up
# --------------------------------------------------------------------------------------


def follow(signal: Any, owner: QObject, action: Callable[[], Any]) -> None:
    """Call ``action()`` on every ``signal`` (of an object that lives longer) while ``owner`` exists.

    Qt disconnects bound methods of a deleted widget by itself, but not lambdas and partials.
    """

    def run(*_: Any) -> None:
        if shiboken6.isValid(owner):
            action()
        else:
            signal.disconnect(run)

    signal.connect(run)


class Throttle:
    """Calls ``action`` at once and then at most every ``interval_ms``.  The last request is never lost."""

    def __init__(self, owner: QObject, interval_ms: int, action: Callable[[], None]) -> None:
        self._action = action
        self._waiting = False
        self._timer = QTimer(owner)
        self._timer.setSingleShot(True)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self._expired)

    def __call__(self) -> None:
        if self._timer.isActive():
            self._waiting = True
            return
        self._timer.start()
        self._action()

    def flush(self) -> None:
        """Do it now, whatever the interval says."""
        self._waiting = False
        self._timer.start()
        self._action()

    def _expired(self) -> None:
        if self._waiting:
            self.flush()


class LatestJob:
    """Runs one background job at a time and keeps only the newest request.

    Analysis that is slower than the frame rate then shows fewer updates instead of piling up threads.  After
    a job the next one waits at least as long as the last one took, drawing included, and longer if other panels
    are in view too, so that the panels leave the live display the time that it needs.  Nothing is delivered to a
    widget that has been deleted meanwhile.
    """

    def __init__(self, state: AppState, owner: QObject, *, rest_ms: int = 0) -> None:
        """``rest_ms`` is the shortest pause between two jobs."""
        self._state, self._owner, self._rest = state, owner, rest_ms
        self._waiting: tuple | None = None
        self._began = 0.0
        self._valid = 0  # number of the job whose result is wanted
        self.busy = False

    def submit(
        self,
        work: Callable[[], Any],
        done: Callable[[Any], None],
        failed: Callable[[Exception], None] | None = None,
    ) -> None:
        """Run ``work`` as soon as possible.  Without ``failed`` an error becomes a line in the status bar."""
        if self.busy:
            self._waiting = work, done, failed
            return
        self.busy = True
        self._waiting = None
        self._valid += 1
        self._began = time.perf_counter()
        self._state.run_in_background(
            work,
            partial(self._finish, self._valid, done),
            partial(self._finish, self._valid, failed or self._report),
            owner=self._owner,
        )

    def cancel(self) -> None:
        """Forget what was requested so far: nothing of it is delivered any more.

        To be called when something else is put on display, because the result of a job that is still running
        would replace it.
        """
        self._waiting = None
        self._valid += 1

    def _finish(self, number: int, deliver: Callable[[Any], None], outcome: Any) -> None:
        try:
            if number == self._valid:
                deliver(outcome)
        finally:
            if shiboken6.isValid(self._owner):
                pause = 1000 * pause_after(self._state, time.perf_counter() - self._began)
                QTimer.singleShot(round(max(self._rest, pause)), self._owner, self._next)

    def _next(self) -> None:
        self.busy = False
        if self._waiting is not None:
            self.submit(*self._waiting)

    def _report(self, error: Exception) -> None:
        log.warning("a calculation for the display failed: %s", error)
        self._state.message.emit(f"The display was not updated: {error}", 5000)


# --------------------------------------------------------------------------------------
# Traces
# --------------------------------------------------------------------------------------


def available_traces(state: AppState) -> list[str]:
    """Keys of all traces that can be analysed at the moment."""
    s = state.settings
    keys = list(s.enabled_channels)
    keys += [f"MATH{i + 1}" for i, m in enumerate(s.math) if m.enabled]
    keys += sorted(state.instrument.references)
    return keys


def trace_label(state: AppState, key: str) -> str:
    """Key of a trace with the name the user gave it."""
    s = state.settings
    if key in CHANNELS:
        name = s.channel(key).label
    elif key.startswith("MATH"):
        name = s.math[int(key[4:]) - 1].label
    else:
        name = s.references[int(key[3:]) - 1].label
    return f"{key} {name}" if name else key


def missing_trace(state: AppState, key: str) -> str:
    """Why ``key`` has no data and what to do about it, or "" if it is there."""
    if not key:
        return "Choose a source."
    if key in available_traces(state):
        return ""
    if key.startswith("REF"):
        return f"{key} is empty. Store a trace in it first."
    return f"{key} is off. Switch it on first."


def trace_problem(state: AppState, key: str, trace: Trace | None, shortest: int = 8) -> str:
    """Why ``trace``, the newest data of ``key``, cannot be analysed; "" if it can."""
    if trace is not None and len(trace.y) >= shortest:
        return ""
    if reason := missing_trace(state, key):
        return reason
    if state.latest is None:
        return "No data yet. Press Run."
    return f"{key} delivers no trace." if trace is None else f"The record of {key} is too short."


def trace_icon(state: AppState, key: str) -> QIcon:
    """Small square in the colour of a trace."""
    pixmap = QPixmap(12, 12)
    pixmap.fill(Qt.GlobalColor.transparent)
    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(theme.current().screen))  # stands out on a button in the same colour
        painter.setBrush(theme.trace_color(state.settings, key))
        painter.drawRoundedRect(1, 1, 10, 10, 2, 2)
    return QIcon(pixmap)


class TraceCombo(ComboBox):
    """Selector for a trace that follows what is switched on.

    Both channels are always listed.  A choice that is not available any more stays selected and says so,
    because silently measuring something else would be worse.
    """

    def __init__(self, state: AppState, tooltip: str, *, none: str = "", references: bool = True) -> None:
        """``none`` is the text of an entry for "no trace"; ``references`` offers reference traces too."""
        self._state = state
        self._none = none
        self._references = references
        self._shown: list | None = None
        super().__init__()
        self.setToolTip(tooltip)
        state.watch("", self.refresh)
        follow(state.references_changed, self, self.refresh)
        theme.notifier.changed.connect(self._recolour)

    def refresh(self) -> None:
        keys = [k for k in available_traces(self._state) if self._references or not k.startswith("REF")]
        items = [("", self._none)] if self._none else []
        for key in dict.fromkeys((*CHANNELS, *keys)):
            label = trace_label(self._state, key)
            items.append((key, label if key in keys else f"{label} (off)"))
        colours = [theme.trace_color(self._state.settings, key).name() for key, _ in items if key]
        if [items, colours] != self._shown:
            self._shown = [items, colours]
            self.set_items(items)
            self._set_icons()

    def set_data(self, data: Any) -> None:
        if data and self.findData(data) < 0:
            self.addItem(trace_icon(self._state, data), f"{data} (off)", data)
        super().set_data(data)

    def _recolour(self) -> None:
        self._shown = None
        self.refresh()

    def _set_icons(self) -> None:
        for index in range(self.count()):
            if self.itemData(index):
                self.setItemIcon(index, trace_icon(self._state, self.itemData(index)))


def screen_window(s: ScopeSettings) -> tuple[float, float]:
    """Times of the left and right edge of the screen, relative to the trigger, before it is moved."""
    span = s.timebase.seconds_per_div * H_DIVS
    return -span * s.trigger.position, span * (1 - s.trigger.position)


def shown_window(s: ScopeSettings) -> tuple[float, float]:
    """The same for what is on the screen now, also if it has been moved along a stopped record."""
    start, stop = screen_window(s)
    return start + s.timebase.view_offset_s, stop + s.timebase.view_offset_s


# --------------------------------------------------------------------------------------
# Forms from option metadata
# --------------------------------------------------------------------------------------


#: Decoder options that are stored in µs but typed and shown like any time: "1.2 ms", not "1200 µs".
_SCALED_UNITS = {"ns": ("s", 1e-9), "µs": ("s", 1e-6), "ms": ("s", 1e-3)}
_CHOICE_TEXTS = {
    "auto": "Automatic", "ascii": "ASCII", "hex": "Hexadecimal", "dec": "Decimal", "bin": "Binary",
    "lsb": "LSB first", "msb": "MSB first", "RX/TX": "RX / TX (transceiver)",
    "differential": "CAN_H \N{MINUS SIGN} CAN_L",
}  # fmt: skip
_SPECIAL = re.compile(r"(-?\d+) = (\w+)")
_SPECIAL_TEXTS = {"unknown": "Unknown", "no": "Off", "show": "Off"}


@dataclass(frozen=True)
class OptionEditor:
    """Input widget for one option.  ``read`` and ``write`` use the unit of the option."""

    widget: QWidget
    read: Callable[[], Any]
    write: Callable[[Any], None]


def choice_text(value: Any) -> str:
    """Readable form of a choice from the option metadata."""
    if isinstance(value, float):
        return f"{value:g}"
    text = str(value)
    if text in _CHOICE_TEXTS:
        return _CHOICE_TEXTS[text]
    plain = text.replace(" ", "").isalpha() and text.islower()
    return text[0].upper() + text[1:] if plain else text


def _special_value(option: Option) -> dict[float, str]:
    """ "0 = automatic" in the help text becomes the word that the field shows for 0."""
    found = _SPECIAL.search(option.help)
    if not found:
        return {}
    return {float(found.group(1)): _SPECIAL_TEXTS.get(found.group(2), "Automatic")}


def option_tooltip(option: Option) -> str:
    parts = [option.help or option.label]
    if isinstance(option.default, (int, float)) and not isinstance(option.default, bool):
        limits = [compact(v, digits=7) for v in (option.minimum, option.maximum) if v is not None]
        if len(limits) == 2 and not option.choices:
            parts.append(f"Range: {limits[0]} to {limits[1]} {option.unit}".rstrip())
    return "\n".join(parts)


def option_editor(option: Option, changed: Callable[[], None]) -> OptionEditor:
    """Editor for ``option``; the type of its default value decides.  ``changed()`` follows every input."""
    editor = _editor_for(option, changed)
    editor.widget.setToolTip(option_tooltip(option))
    editor.widget.setAccessibleName(option.label)
    editor.write(option.default)
    return editor


def _editor_for(option: Option, changed: Callable[[], None]) -> OptionEditor:
    default = option.default
    if isinstance(default, bool):
        box = QCheckBox()
        box.clicked.connect(lambda: changed())
        return OptionEditor(box, box.isChecked, box.setChecked)
    if option.choices:
        combo = ComboBox([(c, choice_text(c)) for c in option.choices])
        combo.picked.connect(lambda _: changed())
        return OptionEditor(combo, combo.currentData, combo.set_data)
    special = _special_value(option)
    if isinstance(default, int):
        low = int(option.minimum if option.minimum is not None else -(2**31))
        high = int(option.maximum if option.maximum is not None else 2**31 - 1)
        spin = CountField(low, high, option.unit, special.get(low, ""))
        spin.valueChanged.connect(lambda _: changed())

        def write(value: Any) -> None:
            spin.blockSignals(True)
            spin.setValue(int(value))
            spin.blockSignals(False)

        return OptionEditor(spin, spin.value, write)
    if isinstance(default, float):
        unit, factor = _SCALED_UNITS.get(option.unit, (option.unit, 1.0))
        low = -math.inf if option.minimum is None else option.minimum * factor
        high = math.inf if option.maximum is None else option.maximum * factor
        field = NumberField(unit, low, high, special=special)
        field.valueChanged.connect(lambda _: changed())
        # Rounding, because 562.5 * 1e-6 * 1e6 is not exactly 562.5.
        return OptionEditor(
            field,
            lambda: float(f"{field.value() / factor:.12g}"),
            lambda value: field.setValue(float(value) * factor),
        )
    line = QLineEdit()
    line.editingFinished.connect(changed)
    return OptionEditor(line, line.text, lambda value: line.hasFocus() or line.setText(str(value)))


class ParameterForm(QWidget):
    """Form for a list of :class:`Option`; the type of the default value selects the editor."""

    changed = Signal(str, object)  # key, new value; only for changes made by the user

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._form = QFormLayout(self)
        self._form.setContentsMargins(0, 0, 0, 0)
        self._form.setHorizontalSpacing(10)
        self._form.setVerticalSpacing(6)
        self._form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._editors: dict[str, OptionEditor] = {}
        self._last: dict[str, Any] = {}

    def build(self, options: Iterable[Option]) -> None:
        """Replace the fields.  Do not call it from a slot of one of them."""
        while self._form.rowCount():
            self._form.removeRow(0)
        self._editors.clear()
        for option in options:
            editor = option_editor(option, partial(self._edited, option.key))
            caption = QLabel(option.label)
            caption.setBuddy(editor.widget)
            self._form.addRow(caption, editor.widget)
            self._editors[option.key] = editor
        self._last = self.values()

    def _edited(self, key: str) -> None:
        value = self._editors[key].read()
        if value != self._last.get(key):
            self._last[key] = value
            self.changed.emit(key, value)

    def set_values(self, values: Mapping[str, Any]) -> None:
        for key, editor in self._editors.items():
            if key in values:
                editor.write(values[key])
        self._last = self.values()

    def values(self) -> dict[str, Any]:
        return {key: editor.read() for key, editor in self._editors.items()}

    def editor(self, key: str) -> QWidget:
        return self._editors[key].widget


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------


class AnalysisPlot(ThemedPlot):
    """Plot with a caption inside, a readout under the mouse, and double-click to see everything."""

    def __init__(self, x_unit: str, y_unit: str, caption: str, tooltip: str = "") -> None:
        self._caption = None
        super().__init__(x_unit, y_unit)
        self._hover: Callable[[float], str] | None = None
        self._home: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._at_home = True
        self.item.vb.sigRangeChangedManually.connect(self._left_home)
        self._caption_text = caption
        self._caption = pg.LabelItem("")
        self._caption.setParentItem(self.item.vb)
        self._caption.setZValue(110)
        self._caption.anchor(itemPos=(0, 0), parentPos=(0, 0), offset=(6, 2))
        self.readout = CornerText(self)
        self.hint = Hint(self)
        self.setAccessibleName(caption)
        self.setToolTip("\n".join(filter(None, (tooltip, "Wheel: zoom, drag: move, double-click: show all"))))
        self.setMinimumSize(120, 60)
        self.scene().sigMouseMoved.connect(self._mouse_moved)
        self.restyle(theme.current())

    def restyle(self, t: theme.Theme) -> None:
        super().restyle(t)
        if self._caption is not None:
            self.set_caption(self._caption_text)

    def dense_curve(self, key: str) -> pg.PlotDataItem:
        """Curve for noise-like data.  Smoothing thousands of overlapping lines would take 100 ms per frame."""
        curve = self.curve(key, 1.0, connect="finite", antialias=False)
        curve.setDownsampling(auto=False)
        curve.setClipToView(False)
        return curve

    def set_caption(self, text: str) -> None:
        self._caption_text = text
        t = theme.current()
        # The background keeps the text readable where a curve passes behind it.
        body = f'<span style="background-color: {t.screen}">{html.escape(text)}</span>' if text else ""
        self._caption.setText(body, color=t.screen_text, size=f"{self.font().pointSizeF():.1f}pt")

    def set_message(self, text: str) -> None:
        """Text in the middle of an empty plot, "" to remove it."""
        self.hint.show_text(text)

    def set_hover(self, text_at: Callable[[float], str]) -> None:
        """``text_at(x)`` gives the readout for the position of the mouse, "" for none."""
        self._hover = text_at

    def set_home(self, x_range: tuple[float, float], y_range: tuple[float, float]) -> None:
        """The view that shows everything.  It is taken at once unless the user has zoomed or moved."""
        self._home = x_range, y_range
        if self._at_home:
            self.item.setRange(xRange=x_range, yRange=y_range, padding=0)

    def _left_home(self, *_: object) -> None:
        self._at_home = False

    def _mouse_moved(self, position: QPointF) -> None:
        inside = self._hover is not None and self.item.vb.sceneBoundingRect().contains(position)
        text = self._hover(self.item.vb.mapSceneToView(position).x()) if inside else ""
        self._crosshair.setVisible(bool(text))
        if text:
            self._crosshair.setPos(self.item.vb.mapSceneToView(position).x())
        self.readout.show_text(text)

    def leaveEvent(self, event: QEvent) -> None:
        super().leaveEvent(event)
        self._crosshair.hide()
        self.readout.show_text("")

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        super().mouseDoubleClickEvent(event)
        self._at_home = True
        if self._home is None:
            self.item.enableAutoRange()
        else:
            self.set_home(*self._home)


# --------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------


class Facts(QWidget):
    """Names and values, in as many columns as fit into the width."""

    def __init__(self, entries: Sequence[tuple[str, str, str]], *, sample: str = "-000.0 mVA") -> None:
        """``entries`` are (key, name, tooltip); ``sample`` is the longest expected value."""
        super().__init__()
        self._sample = sample
        self._cells: dict[str, tuple[QLabel, QLabel]] = {}
        self._columns = 0
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(8)
        self._grid.setVerticalSpacing(4)
        for key, name, tooltip in entries:
            label, value = dim_label(name), QLabel("---")
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            for part in (label, value):
                part.setToolTip(tooltip)
            value.setAccessibleName(name)
            self._cells[key] = (label, value)
        self._style()

    def _style(self) -> None:
        font = theme.mono_font(self.font().pointSizeF())
        for label, value in self._cells.values():
            label.ensurePolished()
            value.setFont(font)
        # The column width must not depend on the present values: the layout would jump.
        mono = self._cells[next(iter(self._cells))][1].fontMetrics() if self._cells else self.fontMetrics()
        self._value_width = mono.horizontalAdvance(self._sample) + 4
        for _, value in self._cells.values():
            value.setMinimumWidth(self._value_width)
        self._name_width = max((label.sizeHint().width() for label, _ in self._cells.values()), default=0)
        self._arrange(force=True)

    def _arrange(self, *, force: bool = False) -> None:
        gap = 20
        width = self._name_width + self._value_width + 8
        columns = max(1, min(4, (self.width() + gap) // (width + gap)))
        if columns == self._columns and not force:
            return
        self._columns = columns
        rows = -(-len(self._cells) // columns)
        for column in range(self._grid.columnCount()):
            self._grid.setColumnStretch(column, 0)
            self._grid.setColumnMinimumWidth(column, 0)
        for index, (label, value) in enumerate(self._cells.values()):
            row, column = index % rows, 3 * (index // rows)
            self._grid.addWidget(label, row, column)
            self._grid.addWidget(value, row, column + 1)
        # Left-over height goes below the last row, not between the rows.
        for row in range(self._grid.rowCount()):
            self._grid.setRowStretch(row, 0)
        self._grid.setRowStretch(rows, 1)
        for column in range(1, columns):
            self._grid.setColumnMinimumWidth(3 * column - 1, gap - 16)
        self._grid.setColumnStretch(3 * columns, 1)
        self.updateGeometry()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._arrange()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._style()

    def minimumSizeHint(self) -> QSize:
        # One column must be allowed; otherwise the present number of columns could never shrink.
        return QSize(self._name_width + self._value_width + 8, super().minimumSizeHint().height())

    def show_values(self, values: Mapping[str, str]) -> None:
        for key, text in values.items():
            self._cells[key][1].setText(text)

    def clear(self) -> None:
        self.show_values(dict.fromkeys(self._cells, "---"))

    def text(self, key: str) -> str:
        return self._cells[key][1].text()

    def mark(self, key: str, role: str) -> None:
        set_role(self._cells[key][1], role)


class FactLine(QWidget):
    """Names and values in one line that wraps; takes little height from the plots above."""

    def __init__(self, entries: Sequence[tuple[str, str, str]]) -> None:
        super().__init__()
        self._values: dict[str, QLabel] = {}
        layout = FlowLayout(self, 4)
        for key, name, tooltip in entries:
            pair = QWidget()
            row = QHBoxLayout(pair)
            row.setContentsMargins(0, 0, 16, 0)
            row.setSpacing(6)
            label, value = dim_label(name), QLabel("---")
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value.setAccessibleName(name)
            pair.setToolTip(tooltip)
            row.addWidget(label)
            row.addWidget(value)
            layout.addWidget(pair)
            self._values[key] = value

    def show_values(self, values: Mapping[str, str]) -> None:
        for key, text in values.items():
            self._values[key].setText(text)

    def clear(self) -> None:
        self.show_values(dict.fromkeys(self._values, "---"))

    def text(self, key: str) -> str:
        return self._values[key].text()

    def mark(self, key: str, role: str) -> None:
        set_role(self._values[key], role)

    def set_shown(self, key: str, shown: bool) -> None:
        """Hide a value that means nothing at the moment."""
        self._values[key].parentWidget().setVisible(shown)


class Verdict(QWidget):
    """PASS or FAIL, readable from across the room; the word carries the message, not the colour."""

    TEXTS = {"pass": "PASS", "fail": "FAIL", "none": "NO DATA", "off": "OFF"}

    def __init__(self, name: str, scale: float = 2.2) -> None:
        super().__init__()
        self._scale = scale
        self._state = "off"
        self.setAccessibleName(name)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.show_state("off")

    @property
    def state(self) -> str:
        return self._state

    def show_state(self, state: str) -> None:
        self._state = state
        self.setAccessibleDescription(self.TEXTS[state])
        self.update()

    def _font(self) -> QFont:
        font = self.font()
        font.setPointSizeF(font.pointSizeF() * self._scale)
        font.setBold(True)
        return font

    def sizeHint(self) -> QSize:
        metrics = QFontMetrics(self._font())
        return QSize(metrics.horizontalAdvance("NO DATA") + 24, metrics.height() + 10)

    minimumSizeHint = sizeHint

    def paintEvent(self, event: QPaintEvent) -> None:
        t = theme.current()
        fill = {"pass": t.ok, "fail": t.error}.get(self._state)
        area = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QColor(fill or t.border))
            painter.setBrush(QColor(fill or t.raised))
            painter.drawRoundedRect(area, 6, 6)
            painter.setPen(theme.ink_on(fill) if fill else QColor(t.dim))
            painter.setFont(self._font())
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, self.TEXTS[self._state])


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------


NUMBER_ALIGNMENT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


def mono_width(sample: str) -> int:
    """Column width for numbers as long as ``sample``."""
    return QFontMetrics(theme.mono_font()).horizontalAdvance(sample) + 18


def tidy_table(view: QTableView) -> None:
    """Settings that all result tables have in common."""
    view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    view.setShowGrid(False)
    view.setAlternatingRowColors(True)
    view.setWordWrap(False)
    view.setCornerButtonEnabled(False)
    view.setTabKeyNavigation(False)  # Tab goes to the next control
    view.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    view.verticalHeader().hide()
    view.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
    view.verticalHeader().setDefaultSectionSize(row_height(view))
    view.horizontalHeader().setHighlightSections(False)
    view.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)


def row_height(view: QWidget) -> int:
    """Height of one row of text in a list or table."""
    return view.fontMetrics().height() + 8


class TextTable(QAbstractTableModel):
    """Small table of finished texts; ``roles`` colours whole rows by meaning.

    All columns hold numbers, right-aligned under their titles, except those named in ``words``.
    """

    def __init__(self, titles: Sequence[str], *, words: Sequence[str] = ()) -> None:
        super().__init__()
        self.titles = tuple(titles)
        self._words = frozenset(words)
        self.rows: Sequence[Sequence[str]] = ()
        self._roles: Sequence[str] = ()

    def show(self, rows: Sequence[Sequence[str]], roles: Sequence[str] = ()) -> None:
        same = len(rows) == len(self.rows)
        if not same:
            self.beginResetModel()
        self.rows, self._roles = rows, roles
        if not same:
            self.endResetModel()
        elif rows:
            self.dataChanged.emit(self.index(0, 0), self.index(len(rows) - 1, len(self.titles) - 1))

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.titles)

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self.titles[section]
        if role == Qt.ItemDataRole.TextAlignmentRole and self.titles[section] not in self._words:
            return int(NUMBER_ALIGNMENT)
        return None

    def data(
        self, index: QModelIndex | QPersistentModelIndex, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        row, column = index.row(), index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            return self.rows[row][column]
        if self.titles[column] not in self._words:
            if role == Qt.ItemDataRole.TextAlignmentRole:
                return int(NUMBER_ALIGNMENT)
            if role == Qt.ItemDataRole.FontRole:
                return theme.mono_font()
        if role == Qt.ItemDataRole.ForegroundRole and row < len(self._roles) and self._roles[row]:
            t = theme.current()
            return QBrush(QColor({"error": t.error, "warn": t.warn, "ok": t.ok}.get(self._roles[row], t.dim)))
        return None


class DenseTable(QTableView):
    """Read-only table with rows of equal height, fast for any number of them.  Ctrl+C copies rows."""

    def __init__(self, model: QAbstractTableModel, name: str) -> None:
        super().__init__()
        self._widest: tuple[str, ...] = ()
        self.setModel(model)
        self.setAccessibleName(name)
        tidy_table(self)

    def set_column_texts(self, widest: Sequence[str]) -> None:
        """Make every column wide enough for a typical text, in the present font."""
        self._widest = tuple(widest)
        self._fit_columns()

    def _fit_columns(self) -> None:
        # Numbers are written in the wider font of fixed pitch.
        plain, mono, model = self.fontMetrics(), QFontMetrics(theme.mono_font()), self.model()
        for column, text in enumerate(self._widest):
            title = str(model.headerData(column, Qt.Orientation.Horizontal))
            width = max(plain.horizontalAdvance(title) + 8, plain.horizontalAdvance(text))
            if any(c.isdigit() for c in text):
                width = max(width, mono.horizontalAdvance(text))
            self.setColumnWidth(column, width + 18)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self.verticalHeader().setDefaultSectionSize(row_height(self))
            self._fit_columns()

    def sizeHint(self) -> QSize:
        return QSize(420, 160)

    def minimumSizeHint(self) -> QSize:
        return QSize(160, 4 * self.verticalHeader().defaultSectionSize())

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.matches(QKeySequence.StandardKey.Copy):
            QApplication.clipboard().setText(self.selected_text())
        else:
            super().keyPressEvent(event)

    def selected_text(self) -> str:
        """The selected rows as tab-separated text with a title line."""
        model = self.model()
        columns = range(model.columnCount())
        rows = sorted(index.row() for index in self.selectionModel().selectedRows())
        lines = [[str(model.headerData(c, Qt.Orientation.Horizontal)) for c in columns]]
        lines += [[str(model.index(r, c).data() or "") for c in columns] for r in rows]
        return "\n".join("\t".join(line) for line in lines)


class FigureTable(QTableWidget):
    """Read-only table whose cells are only touched when their text changes."""

    def __init__(self, headers: Sequence[str], name: str, samples: Sequence[str]) -> None:
        super().__init__(0, len(headers))
        self.setHorizontalHeaderLabels(list(headers))
        self.setAccessibleName(name)
        tidy_table(self)
        self._samples = samples
        self.horizontalHeader().setStretchLastSection(True)
        for column in range(1, len(headers)):
            self.horizontalHeaderItem(column).setTextAlignment(NUMBER_ALIGNMENT)
        self._restyle()
        follow(theme.notifier.changed, self, self._restyle)

    def _restyle(self) -> None:
        for column, sample in enumerate(self._samples):
            self.setColumnWidth(column, mono_width(sample))
        self.verticalHeader().setDefaultSectionSize(row_height(self))
        for row in range(self.rowCount()):
            for column in range(1, self.columnCount()):
                self.item(row, column).setFont(theme.mono_font())

    def sizeHint(self) -> QSize:
        columns = sum(mono_width(sample) for sample in self._samples)
        return QSize(columns + self.verticalScrollBar().sizeHint().width() + 16, 200)

    def fill(self, rows: Sequence[Sequence[str]]) -> None:
        while self.rowCount() < len(rows):
            row = self.rowCount()
            self.insertRow(row)
            for column in range(self.columnCount()):
                cell = QTableWidgetItem()
                if column:  # the first one holds names
                    cell.setFont(theme.mono_font())
                    cell.setTextAlignment(NUMBER_ALIGNMENT)
                self.setItem(row, column, cell)
        if self.rowCount() > len(rows):
            self.setRowCount(len(rows))
        for row, texts in enumerate(rows):
            for column, text in enumerate(texts):
                if self.item(row, column).text() != text:
                    self.item(row, column).setText(text)

    def set_help(self, tooltips: Sequence[str]) -> None:
        """Tool tips per row."""
        for row, text in enumerate(tooltips[: self.rowCount()]):
            for column in range(self.columnCount()):
                self.item(row, column).setToolTip(text)

    def text(self, row: int, column: int) -> str:
        return self.item(row, column).text()
