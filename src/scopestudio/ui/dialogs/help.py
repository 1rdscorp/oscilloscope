# SPDX-License-Identifier: GPL-3.0-or-later
"""The manual window, and the frame of all dialogs, which can open it at their chapter.

:class:`Dialog` gives every dialog the same margins, a button row with a Help button, F1, and a size
that follows the font size but never exceeds the screen.  :class:`Notice` is the one way in which
dialogs say what happened and what to do about it.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import shiboken6
from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, QUrl
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDesktopServices,
    QFont,
    QGuiApplication,
    QKeyEvent,
    QKeySequence,
    QPainter,
    QPaintEvent,
    QPen,
    QResizeEvent,
    QShortcut,
    QShowEvent,
    QTextBlock,
    QTextBlockFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
    QTextFrameFormat,
    QTextLength,
    QTextTable,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTextBrowser,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from scopestudio import APP_NAME
from scopestudio.ui import theme
from scopestudio.ui.files import open_path
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import action_button, set_role

MANUAL = "MANUAL.md"
SHORTCUTS_ANCHOR = "keyboard-shortcuts"
_GRID = 8  # pixels
_BASE_POINT_SIZE = 9.0  # font size for which the dialog sizes are given
_MAX_MATCHES = 2000

#: (group, ((keys, what they do), ...)), in the order of the shortcuts page.
SHORTCUTS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Acquisition",
        (
            ("Space", "Run or stop"),
            ("Enter", "Single: wait for one trigger, then stop"),
            ("T", "Force a trigger now"),
            ("Ctrl+T", "Trigger level to 50 % of the signal"),
            ("Ctrl+H", "Trigger point to the centre of the screen"),
            ("Ctrl+A", "Auto set: find signal, scale and trigger"),
        ),
    ),
    (
        "Scales",
        (
            ("Left / Right", "Faster or slower time base"),
            ("Up / Down", "V/div of the active channel"),
            ("Shift+arrow keys", "Fine steps"),
            ("1 / 2", "Switch channel 1 or 2 on and off"),
        ),
    ),
    (
        "Screen",
        (
            ("C", "Cursors"),
            ("Z", "Zoom window"),
            ("F7", "XY display"),
            ("F9", "Persistence"),
            ("F11", "Full screen"),
            ("F12", "Screenshot"),
        ),
    ),
    (
        "Windows",
        (
            ("F1", "Manual"),
            ("F2", "Spectrum (FFT)"),
            ("F3", "Recorder"),
            ("F4", "Mask test"),
            ("F5", "Measurements"),
            ("F6", "Decoder"),
            ("F8", "History"),
        ),
    ),
    (
        "Files and editing",
        (
            ("Ctrl+O", "Open a session or a waveform file"),
            ("Ctrl+S", "Save the session"),
            ("Ctrl+E", "Export"),
            ("Ctrl+P", "PDF report"),
            ("Ctrl+Shift+C", "Copy a picture of the screen"),
            ("Ctrl+Z / Ctrl+Y", "Undo or redo a change of the settings"),
            ("Ctrl+,", "Preferences"),
            ("Ctrl+Q", "Close the program"),
        ),
    ),
    (
        "Knobs and number fields",
        (
            ("Mouse wheel", "Turn the knob under the pointer"),
            ("Shift+wheel", "Turn it in fine steps"),
            ("Double click, Home", "Default value"),
            ("Typing", "Numbers with prefix: 2.5m, 10 kHz, 3us"),
        ),
    ),
)


# --------------------------------------------------------------------------------------
# Parts of dialogs
# --------------------------------------------------------------------------------------


def label(text: str, role: str = "", *, wrap: bool = True) -> QLabel:
    """Text in one of the roles of the style sheet: heading, dim, ok, warn, error."""
    widget = QLabel(text)
    widget.setWordWrap(wrap)
    widget.setOpenExternalLinks(True)
    set_role(widget, role)
    return widget


def scrolled(content: QWidget) -> QScrollArea:
    """``content`` in a scroll area, so that small screens and large fonts never hide a control."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(content)
    # QScrollArea makes its content opaque, which hides the colour of a tab page.
    content.setAutoFillBackground(False)
    area.viewport().setAutoFillBackground(False)
    return area


def scale_to_font(pixels: int) -> int:
    """A length that was chosen for the normal font size, for the present one."""
    return round(pixels * max(1.0, QApplication.font().pointSizeF() / _BASE_POINT_SIZE))


class _Symbol(QWidget):
    """Sign of a notice.  Shape and colour both tell the kind."""

    SIGNS: ClassVar[dict[str, str]] = {"info": "i", "ok": "✓", "warn": "!", "error": "×"}

    def __init__(self) -> None:
        super().__init__()
        self.kind = "info"
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        side = self.fontMetrics().height() + 4
        return QSize(side, side)

    def paintEvent(self, event: QPaintEvent) -> None:
        t = theme.current()
        color = QColor(notice_color(self.kind, t))
        area = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        font = QFont(self.font())
        font.setBold(True)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(color, 1.6))
            if self.kind == "warn":
                top = QPointF(area.center().x(), area.top())
                painter.drawPolygon([area.bottomLeft(), top, area.bottomRight()])
                area.translate(0, area.height() * 0.12)
            else:
                painter.drawEllipse(area)
            painter.setFont(font)
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, self.SIGNS[self.kind])


def notice_color(kind: str, t: theme.Theme) -> str:
    return {"info": t.accent, "ok": t.ok, "warn": t.warn, "error": t.error}[kind]


class Notice(QFrame):
    """A message inside a dialog: sign, what happened, and what to do.  Hidden while empty."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("notice")
        self._symbol = _Symbol()
        self.title = label("")
        self.text = label("")
        for part in (self.title, self.text):
            part.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.LinksAccessibleByMouse
            )
        bold = QFont(self.title.font())
        bold.setBold(True)
        self.title.setFont(bold)
        column = QVBoxLayout()
        column.setSpacing(2)
        column.addWidget(self.title)
        column.addWidget(self.text)
        row = QHBoxLayout(self)
        row.setContentsMargins(10, _GRID, 10, _GRID)
        row.setSpacing(10)
        row.addWidget(self._symbol, 0, Qt.AlignmentFlag.AlignTop)
        row.addLayout(column, 1)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        theme.notifier.changed.connect(self._restyle)
        self.clear()

    @property
    def kind(self) -> str:
        """info, ok, warn or error."""
        return self._symbol.kind

    def show_message(self, kind: str, title: str, text: str = "") -> None:
        self._symbol.kind = kind
        self.title.setText(title)
        self.text.setText(text)
        self.text.setVisible(bool(text))
        self.setAccessibleName(f"{'Note' if kind == 'info' else kind.capitalize()}: {title}")
        self.setAccessibleDescription(text)
        self._restyle(theme.current())
        self.show()

    def show_error(self, error: Exception) -> None:
        """Errors of the core carry a finished text and a hint."""
        self.show_message("error", str(error) or type(error).__name__, getattr(error, "hint", ""))

    def clear(self) -> None:
        self.title.clear()
        self.text.clear()
        self.hide()

    def _restyle(self, t: theme.Theme) -> None:
        color = notice_color(self.kind, t)
        self.setStyleSheet(
            f"#notice {{ background: {t.panel}; border: 1px solid {t.border}; border-left: 4px solid {color};"
            " border-radius: 4px; }"
        )
        self._symbol.update()


class Dialog(QDialog):
    """Frame of all dialogs.  Subclasses fill ``self.body`` and add buttons with :meth:`add_button`."""

    help_anchor: ClassVar[str] = ""

    def __init__(
        self, state: AppState, title: str, size: tuple[int, int], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.state = state
        self.setWindowTitle(title)
        self.body = QVBoxLayout()
        self.body.setSpacing(12)
        self.buttons = QDialogButtonBox()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 12)
        outer.setSpacing(12)
        outer.addLayout(self.body, 1)
        outer.addWidget(self.buttons)
        if self.help_anchor:
            button = self.add_button("Help", QDialogButtonBox.ButtonRole.HelpRole, "Open the manual (F1)")
            button.clicked.connect(self.open_help)
            QShortcut(QKeySequence(Qt.Key.Key_F1), self, self.open_help)
        self._fit(*size)

    def add_button(
        self, text: str, role: QDialogButtonBox.ButtonRole, tooltip: str, *, primary: bool = False
    ) -> QPushButton:
        """A button of the row at the bottom.  Its place follows the habits of the system."""
        button = action_button(text, tooltip, emphasis="primary" if primary else "")
        self.buttons.addButton(button, role)
        button.setAutoDefault(False)  # the button box switches it on again
        button.setDefault(primary)
        return button

    def add_close_button(self, text: str = "Close") -> QPushButton:
        button = self.add_button(text, QDialogButtonBox.ButtonRole.RejectRole, "Close this window (Esc)")
        button.clicked.connect(self.reject)
        return button

    def open_help(self) -> None:
        show_help(self.state, self.help_anchor, self)

    def run_in_background(
        self,
        work: Callable[[], Any],
        done: Callable[[Any], None],
        failed: Callable[[Exception], None],
    ) -> None:
        """Like ``AppState.run_in_background``, but silent when the dialog is gone by then."""
        self.state.run_in_background(work, done, failed, owner=self)

    def if_alive(self, callback: Callable[[Any], None]) -> Callable[[Any], None]:
        """``callback`` that does nothing once the dialog is deleted."""
        return lambda outcome: callback(outcome) if shiboken6.isValid(self) else None

    def _fit(self, width: int, height: int) -> None:
        screen = QGuiApplication.primaryScreen().availableGeometry()
        self.resize(
            min(scale_to_font(width), round(screen.width() * 0.95)),
            min(scale_to_font(height), round(screen.height() * 0.9)),
        )

    def keyPressEvent(self, event: QKeyEvent) -> None:
        # Enter in an input confirms the value.  It must not start the action of the dialog as well.
        confirm = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        if confirm and isinstance(self.focusWidget(), (QAbstractSpinBox, QLineEdit, QComboBox)):
            event.accept()
            return
        super().keyPressEvent(event)


# --------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------


def find_document(name: str) -> Path | None:
    """A text file of the program: next to the packaged program or in the source tree."""
    if getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent
    else:
        root = Path(__file__).resolve().parents[4]
    candidates = (root / "docs" / name, root / name)
    return next((path for path in candidates if path.is_file()), None)


def slug(heading: str) -> str:
    """Anchor of a heading by GitHub's rules, so that links work there and here."""
    cleaned = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return cleaned.replace(" ", "-")


def show_markdown(browser: QTextBrowser, text: str) -> list[tuple[int, str, int]]:
    """Render ``text`` in the colours of the theme; returns (level, heading, position) of the headings."""
    # HTML comments, e.g. the licence line, would be shown as text.
    browser.setMarkdown(re.sub(r"<!--.*?-->\s*", "", text, flags=re.DOTALL))
    document = browser.document()
    document.setDocumentMargin(12)
    edit = QTextCursor(document)
    edit.beginEditBlock()  # else a visible document is laid out again after each of thousands of changes
    try:
        _style_document(document, theme.current())
    finally:
        edit.endEditBlock()
    headings = []
    block = document.begin()
    while block.isValid():
        level = block.blockFormat().headingLevel()
        if level and block.text().strip():
            headings.append((level, block.text().strip(), block.position()))
        block = block.next()
    browser.moveCursor(QTextCursor.MoveOperation.Start)
    return headings


def _style_document(document: QTextDocument, t: theme.Theme) -> None:
    """Qt gives Markdown no style of its own: add spacing, colours and code backgrounds."""
    cursor = QTextCursor(document)
    block = document.begin()
    while block.isValid():
        format_ = block.blockFormat()
        level = format_.headingLevel()
        cursor.setPosition(block.position())
        change = QTextBlockFormat()
        if level:
            change.setTopMargin(0 if block.blockNumber() == 0 else 18 if level < 3 else 12)
            change.setBottomMargin(6)
        elif format_.hasProperty(QTextFormat.Property.BlockCodeFence) or format_.nonBreakableLines():
            change.setBackground(QColor(t.window))
            change.setLeftMargin(_GRID)
        elif cursor.currentTable() is None:
            change.setBottomMargin(3 if block.textList() else 8)
            change.setLineHeight(115, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
            if format_.hasProperty(QTextFormat.Property.BlockQuoteLevel):
                change.setBackground(QColor(t.window))
        cursor.mergeBlockFormat(change)
        _style_characters(cursor, block, level, t)
        block = block.next()
    _style_tables(document, t)


def _style_characters(cursor: QTextCursor, block: QTextBlock, level: int, t: theme.Theme) -> None:
    """Fonts and colours of headings and of inline code."""
    base = block.document().defaultFont().pointSizeF()
    spans = []
    iterator = block.begin()
    while not iterator.atEnd():
        fragment = iterator.fragment()
        if fragment.isValid() and (level or fragment.charFormat().fontFixedPitch()):
            spans.append((fragment.position(), fragment.length(), fragment.charFormat()))
        iterator += 1
    for position, length, format_ in spans:
        if format_.fontFixedPitch():
            format_.setFontFamilies(theme.mono_font().families())
            format_.setBackground(QColor(t.window))
        if level:
            format_.clearProperty(QTextFormat.Property.FontSizeAdjustment.value)
            format_.setFontPointSize(base * {1: 1.8, 2: 1.4, 3: 1.15}.get(level, 1.0))
            format_.setFontWeight(QFont.Weight.DemiBold)
            if level <= 2:
                format_.setForeground(QColor(t.accent))
        cursor.setPosition(position)
        cursor.setPosition(position + length, QTextCursor.MoveMode.KeepAnchor)
        cursor.setCharFormat(format_)


def _style_tables(document: QTextDocument, t: theme.Theme) -> None:
    for frame in document.rootFrame().childFrames():
        if not isinstance(frame, QTextTable):
            continue
        format_ = frame.format()
        format_.setBorder(1)
        format_.setBorderBrush(QBrush(QColor(t.border)))
        format_.setBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_Solid)
        format_.setCellPadding(5)
        format_.setTopMargin(4)
        format_.setBottomMargin(12)
        format_.setWidth(QTextLength(QTextLength.Type.PercentageLength, 99))
        frame.setFormat(format_)
        for column in range(frame.columns()):
            cell = frame.cellAt(0, column)
            cell_format = cell.format()
            cell_format.setBackground(QColor(t.window))
            cell.setFormat(cell_format)


# --------------------------------------------------------------------------------------
# Manual window
# --------------------------------------------------------------------------------------

_NO_MANUAL = f"""# {APP_NAME}

The manual is not part of this copy of the program. The installer puts it into the folder `docs`
next to the program.

The most important steps:

1. Connect the probe to CH1 and set its switch and the probe factor in the program to the same value.
2. Press **Auto set** (Ctrl+A). The program looks for the signal and chooses scale, time base and trigger.
3. Turn the knobs with the mouse wheel. Press **Space** to stop and look at the record.

Never connect the scope to mains voltage. Its ground clip is connected to the ground of the PC.
"""


class _ManualText(QTextBrowser):
    """Text that keeps its place when it is wrapped anew, because the window or the font changed."""

    def __init__(self) -> None:
        super().__init__()
        self._place: tuple[int, int] | None = None  # see place(); None after the user has scrolled
        self._wrapping = False
        self.verticalScrollBar().valueChanged.connect(self._scrolled)

    def place(self) -> tuple[int, int]:
        """The character at the top edge, and how many pixels its line begins below that edge."""
        if self._place is None:
            if self.verticalScrollBar().value() == 0:
                self._place = 0, 0
            else:
                cursor = self.cursorForPosition(QPoint(0, 0))
                self._place = cursor.position(), self.cursorRect(cursor).top()
        return self._place

    def go_to_place(self, place: tuple[int, int]) -> None:
        bar = self.verticalScrollBar()
        if place == (0, 0):
            bar.setValue(0)
            return
        cursor = QTextCursor(self.document())
        cursor.setPosition(min(place[0], max(self.document().characterCount() - 1, 0)))
        bar.setValue(bar.value() + self.cursorRect(cursor).top() - place[1])

    def resizeEvent(self, event: QResizeEvent) -> None:
        # The place is kept over many steps of a drag: read anew at each, it would drift by lines.
        place = self.place()
        self._wrapping = True
        try:
            super().resizeEvent(event)
            self.go_to_place(place)
        finally:
            self._wrapping = False

    def _scrolled(self) -> None:
        if not self._wrapping:
            self._place = None


class HelpWindow(QDialog):
    """The manual with table of contents and search, and a page with the keyboard shortcuts."""

    def __init__(self, state: AppState, parent: QWidget | None = None, manual: Path | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.setWindowTitle(f"{APP_NAME} - Manual")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.setModal(False)
        self._path = manual or find_document(MANUAL)
        self._anchors: dict[str, int] = {}
        self._matches: list[QTextCursor] = []
        self._match = -1
        self.browser = self._make_browser()
        self.contents = self._make_contents()
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.addTab(self._make_manual_page(), "Manual")
        self.shortcuts = ShortcutsPage()
        self.tabs.addTab(scrolled(self.shortcuts), "Keyboard shortcuts")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(_GRID, _GRID, _GRID, _GRID)
        layout.addWidget(self.tabs)
        QShortcut(QKeySequence.StandardKey.Find, self, self._focus_search)
        QShortcut(QKeySequence(Qt.Key.Key_F3), self, lambda: self.find_next(1))
        QShortcut(QKeySequence("Shift+F3"), self, lambda: self.find_next(-1))
        self._outdated = False
        theme.notifier.changed.connect(self._theme_changed)
        self._render()
        screen = QGuiApplication.primaryScreen().availableGeometry()
        self.resize(
            min(scale_to_font(980), round(screen.width() * 0.9)),
            min(scale_to_font(680), round(screen.height() * 0.88)),
        )

    # -- construction ------------------------------------------------------------------

    def _make_browser(self) -> _ManualText:
        browser = _ManualText()
        browser.setAccessibleName("Manual text")
        browser.setOpenLinks(False)
        browser.setFrameShape(QFrame.Shape.NoFrame)
        browser.anchorClicked.connect(self._follow)
        if self._path is not None:
            browser.setSearchPaths([str(self._path.parent)])
        return browser

    def _make_contents(self) -> QTreeWidget:
        tree = QTreeWidget()
        tree.setHeaderHidden(True)
        tree.setAccessibleName("Table of contents")
        tree.setToolTip("Click a chapter to go there")
        tree.setTextElideMode(Qt.TextElideMode.ElideRight)
        tree.setIndentation(14)
        tree.currentItemChanged.connect(self._chapter_chosen)
        return tree

    def _make_manual_page(self) -> QWidget:
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search the manual")
        self.search.setToolTip("Search the manual (Ctrl+F). Enter or F3 goes to the next place")
        self.search.setAccessibleName("Search the manual")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._search)
        self.search.returnPressed.connect(lambda: self.find_next(1))
        self.search_state = label("", "dim", wrap=False)
        row = QHBoxLayout()
        row.addWidget(self.search, 1)
        for text, tip, step in (("▲", "Previous place (Shift+F3)", -1), ("▼", "Next place (F3)", 1)):
            button = QToolButton()
            button.setText(text)
            button.setToolTip(tip)
            button.setAccessibleName(tip)
            button.clicked.connect(lambda _=False, step=step: self.find_next(step))
            row.addWidget(button)
        side = QWidget()
        column = QVBoxLayout(side)
        column.setContentsMargins(0, _GRID, 0, 0)
        column.addLayout(row)
        column.addWidget(self.search_state)
        column.addWidget(self.contents, 1)
        splitter = QSplitter()
        splitter.addWidget(side)
        splitter.addWidget(self.browser)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([scale_to_font(250), scale_to_font(730)])
        splitter.setChildrenCollapsible(False)
        return splitter

    # -- content -----------------------------------------------------------------------

    def _theme_changed(self, *_: object) -> None:
        self._outdated = True
        if self.isVisible():
            self._render()

    def showEvent(self, event: QShowEvent) -> None:
        if self._outdated:
            self._render()
        super().showEvent(event)

    def _render(self) -> None:
        self._outdated = False
        text = _NO_MANUAL
        if self._path is not None:
            try:
                text = self._path.read_text(encoding="utf-8")
            except OSError as error:
                text = f"{_NO_MANUAL}\n\n`{self._path}` cannot be read: {error.strerror}."
        self._show_text(text)

    def _show_text(self, text: str) -> None:
        place = self.browser.place()
        headings = show_markdown(self.browser, text)
        single_title = sum(level == 1 for level, _, _ in headings) == 1
        self._anchors = {}
        self.contents.blockSignals(True)
        self.contents.clear()
        parents: list[tuple[int, QTreeWidgetItem]] = []
        for level, title, start in headings:
            name = anchor = slug(title)
            number = 0
            while anchor in self._anchors:
                number += 1
                anchor = f"{name}-{number}"
            self._anchors[anchor] = start
            if level > 3 or (level == 1 and single_title):
                continue
            while parents and parents[-1][0] >= level:
                parents.pop()
            item = QTreeWidgetItem(parents[-1][1] if parents else self.contents.invisibleRootItem(), [title])
            item.setData(0, Qt.ItemDataRole.UserRole, anchor)
            item.setToolTip(0, title)
            item.setSizeHint(0, QSize(0, self.contents.fontMetrics().height() + _GRID))
            parents.append((level, item))
        self.contents.blockSignals(False)
        self.browser.go_to_place(place)
        self._search(self.search.text())

    def open_at(self, anchor: str = "") -> None:
        """Show the chapter ``anchor`` (as in ``MANUAL.md#anchor``), or the start if there is none."""
        self.show()
        self.raise_()
        self.activateWindow()
        if anchor == SHORTCUTS_ANCHOR:
            self.tabs.setCurrentIndex(1)
            return
        self.tabs.setCurrentIndex(0)
        if anchor:
            self._go_to(anchor)

    def _go_to(self, anchor: str) -> bool:
        exact = anchor if anchor in self._anchors else None
        found = exact or next((name for name in self._anchors if name.startswith(anchor)), None)
        if found is None:
            return False
        cursor = QTextCursor(self.browser.document())
        # Scrolling to the end first puts the heading at the top instead of the bottom.
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.browser.setTextCursor(cursor)
        cursor.setPosition(self._anchors[found])
        self.browser.setTextCursor(cursor)
        self._mark_chapter(found)
        return True

    def _mark_chapter(self, anchor: str) -> None:
        self.contents.blockSignals(True)
        for item in self.contents.findItems("*", Qt.MatchFlag.MatchWildcard | Qt.MatchFlag.MatchRecursive, 0):
            if item.data(0, Qt.ItemDataRole.UserRole) == anchor:
                self.contents.setCurrentItem(item)
        self.contents.blockSignals(False)

    def _chapter_chosen(self, item: QTreeWidgetItem | None) -> None:
        if item is not None:
            self._go_to(item.data(0, Qt.ItemDataRole.UserRole))

    def _follow(self, url: QUrl) -> None:
        if url.scheme() in ("http", "https", "mailto"):
            QDesktopServices.openUrl(url)
        elif url.hasFragment() and url.path() in ("", MANUAL):
            self._go_to(url.fragment())
        elif self._path is not None:
            target = self._path.parent / url.path()
            page = target.with_suffix(".html")  # Windows has no program for Markdown files
            open_path(page if target.suffix == ".md" and page.is_file() else target)

    # -- search ------------------------------------------------------------------------

    def _focus_search(self) -> None:
        self.tabs.setCurrentIndex(0)
        self.search.setFocus()
        self.search.selectAll()

    def _search(self, text: str) -> None:
        """Mark every occurrence and go to the first one after the present position."""
        self._matches, self._match = [], -1
        document = self.browser.document()
        text = text.strip()
        cursor = QTextCursor(document)
        while len(text) > 1 and len(self._matches) < _MAX_MATCHES:
            cursor = document.find(text, cursor)
            if cursor.isNull():
                break
            self._matches.append(QTextCursor(cursor))
        if self._matches:
            here = self.browser.textCursor().selectionStart()
            following = (i for i, m in enumerate(self._matches) if m.selectionStart() >= here)
            self._match = next(following, 0)
            self.browser.setTextCursor(self._matches[self._match])
        self._show_matches(bool(len(text) > 1))

    def find_next(self, step: int) -> None:
        if self._matches:
            self._match = (self._match + step) % len(self._matches)
            self.browser.setTextCursor(self._matches[self._match])
            self._show_matches(True)

    def _show_matches(self, searching: bool) -> None:
        t = theme.current()
        selections = []
        for index, cursor in enumerate(self._matches):
            selection = QTextBrowser.ExtraSelection()
            selection.cursor = cursor
            selection.format.setBackground(QColor(t.accent if index == self._match else t.warn))
            selection.format.setForeground(QColor(t.accent_text if index == self._match else t.window))
            selections.append(selection)
        self.browser.setExtraSelections(selections)
        if not searching:
            self.search_state.setText("Contents")
        elif self._matches:
            self.search_state.setText(f"Place {self._match + 1} of {len(self._matches)}")
        else:
            self.search_state.setText("Not found. Try another word.")


class ShortcutsPage(QWidget):
    """All shortcuts in as many columns as fit."""

    COLUMN_WIDTH = 330

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._layout = QGridLayout(self)
        self._layout.setContentsMargins(16, 16, 16, 16)
        self._layout.setHorizontalSpacing(24)
        self._layout.setVerticalSpacing(16)
        note = "These are the original keys. You can change them in the Help menu, under Keyboard shortcuts."
        self._layout.addWidget(label(note, "dim"), 0, 0, 1, 3)
        self._groups = [self._make_group(title, rows) for title, rows in SHORTCUTS]
        self._columns = 0
        self._arrange(2)

    @staticmethod
    def _make_group(title: str, rows: tuple[tuple[str, str], ...]) -> QWidget:
        group = QWidget()
        grid = QGridLayout(group)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(6)
        heading = label(title, "heading")
        grid.addWidget(heading, 0, 0, 1, 2)
        for row, (keys, meaning) in enumerate(rows, 1):
            key = QLabel(keys)
            key.setFont(theme.mono_font())
            grid.addWidget(key, row, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(label(meaning, "dim"), row, 1)
        grid.setColumnMinimumWidth(0, key.fontMetrics().horizontalAdvance("Shift+arrow keys"))
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(len(rows) + 1, 1)
        return group

    def _arrange(self, columns: int) -> None:
        if columns == self._columns:
            return
        for column in range(self._columns):
            self._layout.setColumnStretch(column, 0)
        self._columns = columns
        for index, group in enumerate(self._groups):
            self._layout.removeWidget(group)
            self._layout.addWidget(group, 1 + index // columns, index % columns)
        for column in range(columns):
            self._layout.setColumnStretch(column, 1)
        self._layout.setRowStretch(len(self._groups) + 1, 1)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._arrange(max(1, min(3, self.width() // scale_to_font(self.COLUMN_WIDTH))))


_window: HelpWindow | None = None


def show_help(state: AppState, anchor: str = "", parent: QWidget | None = None) -> HelpWindow:
    """Open the manual at ``anchor``.  There is only one manual window, which is used again."""
    global _window
    # A modal dialog blocks every window that is not its child, so the manual has to become one.
    owner = QApplication.activeModalWidget() or (parent.window() if parent is not None else None)
    if _window is not None and (not shiboken6.isValid(_window) or _window.parent() is not owner):
        if shiboken6.isValid(_window):
            _window.close()
            _window.deleteLater()
        _window = None
    if _window is None:
        _window = HelpWindow(state, owner)
    _window.open_at(anchor)
    return _window
