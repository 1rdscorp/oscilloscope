# SPDX-License-Identifier: GPL-3.0-or-later
"""Script console: a small Python editor with output and a reference of the object ``scope``.

Scripts run with all rights of the user, so only the Run button starts them.  The text is kept between two
starts of the program, but it never comes from a session file or a preset.
"""

from __future__ import annotations

import builtins
import html
import keyword
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFontInfo,
    QFontMetrics,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QResizeEvent,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QSplitter,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from scopestudio.automation.scpi import settings_table
from scopestudio.automation.script import EXAMPLES, ScriptOutcome, ScriptRunner, api_reference
from scopestudio.dsp.measurements import REGISTRY as MEASUREMENTS
from scopestudio.io import paths
from scopestudio.ui import theme
from scopestudio.ui.docks.base import Panel
from scopestudio.ui.docks.common import (
    bare_tabs,
)
from scopestudio.ui.files import (
    SCRIPT_FOLDER,
    ask_open_path,
    ask_save_path,
    remember_folder,
)
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ElidedLabel,
    action_button,
    menu_button,
    set_role,
    tool_button,
)

log = logging.getLogger(__name__)

_COMMAND = Qt.KeyboardModifier.ControlModifier
_FILE_FILTER = "Python scripts (*.py);;All files (*)"


# --------------------------------------------------------------------------------------
# Editor
# --------------------------------------------------------------------------------------


class PythonHighlighter(QSyntaxHighlighter):
    """Colours for keywords, strings, comments, numbers and the names a script gets for free."""

    _TRIPLE = ("'''", '"""')
    _TOKENS = re.compile(
        r"""(?P<comment>\#.*)
        |(?P<triple>[rbfuRBFU]{0,2}(?:'''|\"\"\"))
        |(?P<string>[rbfuRBFU]{0,2}(?:'(?:\\.|[^'\\])*'?|"(?:\\.|[^"\\])*"?))
        |(?P<number>\b(?:0[xXbBoO][\da-fA-F_]+|\d[\d_]*\.?\d*(?:[eE][+-]?\d+)?j?)\b)
        |(?P<word>[^\W\d]\w*)""",
        re.VERBOSE,
    )
    _OWN = frozenset({"scope", "np", "args", "sleep"})
    _BUILTINS = frozenset(name for name in dir(builtins) if not name.startswith("_"))

    def __init__(self, document: QTextDocument) -> None:
        super().__init__(document)
        self._formats: dict[str, QTextCharFormat] = {}
        self.restyle(theme.current())

    def restyle(self, t: theme.Theme) -> None:
        colors = {
            "keyword": t.accent,
            "string": t.ok,
            "comment": t.dim,
            "number": t.trigger,
            "own": t.traces["MATH1"],
            "builtin": t.traces["CH2"],
        }
        for name, color in colors.items():
            style = QTextCharFormat()
            style.setForeground(QColor(color))
            style.setFontItalic(name == "comment")
            self._formats[name] = style
        self.rehighlight()

    def highlightBlock(self, text: str) -> None:
        position = 0
        self.setCurrentBlockState(0)
        if self.previousBlockState() > 0:
            position = self._finish_triple(text, 0, 0, self.previousBlockState() - 1)
        while match := self._TOKENS.search(text, position):
            kind, start, position = match.lastgroup, match.start(), match.end()
            if kind == "triple":
                position = self._finish_triple(text, start, position, self._TRIPLE.index(match[0][-3:]))
            elif kind == "word":
                self._paint_word(match[0], start)
            else:
                self.setFormat(start, position - start, self._formats[kind])

    def _finish_triple(self, text: str, start: int, search_from: int, mark: int) -> int:
        """Paint up to the end of a triple-quoted string, which may be in a later line."""
        end = text.find(self._TRIPLE[mark], search_from)
        if end < 0:
            self.setCurrentBlockState(mark + 1)
            end = len(text)
        else:
            end += 3
        self.setFormat(start, end - start, self._formats["string"])
        return end

    def _paint_word(self, word: str, start: int) -> None:
        kind = (
            "keyword" if keyword.iskeyword(word)
            else "own" if word in self._OWN
            else "builtin" if word in self._BUILTINS
            else ""
        )  # fmt: skip
        if kind:
            self.setFormat(start, len(word), self._formats[kind])


class _Gutter(QWidget):
    """Line numbers beside the editor."""

    def __init__(self, editor: CodeEditor) -> None:
        super().__init__(editor)
        self._editor = editor

    def sizeHint(self) -> QSize:
        return QSize(self._editor.gutter_width(), 0)

    def paintEvent(self, event: QPaintEvent) -> None:
        self._editor.paint_gutter(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        cursor = self._editor.cursorForPosition(QPoint(0, round(event.position().y())))
        self._editor.go_to_line(cursor.blockNumber() + 1)


class CodeEditor(QPlainTextEdit):
    """Plain text editor with the habits programmers expect."""

    INDENT = "    "

    run_requested = Signal()
    save_requested = Signal()
    leave_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setAccessibleName("Script")
        self.setPlaceholderText("Write Python here, or choose one of the examples.")
        self._error_line = 0
        self._gutter = _Gutter(self)
        self.highlighter = PythonHighlighter(self.document())
        self.blockCountChanged.connect(self._fit_gutter)
        self.updateRequest.connect(self._scroll_gutter)
        self.cursorPositionChanged.connect(self._mark_lines)
        self.document().contentsChange.connect(self._edited)
        self.restyle(theme.current())

    # -- appearance --------------------------------------------------------------------

    def restyle(self, t: theme.Theme) -> None:
        self.highlighter.restyle(t)
        self._fit_font()
        self._mark_lines()

    def _fit_font(self) -> None:
        font = theme.mono_font()
        if font != self.font():
            self.setFont(font)
        self.setTabStopDistance(4 * QFontMetrics(font).horizontalAdvance(" "))
        self._fit_gutter()

    def gutter_width(self) -> int:
        digits = max(2, len(str(self.blockCount())))
        return self.fontMetrics().horizontalAdvance("9") * (digits + 2) + 14

    def _fit_gutter(self, *_: object) -> None:
        self.setViewportMargins(self.gutter_width(), 0, 0, 0)
        frame = self.contentsRect()
        self._gutter.setGeometry(QRect(frame.left(), frame.top(), self.gutter_width(), frame.height()))

    def _scroll_gutter(self, area: QRect, dy: int) -> None:
        if dy:
            self._gutter.scroll(0, dy)
        else:
            self._gutter.update(0, area.y(), self._gutter.width(), area.height())

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit_gutter()

    def paint_gutter(self, event: QPaintEvent) -> None:
        with QPainter(self._gutter) as painter:
            self._draw_line_numbers(painter, event)

    def _draw_line_numbers(self, painter: QPainter, event: QPaintEvent) -> None:
        t = theme.current()
        painter.fillRect(event.rect(), QColor(t.raised))
        painter.setPen(QColor(t.border))
        edge = self._gutter.width() - 5
        painter.drawLine(edge, event.rect().top(), edge, event.rect().bottom())
        painter.setFont(self.font())
        width, height = self._gutter.width() - 10, self.fontMetrics().height()
        block, current = self.firstVisibleBlock(), self.textCursor().blockNumber()
        area = self.blockBoundingGeometry(block).translated(self.contentOffset())
        while block.isValid() and area.top() <= event.rect().bottom():
            number = block.blockNumber() + 1
            wrong = number == self._error_line
            painter.setPen(QColor(t.error if wrong else t.text if number == current + 1 else t.dim))
            text = f"! {number}" if wrong else str(number)
            row = QRect(0, round(area.top()), width, height)
            painter.drawText(row, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)
            block = block.next()
            area = self.blockBoundingGeometry(block).translated(self.contentOffset())

    def _mark_lines(self) -> None:
        """Highlight the current line and the one with the last error."""
        t = theme.current()
        marks = []
        here = self.textCursor()
        here.clearSelection()
        marks.append(self._line_mark(here, t.hover, 110))
        if 0 < self._error_line <= self.blockCount():
            wrong = QTextCursor(self.document().findBlockByNumber(self._error_line - 1))
            marks.append(self._line_mark(wrong, t.error, 60))
        self.setExtraSelections(marks)
        self._gutter.update()

    @staticmethod
    def _line_mark(cursor: QTextCursor, color: str, alpha: int) -> QTextEdit.ExtraSelection:
        mark = QTextEdit.ExtraSelection()
        shade = QColor(color)
        shade.setAlpha(alpha)
        mark.format.setBackground(shade)
        mark.format.setProperty(QTextFormat.Property.FullWidthSelection, True)
        mark.cursor = cursor
        return mark

    def set_error_line(self, line: int) -> None:
        """Mark ``line`` until the text changes; 0 removes the mark."""
        if line != self._error_line:
            self._error_line = line
            self._mark_lines()

    def _edited(self, _position: int, removed: int, added: int) -> None:
        if removed or added:
            self.set_error_line(0)

    def go_to_line(self, line: int) -> None:
        block = self.document().findBlockByNumber(max(0, min(line, self.blockCount()) - 1))
        self.setTextCursor(QTextCursor(block))
        self.centerCursor()
        self.setFocus()

    # -- keys --------------------------------------------------------------------------

    def _action_for(self, event: QKeyEvent) -> Callable[[], None] | None:
        key, modifiers = event.key(), event.modifiers()
        enter = key in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        if event.matches(QKeySequence.StandardKey.Save):
            return self.save_requested.emit
        if modifiers & _COMMAND and enter:
            return self.run_requested.emit
        if modifiers & _COMMAND and key == Qt.Key.Key_Slash:
            return self.toggle_comment
        if key == Qt.Key.Key_Escape and not modifiers:
            return self.leave_requested.emit
        if self.isReadOnly():
            return None
        if key == Qt.Key.Key_Tab and not modifiers:
            return self.indent
        if key == Qt.Key.Key_Backtab:
            return self.unindent
        if enter and not modifiers:
            return self.new_line
        if key == Qt.Key.Key_Backspace and not modifiers and self._in_indentation():
            return self._delete_indent
        return None

    def event(self, event: QEvent) -> bool:
        # The main window has shortcuts for some of these keys; while typing they belong to the editor.
        if event.type() == QEvent.Type.ShortcutOverride and self._action_for(event) is not None:
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        action = self._action_for(event)
        if action is None:
            super().keyPressEvent(event)
        else:
            action()
            event.accept()

    def new_line(self) -> None:
        """Keep the indentation, one level more after a colon."""
        cursor = self.textCursor()
        before = cursor.block().text()[: cursor.positionInBlock()]
        indent = re.match(r"\s*", before)[0]
        if before.split("#")[0].rstrip().endswith(":"):
            indent += self.INDENT
        cursor.insertText("\n" + indent)
        self.setTextCursor(cursor)
        self.ensureCursorVisible()

    def _in_indentation(self) -> bool:
        cursor = self.textCursor()
        before = cursor.block().text()[: cursor.positionInBlock()]
        return not cursor.hasSelection() and len(before) >= len(self.INDENT) and not before.strip(" ")

    def _delete_indent(self) -> None:
        cursor = self.textCursor()
        for _ in range(cursor.positionInBlock() % len(self.INDENT) or len(self.INDENT)):
            cursor.deletePreviousChar()

    def _change_lines(self, change: Callable[[list[str]], list[str]]) -> None:
        """Replace the selected lines, or the current one, as one step of undo."""
        cursor = self.textCursor()
        first = self.document().findBlock(cursor.selectionStart())
        last = self.document().findBlock(cursor.selectionEnd())
        if last != first and cursor.selectionEnd() == last.position():
            last = last.previous()  # the selection ends in front of this line
        begin = first.position()
        cursor.setPosition(begin)
        cursor.setPosition(last.position() + last.length() - 1, QTextCursor.MoveMode.KeepAnchor)
        lines = cursor.selectedText().split("\u2029")
        cursor.insertText("\n".join(change(lines)))
        if len(lines) > 1:
            stop = cursor.position()
            cursor.setPosition(begin)
            cursor.setPosition(stop, QTextCursor.MoveMode.KeepAnchor)
        self.setTextCursor(cursor)

    def indent(self) -> None:
        cursor = self.textCursor()
        if cursor.hasSelection():
            self._change_lines(lambda lines: [self.INDENT + line if line else line for line in lines])
        else:
            cursor.insertText(" " * (4 - cursor.positionInBlock() % 4))

    def unindent(self) -> None:
        self._change_lines(lambda lines: [re.sub(r"^ {1,4}", "", line) for line in lines])

    def toggle_comment(self) -> None:
        def change(lines: list[str]) -> list[str]:
            code = [line for line in lines if line.strip()]
            if code and all(line.lstrip().startswith("#") for line in code):
                return [re.sub(r"^(\s*)# ?", r"\1", line) for line in lines]
            margin = min((len(line) - len(line.lstrip()) for line in code), default=0)
            return [f"{line[:margin]}# {line[margin:]}" if line.strip() else line for line in lines]

        self._change_lines(change)

    def replace_text(self, text: str) -> None:
        """Set a new text in a way that Ctrl+Z can take back."""
        cursor = QTextCursor(self.document())
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.insertText(text)
        cursor.movePosition(QTextCursor.MoveOperation.Start)
        self.setTextCursor(cursor)


# --------------------------------------------------------------------------------------
# Output and reference
# --------------------------------------------------------------------------------------


class OutputView(QPlainTextEdit):
    """What scripts print.

    :meth:`feed` may be called on any thread.  A script that prints faster than the text can be shown is
    slowed down instead of filling the memory.
    """

    LINES = 5000
    PIECE = 16_000  # characters per update, which take a few milliseconds
    WAITING = 200_000  # characters after which the script has to wait

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)  # tables stay tables
        self.setMaximumBlockCount(self.LINES)
        self.setAccessibleName("Output of the script")
        self.setPlaceholderText("Everything the script prints appears here.")
        self.setToolTip(f"What the script prints. The last {self.LINES} lines are kept")
        self._pieces: deque[str] = deque()
        self._size = 0
        self._changed = threading.Condition()
        self._follow = True  # keep the newest line in view until the user scrolls away
        self.verticalScrollBar().actionTriggered.connect(self._scrolled)

    def _scrolled(self, *_: object) -> None:
        bar = self.verticalScrollBar()
        self._follow = bar.sliderPosition() >= bar.maximum()

    def wheelEvent(self, event: QWheelEvent) -> None:
        super().wheelEvent(event)
        self._scrolled()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._follow:
            self.scroll_to_end()

    def scroll_to_end(self) -> None:
        self._follow = True
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())

    def feed(self, text: str) -> None:
        with self._changed:
            deadline = time.monotonic() + 1.0
            while self._size > self.WAITING and time.monotonic() < deadline:
                self._changed.wait(0.02)
            self._pieces.append(text)
            self._size += len(text)

    def show_waiting(self, everything: bool = False) -> None:
        """Move waiting text to the screen; GUI thread."""
        text = self._take(everything)
        if not text:
            return
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text)
        if self._follow:
            self.scroll_to_end()

    def _take(self, everything: bool) -> str:
        with self._changed:
            taken, length = [], 0
            while self._pieces and (everything or length < self.PIECE):
                taken.append(self._pieces.popleft())
                length += len(taken[-1])
            self._size -= length
            self._changed.notify_all()
        text = "".join(taken)
        # More than fits is not worth laying out.
        return "".join(text.splitlines(keepends=True)[-self.LINES :]) if len(text) > self.PIECE else text


def _markup(text: str) -> str:
    """The little Markdown of the doc strings as HTML."""
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*([^*\s][^*]*)\*", r"<i>\1</i>", text)
    return "".join(f"<p>{part}</p>" for part in text.split("\n\n"))


class ReferenceView(QWidget):
    """Everything ``scope`` can do, with a filter."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(4)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Find a function, setting or measurement")
        self.filter.setAccessibleName("Find in the reference")
        self.filter.setToolTip("Show only entries with this text, e.g. trigger or save")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(lambda _: self.refresh())
        self.view = QTextBrowser()
        self.view.setAccessibleName("Reference")
        self.view.setOpenLinks(False)
        layout.addWidget(self.filter)
        layout.addWidget(self.view, 1)
        self._sections = [*self._functions(), self._settings(), self._measurements()]
        self.refresh()

    @staticmethod
    def _functions() -> list[tuple[str, str, list[tuple[str, str]]]]:
        intro = (
            "The object <code>scope</code> controls the oscilloscope. NumPy is available as <code>np</code>."
        )
        return [
            (title, intro if number == 0 else "", [(e.signature, _markup(e.text)) for e in entries])
            for number, (title, entries) in enumerate(api_reference())
        ]

    @staticmethod
    def _settings() -> tuple[str, str, list[tuple[str, str]]]:
        rows = []
        for row in settings_table():
            if re.match(r"ch2\.|(math|references)\.[123]\.", row["path"]):
                continue  # the same again
            default = f", default {html.escape(row['default'])}" if row["default"] else ""
            rows.append((row["path"], f"<p>{html.escape(row['allowed'])}{default}</p>"))
        return (
            "Settings",
            "Paths for <code>scope.set()</code> and <code>scope.get()</code>. The same exist for "
            "<code>ch2</code>, <code>math.1</code> to <code>math.3</code> and <code>references.1</code> to "
            "<code>references.3</code>.",
            rows,
        )

    @staticmethod
    def _measurements() -> tuple[str, str, list[tuple[str, str]]]:
        rows = [
            (kind, f"<p>{html.escape(f'{d.label}: {d.description}')}</p>") for kind, d in MEASUREMENTS.items()
        ]
        return "Measurements", "Names for <code>scope.measure()</code>.", rows

    def refresh(self) -> None:
        t, wanted = theme.current(), self.filter.text().strip().lower()
        parts = [
            f"<style>code {{ font-family: '{QFontInfo(theme.mono_font()).family()}'; }} "
            f"h3 {{ color: {t.accent}; margin: 12px 0 2px 0; }} p {{ margin: 0 0 2px 16px; }} "
            f".name {{ margin: 6px 0 0 0; font-weight: 600; }} .none {{ color: {t.dim}; }}</style>"
        ]
        for title, intro, entries in self._sections:
            shown = [e for e in entries if not wanted or wanted in f"{title} {e[0]} {e[1]}".lower()]
            if not shown:
                continue
            parts.append(f"<h3>{title}</h3>")
            if intro and not wanted:
                parts.append(f"<p style='margin-left: 0'>{intro}</p>")
            parts += [f"<p class='name'><code>{html.escape(name)}</code></p>{text}" for name, text in shown]
        if len(parts) == 1:
            parts.append(f"<p class='none'>Nothing contains “{html.escape(wanted)}”.</p>")
        self.view.setHtml("".join(parts))


# --------------------------------------------------------------------------------------
# Panel
# --------------------------------------------------------------------------------------


class ScriptPanel(Panel):
    _TEXT, _PATH = "script/text", "script/path"

    _script_ended = Signal(object)  # ScriptOutcome, from the thread of the script

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self.path: Path | None = None  # file of the script, None = never saved
        self._started = 0.0
        self._runner: ScriptRunner | None = None
        self._outcome: ScriptOutcome | None = None  # of the last run, until the next one
        self._tick = QTimer(self)
        self._tick.setInterval(40)
        self._tick.timeout.connect(self._update_run)
        self._draft_timer = QTimer(self)
        self._draft_timer.setSingleShot(True)
        self._draft_timer.setInterval(1500)
        self._draft_timer.timeout.connect(self.save_draft)
        self._font_timer = QTimer(self)
        self._font_timer.setSingleShot(True)
        self._font_timer.setInterval(0)
        self._font_timer.timeout.connect(lambda: self._restyle(theme.current()))
        self.editor = CodeEditor()
        self.output = OutputView()
        self.reference = ReferenceView()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        layout.addLayout(self._build_buttons())
        layout.addWidget(self._build_split(), 1)
        self._connect()
        self._restore_draft()
        self._restyle(theme.current())
        self._show_state()

    # -- construction ------------------------------------------------------------------

    def _build_buttons(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        self.run_button = action_button(
            "Run", "Start the script (Ctrl+Enter in the editor). It has all rights that you have", self.run,
            emphasis="primary",
        )  # fmt: skip
        self.stop_button = action_button(
            "Stop", "End the running script (Ctrl+Enter in the editor)", self.stop
        )
        self.file_menu = QMenu(self)
        self.file_menu.addAction("New", self.new).setToolTip("Begin with an empty script")
        self.file_menu.addAction("Open…", self.open).setToolTip("Open a Python file")
        self.save_action = self.file_menu.addAction("Save\tCtrl+S", self.save)
        self.save_action.setToolTip("Save the script; the shortcut works in the editor")
        self.file_menu.addAction("Save as…", self.save_as).setToolTip("Save the script in another file")
        self.file_menu.setToolTipsVisible(True)
        self.file_button = menu_button("File", "New, open and save", self.file_menu)
        self.examples_menu = QMenu(self)
        for name, source in EXAMPLES.items():
            first_line = source.splitlines()[0].lstrip("# ")
            action = self.examples_menu.addAction(name, lambda s=source: self.load_example(s))
            action.setToolTip(first_line)
        self.examples_menu.setToolTipsVisible(True)
        self.examples_button = menu_button("Examples", "Small scripts to learn from", self.examples_menu)
        self.file_label = ElidedLabel(Qt.TextElideMode.ElideMiddle)
        set_role(self.file_label, "dim")
        self.status = QLabel()
        self.status.setAccessibleName("State of the script")
        self.status.linkActivated.connect(lambda line: self.editor.go_to_line(int(line)))
        for button in (self.run_button, self.stop_button, self.file_button, self.examples_button):
            row.addWidget(button)
        row.addWidget(self.file_label, 1)
        row.addWidget(self.status)
        return row

    def _build_split(self) -> QSplitter:
        self.tabs = bare_tabs()
        self.tabs.addTab(self.output, "Output")
        self.tabs.addTab(self.reference, "Reference")
        self.tabs.setTabToolTip(0, "What the script prints")
        self.tabs.setTabToolTip(1, "Functions, settings and measurements for scripts")
        self.clear_button = tool_button("Clear", "Empty the output", self.output.clear)
        self.tabs.setCornerWidget(self.clear_button)
        self.tabs.currentChanged.connect(lambda index: self.clear_button.setVisible(index == 0))
        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(8)
        self.split.addWidget(self.editor)
        self.split.addWidget(self.tabs)
        self.split.setStretchFactor(0, 3)
        self.split.setStretchFactor(1, 2)
        self.split.setFrameShape(QFrame.Shape.NoFrame)
        for widget in (self.editor, self.tabs):
            widget.setMinimumSize(160, 72)
        return self.split

    def _connect(self) -> None:
        self.editor.run_requested.connect(self.toggle_run)
        self.editor.save_requested.connect(self.save)
        self.editor.leave_requested.connect(self._leave_editor)
        self.editor.textChanged.connect(self._draft_timer.start)
        self.editor.modificationChanged.connect(lambda _: self._show_file())
        self._script_ended.connect(self._ended)
        theme.notifier.changed.connect(self._restyle)
        QApplication.instance().aboutToQuit.connect(self.shut_down)

    def _restyle(self, t: theme.Theme) -> None:
        self.editor.restyle(t)
        self.output.setFont(theme.mono_font())
        self.output.scroll_to_end()
        self.reference.refresh()
        self._show_outcome()  # the link has a colour of its own

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        # A new text size arrives in several steps, and a new style sheet replaces the fonts of the widgets.
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange) and hasattr(self, "_font_timer"):
            self._font_timer.start()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        # Beside each other in the wide dock below the waveform, on top of each other in a narrow one.
        few_columns = self.width() < 90 * self.fontMetrics().averageCharWidth()
        narrow = few_columns and self.width() < 1.6 * self.height()
        self.split.setOrientation(Qt.Orientation.Vertical if narrow else Qt.Orientation.Horizontal)

    def _leave_editor(self) -> None:
        """Esc: the Tab key belongs to the editor, so there has to be another way out for the keyboard."""
        (self.stop_button if self.running else self.run_button).setFocus()

    # -- running -----------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._runner is not None

    def toggle_run(self) -> None:
        if self.running:
            self.stop()
        else:
            self.run()

    def run(self) -> None:
        """Start the script that is in the editor, saved or not."""
        source = self.editor.toPlainText()
        if self.running:
            return
        if not source.strip():
            self._set_status("Write a script or choose an example first.", "warn")
            return
        self.save_draft()
        self._outcome = None
        self.editor.set_error_line(0)
        self.tabs.setCurrentIndex(0)
        self.output.scroll_to_end()
        self.output.feed(f"--- {time.strftime('%H:%M:%S')} {self._name()} ---\n")
        self._runner = ScriptRunner(
            self.state.instrument, self.output.feed, self._script_ended.emit, screenshot=self._screenshot()
        )
        self._started = time.monotonic()
        self._runner.start(source, self._name())
        self._tick.start()
        self._show_state()

    def stop(self) -> None:
        if self._runner is not None:
            self._runner.stop()
            self._set_status("Stopping…", "warn")

    def _screenshot(self) -> Callable[[], bytes] | None:
        """Function that takes a picture of the screen from another thread, if the main window has one."""
        from scopestudio.ui.dialogs.preferences import remote_control

        return remote_control(self.state).screenshot

    def _update_run(self) -> None:
        self.output.show_waiting()
        if self._runner is not None and self.status.text() != "Stopping…":
            self._set_status(f"Running, {time.monotonic() - self._started:.0f} s", "ok")

    def _ended(self, outcome: ScriptOutcome) -> None:
        self._runner = None
        self._tick.stop()
        self.output.show_waiting(everything=True)
        self._show_state()
        self.editor.set_error_line(outcome.line)
        self._outcome = outcome
        self._show_outcome()

    def _show_outcome(self) -> None:
        outcome = self._outcome
        if outcome is None:
            return
        if outcome.ok:
            self._set_status(f"Finished after {_duration(outcome.seconds)}", "ok")
        elif outcome.status == "stopped":
            self._set_status(f"Stopped after {_duration(outcome.seconds)}", "warn")
        else:
            color = theme.current().error
            place = f' in <a href="{outcome.line}" style="color: {color}">line {outcome.line}</a>'
            self._set_status(f"Error{place if outcome.line else ''}", "error", outcome.message)

    def _show_state(self) -> None:
        self.run_button.setEnabled(not self.running)
        self.stop_button.setEnabled(self.running)
        if not self.running and not self.status.text():
            self._set_status("Ready", "dim")
        self._show_file()

    def _set_status(self, text: str, role: str, tooltip: str = "") -> None:
        set_role(self.status, role)
        self.status.setText(text)
        self.status.setToolTip(tooltip)

    def shut_down(self) -> None:
        """The program ends: keep the text and stop a running script."""
        self.save_draft()
        if self._runner is not None:
            self._runner.stop()

    # -- files -------------------------------------------------------------------------

    def _name(self) -> str:
        return self.path.name if self.path is not None else "script.py"

    def _show_file(self) -> None:
        modified = self.editor.document().isModified()
        name = self._name() if self.path is not None else "Not saved yet"
        text = f"{name} (changed)" if modified and self.path is not None else name
        self.file_label.setText(text)
        self.file_label.setToolTip(str(self.path or text))
        self.save_action.setEnabled(modified or self.path is None)

    def _may_discard(self) -> bool:
        """Ask before unsaved changes get lost."""
        if not self.editor.document().isModified() or not self.editor.toPlainText().strip():
            return True
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self,
            "Unsaved script",
            f"Do you want to save the changes in {self._name()}?",
            buttons.Save | buttons.Discard | buttons.Cancel,
            buttons.Save,
        )
        if answer == buttons.Save:
            return self.save()
        return answer == buttons.Discard

    def _show_text(self, text: str, path: Path | None) -> None:
        self.path = path
        self.editor.replace_text(text)
        self.editor.document().setModified(False)
        self._show_file()
        self.save_draft()

    def new(self) -> None:
        if self._may_discard():
            self._show_text("", None)
            self.editor.setFocus()

    def open(self) -> None:
        if not self._may_discard():
            return
        path = ask_open_path(self.state, self, "Open script", _FILE_FILTER, SCRIPT_FOLDER)
        if path is not None:
            self.open_file(path)

    def open_file(self, path: Path) -> bool:
        """Show the script in ``path``; it is not started."""
        try:
            text = path.read_text(encoding="utf-8-sig")
        except OSError as error:
            self._complain("The script cannot be opened", paths.read_error(path, error))
            return False
        except UnicodeDecodeError:
            self._complain(
                "The script cannot be opened", paths.FileError(f"{path.name} is no text file in UTF-8.")
            )
            return False
        remember_folder(self.state, path, SCRIPT_FOLDER)
        self._show_text(text, path)
        return True

    def save(self) -> bool:
        return self.save_as() if self.path is None else self.save_file(self.path)

    def save_as(self) -> bool:
        path = ask_save_path(self.state, self, "Save script", self._name(), _FILE_FILTER, SCRIPT_FOLDER)
        return path is not None and self.save_file(path)

    def save_file(self, path: Path) -> bool:
        try:
            paths.write_text(path, self.editor.toPlainText())
        except paths.FileError as error:
            self._complain("The script was not saved", error)
            return False
        self.path = path
        remember_folder(self.state, path, SCRIPT_FOLDER)
        self.editor.document().setModified(False)
        self._show_file()
        self.save_draft()
        return True

    def _complain(self, title: str, error: paths.FileError) -> None:
        QMessageBox.warning(self, title, f"{error}\n{error.hint}".strip())

    def load_example(self, source: str) -> None:
        if self._may_discard():
            self._show_text(source, None)
            if not self.running:
                self._outcome = None
                self._set_status("Ready", "dim")
            self.editor.setFocus()

    # -- draft -------------------------------------------------------------------------

    def save_draft(self) -> None:
        """Remember the text for the next start of the program."""
        self._draft_timer.stop()
        self.state.preferences.setValue(self._TEXT, self.editor.toPlainText())
        self.state.preferences.setValue(self._PATH, str(self.path or ""))

    def _restore_draft(self) -> None:
        text = self.state.preferences.value(self._TEXT)
        stored = str(self.state.preferences.value(self._PATH, "") or "")
        path = Path(stored) if stored else None
        if text is None:
            text = next(iter(EXAMPLES.values()))
        self.editor.setPlainText(str(text))
        self.path = path
        self.editor.document().setModified(path is not None and _content(path) != str(text))
        self._show_file()


def _content(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return None


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    return f"{int(seconds // 60)} min {int(seconds % 60)} s"
