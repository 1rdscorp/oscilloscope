# SPDX-License-Identifier: GPL-3.0-or-later
"""The script console, driven through its real widgets."""

import time

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent, QTextCursor
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox

from scopestudio.automation.script import EXAMPLES
from scopestudio.core import types as T
from scopestudio.ui import theme
from scopestudio.ui.docks.script import OutputView, ScriptPanel
from timing import budget

CTRL = Qt.KeyboardModifier.ControlModifier
SHIFT = Qt.KeyboardModifier.ShiftModifier


@pytest.fixture
def panel(state, qtbot):
    found = ScriptPanel(state)
    qtbot.addWidget(found)
    found.resize(950, 260)
    found.show()
    qtbot.waitExposed(found)
    yield found
    found.shut_down()
    found.editor.document().setModified(False)


def type_text(qtbot, panel, text):
    """Real key presses, line by line."""
    panel.editor.setPlainText("")
    for number, line in enumerate(text.split("\n")):
        if number:
            qtbot.keyClick(panel.editor, Qt.Key.Key_Return)
        qtbot.keyClicks(panel.editor, line)


def run(qtbot, panel, source, timeout=10_000):
    panel.editor.setPlainText(source)
    qtbot.mouseClick(panel.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not panel.running, timeout=timeout)
    return panel.output.toPlainText()


def test_starts_with_an_example_that_runs(panel, qtbot):
    assert panel.editor.toPlainText() == next(iter(EXAMPLES.values()))
    qtbot.mouseClick(panel.run_button, Qt.MouseButton.LeftButton)
    assert panel.running and not panel.run_button.isEnabled() and panel.stop_button.isEnabled()
    qtbot.waitUntil(lambda: not panel.running, timeout=15_000)
    assert "Triggered: True" in panel.output.toPlainText()
    assert panel.status.text().startswith("Finished") and panel.run_button.isEnabled()


def test_scripts_change_the_instrument(panel, qtbot, state):
    text = run(qtbot, panel, 'scope.set("ch1.volts_per_div", "200m")\nprint(scope.get("ch1.volts_per_div"))')
    assert "0.2" in text and state.settings.ch1.volts_per_div == 0.2


def test_typing_indents_like_python(panel, qtbot):
    type_text(qtbot, panel, "for k in range(3):\nif k:  # odd: or even\nprint(k)")
    assert panel.editor.toPlainText() == "for k in range(3):\n    if k:  # odd: or even\n        print(k)"
    qtbot.keyClick(panel.editor, Qt.Key.Key_Return)
    qtbot.keyClick(panel.editor, Qt.Key.Key_Backspace)
    qtbot.keyClicks(panel.editor, "x")
    assert panel.editor.toPlainText().endswith("\n    x")


def test_tab_and_comments_work_on_selected_lines(panel, qtbot):
    editor = panel.editor
    editor.setPlainText("a\n\nb\nc")
    cursor = editor.textCursor()
    cursor.setPosition(0)
    cursor.setPosition(4, QTextCursor.MoveMode.KeepAnchor)  # up to the b
    editor.setTextCursor(cursor)
    qtbot.keyClick(editor, Qt.Key.Key_Tab)
    assert editor.toPlainText() == "    a\n\n    b\nc"
    qtbot.keyClick(editor, Qt.Key.Key_Slash, CTRL)
    assert editor.toPlainText() == "    # a\n\n    # b\nc"
    qtbot.keyClick(editor, Qt.Key.Key_Slash, CTRL)
    qtbot.keyClick(editor, Qt.Key.Key_Backtab, SHIFT)
    assert editor.toPlainText() == "a\n\nb\nc"
    editor.undo()
    assert editor.toPlainText() == "    a\n\n    b\nc"
    editor.setPlainText("ab")
    editor.moveCursor(QTextCursor.MoveOperation.End)
    qtbot.keyClick(editor, Qt.Key.Key_Tab)
    assert editor.toPlainText() == "ab  "


def test_keys_of_the_editor_do_not_reach_the_window(panel, qtbot):
    window = QMainWindow()
    qtbot.addWidget(window)
    fired = []
    for keys in ("Ctrl+S", "Ctrl+Return", "Space", "T", "Escape"):
        action = window.addAction(keys)
        action.setShortcut(keys)
        action.triggered.connect(lambda _=False, k=keys: fired.append(k))
    window.setCentralWidget(panel)
    window.show()
    panel.editor.setFocus()
    for key, modifiers in (
        (Qt.Key.Key_S, CTRL), (Qt.Key.Key_Return, CTRL), (Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    ):  # fmt: skip
        event = QKeyEvent(QEvent.Type.ShortcutOverride, key, modifiers)
        event.ignore()
        QApplication.sendEvent(panel.editor, event)
        assert event.isAccepted()
    qtbot.keyClick(panel.editor, Qt.Key.Key_Escape)
    assert panel.run_button.hasFocus() or not window.isActiveWindow()
    assert fired == []
    window.takeCentralWidget()


def test_ctrl_enter_starts_and_stops(panel, qtbot):
    panel.editor.setPlainText("while True:\n    scope.sleep(1)")
    qtbot.keyClick(panel.editor, Qt.Key.Key_Return, CTRL)
    assert panel.running
    qtbot.waitUntil(lambda: panel.status.text().startswith("Running"), timeout=2000)
    qtbot.keyClick(panel.editor, Qt.Key.Key_Return, CTRL)
    qtbot.waitUntil(lambda: not panel.running, timeout=3000)
    assert panel.status.text().startswith("Stopped")


def test_error_is_marked_and_linked(panel, qtbot):
    text = run(qtbot, panel, "a = 1\n\nscope.set('ch1.foo', a)\n")
    assert "There is no setting 'ch1.foo'" in text and "line 3" in panel.status.text()
    assert len(panel.editor.extraSelections()) == 2
    panel.status.linkActivated.emit("3")
    assert panel.editor.textCursor().blockNumber() == 2
    qtbot.keyClicks(panel.editor, "#")  # editing removes the mark
    assert len(panel.editor.extraSelections()) == 1


def test_empty_script_and_hidden_text(panel, qtbot):
    panel.editor.setPlainText("  \n")
    qtbot.mouseClick(panel.run_button, Qt.MouseButton.LeftButton)
    assert not panel.running and "example" in panel.status.text()


def test_stop_button_ends_a_flood(panel, qtbot):
    """Millions of lines must neither freeze the window nor fill the memory."""
    panel.editor.setPlainText("k = 0\nwhile True:\n    print('line', k)\n    k += 1")
    qtbot.mouseClick(panel.run_button, Qt.MouseButton.LeftButton)
    longest, begin = 0.0, time.perf_counter()
    while time.perf_counter() - begin < 1.0:
        before = time.perf_counter()
        QApplication.processEvents()
        longest = max(longest, time.perf_counter() - before)
        time.sleep(0.002)
    assert longest < budget(0.25)
    assert panel.output._size <= OutputView.WAITING + 1000
    qtbot.mouseClick(panel.stop_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not panel.running, timeout=5000)
    assert panel.output.blockCount() <= OutputView.LINES
    qtbot.mouseClick(panel.clear_button, Qt.MouseButton.LeftButton)
    assert panel.output.toPlainText() == ""


def test_output_follows_until_the_user_scrolls(panel, qtbot):
    output = panel.output
    output.feed("\n".join(map(str, range(500))) + "\n")
    output.show_waiting(everything=True)
    bar = output.verticalScrollBar()
    assert bar.value() == bar.maximum()
    bar.setSliderPosition(100)
    bar.triggerAction(bar.SliderAction.SliderSingleStepAdd)
    place = bar.value()
    output.feed("more\n" * 50)
    output.show_waiting(everything=True)
    assert bar.value() == place


def test_save_open_and_unsaved_changes(panel, qtbot, tmp_path, monkeypatch):
    path = tmp_path / "one"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), ""))
    panel.editor.replace_text("print('µ')\n")
    qtbot.keyClick(panel.editor, Qt.Key.Key_S, CTRL)
    saved = tmp_path / "one.py"
    assert saved.read_text(encoding="utf-8") == "print('µ')\n" and panel.path == saved
    assert panel.file_label.text() == "one.py" and not panel.save_action.isEnabled()
    qtbot.keyClicks(panel.editor, "#")
    assert "changed" in panel.file_label.text() and panel.save_action.isEnabled()

    answers = []

    def question(*arguments):
        answers.append(arguments)
        return answer

    monkeypatch.setattr(QMessageBox, "question", question)
    answer = QMessageBox.StandardButton.Cancel
    panel.examples_menu.actions()[1].trigger()
    assert panel.path == saved and len(answers) == 1  # nothing was lost
    answer = QMessageBox.StandardButton.Save
    panel.examples_menu.actions()[1].trigger()
    assert saved.read_text(encoding="utf-8").startswith("#print")
    assert panel.editor.toPlainText() == list(EXAMPLES.values())[1] and panel.path is None
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(saved), ""))
    panel.file_menu.actions()[1].trigger()
    assert panel.path == saved and len(answers) == 2  # an example without changes needs no question
    panel.file_menu.actions()[0].trigger()
    assert panel.editor.toPlainText() == "" and panel.path is None


def test_file_errors_are_explained(panel, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: shown.append(a[2]))
    (tmp_path / "bad.py").write_bytes(b"\xff\xfe\x00")
    assert not panel.open_file(tmp_path / "nothing.py") and not panel.open_file(tmp_path / "bad.py")
    assert not panel.save_file(tmp_path / "no folder" / "x.py")
    assert "does not exist" in shown[0] and "UTF-8" in shown[1] and len(shown) == 3


def test_text_is_kept_between_starts(panel, state, qtbot, tmp_path):
    panel.save_file(tmp_path / "keep.py")
    panel.editor.setPlainText("print(5)")
    panel.shut_down()
    again = ScriptPanel(state)
    qtbot.addWidget(again)
    assert again.editor.toPlainText() == "print(5)" and again.path == tmp_path / "keep.py"
    assert again.editor.document().isModified() and not again.running
    again.editor.document().setModified(False)


def test_sessions_do_not_touch_scripts(panel, state):
    """Safety: replacing all settings neither changes nor starts a script."""
    text = panel.editor.toPlainText()
    state.instrument.apply_settings(T.ScopeSettings())
    assert panel.editor.toPlainText() == text and not panel.running
    assert "script" not in T.to_dict(T.ScopeSettings())


def test_reference_filter(panel, qtbot):
    panel.tabs.setCurrentIndex(1)
    assert not panel.clear_button.isVisible()
    view = panel.reference.view
    assert "scope.capture(" in view.toPlainText() and "ch1.volts_per_div" in view.toPlainText()
    qtbot.keyClicks(panel.reference.filter, "duty")
    assert "duty_pos" in view.toPlainText() and "scope.capture(" not in view.toPlainText()
    panel.reference.filter.setText("<nothing>")
    assert "Nothing contains" in view.toPlainText() and "<nothing>" in view.toPlainText()


@pytest.mark.parametrize("size", [(950, 260), (420, 620), (1600, 900), (330, 180)])
def test_every_size_and_theme(panel, qtbot, qapp, size):
    run(qtbot, panel, 'def f(x):\n    """Two\n    lines"""\n    return x / 0  # µ\nf(0x1F + 1.5e3)\n')
    panel.resize(*size)
    for name in theme.THEMES:
        theme.apply(qapp, name)
        QApplication.processEvents()
        assert not panel.grab().isNull()
        assert panel.editor.font().families() == theme.mono_font().families()
    narrow = size[0] < size[1]
    assert (panel.split.orientation() == Qt.Orientation.Vertical) == narrow
    # Every control explains itself.
    for widget in (
        panel.run_button,
        panel.stop_button,
        panel.file_button,
        panel.examples_button,
        panel.clear_button,
    ):
        assert widget.toolTip() and widget.text()


def test_highlighting_across_lines(panel):
    panel.editor.setPlainText('x = """a\nif b\n"""; if\n# if\n"if')
    document = panel.editor.document()
    t = theme.current()

    def color(line, column):
        for part in document.findBlockByNumber(line).layout().formats():
            if part.start <= column < part.start + part.length:
                return part.format.foreground().color().name().upper()
        return ""

    assert color(1, 0) == t.ok.upper() and color(2, 5) == t.accent.upper()
    assert color(3, 2) == t.dim.upper() and color(4, 1) == t.ok.upper()
