# SPDX-License-Identifier: GPL-3.0-or-later
"""Controls, file dialogs and building blocks that all parts of the window share."""

import math
from itertools import pairwise
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QPushButton, QWidget

from scopestudio.io import paths
from scopestudio.ui import files, theme
from scopestudio.ui.docks.common import (
    AdaptiveSplitter,
    AnalysisPlot,
    FlowLayout,
    LatestJob,
    TextTable,
    TraceCombo,
    labelled,
    missing_trace,
    trace_problem,
)
from scopestudio.ui.plots import SiAxis
from scopestudio.ui.widgets import (
    CountField,
    ElidedLabel,
    NumberField,
    Segmented,
    SiSpinBox,
    compact,
    set_emphasis,
    trimmed,
)

# --------------------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "unit", "digits", "text"),
    [
        (1.5e-3, "s", 7, "1.5 ms"),
        (1.23456789e-3, "s", 4, "1.235 ms"),
        (0.3, "div", 4, "0.3 div"),  # not "300 mdiv"
        (0.5, "%", 4, "0.5 %"),
        (2.0, "dB/div", 4, "2 dB/div"),
        (1e-3, "/div", 4, "1 m/div"),
        (0.02, "bar/V", 4, "20 mbar/V"),
        (0.25, "°C", 4, "0.25 °C"),
        (-0.0, "V", 4, "0 V"),
        (math.nan, "V", 4, "---"),
    ],
)
def test_compact(value, unit, digits, text):
    assert compact(value, unit, digits) == text


def test_trimmed():
    assert [trimmed(t) for t in ("1.500 kHz", "10 V", "1.000")] == ["1.5 kHz", "10 V", "1"]


def test_number_field_keeps_what_was_typed(qtbot):
    coarse, fine = SiSpinBox("s"), NumberField("s")
    for field in (coarse, fine):
        qtbot.addWidget(field)
        field.setValue(1.234567e-3)
        assert field.value() == 1.234567e-3
    assert (coarse.text(), fine.text()) == ("1.235 ms", "1.234567 ms")


def test_typed_text_can_be_taken_back(qtbot):
    field, changes = SiSpinBox("V", 0, 10, step=0.5), []
    qtbot.addWidget(field)
    field.show()
    field.valueChanged.connect(changes.append)
    field.setFocus()
    field.selectAll()
    qtbot.keyClicks(field, "3")
    field.revert()
    assert field.text() == "0 V"
    field.clearFocus()
    assert changes == []
    assert field.fine(1.0, 2) == pytest.approx(1.2)


def test_count_field(qtbot):
    field = CountField(0, 100, "records", "No limit")
    qtbot.addWidget(field)
    assert field.text() == "No limit"
    field.setValue(3)
    assert field.text() == "3 records"


# --------------------------------------------------------------------------------------
# Looks
# --------------------------------------------------------------------------------------


def test_emphasis_is_one_of_three(qapp, qtbot):
    theme.apply(qapp, "dark")
    button = QPushButton("Go")
    qtbot.addWidget(button)
    for kind, looks in (("primary", (True, False)), ("danger", (False, True)), ("", (False, False))):
        set_emphasis(button, kind)
        assert (button.property("primary"), button.property("danger")) == looks


def test_elided_label_keeps_its_text(qtbot):
    label = ElidedLabel(Qt.TextElideMode.ElideMiddle)
    qtbot.addWidget(label)
    label.setText("/a/very/long/path/to/a/recording.s6rec")
    label.resize(80, 20)
    assert not label.grab().isNull() and label.text().endswith("recording.s6rec")


@pytest.mark.parametrize("name", ["dark", "light", "contrast", "print"])
def test_text_on_colours_is_readable(name):
    t = theme.THEMES[name]

    def luminance(color):
        parts = (color.redF(), color.greenF(), color.blueF())
        r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    for color in (t.ok, t.error, t.accent, t.trigger, *t.traces.values()):
        low, high = sorted(map(luminance, (theme.QColor(color), theme.ink_on(color))))
        assert (high + 0.05) / (low + 0.05) >= 4.5, color


def test_level_labels_do_not_collide_on_a_low_logarithmic_axis(qapp):
    axis = SiAxis("left", "A")
    axis.setLogMode(x=False, y=True)
    height = 60  # for five decades: room for two or three labels
    labelled_ticks = axis.tickValues(-4.0, 1.0, height)[0][1]
    line = QFontMetrics(axis.font()).height()
    gaps = [(b - a) * height / 5 for a, b in pairwise(labelled_ticks)]
    assert len(labelled_ticks) >= 2 and min(gaps) >= line


def test_own_axis_texts(qapp):
    axis = SiAxis("bottom", "s")
    axis.set_texts(lambda values, spacing: [f"{v:.0f}!" for v in values])
    assert axis.tickStrings([1.0, 2.0], 1.0, 1.0) == ["1!", "2!"]
    assert axis.tickSpacing(0.0, 10.0, 300.0)  # asks for the texts to know their width


def test_message_hides_the_axis_numbers(qapp, qtbot):
    plot = AnalysisPlot("s", "V", "Test")
    qtbot.addWidget(plot)
    plot.show()
    plot.set_message("Nothing here")
    assert plot.hint.isVisible() and not plot.x_axis.style["showValues"]
    plot.set_message("")
    assert plot.hint.isHidden() and plot.x_axis.style["showValues"]


# --------------------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------------------


def test_flow_layout_stretches_only_what_wants_to(qtbot):
    holder = QWidget()
    qtbot.addWidget(holder)
    layout = FlowLayout(holder)
    choice = labelled("Mode", Segmented([(1, "One"), (2, "Two")]))
    layout.addWidget(choice)
    holder.resize(900, 40)
    holder.show()
    assert choice.width() < 300


def test_splitter_stacks_when_there_is_no_room(qtbot):
    left, right = QLabel("left"), QLabel("right")
    left.setMinimumWidth(200)
    right.setMinimumWidth(200)
    holder = QWidget()  # a splitter that is a window of its own keeps the width of both parts
    qtbot.addWidget(holder)
    splitter = AdaptiveSplitter((left, 3), (right, 1))
    splitter.setParent(holder)
    splitter.resize(800, 200)
    holder.resize(900, 400)
    holder.show()
    qtbot.waitUntil(lambda: splitter.sizes()[0] > 2 * splitter.sizes()[1], timeout=2000)
    splitter.resize(390, 290)
    assert splitter.orientation() == Qt.Orientation.Vertical
    assert splitter.minimumSizeHint().width() == 200


def test_text_table_aligns_numbers(qapp):
    table = TextTable(("Gain", "Remark"), words=("Remark",))
    table.show([["1.0 dB", "fine"]])
    role = Qt.ItemDataRole.TextAlignmentRole
    right = int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    for column, wanted in ((0, right), (1, None)):
        assert table.data(table.index(0, column), role) == wanted
        assert table.headerData(column, Qt.Orientation.Horizontal, role) == wanted


# --------------------------------------------------------------------------------------
# Traces and background work
# --------------------------------------------------------------------------------------


def test_trace_combo_follows_the_channels(state, qtbot):
    everything, inputs = TraceCombo(state, "x", none="None"), TraceCombo(state, "x", references=False)
    for combo in (everything, inputs):
        qtbot.addWidget(combo)
    qtbot.waitUntil(lambda: state.instrument.run() or state.latest is not None, timeout=8000)
    state.set("math.1.enabled", True)
    state.instrument.store_reference("REF3", state.latest.frame["CH1"])
    qtbot.waitUntil(lambda: everything.findData("REF3") >= 0, timeout=3000)
    assert [everything.itemData(i) for i in range(everything.count())] == ["", "CH1", "CH2", "MATH2", "REF3"]
    assert inputs.findData("REF3") < 0 <= inputs.findData("MATH2")


def test_why_a_trace_cannot_be_analysed(state, qtbot):
    assert trace_problem(state, "CH1", None) == "No data yet. Press Run."
    state.instrument.run()
    qtbot.waitUntil(lambda: state.latest is not None, timeout=8000)
    good = state.latest.frame["CH1"]
    assert trace_problem(state, "CH1", good) == "" == missing_trace(state, "CH1")
    assert "too short" in trace_problem(state, "CH1", good, 10**9)
    state.set("ch2.enabled", False)
    assert "CH2 is off" in missing_trace(state, "CH2") and "REF1 is empty" in missing_trace(state, "REF1")


def test_background_work_forgets_deleted_owners(state, qtbot):
    owner, seen = QWidget(), []
    state.run_in_background(lambda: 1, seen.append, owner=owner)
    owner.deleteLater()
    QApplication.sendPostedEvents(None, 52)  # QEvent.DeferredDelete
    state.run_in_background(lambda: 2, seen.append)
    qtbot.waitUntil(lambda: 2 in seen, timeout=3000)
    assert seen == [2]


def test_failed_job_is_reported_and_the_next_one_runs(state, qtbot):
    owner, texts, seen = QWidget(), [], []
    qtbot.addWidget(owner)
    state.message.connect(lambda text, _ms: texts.append(text))
    job = LatestJob(state, owner)
    job.submit(lambda: 1 / 0, seen.append)
    job.submit(lambda: 3, seen.append)
    qtbot.waitUntil(lambda: seen == [3], timeout=3000)
    assert "division by zero" in texts[0]


# --------------------------------------------------------------------------------------
# Preferences and files
# --------------------------------------------------------------------------------------


def test_preference_has_the_type_of_its_default(state):
    for value, default, wanted in (("true", False, True), ("5", 1, 5), ("x", 1.5, 1.5), ("2.5", 0.0, 2.5)):
        state.preferences.setValue("test/value", value)
        assert state.preference("test/value", default) == wanted
    assert state.preference("test/none", "default") == "default"


def test_folders_are_remembered_by_kind(state, tmp_path, monkeypatch):
    exports, sessions = tmp_path / "exports", tmp_path / "sessions"
    for folder in (exports, sessions):
        folder.mkdir()
    assert files.folder(state) == paths.export_dir()
    asked = []

    def answer(*arguments, **_):
        asked.append(Path(arguments[2]))
        return str(target), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", answer)
    target = exports / "result"
    assert files.ask_save_path(state, None, "Save", "x.csv", "*") == exports / "result.csv"
    assert files.folder(state) == exports == Path(state.preferences.value("folders/export"))
    # Another kind of file starts in the folder for exports, then has its own.
    target = sessions / "a.s6022"
    files.ask_save_path(state, None, "Save", "b.s6022", "*", files.SESSION_FOLDER)
    assert asked[-1] == exports / "b.s6022"
    assert files.folder(state, files.SESSION_FOLDER) == sessions and files.folder(state) == exports
    sessions.rmdir()
    assert files.folder(state, files.SESSION_FOLDER) == exports
    target = ""
    assert files.ask_save_path(state, None, "Save", "x.csv", "*") is None
