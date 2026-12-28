# SPDX-License-Identifier: GPL-3.0-or-later
import threading
import time

from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtWidgets import QCheckBox, QLineEdit, QVBoxLayout, QWidget

from scopestudio.core.types import Coupling, RunState
from scopestudio.ui.widgets import Knob, KnobField, Segmented, SiSpinBox


def test_results_arrive_on_the_gui_thread(state, qtbot):
    threads = []
    state.result.connect(lambda result: threads.append(QThread.currentThread()))
    state.run_state.connect(lambda run_state: threads.append(QThread.currentThread()))
    with qtbot.waitSignal(state.result, timeout=5000):
        state.instrument.run()
    qtbot.waitUntil(lambda: state.state is not RunState.STOPPED)
    assert threads and set(threads) == {state.thread()}


def test_binding_works_in_both_directions(state, qtbot):
    knob = KnobField(SiSpinBox("V/div", 0.005, 5, sequence=(0.5, 1.0, 2.0, 5.0)), "Scale", default=1.0)
    coupling = Segmented([(Coupling.DC, "DC"), (Coupling.AC, "AC")])
    invert = QCheckBox()
    label = QLineEdit()
    for widget, path in (
        (knob, "ch1.volts_per_div"),
        (coupling, "ch1.coupling"),
        (invert, "ch1.invert"),
        (label, "ch1.label"),
    ):
        qtbot.addWidget(widget)
        state.bind(widget, path)
    knob.knob.stepped.emit(1, False)
    assert state.settings.ch1.volts_per_div == 2.0 and knob.value() == 2.0
    state.set_many({"ch1.volts_per_div": 0.5, "ch1.coupling": "AC", "ch1.invert": True, "ch1.label": "Clock"})
    assert knob.value() == 0.5 and coupling.button(Coupling.AC).isChecked()
    assert invert.isChecked() and label.text() == "Clock"


def test_changes_from_other_threads_reach_widgets(state, qtbot):
    calls = []
    state.watch("trigger", lambda: calls.append(QThread.currentThread()), now=False)
    threading.Thread(target=lambda: state.instrument.update("trigger.level", 0.25)).start()
    qtbot.waitUntil(lambda: bool(calls), timeout=2000)
    assert calls == [state.thread()]


def test_a_flood_of_changes_does_not_freeze_the_window(state, qtbot):
    """As from ``while True: scope.set(...)`` in a script, with panels that need time for every change."""
    shown, beats, ending = [], [], threading.Event()

    def show():
        shown.append(state.get("trigger.level"))
        time.sleep(0.005)

    def script():
        n = 0
        while not ending.is_set():
            n += 1
            state.instrument.update("trigger.level", n % 100 / 100)
        state.instrument.update("trigger.level", 2.0)

    state.watch("trigger", show, now=False)
    clock = QTimer()
    clock.timeout.connect(lambda: beats.append(time.perf_counter()))
    clock.start(5)
    thread = threading.Thread(target=script)
    thread.start()
    try:
        qtbot.waitUntil(lambda: len(beats) > 40, timeout=5000)
    finally:
        ending.set()
        thread.join()
    qtbot.waitUntil(lambda: shown[-1] == 2.0, timeout=1000)  # the last change is not lost
    assert len(shown) > 3


def test_changes_are_told_before_what_happened_after_them(state, qtbot):
    heard = []
    state.settings_changed.connect(lambda paths: heard.append(sorted(paths)))
    state.references_changed.connect(heard.append)

    def work():
        for path, value in (("trigger.level", 0.1), ("ch1.probe", 10), ("ch2.invert", True)):
            state.instrument.update(path, value)
        state.instrument._emit("references", "REF1")
        state.instrument.update("trigger.level", 0.2)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    qtbot.waitUntil(lambda: "REF1" in heard, timeout=1000)
    qtbot.wait(50)
    before = {path for paths in heard[: heard.index("REF1")] for path in paths}
    assert before == {"trigger.level", "ch1.probe", "ch2.invert"}
    assert len(heard) <= 3  # several changes in one message


def test_rejected_values_restore_the_widget(state, qtbot):
    calls = []
    state.watch("ch1.probe", lambda: calls.append(state.get("ch1.probe")), now=False)
    state.set("ch1.probe", "abc")
    assert calls == [1.0]


def test_background_jobs(state, qtbot):
    done, failed = [], []
    state.run_in_background(lambda: 42, done.append)
    state.run_in_background(lambda: 1 / 0, done.append, failed.append)
    qtbot.waitUntil(lambda: done == [42] and len(failed) == 1, timeout=2000)


def type_text(qtbot, field, text, key):
    field.setFocus()
    field.selectAll()
    qtbot.keyClicks(field.lineEdit(), text)
    qtbot.keyClick(field, key)


def test_number_field_understands_units(qtbot):
    field = SiSpinBox("Hz", 0, 1e6)
    qtbot.addWidget(field)
    field.show()
    seen = []
    field.valueChanged.connect(seen.append)
    for text, value in (("2.5k", 2500.0), ("10 kHz", 10_000.0), ("1e3", 1000.0), ("9M", 1e6)):
        type_text(qtbot, field, text, Qt.Key.Key_Return)
        assert field.value() == value
    type_text(qtbot, field, "nonsense", Qt.Key.Key_Return)
    assert field.value() == 1e6 and field.text() == "1 MHz"
    assert seen == [2500.0, 10_000.0, 1000.0, 1e6]


def test_number_field_commits_on_leaving(qtbot):
    window = QWidget()
    qtbot.addWidget(window)
    layout = QVBoxLayout(window)
    field, other = SiSpinBox("V"), QLineEdit()
    layout.addWidget(field)
    layout.addWidget(other)
    window.show()
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    type_text(qtbot, field, "3 mV", Qt.Key.Key_Tab)
    assert field.value() == 3e-3


def test_programmatic_change_does_not_disturb_typing(qtbot):
    field = SiSpinBox("V")
    qtbot.addWidget(field)
    field.show()
    field.setFocus()
    field.selectAll()
    qtbot.keyClicks(field.lineEdit(), "1.")
    if field.lineEdit().hasFocus():
        field.setValue(7.0)
        assert field.text() == "1."


def test_knob_keyboard(qtbot):
    knob = Knob()
    qtbot.addWidget(knob)
    steps = []
    knob.stepped.connect(lambda n, fine: steps.append((n, fine)))
    qtbot.keyClick(knob, "+")

    qtbot.keyClick(knob, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
    assert steps == [(1, False), (-1, True)]
