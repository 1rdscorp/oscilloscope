# SPDX-License-Identifier: GPL-3.0-or-later
"""The dialogs, driven like a user would, on the demo device and on an emulated scope."""

import json
import math
import socket
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QSettings, Qt, QUrl
from PySide6.QtGui import QColor, QFont, QImage, QPalette
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFileDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QWidget,
)

from scopestudio.core.types import DecoderSettings, Frame, MeasurementRequest, Trace
from scopestudio.device import driver_setup
from scopestudio.device.base import Calibration, DeviceError
from scopestudio.device.calibration import CalibrationStore, from_openhantek_ini
from scopestudio.device.demo import DemoDevice
from scopestudio.device.driver_setup import DriverSetup, LaunchError
from scopestudio.device.emulator import EmulatedBus
from scopestudio.device.protocol import FirmwareState
from scopestudio.device.transport import UsbFault
from scopestudio.instrument import AnalysisResult, Instrument
from scopestudio.io import paths
from scopestudio.io.exporters import EXPORTERS
from scopestudio.io.importers import load_any
from scopestudio.io.presets import PresetStore
from scopestudio.ui import theme
from scopestudio.ui.connector import Connector
from scopestudio.ui.dialogs import device as device_module
from scopestudio.ui.dialogs import help as help_module
from scopestudio.ui.dialogs.about import AboutDialog
from scopestudio.ui.dialogs.calibration import CalibrationWizard, read_inputs
from scopestudio.ui.dialogs.device import DeviceDialog, report_text
from scopestudio.ui.dialogs.export import ExportDialog
from scopestudio.ui.dialogs.help import Dialog, HelpWindow, Notice, find_document, show_help, slug
from scopestudio.ui.dialogs.preferences import (
    FONT_KEY,
    WELCOME_KEY,
    PreferencesDialog,
    apply_font_size,
    remote_control,
)
from scopestudio.ui.dialogs.presets import NameDialog, PresetsDialog
from scopestudio.ui.dialogs.probe import GOOD, ProbeDialog, judge, step_response
from scopestudio.ui.dialogs.report import ReportDialog
from scopestudio.ui.dialogs.welcome import WelcomeDialog
from scopestudio.ui.files import folder
from scopestudio.ui.state import AppState
from timing import budget

LEFT = Qt.MouseButton.LeftButton


# -- helpers ---------------------------------------------------------------------------


@pytest.fixture
def fast(qapp, tmp_path):
    """AppState on a demo device that delivers as fast as it can, for calibration."""
    theme.apply(qapp, "dark")
    instrument = Instrument()
    instrument.connect(DemoDevice(time_scale=math.inf))
    state = AppState(instrument, QSettings(str(tmp_path / "fast.ini"), QSettings.Format.IniFormat))
    yield state
    state.close()
    instrument.close()


@pytest.fixture
def bare(qapp, tmp_path):
    """AppState without any device."""
    theme.apply(qapp, "dark")
    instrument = Instrument()
    state = AppState(instrument, QSettings(str(tmp_path / "bare.ini"), QSettings.Format.IniFormat))
    yield state
    state.close()
    instrument.close()


@pytest.fixture
def show(qtbot):
    def show(widget: QWidget) -> QWidget:
        qtbot.addWidget(widget)
        widget.show()
        qtbot.waitExposed(widget)
        return widget

    return show


@pytest.fixture
def yes(monkeypatch):
    """Answer every question with Yes and record it."""
    questions = []

    def question(parent, title, text, *_):
        questions.append(text)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", question)
    return questions


def with_result(state, frame: Frame, **analysis) -> AnalysisResult:
    """Make ``frame`` the newest result of ``state`` without a device."""
    settings = state.settings.copy()
    state.latest = AnalysisResult(replace(frame, settings=settings), settings, **analysis)
    return state.latest


def frame_of(samples: int = 1000, channels=("CH1", "CH2"), dt=1e-6, **changes) -> Frame:
    t = np.arange(samples) * dt
    traces = {}
    for index, name in enumerate(channels):
        y = np.sin(2 * np.pi * 5000 * t + index).astype(np.float32)
        traces[name] = Trace(name, y, dt, t0=-samples * dt / 2, lsb=0.04)
    return Frame(1, traces, 1 / dt, triggered=True, **changes)


def drawn_text(widget: QWidget) -> str:
    return "\n".join(w.text() for w in widget.findChildren(QLabel) if not w.isHidden())


def pick(combo: QComboBox, data: object) -> None:
    """Choose an entry as a user does; findData() does not find tuples."""
    index = next(i for i in range(combo.count()) if combo.itemData(i) == data)
    combo.setCurrentIndex(index)
    combo.activated.emit(index)


def type_into(qtbot, field: QWidget, text: str) -> None:
    """Replace the text of a field and leave it with the Tab key."""
    field.window().activateWindow()
    qtbot.waitUntil(field.window().isActiveWindow)
    field.setFocus()
    edit = field.lineEdit() if isinstance(field, QAbstractSpinBox) else field
    edit.selectAll()
    qtbot.keyClicks(field, text)
    qtbot.keyClick(field, Qt.Key.Key_Tab)


# -- shared parts ----------------------------------------------------------------------


def all_dialogs(state) -> list[QWidget]:
    return [
        DeviceDialog(state, backend=EmulatedBus()),
        CalibrationWizard(state),
        ExportDialog(state),
        ReportDialog(state),
        PreferencesDialog(state),
        PresetsDialog(state),
        HelpWindow(state),
        AboutDialog(state),
        WelcomeDialog(state, backend=EmulatedBus()),
        ProbeDialog(state),
    ]


def test_every_dialog_opens_without_a_device_and_follows_the_theme(bare, show, qtbot, qapp):
    dialogs = [show(d) for d in all_dialogs(bare)]
    for name in ("light", "contrast"):
        theme.apply(qapp, name)
        for dialog in dialogs:
            image = dialog.grab().toImage()
            background = theme.current().window
            assert image.pixelColor(2, 2) == QColor(background), type(dialog).__name__
    for dialog in dialogs:
        dialog.close()


def test_every_control_has_a_tooltip_and_a_name(state, show, qtbot):
    with qtbot.waitSignal(state.result, timeout=5000):
        state.instrument.run()
    for dialog in all_dialogs(state):
        show(dialog)
        for control in dialog.findChildren(QWidget):
            if not isinstance(control, (QAbstractButton, QComboBox, QAbstractSpinBox, QLineEdit)):
                continue
            inner = isinstance(control.parent(), (QAbstractSpinBox, QLineEdit, QComboBox))
            if inner or control.objectName().startswith(("qt_", "Scroll")):  # made by Qt
                continue
            what = f"{type(dialog).__name__}: {type(control).__name__} {control.accessibleName()!r}"
            labelled = isinstance(control, QAbstractButton) and control.text()
            assert labelled or control.accessibleName(), what
            # Without an own tooltip Qt shows that of the surrounding widget, e.g. of a row of buttons.
            assert control.toolTip() or control.parentWidget().toolTip(), what
        dialog.close()


@pytest.mark.parametrize("size", [9.0, 13.5])
def test_dialogs_fit_on_a_small_screen(state, show, qapp, size):
    before = qapp.font()
    qapp.setFont(QFont(before.family(), round(size)))
    try:
        for dialog in all_dialogs(state):
            hint = dialog.minimumSizeHint()
            name = type(dialog).__name__
            assert hint.width() <= 1240 and hint.height() <= 660, f"{name} needs {hint}"
            dialog.close()
    finally:
        qapp.setFont(before)


def test_notice_shows_errors_with_their_hint(qtbot, show):
    notice = Notice()
    qtbot.addWidget(notice)
    assert notice.isHidden()
    notice.show_error(DeviceError("It broke.", "Repair it."))
    assert (
        notice.kind == "error" and notice.title.text() == "It broke." and notice.text.text() == "Repair it."
    )
    assert "It broke." in notice.accessibleName()
    notice.show_error(ValueError())
    assert notice.title.text() == "ValueError"
    notice.clear()
    assert notice.isHidden()


def test_enter_in_a_field_does_not_press_the_main_button(state, show, qtbot):
    dialog = Dialog(state, "Test", (200, 100))
    field = QLineEdit()
    dialog.body.addWidget(field)
    pressed = []
    dialog.add_button("Go", dialog.buttons.ButtonRole.AcceptRole, "go", primary=True).clicked.connect(
        lambda: pressed.append(1)
    )
    show(dialog)
    field.setFocus()
    qtbot.keyClick(field, Qt.Key.Key_Return)
    assert not pressed and dialog.isVisible()


# -- help ------------------------------------------------------------------------------

MANUAL = """<!-- licence -->
# Manual

See [the trigger](#edge-trigger) and [the web](https://example.org).

## Edge trigger

The word needle is here.

### Level

| Name | Value |
|---|---|
| needle | 1 |

```
code needle
```

## Edge trigger

Second chapter with the same name.
""" + "\n\n".join(f"Filler {i}" for i in range(80))


@pytest.fixture
def manual(tmp_path):
    path = tmp_path / "MANUAL.md"
    path.write_text(MANUAL, encoding="utf-8")
    return path


def test_manual_has_contents_search_and_links(state, show, qtbot, manual, monkeypatch):
    opened = []
    monkeypatch.setattr(help_module.QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    window = show(HelpWindow(state, manual=manual))
    assert "licence" not in window.browser.toPlainText()
    items = [window.contents.topLevelItem(i) for i in range(window.contents.topLevelItemCount())]
    assert [i.text(0) for i in items] == ["Edge trigger", "Edge trigger"]
    assert items[0].child(0).text(0) == "Level"

    window.open_at("edge-trigger-1")
    assert window.browser.textCursor().block().text() == "Edge trigger"
    second = window.browser.textCursor().position()
    window.browser.anchorClicked.emit(QUrl("#edge-trigger"))
    assert window.browser.textCursor().position() < second
    window.browser.anchorClicked.emit(QUrl("https://example.org"))
    assert [u.toString() for u in opened] == ["https://example.org"]
    window.contents.setCurrentItem(items[0].child(0))
    assert window.browser.textCursor().block().text() == "Level"

    window.search.clear()
    qtbot.keyClicks(window.search, "needle")
    assert window.search_state.text().endswith("of 3")
    places = set()
    for _ in range(3):
        qtbot.keyClick(window.search, Qt.Key.Key_Return)
        places.add(window.browser.textCursor().position())
        assert window.browser.textCursor().selectedText() == "needle"
    assert len(places) == 3 and len(window.browser.extraSelections()) == 3
    window.search.setText("absent word")
    assert "Not found" in window.search_state.text()
    window.open_at("no-such-chapter")  # must not fail
    window.open_at(help_module.SHORTCUTS_ANCHOR)
    assert window.tabs.currentIndex() == 1 and "Run or stop" in drawn_text(window.shortcuts)


def test_manual_keeps_its_place_when_the_window_changes(state, show, manual):
    long = "word " * 60
    manual.write_text(
        "# Manual\n\n" + "\n\n".join(f"## Part {i}\n\n{long}" for i in range(60)), encoding="utf-8"
    )
    window = show(HelpWindow(state, manual=manual))
    browser = window.browser

    def top() -> str:
        return browser.cursorForPosition(QPoint(2, 2)).block().text()

    window.resize(720, 600)
    QApplication.processEvents()
    window.open_at("part-30")
    assert top() == "Part 30"
    for width in (*range(740, 1100, 40), *range(1100, 640, -45)):
        window.resize(width, 600 + width % 90)
        QApplication.processEvents()
        assert top() == "Part 30", width
    window._render()  # as after a change of colours
    assert top() == "Part 30"
    browser.verticalScrollBar().setValue(0)
    window.resize(900, 700)
    QApplication.processEvents()
    assert browser.verticalScrollBar().value() == 0


def test_new_colours_for_the_manual_take_no_time(state, show, qapp):
    """The whole manual was laid out again after each of thousands of changes, for more than 5 s."""
    window = show(HelpWindow(state))
    window.open_at("trigger")
    QApplication.processEvents()
    try:
        begin = time.perf_counter()
        theme.apply(qapp, "light")
        QApplication.processEvents()
        assert time.perf_counter() - begin < budget(1.5)
        assert window.browser.document().characterCount() > 50_000 and not window._outdated
        window.close()
        theme.apply(qapp, "dark")
        assert window._outdated  # work for the time when somebody wants to see it
        window.show()
        assert not window._outdated
    finally:
        theme.apply(qapp, "dark")


def test_help_without_manual_and_window_reuse(state, qtbot, show, monkeypatch):
    monkeypatch.setattr(help_module, "find_document", lambda name: None)
    window = show_help(state)
    qtbot.addWidget(window)
    assert "not part of this copy" in window.browser.toPlainText()
    assert show_help(state, "x") is window
    dialog = show(ReportDialog(state))
    # A modal dialog blocks every window that is not its child.
    dialog.open_help()
    assert help_module._window is not window and help_module._window.parent() is dialog
    dialog.close()


def test_shortcut_page_agrees_with_the_commands():
    actions = pytest.importorskip("scopestudio.ui.actions")
    registry = pytest.importorskip("scopestudio.ui.docks.registry")
    known = {key.lower() for spec in actions.ACTIONS for key in spec.shortcuts}
    known |= {spec.shortcut.lower() for spec in registry.SPECS}
    known.add("shift+arrow keys")
    for title, rows in help_module.SHORTCUTS:
        if title.startswith("Knobs"):
            continue
        for keys, _ in rows:
            for key in keys.lower().split(" / "):
                assert key in known, key


def test_slug_follows_github():
    assert slug("Probe compensation (x10): how?") == "probe-compensation-x10-how"
    assert slug("Öffnen & Speichern") == "öffnen--speichern"


# -- devices ---------------------------------------------------------------------------


@pytest.fixture
def bus():
    return EmulatedBus()


def wait_for_search(qtbot, dialog, count):
    dialog.start_search()
    qtbot.waitUntil(lambda: dialog.search is not None and len(dialog.search.devices) == count, timeout=5000)


def test_nothing_attached_is_explained(bare, show, qtbot, bus):
    dialog = show(DeviceDialog(bare, backend=bus))
    wait_for_search(qtbot, dialog, 0)
    page = dialog.devices
    assert page.list.topLevelItemCount() == 1 and page.selected.found.is_demo
    assert "No oscilloscope" in page.notice.title.text() and "USB" in page.notice.text.text()
    assert "Not connected" in page.current.text()
    assert not dialog.disconnect_button.isEnabled()


def test_connect_replug_details_and_disconnect(state, show, qtbot, bus):
    bus.add_device(state=FirmwareState.READY, serial="AAA")
    bus.add_device(state=FirmwareState.NONE)
    dialog = show(DeviceDialog(state, backend=bus))
    wait_for_search(qtbot, dialog, 2)
    page = dialog.devices
    assert [row.serial for row in page._rows] == ["AAA", "", ""]
    page.list.setCurrentItem(page.list.topLevelItem(0))
    qtbot.mouseClick(dialog.connect_button, LEFT)
    assert dialog.busy and not page.list.isEnabled()
    qtbot.waitUntil(lambda: not dialog.busy, timeout=8000)
    instrument = state.instrument
    assert instrument.device_info.serial == "AAA" and instrument.running
    assert state.preferences.value("device/last") == "AAA"
    assert page.list.topLevelItem(0).text(3) == "Connected"
    assert dialog.connect_button.text() == "Connect again"

    dialog.show_page("details")
    shown = drawn_text(dialog.details)
    for part in ("04B5:6022", "AAA", "480 Mbit/s", "RAW_IO", "Green", "blinking"):
        assert part in shown, part
    qtbot.mouseClick(dialog.copy_button, LEFT)
    report = QApplication.clipboard().text()
    assert "AAA" in report and "[System]" in report and "[Acquisition]" in report
    assert str(Path.home()) not in report or str(Path.home()) == "/"

    dialog.show_page("devices")
    qtbot.mouseClick(dialog.disconnect_button, LEFT)
    qtbot.waitUntil(lambda: "Not connected" in page.current.text(), timeout=5000)
    assert instrument.device is None and not dialog.busy


def test_firmware_is_loaded_on_connecting(bare, show, qtbot):
    bus = EmulatedBus(speed=20.0)
    bus.add_device(state=FirmwareState.NONE, serial="BBB")
    dialog = show(DeviceDialog(bare, backend=bus))
    wait_for_search(qtbot, dialog, 1)
    assert "firmware" in dialog.devices.list.topLevelItem(0).text(3)
    dialog.devices.list.itemActivated.emit(dialog.devices.list.topLevelItem(0), 0)  # double click
    qtbot.waitUntil(lambda: bare.instrument.device_info is not None, timeout=8000)
    assert bare.instrument.device_info.serial == "BBB"


def test_connection_errors_and_missing_driver(bare, show, qtbot, bus):
    scope = bus.add_device(state=FirmwareState.READY, serial="CCC")
    scope.open_fault = UsbFault.NO_DRIVER
    dialog = show(DeviceDialog(bare, backend=bus, platform="win32"))
    wait_for_search(qtbot, dialog, 1)
    page = dialog.devices
    page.list.setCurrentItem(page.list.topLevelItem(0))
    assert page.list.topLevelItem(0).text(3) == "No USB driver"
    assert not dialog.connect_button.isEnabled() and page.driver_button.isVisible()
    qtbot.mouseClick(page.driver_button, LEFT)
    assert dialog.tabs.currentWidget() is dialog.driver

    dialog.show_page("devices")
    scope.open_fault = None
    dialog.start_search()
    qtbot.waitUntil(lambda: dialog.connect_button.isEnabled(), timeout=5000)
    scope.claim_fault = UsbFault.ACCESS
    dialog.connect_selected()
    qtbot.waitUntil(lambda: not dialog.busy, timeout=8000)
    assert page.notice.kind == "error" and page.notice.text.text()
    assert bare.instrument.device is None


def test_the_window_that_connects_by_itself_is_no_conflict(bare, qtbot, bus):
    """The main window may open a plugged-in scope at the same moment as the user."""
    bus.add_device(state=FirmwareState.READY, serial="DDD")
    found = device_module.find_devices(backend=bus)[0]
    connector = Connector(bare, backend=bus)
    assert connector.connect(found) and connector.connect(found)
    qtbot.waitUntil(lambda: not connector.busy, timeout=8000)
    assert connector.failure is None and bare.instrument.device_info.serial == "DDD"


def test_slow_usb_port_is_reported(bare, show, qtbot, bus):
    bus.add_device(state=FirmwareState.READY, serial="SLOW", high_speed=False)
    dialog = show(DeviceDialog(bare, backend=bus))
    wait_for_search(qtbot, dialog, 1)
    dialog.connect_selected()
    qtbot.waitUntil(lambda: not dialog.busy, timeout=8000)
    assert dialog.devices.notice.kind == "warn" and "USB 1.1" in dialog.devices.notice.title.text()
    dialog.show_page("details")
    assert "12 Mbit/s" in drawn_text(dialog.details)


def test_report_without_device(bare):
    assert "[System]" in report_text(bare, None)


class FakePowerShell:
    def __init__(self):
        self.code: int | Exception = 0
        self.status = {"NativeArchitecture": "AMD64", "OurPackages": [], "OtherPackages": [], "Devices": []}
        self.windows = []

    def elevated(self, program, arguments, window, timeout):
        self.windows.append(window)
        if isinstance(self.code, Exception):
            raise self.code
        self.status["OurPackages"] = ["oem1.inf"] if arguments[-1] == "Install" else []
        return self.code

    def output(self, program, arguments, timeout):
        return json.dumps(self.status)


@pytest.fixture
def driver_dialog(bare, show, qtbot, bus, tmp_path):
    folder = tmp_path / "driver"
    folder.mkdir()
    (folder / driver_setup.SCRIPT).write_text("")
    (folder / driver_setup.LOG_FILE).write_text("ERROR: something")
    shell = FakePowerShell()
    driver = DriverSetup(folder, platform="win32", runner=shell)
    dialog = DeviceDialog(bare, page="driver", backend=bus, driver=driver, platform="win32")
    show(dialog)
    qtbot.waitUntil(lambda: dialog.driver.check_button.isEnabled(), timeout=5000)
    return dialog, shell


def test_driver_page_installs_and_removes(driver_dialog, qtbot, yes):
    dialog, shell = driver_dialog
    page = dialog.driver
    text = drawn_text(page)
    for part in (
        "WinUSB",
        "Microsoft",
        "certificate",
        "private key is destroyed",
        "Zadig",
        "04B4",
        "04B5",
        "Hantek",
    ):
        assert part in text, part
    assert not page.remove_button.isEnabled()
    qtbot.mouseClick(page.install_button, LEFT)
    assert page.busy and page.progress.isVisible()
    dialog.reject()
    assert dialog.isVisible(), "the window must not close while the setup runs"
    qtbot.waitUntil(lambda: not page.busy and page.remove_button.isEnabled(), timeout=5000)
    assert page.result.kind == "ok" and "installed" in page.result.title.text()
    assert shell.windows == [int(dialog.winId())]
    qtbot.mouseClick(page.remove_button, LEFT)
    qtbot.waitUntil(lambda: not page.busy and not page.remove_button.isEnabled(), timeout=5000)
    assert yes and "removed" in page.result.title.text()


@pytest.mark.parametrize(
    ("code", "kind"), [(3010, "warn"), (LaunchError(1223), "info"), (4, "error"), (LaunchError(5), "error")]
)
def test_driver_page_explains_every_outcome(driver_dialog, qtbot, code, kind):
    dialog, shell = driver_dialog
    shell.code = code
    dialog.driver.install()
    qtbot.waitUntil(lambda: not dialog.driver.busy, timeout=5000)
    assert dialog.driver.result.kind == kind and dialog.driver.result.title.text()
    if code == 4:
        assert not dialog.driver.log_section.is_collapsed()
        assert "something" in dialog.driver.log_view.toPlainText()


def test_driver_page_on_linux_offers_udev_rules(bare, show, bus):
    dialog = show(DeviceDialog(bare, page="driver", backend=bus, driver=DriverSetup(platform="linux")))
    assert dialog.driver.rules.toPlainText().count("uaccess") == 5


# -- calibration -----------------------------------------------------------------------


def test_zero_calibration_from_start_to_eeprom(fast, show, qtbot, yes, tmp_path):
    instrument = fast.instrument
    device = instrument.device
    device.set_signal("CH1", "sine", amplitude=3.0)
    instrument.run()
    wizard = show(CalibrationWizard(fast))
    qtbot.waitUntil(lambda: not instrument.running, timeout=5000)
    assert "factory" in wizard.pages["overview"].source.text()
    qtbot.mouseClick(wizard.next_button, LEFT)
    page = wizard.pages["zero"]
    assert page.simulate.isChecked()
    qtbot.waitUntil(lambda: "ready" in page.readings["CH1"].text(), timeout=5000)
    qtbot.mouseClick(page.start_button, LEFT)
    assert wizard.busy and page.cancel_button.isVisible() and not wizard.next_button.isEnabled()
    qtbot.waitUntil(lambda: not wizard.busy, timeout=15000)
    assert wizard.notice.kind == "ok" and page.table.rowCount() == 12
    assert page.apply_button.isEnabled() and page.confirm.isHidden()
    before = device.calibration.offset["CH1"][10]
    qtbot.mouseClick(page.apply_button, LEFT)
    after = device.calibration.offset["CH1"][10]
    assert before != after and device.calibration.source == "user"
    store = CalibrationStore(paths.calibration_dir())
    assert store.load(device.info.serial).offset["CH1"][10] == pytest.approx(after)

    wizard.show_page("store")
    store_page = wizard.pages["store"]
    assert not store_page.write_button.isEnabled(), "writing needs consent"
    store_page.consent.setChecked(True)
    qtbot.mouseClick(store_page.write_button, LEFT)
    qtbot.waitUntil(lambda: not wizard.busy, timeout=5000)
    assert wizard.notice.kind == "ok" and store.eeprom_backups(device.info.serial)
    assert store_page.backups.count() == 1 and not store_page.consent.isChecked()

    path = tmp_path / "openhantek.ini"
    store_page.export_to(path)
    assert from_openhantek_ini(path.read_text()).offset["CH1"][10] == pytest.approx(after, abs=1e-3)
    device.calibration = Calibration()
    store_page.import_from(path)
    qtbot.waitUntil(lambda: not wizard.busy, timeout=5000)
    assert device.calibration.offset["CH1"][10] == pytest.approx(after, abs=1e-3)
    path.write_text("nonsense")
    store_page.import_from(path)
    qtbot.waitUntil(lambda: not wizard.busy, timeout=5000)
    assert wizard.notice.kind == "error"

    store_page.consent.setChecked(True)
    qtbot.mouseClick(store_page.restore_button, LEFT)
    qtbot.waitUntil(lambda: not wizard.busy, timeout=5000)
    assert device.calibration.offset["CH1"][10] == pytest.approx(before)
    assert store.load(device.info.serial) is None

    qtbot.mouseClick(wizard.close_button, LEFT)
    qtbot.waitUntil(lambda: instrument.running, timeout=5000)
    assert device.signal("CH1").key == "sine" and device.signal("CH1").params["amplitude"] == 3.0


def test_undo_and_factory_values(fast, show, qtbot, yes):
    device = fast.instrument.device
    factory = device.calibration.offset["CH1"][1]
    wizard = show(CalibrationWizard(fast, page="store"))
    page = wizard.pages["store"]
    assert not page.undo_button.isEnabled() and not page.factory_button.isEnabled()
    for offset in (3.0, 5.0):
        calibration = Calibration()
        calibration.offset["CH1"][1] = offset
        assert wizard.use(calibration)
    page.activated()
    qtbot.mouseClick(page.undo_button, LEFT)
    assert device.calibration.offset["CH1"][1] == 3.0
    qtbot.mouseClick(page.undo_button, LEFT)
    assert device.calibration.offset["CH1"][1] == 5.0
    qtbot.mouseClick(page.factory_button, LEFT)
    qtbot.waitUntil(lambda: not wizard.busy, timeout=5000)
    assert device.calibration.offset["CH1"][1] == factory
    assert not page.factory_button.isEnabled()


def test_connected_signals_are_refused_and_small_voltages_questioned(fast, show, qtbot):
    device = fast.instrument.device
    device.set_signal("CH1", "sine", amplitude=4.0)
    wizard = show(CalibrationWizard(fast, page="zero"))
    page = wizard.pages["zero"]
    page.simulate.setChecked(False)
    qtbot.waitUntil(lambda: "connected" in page.readings["CH1"].text(), timeout=5000)
    page.start()
    qtbot.waitUntil(lambda: not wizard.busy, timeout=15000)
    assert wizard.notice.kind == "warn" and "ground" in wizard.notice.text.text()

    device.set_signal("CH1", "dc", voltage=0.05)
    device.set_signal("CH2", "dc", voltage=0.0)
    page.start()
    qtbot.waitUntil(lambda: not wizard.busy, timeout=15000)
    assert "CH1" in wizard.notice.title.text() and page.confirm.isVisible()
    assert not page.apply_button.isEnabled()
    page.confirm.setChecked(True)
    assert page.apply_button.isEnabled()


def test_closing_during_a_measurement_cancels_it(state, show, qtbot):
    wizard = show(CalibrationWizard(state, page="zero"))
    page = wizard.pages["zero"]
    page.start()
    qtbot.waitUntil(lambda: page.progress.value() > 0, timeout=5000)
    before = state.instrument.device.calibration
    wizard.close()
    qtbot.waitUntil(lambda: not wizard.isVisible(), timeout=5000)
    assert not wizard.busy and state.instrument.device.calibration is before


def test_gain_calibration(fast, show, qtbot):
    device = fast.instrument.device
    right = device.calibration.gain["CH1"][1]
    device.calibration.gain["CH1"][1] = 1.0
    wizard = show(CalibrationWizard(fast, page="gain"))
    page = wizard.pages["gain"]
    assert page.simulate.isChecked() and not page.apply_button.isEnabled()
    type_into(qtbot, page.fields[1], "3.5 V")
    qtbot.mouseClick(page.buttons[1], LEFT)
    qtbot.waitUntil(lambda: not wizard.busy, timeout=8000)
    assert "✓" in page.results["CH1", 1].text() and page.results["CH1", 2].text() == "not measured"
    qtbot.mouseClick(page.apply_button, LEFT)
    assert device.calibration.gain["CH1"][1] == pytest.approx(right, abs=0.01)
    # A voltage that is too small for the range is refused.
    page.channels.button("CH2").click()
    type_into(qtbot, page.fields[1], "0.1")
    page.measure(1)
    qtbot.waitUntil(lambda: not wizard.busy, timeout=8000)
    assert wizard.notice.kind == "warn" and "too small" in wizard.notice.text.text()
    assert "!" in page.results["CH2", 1].text() and not page.apply_button.isEnabled()


def test_wizard_survives_unplugging(fast, show, qtbot):
    wizard = show(CalibrationWizard(fast, page="zero"))
    fast.instrument.disconnect()
    page = wizard.pages["zero"]
    page.start()
    page.apply()
    wizard.show_page("gain")
    wizard.pages["gain"].measure(1)
    wizard.show_page("store")
    assert not wizard.pages["store"].write_button.isEnabled()
    assert not wizard.use(Calibration()) and wizard.notice.kind == "error"
    wizard.reject()


def test_read_inputs_judges_level_and_noise():
    device = DemoDevice(time_scale=math.inf)
    device.open()
    device.set_signal("CH1", "dc", voltage=0.0)
    device.set_signal("CH2", "sine", amplitude=0.3)
    readings = read_inputs(device)
    assert readings["CH1"].shorted and abs(readings["CH1"].volts) < 0.003
    assert not readings["CH2"].shorted and not readings["CH2"].overloaded
    device.set_signal("CH2", "dc", voltage=3.0)
    assert read_inputs(device)["CH2"].overloaded
    device.close()


# -- probe compensation ----------------------------------------------------------------


def square(
    compensation: float, *, frequency=1000.0, amplitude=2.0, rate=5e6, duration=2e-3, noise=0.0
) -> Trace:
    t = np.arange(int(duration * rate)) / rate
    phase = (t * frequency + 0.13) % 1.0
    half = 0.5 / frequency
    since = np.where(phase < 0.5, phase, phase - 0.5) / frequency
    error = compensation * np.exp(-since / (half / 6))
    y = np.where(phase < 0.5, 1 + error, -error) * amplitude
    y += np.random.default_rng(1).normal(0, noise, len(y))
    return Trace("CH1", y.astype(np.float32), 1 / rate, lsb=0.04)


@pytest.mark.parametrize("compensation", [-0.3, -0.1, -0.04, 0.0, 0.04, 0.1, 0.3])
def test_step_response_finds_direction_and_size(compensation):
    trace = square(compensation, noise=0.03)
    response = step_response(trace)
    assert response.low == pytest.approx(0, abs=0.02) and response.high == pytest.approx(2, abs=0.02)
    assert response.half_period == pytest.approx(5e-4, rel=1e-3)
    expected = "good" if abs(compensation) < 0.02 else "under" if compensation < 0 else "over"
    verdict = judge(response, trace)
    assert verdict.key == expected, response.error
    if compensation:
        assert 0.5 < response.error / compensation < 1.0


def test_step_response_refuses_everything_else():
    t = np.arange(10_000) / 5e6
    for y in (
        np.zeros(10_000), np.zeros(0), np.full(10_000, np.nan), np.random.default_rng(1).normal(0, 0.03, 10_000),
        (np.sin(2 * np.pi * 1000 * t**1.5 * 20) > 0) * 2.0,  # changing frequency
    ):  # fmt: skip
        assert step_response(Trace("CH1", y, 2e-7, lsb=0.04)) is None


def test_verdicts_guide_the_user():
    clipped = replace(square(0.0), clipped_high=True)
    assert "×10" in judge(step_response(clipped), clipped).hint
    small = square(0.0, amplitude=0.4)
    assert "smaller" in judge(step_response(small), small).title
    assert judge(None, None).key == "none"
    bad = square(0.2)
    response = step_response(bad)
    assert "same direction" in judge(response, bad, -0.02).hint
    assert "other way" in judge(response, bad, 0.02).hint


def test_probe_assistant_follows_the_trimmer_and_restores_everything(state, show, qtbot, scenario):
    scenario("I2C sensor")
    before = state.settings.copy()
    device = state.instrument.device
    dialog = show(ProbeDialog(state))
    assert dialog.trimmer.isVisible() and state.settings.trigger.level == 1.0
    qtbot.waitUntil(lambda: dialog.verdict is not None and dialog.verdict.key == "under", timeout=6000)
    assert dialog.gauge._value < -GOOD and dialog.samples["under"]._active
    dialog.trimmer.setValue(150)
    qtbot.waitUntil(lambda: dialog.verdict.key == "over", timeout=6000)
    dialog.trimmer.setValue(0)
    qtbot.waitUntil(lambda: dialog.verdict.key == "good", timeout=6000)
    assert dialog.notice.kind == "ok"
    dialog.channels.button("CH2").click()
    assert state.settings.trigger.source == "CH2" and device.signal("CH2").key == "probe_comp"
    qtbot.waitUntil(lambda: dialog.verdict.key == "good", timeout=6000)

    started = time.perf_counter()
    for _ in range(20):
        dialog._show_result(state.latest)
    assert (time.perf_counter() - started) / 20 < budget(0.02)
    dialog.reject()
    assert state.settings == before and device.signal("CH1").key == "i2c"


def test_probe_assistant_says_when_there_is_no_signal(state, show, qtbot):
    dialog = show(ProbeDialog(state))
    state.instrument.device.set_signal("CH1", "dc", voltage=0.0)
    qtbot.waitUntil(lambda: dialog.verdict is not None and dialog.verdict.key == "none", timeout=6000)
    assert "test terminal" in dialog.notice.text.text()
    state.instrument.disconnect()
    qtbot.waitUntil(lambda: "disconnected" in dialog.notice.title.text(), timeout=5000)
    dialog.reject()


# -- export ----------------------------------------------------------------------------


@pytest.fixture
def recorded(state):
    """A stopped record with peak-detect envelope, measurements, spectrum and decoded data."""
    from scopestudio.decoders.base import Annotation

    frame = frame_of(4000)
    y = frame.traces["CH1"].y
    frame.traces["CH1"].y_min, frame.traces["CH1"].y_max = y - 0.1, y + 0.1
    instrument = state.instrument
    instrument.update("measurements", [MeasurementRequest("vpp"), MeasurementRequest("freq")])
    instrument.update("spectrum.enabled", True)
    instrument.update("timebase.seconds_per_div", 1e-4)
    result = instrument.analyze(replace(frame, settings=state.settings))
    result.settings.decoders.append(DecoderSettings())
    result.annotations.append([Annotation(0.0, 1e-4, "data", "data", "=0x41", 0x41)])
    state.latest = result
    return state


def export_to(qtbot, dialog, path):
    dialog.file.set_path(path)
    qtbot.mouseClick(dialog.export_button, LEFT)
    qtbot.waitUntil(lambda: dialog._task is None, timeout=8000)
    return dialog.notice


@pytest.mark.parametrize("key", list(EXPORTERS))
def test_every_format_can_be_written_and_read(recorded, show, qtbot, tmp_path, key):
    dialog = show(ExportDialog(recorded))
    page = dialog.pages["waveform"]
    pick(page.format, key)
    path = tmp_path / f"out{EXPORTERS[key].suffix}"
    assert dialog.file.path().suffix == EXPORTERS[key].suffix
    qtbot.waitUntil(lambda: "4,000 samples" in dialog.summary.text(), timeout=5000)
    if key != "vcd":
        assert "about" in dialog.summary.text()
    assert dialog.sample.isVisible() == (key in ("csv", "tsv"))
    notice = export_to(qtbot, dialog, path)
    assert notice.kind in ("ok", "warn"), notice.title.text()
    assert path.stat().st_size > 100 and dialog.folder_button.isVisible()
    assert folder(recorded) == tmp_path
    if key not in ("vcd", "xlsx"):
        assert len(load_any(path).traces["CH1"].y) == 4000


def test_traces_range_and_csv_options(recorded, show, qtbot, tmp_path):
    dialog = show(ExportDialog(recorded))
    page = dialog.pages["waveform"]
    pick(page.format, "csv")
    page.traces.box("CH2").click()
    type_into(qtbot, page.range.start, "0")
    type_into(qtbot, page.range.stop, "9.5us")
    assert page.range.choice.currentData() == "custom"
    pick(page.style.decimal, ",")
    assert page.style.separator.currentData() == ";", "separator and decimal sign must differ"
    page.header.setChecked(False)
    page.envelope.setChecked(False)
    qtbot.waitUntil(lambda: "10 samples" in dialog.summary.text(), timeout=5000)
    assert dialog.sample.text().splitlines()[0] == "Time (s);CH1 (V)"
    path = tmp_path / "part.csv"
    export_to(qtbot, dialog, path)
    lines = path.read_text().splitlines()
    assert len(lines) == 11 and "," in lines[1] and ";" in lines[1]
    # The choice is remembered.
    again = ExportDialog(recorded)
    qtbot.addWidget(again)
    assert again.pages["waveform"].style.options() == {"separator": ";", "decimal": ","}

    qtbot.mouseClick(dialog.copy_button, LEFT)
    qtbot.waitUntil(lambda: "clipboard" in dialog.notice.title.text(), timeout=5000)
    assert len(QApplication.clipboard().text().splitlines()) == 11
    page.traces.box("CH1").click()
    qtbot.waitUntil(lambda: not dialog.export_button.isEnabled(), timeout=5000)
    assert "nothing to export" in dialog.notice.title.text().lower()


@pytest.mark.parametrize(
    ("content", "text"), [("measurements", "Peak-peak"), ("decoded", "0x41"), ("spectrum", "Frequency (Hz)")]
)
def test_tables_of_results(recorded, show, qtbot, tmp_path, content, text):
    dialog = show(ExportDialog(recorded, content=content))
    qtbot.waitUntil(lambda: dialog.sample.isVisible(), timeout=5000)
    path = tmp_path / "table.csv"
    export_to(qtbot, dialog, path)
    assert text in path.read_text(encoding="utf-8-sig")
    qtbot.mouseClick(dialog.copy_button, LEFT)
    qtbot.waitUntil(lambda: "clipboard" in dialog.notice.title.text(), timeout=5000)
    assert "\t" in QApplication.clipboard().text()


class FakeScreen:
    def render_image(self, width, height, theme_name=None, scale=1.0):
        image = QImage(round(width * scale), round(height * scale), QImage.Format.Format_RGB32)
        image.fill(QColor(theme.THEMES[theme_name or "dark"].screen))
        image.setDevicePixelRatio(scale)
        return image

    def render_svg(self, path, width=1280, height=800, theme_name=None):
        Path(path).write_text(f"<svg width='{width}'/>")


def test_pictures(recorded, show, qtbot, tmp_path):
    dialog = show(ExportDialog(recorded, picture_source=FakeScreen(), content="picture"))
    page = dialog.pages["picture"]
    pick(page.size, (1920, 1080))
    path = tmp_path / "screen.png"
    export_to(qtbot, dialog, path)
    image = QImage(str(path))
    assert (image.width(), image.height()) == (1920, 1080)
    assert image.pixelColor(5, 5) == QColor(theme.THEMES["print"].screen)
    qtbot.mouseClick(dialog.copy_button, LEFT)
    assert QApplication.clipboard().image().width() == 1920
    pick(page.format, "svg")
    assert dialog.file.path().suffix == ".svg"
    export_to(qtbot, dialog, tmp_path / "screen.svg")
    assert (tmp_path / "screen.svg").read_text().startswith("<svg")


def test_nothing_to_export_is_explained(bare, show):
    dialog = show(ExportDialog(bare))
    for key, word in (
        ("waveform", "Run"), ("measurements", "F5"), ("decoded", "F6"), ("spectrum", "F2"), ("picture", "not open"),
    ):  # fmt: skip
        dialog.content.button(key).click()
        assert word in dialog.notice.text.text(), key
        assert not dialog.export_button.isEnabled()


def test_existing_files_are_only_replaced_after_a_question(recorded, show, qtbot, tmp_path, monkeypatch):
    path = tmp_path / "old.csv"
    path.write_text("old")
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.No)
    dialog = show(ExportDialog(recorded))
    dialog.file.set_path(path)
    dialog.start_export()
    assert dialog._task is None and path.read_text() == "old"
    dialog.file.edit.clear()
    dialog.start_export()
    assert "no name" in dialog.notice.title.text()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "new.csv"), ""))
    qtbot.mouseClick(dialog.file.browse, LEFT)
    assert dialog.file.path() == tmp_path / "new.csv"
    dialog.file.set_path(tmp_path / "missing" / "x.csv")
    dialog.start_export()
    qtbot.waitUntil(lambda: dialog._task is None, timeout=5000)
    assert dialog.notice.kind == "error"


def test_a_huge_record_shows_progress_and_can_be_cancelled(bare, show, qtbot, tmp_path):
    with_result(bare, frame_of(5_000_000, dt=1e-7))
    started = time.perf_counter()
    dialog = ExportDialog(bare)
    show(dialog)
    assert time.perf_counter() - started < budget(1.0)
    qtbot.waitUntil(lambda: "5,000,000 samples" in dialog.summary.text(), timeout=5000)
    assert "MB" in dialog.summary.text()
    dialog.copy()
    qtbot.waitUntil(lambda: "too many" in dialog.notice.title.text(), timeout=5000)
    dialog.file.set_path(tmp_path / "huge.csv")
    dialog.start_export()
    qtbot.waitUntil(lambda: dialog.progress.value() > 0, timeout=8000)
    assert dialog.close_button.text() == "Cancel"
    qtbot.mouseClick(dialog.close_button, LEFT)
    qtbot.waitUntil(lambda: dialog._task is None, timeout=5000)
    assert "cancelled" in dialog.notice.title.text() and dialog.isVisible()
    assert not list(tmp_path.glob("huge*"))


@pytest.mark.parametrize("kind", ["one", "clipped", "nan", "empty"])
def test_unusual_records(bare, show, qtbot, tmp_path, kind):
    frame = frame_of(500, channels=("CH1",))
    trace = frame.traces["CH1"]
    if kind == "clipped":
        trace.clipped_high = True
    elif kind == "nan":
        trace.y = np.full(500, np.nan, dtype=np.float32)
    elif kind == "empty":
        trace.y = trace.y[:0]
    with_result(bare, frame)
    export, report = show(ExportDialog(bare)), show(ReportDialog(bare))
    if kind == "empty":
        assert not export.export_button.isEnabled()
    else:
        export_to(qtbot, export, tmp_path / "x.csv")
        assert (tmp_path / "x.csv").exists()
    report.open_after.setChecked(False)
    report.file.set_path(tmp_path / "x.pdf")
    report.create()
    qtbot.waitUntil(lambda: not report._running, timeout=10000)
    assert report.notice.kind == ("error" if kind == "empty" else "ok"), report.notice.title.text()


# -- report ----------------------------------------------------------------------------


def test_report_contains_what_was_chosen(recorded, show, qtbot, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(help_module.QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    captured = {}
    import scopestudio.io.report as report_module

    original = report_module.create_report

    def spy(path, data):
        captured["data"] = data
        return original(path, data)

    monkeypatch.setattr(report_module, "create_report", spy)
    dialog = show(ReportDialog(recorded))
    type_into(qtbot, dialog.author, "Ada")
    dialog.object.setText("Board 7")
    dialog.notes.setPlainText("A note")
    dialog.spectrum.setChecked(False)
    dialog.traces.box("CH2").click()
    dialog.file.set_path(tmp_path / "r.pdf")
    qtbot.mouseClick(dialog.create_button, LEFT)
    qtbot.waitUntil(lambda: dialog.open_button.isVisible(), timeout=10000)
    assert (tmp_path / "r.pdf").read_bytes().startswith(b"%PDF")
    data = captured["data"]
    assert data.author == "Ada" and data.traces == ["CH1"] and data.facts == [("Test object", "Board 7")]
    assert data.measurements and data.annotations and not data.spectra
    assert data.time_range == pytest.approx((-5e-4, 5e-4))
    assert len(opened) == 1
    again = ReportDialog(recorded)
    qtbot.addWidget(again)
    assert again.author.text() == "Ada"


# -- preferences -----------------------------------------------------------------------


def test_device_and_display_preferences_change_the_settings(state, show, qtbot):
    dialog = show(PreferencesDialog(state, page="device"))
    page = dialog.pages["device"]
    type_into(qtbot, page.cal, "7 kHz")
    assert state.settings.device.cal_frequency_hz == 7000
    assert "7.018 kHz" in page.real.text(), "the frequency that is really produced"
    page.mode.button("burst").click()
    page.experimental.click()
    page.ac.click()
    pick(page.transfer_size, 65536)
    page.transfer_count.setValue(16)
    device = state.settings.device
    assert (device.stream_mode, device.allow_experimental_rates, device.has_ac_mod) == ("burst", True, True)
    assert (device.transfer_size, device.transfer_count) == (65536, 16)
    state.set("device.stream_mode", "auto")
    assert page.mode.button("auto").isChecked()

    dialog.show_page("display")
    page = dialog.pages["display"]
    pick(page.theme, "light")
    assert state.settings.display.theme == "light"
    assert not page.reset_buttons["CH1"].isEnabled()
    page.colors["CH1"].picked.emit("#ff0000")
    page.colors["MATH2"].picked.emit("#00ff00")
    assert state.settings.ch1.color == "#ff0000" and state.settings.math[1].color == "#00ff00"
    assert page.colors["CH1"]._color == "#ff0000"
    qtbot.mouseClick(page.reset_buttons["CH1"], LEFT)
    assert state.settings.ch1.color == "" and page.colors["CH1"]._color != "#ff0000"


def test_text_size_is_applied_and_kept_after_a_theme_change(state, show, qtbot, qapp):
    normal = qapp.font().pointSizeF()
    try:
        dialog = show(PreferencesDialog(state, page="display"))
        pick(dialog.pages["display"].font_size, 150)
        assert qapp.font().pointSizeF() == pytest.approx(1.5 * normal)
        theme.apply(qapp, "light")
        assert qapp.font().pointSizeF() == pytest.approx(1.5 * normal)
        assert state.preferences.value(FONT_KEY, type=int) == 150
        dialog.restore_defaults()
        assert qapp.font().pointSizeF() == pytest.approx(normal)
        assert dialog.pages["display"].font_size.currentData() == 100
    finally:
        state.preferences.remove(FONT_KEY)
        apply_font_size(qapp, state.preferences)


def test_folders(state, show, qtbot, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(help_module.QDesktopServices, "openUrl", lambda url: opened.append(url) or False)
    dialog = show(PreferencesDialog(state, page="files"))
    page = dialog.pages["files"]
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    page._browse()
    assert folder(state) == tmp_path == Path(page.folder.text())
    page._open(tmp_path)
    assert opened and str(tmp_path) in page.notice.text.text()
    state.preferences.setValue("folders/export", str(tmp_path / "gone"))
    assert folder(state) == paths.export_dir()


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_remote_control_starts_moves_and_stops(state, show, qtbot):
    dialog = show(PreferencesDialog(state, page="automation"))
    page, remote = dialog.pages["automation"], remote_control(state)
    assert "off" in page.notice.title.text() and page.warning.isHidden()
    first, second = free_port(), free_port()
    page.port.setValue(first)
    page.enabled.click()
    qtbot.waitUntil(lambda: remote.address == ("127.0.0.1", first), timeout=5000)
    qtbot.waitUntil(lambda: page.notice.kind == "ok", timeout=5000)
    namespace: dict = {}
    lines: list[str] = []
    exec(page.example.text(), {"print": lines.append}, namespace)  # the example must work as shown
    assert "6022" in lines[0]
    namespace["scope"].close()

    with socket.socket() as other:
        other.bind(("127.0.0.1", second))
        other.listen()
        page.port.setValue(second)
        qtbot.waitUntil(lambda: page.notice.kind == "error", timeout=5000)
        assert str(second) in page.notice.text.text()
    page.enabled.click()
    qtbot.waitUntil(lambda: page.notice.kind == "info" and remote.address is None, timeout=5000)
    page.network.click()
    assert page.warning.isVisible() and "password" in page.warning.text()
    assert remote.wanted() is None
    page.enabled.click()
    assert remote.wanted()[0] == "0.0.0.0"
    page.network.click()
    page.enabled.click()
    qtbot.waitUntil(lambda: remote.address is None, timeout=5000)
    remote.stop()


# -- presets ---------------------------------------------------------------------------


@pytest.fixture
def presets(state, show, tmp_path):
    return show(PresetsDialog(state, store=PresetStore(tmp_path / "presets")))


def test_presets_from_saving_to_deleting(presets, state, qtbot, yes, tmp_path):
    state.set("timebase.seconds_per_div", 0.02)
    presets.save_as("  My  test ", "for the pump")
    assert presets.selected.name == "My test" and presets.selected.description == "for the pump"
    state.set("timebase.seconds_per_div", 0.5)
    qtbot.mouseClick(presets.apply_button, LEFT)
    assert state.settings.timebase.seconds_per_div == 0.02
    presets.rename_to("Pump")
    assert presets.selected.name == "Pump"
    state.set("ch1.label", "Motor")
    qtbot.mouseClick(presets.update_button, LEFT)
    assert "Replace" in yes[-1]
    assert presets.store.get("pump").patch["ch1"]["label"] == "Motor"

    path = tmp_path / "exchange.s6preset"
    presets.export_to(path, ["Pump"])
    qtbot.mouseClick(presets.delete_button, LEFT)
    assert "Pump" not in presets._presets and yes[-1].startswith("Delete")
    presets.import_from(path)
    assert presets.selected.name == "Pump"
    (tmp_path / "bad.s6preset").write_text("{}")
    presets.import_from(tmp_path / "bad.s6preset")
    assert presets.notice.kind == "error"
    presets.save_as("Default")
    assert presets.notice.kind == "error" and "built-in" in presets.notice.title.text()


def test_presets_search_and_builtin(presets, state, qtbot):
    qtbot.keyClicks(presets.filter, "i2c")
    assert presets.selected.name == "I2C" and not presets.delete_button.isVisible()
    presets.tree.itemActivated.emit(presets.tree.currentItem(), 0)
    assert state.settings.decoders[0].protocol == "i2c"
    presets.filter.setText("qqq")
    assert presets.selected is None and not presets.apply_button.isEnabled()
    assert presets.name.text() == "Nothing found"
    presets.filter.clear()
    assert presets.selected is not None


def test_name_dialog(state, show, qtbot):
    dialog = show(NameDialog(state, "Save preset", "Save", "", "", None))
    assert not dialog.accept_button.isEnabled()
    qtbot.keyClicks(dialog.name, "abc")
    qtbot.keyClick(dialog.name, Qt.Key.Key_Return)
    assert dialog.result() == NameDialog.DialogCode.Accepted


# -- about and welcome -----------------------------------------------------------------


def test_about(state, show, qtbot, monkeypatch):
    opened = []
    monkeypatch.setattr(help_module.QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    dialog = show(AboutDialog(state))
    qtbot.mouseClick(dialog.copy_button, LEFT)
    text = QApplication.clipboard().text()
    assert "Scope Studio 6022 1." in text and "DEMO6022" in text and "numpy" in text
    qtbot.mouseClick(dialog.log_button, LEFT)
    assert Path(opened[0].toLocalFile()) == paths.log_dir()
    assert "libusb" in dialog.components.toPlainText()
    assert find_document("LICENSE") is not None


def test_welcome_states_the_limits_and_starts_the_demo(bare, show, qtbot):
    assert WelcomeDialog.wanted(bare.preferences)
    dialog = show(WelcomeDialog(bare, backend=EmulatedBus()))
    text = drawn_text(dialog)
    for part in ("mains", "±5 V", "±35 V", "earth", "Auto set", "×10"):
        assert part in text, part
    qtbot.mouseClick(dialog.demo_button, LEFT)
    qtbot.waitUntil(lambda: not dialog.isVisible(), timeout=8000)
    assert bare.instrument.device_info.is_demo and bare.instrument.running and dialog.choice == "demo"
    assert not WelcomeDialog.wanted(bare.preferences)


def test_welcome_connects_or_explains(bare, show, qtbot):
    bus = EmulatedBus()
    dialog = show(WelcomeDialog(bare, backend=bus))
    dialog.scope_button.setFocus()
    qtbot.keyClick(dialog.scope_button, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: dialog.device_button.isVisible(), timeout=5000)
    assert "No oscilloscope" in dialog.notice.title.text()
    qtbot.mouseClick(dialog.driver_button, LEFT)
    (child,) = dialog.findChildren(DeviceDialog)
    assert child.tabs.currentWidget() is child.driver
    child.close()
    bus.add_device(state=FirmwareState.READY, serial="EEE")
    dialog.again.setChecked(True)
    qtbot.mouseClick(dialog.scope_button, LEFT)
    qtbot.waitUntil(lambda: not dialog.isVisible(), timeout=8000)
    assert bare.instrument.device_info.serial == "EEE"
    assert bare.preferences.value(WELCOME_KEY, type=bool)


def test_text_is_readable_in_every_theme(qapp):
    """The parts painted by hand use theme colours with enough contrast."""

    def luminance(color: QColor) -> float:
        channels = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in color.getRgbF()[:3]]
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]

    for t in theme.THEMES.values():
        for kind in ("info", "ok", "warn", "error"):
            pair = sorted((luminance(QColor(help_module.notice_color(kind, t))), luminance(QColor(t.panel))))
            assert (pair[1] + 0.05) / (pair[0] + 0.05) > 3, (t.name, kind)
    theme.apply(qapp, "dark")
    assert qapp.palette().color(QPalette.ColorRole.Window) == QColor(theme.current().window)
