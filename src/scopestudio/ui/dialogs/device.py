# SPDX-License-Identifier: GPL-3.0-or-later
"""Choosing and inspecting the oscilloscope, and setting up its USB driver on Windows."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QFont, QFontMetrics, QGuiApplication, QHideEvent, QShowEvent
from PySide6.QtWidgets import (
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QStyle,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from scopestudio.core.units import format_compact
from scopestudio.device import protocol
from scopestudio.device.base import DeviceDisconnected, DeviceDriverMissing, DeviceInfo, ScopeDevice
from scopestudio.device.discovery import (
    DeviceDiagnosis,
    DeviceState,
    Diagnosis,
    FoundDevice,
    diagnose,
    find_devices,
    open_device,
)
from scopestudio.device.driver_setup import DriverResult, DriverSetup, DriverStatus, Outcome
from scopestudio.device.transport import DeviceInUse, UsbBackend
from scopestudio.instrument import Instrument
from scopestudio.ui import theme
from scopestudio.ui.dialogs.about import as_text, system_info
from scopestudio.ui.dialogs.help import Dialog, Notice, label, scrolled
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    Lamp,
    Section,
    action_button,
)

#: QSettings key with the serial number of the last device, or ``DEMO`` for the demo device.
LAST_DEVICE_KEY = "device/last"
DEMO = "demo"

_SEARCH_INTERVAL = 2000  # ms
_DETAILS_INTERVAL = 1000  # ms
_RACE_SECONDS = 4.0  # that another connection attempt of this program may take

_STATE_TEXTS = {
    DeviceState.READY: "Ready",
    DeviceState.NO_FIRMWARE: "Ready (firmware is loaded on connecting)",
    DeviceState.FOREIGN_FIRMWARE: "Ready (firmware of another program is replaced)",
    DeviceState.IN_USE: "In use by another program",
    DeviceState.NO_DRIVER: "No USB driver",
    DeviceState.BLANK_EEPROM: "Unknown chip",
    DeviceState.FAULTY: "Does not respond",
}
_UDEV_FILE = "/etc/udev/rules.d/60-scopestudio6022.rules"


# --------------------------------------------------------------------------------------
# Connecting
# --------------------------------------------------------------------------------------


def is_connected(instrument: Instrument, found: FoundDevice) -> bool:
    """Whether ``found`` is the device in use."""
    info = instrument.device_info
    if info is None:
        return False
    if found.is_demo or info.is_demo:
        return found.is_demo == info.is_demo
    return info.serial == found.serial if found.serial else info.location == found.location


def connect_device(
    state: AppState,
    found: FoundDevice,
    done: Callable[[DeviceInfo], None],
    failed: Callable[[Exception], None],
    *,
    again: bool = False,
    scenario: str = "",
    backend: UsbBackend | None = None,
) -> None:
    """Open ``found`` in the background, use it from now on and start acquiring.

    The device in use stays connected if the new one cannot be opened.  ``again`` opens a device anew that is
    in use already.  ``scenario`` is for the demo device.
    """
    instrument = state.instrument

    def work() -> DeviceInfo:
        if again and is_connected(instrument, found):
            instrument.disconnect()
        if not _is_ready(instrument, found):
            _open(instrument, found, backend)
        if scenario:
            instrument.load_scenario(scenario)
        else:
            instrument.run()
        info = instrument.device_info
        if info is None:
            raise DeviceDisconnected("The scope was disconnected.", "Check the USB cable and try again.")
        return info

    def finished(info: DeviceInfo) -> None:
        state.preferences.setValue(LAST_DEVICE_KEY, DEMO if info.is_demo else info.serial)
        done(info)

    state.run_in_background(work, finished, failed)


def _is_ready(instrument: Instrument, found: FoundDevice) -> bool:
    """Connected, and the engine has it too: another thread may be in the middle of connecting."""
    return is_connected(instrument, found) and instrument.engine.device is not None


def _open(instrument: Instrument, found: FoundDevice, backend: UsbBackend | None) -> None:
    try:
        device = open_device(found, backend=backend)
    except DeviceInUse:
        # The main window connects a scope by itself when it is plugged in.  It may just be doing so.
        deadline = time.monotonic() + _RACE_SECONDS
        while time.monotonic() < deadline:
            if _is_ready(instrument, found):
                return
            time.sleep(0.05)
        raise
    try:
        instrument.connect(device)
    except Exception:
        device.close()
        raise


@dataclass(frozen=True)
class SearchResult:
    devices: tuple[FoundDevice, ...]
    diagnosis: Diagnosis


def search_devices(backend: UsbBackend | None = None, platform: str = sys.platform) -> SearchResult:
    """Everything that is attached and why it may not be usable.  Takes up to a second."""
    return SearchResult(tuple(find_devices(backend=backend)), diagnose(backend=backend, platform=platform))


# --------------------------------------------------------------------------------------
# Facts about the device
# --------------------------------------------------------------------------------------

Facts = list[tuple[str, list[tuple[str, str]]]]


def device_facts(state: AppState, search: SearchResult | None) -> Facts:
    """Groups of (name, value) for the details page and the report."""
    device = state.instrument.device
    if device is None:
        return []
    info = device.info
    known = _diagnosis_of(info, search)
    scope = [("Model", info.model), ("Serial number", info.serial or "unknown"), ("Firmware", info.firmware)]
    scope.append(("Calibration", _calibration_text(device)))
    if device.capabilities.cal_output:
        wanted = state.settings.device.cal_frequency_hz
        real = protocol.encode_cal_frequency(wanted)[1]
        scope.append(("Calibration output", f"{format_compact(real, 'Hz')} square wave, 0 to 2 V"))
    return [("Scope", scope), ("USB", _usb_facts(device, known, search)), ("Acquisition", _live_facts(state))]


def _diagnosis_of(info: DeviceInfo, search: SearchResult | None) -> DeviceDiagnosis | None:
    devices = search.diagnosis.devices if search is not None else ()
    return next((d for d in devices if d.location == info.location), None)


def runs_at_low_speed(device: ScopeDevice | None) -> bool:
    """The scope is behind a USB 1.1 port or hub.  Only then it has no fast block rates."""
    return device is not None and not device.capabilities.burst_rates_1ch


def _calibration_text(device: ScopeDevice) -> str:
    return {
        "default": "none, nominal values",
        "eeprom": "factory values from the scope",
        "file": "your calibration, from this PC",
        "user": "your calibration, from this PC",
    }.get(device.calibration.source, device.calibration.source)


def _usb_facts(
    device: ScopeDevice, known: DeviceDiagnosis | None, search: SearchResult | None
) -> list[tuple[str, str]]:
    if device.info.is_demo:
        return [("Connection", "none, the demo device is part of the program")]
    vid, pid = known.usb_id if known is not None else (0, 0)
    rows = [("USB ID", f"{vid:04X}:{pid:04X}" if vid else "unknown"), ("Bus and port", device.info.location)]
    slow = runs_at_low_speed(device)
    rows.append(("Speed", "12 Mbit/s only: use another port" if slow else "480 Mbit/s (high speed)"))
    if known is not None and known.driver:
        rows.append(("Windows driver", known.driver))
    if search is not None:
        rows.append(("libusb", search.diagnosis.libusb_version or "unknown"))
    transport = getattr(device, "_transport", None)
    if transport is not None:
        rows.append(("RAW_IO", "on" if transport.raw_io else "off (only Windows needs it)"))
        if transport.serialised_reads:
            rows[-1] = ("RAW_IO", "off: samples may be lost at high rates, libusb 1.0.30 is needed")
    statistics = getattr(device, "statistics", None)
    if statistics is not None:
        rows.append(("Received", format_compact(float(statistics.received_bytes), "B")))
        rows.append(("Restarts after errors", str(statistics.restarts)))
    return rows


def _live_facts(state: AppState) -> list[tuple[str, str]]:
    instrument = state.instrument
    plan, statistics = instrument.engine.plan, instrument.engine.statistics
    channels = len(plan.channels)
    rows = [
        ("State", instrument.state.value),
        (
            "Sample rate",
            f"{format_compact(plan.sample_rate, 'S/s')}, {channels} channel{'s'[: channels > 1]}",
        ),
        ("Mode", f"blocks of {plan.block:,} samples" if plan.block else "continuous"),
        ("Needed throughput", format_compact(plan.sample_rate * channels, "B/s")),
    ]
    quality = statistics.link_quality
    rows.append(
        ("Link quality", f"{100 * quality:.1f} % of the samples received" if quality else "not measured yet")
    )
    rows.append(("Gaps", str(statistics.gaps)))
    rows.append(("Triggers per second", f"{statistics.triggers_per_second:.1f}"))
    return rows


def report_text(state: AppState, search: SearchResult | None) -> str:
    """Everything about scope and system as plain text, for a bug report."""
    parts = ["Scope Studio 6022 device report"]
    facts = device_facts(state, search)
    for title, rows in facts:
        parts.append(f"[{title}]\n{as_text(rows)}")
    if search is not None:
        lines = [
            f"{d.model} ({d.usb_id[0]:04X}:{d.usb_id[1]:04X}): {d.title}" for d in search.diagnosis.devices
        ]
        parts.append("[Search]\n" + "\n".join(lines or [search.diagnosis.title]))
    parts.append(f"[System]\n{as_text(system_info(state))}")
    return "\n\n".join(parts) + "\n"


# --------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Row:
    """One line of the device list."""

    name: str
    serial: str
    port: str
    status: str
    title: str = ""
    hint: str = ""
    found: FoundDevice | None = None
    state: DeviceState = DeviceState.READY

    @property
    def usable(self) -> bool:
        return self.found is not None and self.state.usable


_DEMO_ROW = _Row(
    "Demo device",
    "",
    "",
    "Always available",
    "The demo device needs no hardware.",
    "It produces test signals, serial buses and power waveforms, and behaves like the real scope.",
    FoundDevice("Demo device", is_demo=True),
)


class DevicesPage(QWidget):
    """List of attached scopes with a plain explanation of the selected one."""

    def __init__(self, dialog: DeviceDialog) -> None:
        super().__init__()
        self._dialog = dialog
        self._rows: list[_Row] = []
        self.current = label("")
        self.lamp = Lamp("Green: connected. Yellow: waiting for the scope. Grey: not connected")
        top = QHBoxLayout()
        top.addWidget(self.lamp)
        top.addWidget(self.current, 1)
        self.list = self._make_list()
        self.notice = Notice()
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setAccessibleName("Connecting")
        self.progress.hide()
        self.driver_button = action_button(
            "Set up the USB driver", "Explains the driver and installs it", lambda: dialog.show_page("driver")
        )
        self.driver_button.hide()
        actions = QHBoxLayout()
        actions.addWidget(self.driver_button)
        actions.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)
        layout.addLayout(top)
        layout.addWidget(self.list, 1)
        layout.addWidget(self.progress)
        layout.addWidget(self.notice)
        layout.addLayout(actions)

    def _make_list(self) -> QTreeWidget:
        tree = QTreeWidget()
        tree.setColumnCount(4)
        tree.setHeaderLabels(["Device", "Serial number", "USB port", "State"])
        tree.setRootIsDecorated(False)
        tree.setAccessibleName("Oscilloscopes")
        tree.setToolTip("Attached oscilloscopes. A double click connects")
        header = tree.header()
        header.setStretchLastSection(True)
        for column in range(3):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        tree.currentItemChanged.connect(self._selected)
        tree.itemActivated.connect(lambda *_: self._dialog.connect_selected())
        return tree

    @property
    def selected(self) -> _Row | None:
        index = self.list.indexOfTopLevelItem(self.list.currentItem())
        return self._rows[index] if 0 <= index < len(self._rows) else None

    def show_search(self, result: SearchResult) -> None:
        rows = [*_device_rows(result), _DEMO_ROW]
        changed = [_identity(r) for r in rows] != [_identity(r) for r in self._rows]
        self._rows = rows
        if changed:
            self._fill()
        self.refresh()

    def _fill(self) -> None:
        previous = self.selected
        self.list.blockSignals(True)
        self.list.clear()
        bold = QFont(self.list.font())
        bold.setBold(True)
        metrics = QFontMetrics(bold)
        for row in self._rows:
            item = QTreeWidgetItem(self.list, [row.name, row.serial or "-", row.port or "-", row.status])
            item.setSizeHint(0, QSize(metrics.horizontalAdvance(row.name) + 24, metrics.height() + 12))
            item.setToolTip(3, row.title or row.status)
        names = [(r.name, r.serial, r.port) for r in self._rows]
        wanted = (previous.name, previous.serial, previous.port) if previous else None
        index = names.index(wanted) if wanted in names else 0
        # A scope that has just been plugged in is more interesting than the demo device.
        if previous is _DEMO_ROW and self._rows[0].usable:
            index = 0
        self.list.setCurrentItem(self.list.topLevelItem(index))
        self.list.blockSignals(False)

    def refresh(self) -> None:
        """Show which device is in use."""
        instrument, t = self._dialog.state.instrument, theme.current()
        info = instrument.device_info
        if info is not None:
            self.lamp.set_color(t.ok)
            serial = f", serial number {info.serial}" if info.serial and not info.is_demo else ""
            self.current.setText(f"<b>Connected:</b> {info.model}{serial}")
        elif instrument.reconnecting:
            self.lamp.set_color(t.warn)
            self.current.setText(
                "<b>The scope was unplugged.</b> Plug it in again and it continues by itself."
            )
        else:
            self.lamp.set_color(t.dim)
            self.current.setText("<b>Not connected.</b> Choose a device and press Connect.")
        for index, row in enumerate(self._rows):
            item = self.list.topLevelItem(index)
            used = self._is_used(row)
            item.setText(3, "Connected" if used else row.status)
            font = QFont(self.list.font())
            font.setBold(used)
            item.setFont(0, font)
        self._explain()

    def _is_used(self, row: _Row | None) -> bool:
        found = row.found if row is not None else None
        return found is not None and is_connected(self._dialog.state.instrument, found)

    def _selected(self, *_: object) -> None:
        self._dialog.failure = None
        self._explain()

    def _explain(self) -> None:
        """Title and hint of the selected device, or the reason why there is none."""
        if self._dialog.busy or self._dialog.failure is not None:
            return
        row, search = self.selected, self._dialog.search
        if search is not None and self._rows == [_DEMO_ROW]:
            kind = "warn" if self._dialog.state.instrument.device is None else "info"
            title, hint = search.diagnosis.title, search.diagnosis.hint
            if self._dialog.state.instrument.device is None:
                hint += " Without a scope you can use the demo device."
            elif search.diagnosis.state is DeviceState.NOT_ATTACHED:
                title = "No oscilloscope was found, so only the demo device is listed."
            self.notice.show_message(kind, title, hint)
        elif self._is_used(row) and runs_at_low_speed(self._dialog.state.instrument.device):
            self.notice.show_message(
                "warn",
                "The scope runs at USB 1.1 speed.",
                "Only low sample rates are possible. Plug it directly into a USB 2.0 or 3.0 port of the PC, not into "
                "an old hub or a keyboard.",
            )
        elif row is not None and row.title:
            usable = row.usable
            self.notice.show_message("info" if usable else "warn", row.title, row.hint)
        else:
            self.notice.clear()
        self.driver_button.setVisible(row is not None and row.state is DeviceState.NO_DRIVER)
        self._dialog.update_buttons()

    def set_busy(self, busy: bool) -> None:
        self.progress.setVisible(busy)
        self.list.setEnabled(not busy)


def _identity(row: _Row) -> tuple[str, str, str, DeviceState]:
    """What identifies a line; everything else may change without filling the list again."""
    return row.name, row.serial, row.port, row.state


def _device_rows(result: SearchResult) -> list[_Row]:
    """Scopes that libusb found, then those only Windows knows."""
    rows, seen = [], set()
    for found in result.devices:
        details = next((d for d in result.diagnosis.devices if d.location == found.location), None)
        seen.add(found.location)
        rows.append(
            _Row(
                found.model,
                found.serial,
                found.location,
                _STATE_TEXTS.get(found.state, found.state.value),
                details.title if details else found.message,
                details.hint if details else "",
                found,
                found.state,
            )
        )
    for d in result.diagnosis.devices:
        if d.location not in seen:
            status = _STATE_TEXTS.get(d.state, d.state.value)
            rows.append(_Row(d.model, "", "", status, d.title, d.hint, None, d.state))
    return rows


class DetailsPage(QWidget):
    """IDs, versions and link quality of the connected scope."""

    LEDS = (
        ("error", "Red, blinking", "The firmware runs and the scope waits."),
        ("ok", "Green", "The scope is sampling."),
        ("dim", "Off", "No power, or the firmware is not loaded yet."),
    )

    def __init__(self, dialog: DeviceDialog) -> None:
        super().__init__()
        self._dialog = dialog
        self._values: dict[tuple[str, str], QLabel] = {}
        self._layout_key: tuple[tuple[str, str], ...] = ()
        self._content = QWidget()
        self._grid = QGridLayout(self._content)
        self._grid.setContentsMargins(12, 12, 12, 12)
        self._grid.setHorizontalSpacing(24)
        self._grid.setVerticalSpacing(6)
        self._grid.setColumnStretch(1, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scrolled(self._content))

    def refresh(self) -> None:
        facts = device_facts(self._dialog.state, self._dialog.search)
        key = tuple((group, name) for group, rows in facts for name, _ in rows)
        if key != self._layout_key or not self._values:
            self._layout_key = key
            self._build(facts)
        for group, rows in facts:
            for name, value in rows:
                self._values[group, name].setText(value)

    def _build(self, facts: Facts) -> None:
        while item := self._grid.takeAt(0):
            if item.widget() is not None:
                item.widget().deleteLater()
        self._values = {}
        row = 0
        if not facts:
            self._grid.addWidget(label("No device is connected. Choose one on the first page."), row, 0, 1, 2)
            row += 1
        for group, rows in facts:
            row = self._add_heading(group, row)
            for name, _ in rows:
                value = label("")
                value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                value.setAccessibleName(name)
                self._values[group, name] = value
                self._grid.addWidget(label(name, "dim", wrap=False), row, 0, Qt.AlignmentFlag.AlignTop)
                self._grid.addWidget(value, row, 1)
                row += 1
        row = self._add_heading("LED of the scope", row)
        for color, name, meaning in self.LEDS:
            lamp = Lamp(name)
            lamp.set_color(getattr(theme.current(), color))
            caption = QHBoxLayout()
            caption.setSpacing(8)
            caption.addWidget(lamp)
            caption.addWidget(label(name, "dim", wrap=False), 1)
            self._grid.addLayout(caption, row, 0)
            self._grid.addWidget(label(meaning), row, 1)
            row += 1
        self._grid.setRowStretch(row, 1)

    def _add_heading(self, text: str, row: int) -> int:
        heading = QLabel(text)
        font = QFont(heading.font())
        font.setBold(True)
        heading.setFont(font)
        if row:
            heading.setContentsMargins(0, 10, 0, 0)
        self._grid.addWidget(heading, row, 0, 1, 2)
        return row + 1


_DRIVER_INTRO = """<p>Windows needs to be told that this program may talk to the scope. For that it uses
<b>WinUSB</b>, a driver from Microsoft that is part of Windows. This page assigns WinUSB to the scope.
You do this once per PC.</p>"""
_DRIVER_STEPS = """<ol style="margin-left:-20px">
<li>A small description file for the scope is added to Windows. It contains no program code.</li>
<li>Windows accepts it only with a signature. So a certificate is created on this PC, used for this one
file, and its private key is destroyed. Nobody, not even this program, can sign anything with it again.</li>
<li>WinUSB is assigned to both identities of the scope: 04B4:6022 after plugging it in, and 04B5:6022 as
soon as its firmware runs.</li></ol>
<p>Windows asks for permission first. Uninstalling the program, or the button "Remove driver", removes the
driver and the certificate.</p>"""
_ZADIG = """<ol style="margin-left:-20px">
<li>Download Zadig from <a href="https://zadig.akeo.ie">zadig.akeo.ie</a>, plug in the scope and start
Zadig.</li>
<li>Choose Options, List All Devices. Select the entry with the USB ID <b>04B4 6022</b>. Never select a
device with another ID: a keyboard or a disk stops working with this driver.</li>
<li>Choose <b>WinUSB</b> on the right side and press Install Driver or Replace Driver.</li>
<li>Connect the scope in this program. It loads the firmware, and the scope appears with a second ID.</li>
<li>Do the same in Zadig for the ID <b>04B5 6022</b>, then connect again.</li></ol>"""
_DEVICE_MANAGER = """<p>This way needs no certificate and also works on Windows for ARM.</p>
<ol style="margin-left:-20px">
<li>Plug in the scope. Right-click the Start button and open the Device Manager.</li>
<li>Find the scope, often under Other devices. Right-click it and choose Update driver.</li>
<li>Choose Browse my computer for drivers, then Let me pick from a list of available drivers.</li>
<li>Choose <b>Universal Serial Bus devices</b>, then <b>WinUsb Device</b>, and confirm the warning.</li>
<li>Connect the scope in this program so that it loads the firmware. The scope appears a second time in the
Device Manager. Repeat the steps for this entry.</li></ol>
<p>Windows remembers this for one USB port. Repeat it if you use another port.</p>"""
_VENDOR = """<p>Only one driver can be used at a time, so the program from Hantek does not work while WinUSB is
assigned. To go back:</p><ol style="margin-left:-20px">
<li>Press Remove driver above, or, if you used Zadig: open the Device Manager, right-click the scope, choose
Uninstall device and tick the box that deletes the driver software.</li>
<li>Unplug the scope and plug it in again. If Hantek's driver is still installed, Windows uses it now.</li>
<li>Otherwise install the program from Hantek again. Do this for both identities of the scope: before and
after its firmware was loaded.</li></ol>
<p>Nothing in the scope itself is changed by either driver.</p>"""


class DriverPage(QWidget):
    """Explains the WinUSB driver, installs or removes it, and describes the manual ways."""

    def __init__(self, dialog: DeviceDialog, driver: DriverSetup) -> None:
        super().__init__()
        self._dialog = dialog
        self.driver = driver
        self.busy = False
        self._checked = False
        content = QWidget()
        self._layout = QVBoxLayout(content)
        self._layout.setContentsMargins(12, 12, 12, 12)
        self._layout.setSpacing(12)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scrolled(content))
        if driver.platform == "win32":
            self._build_windows()
        else:
            self._build_linux()
        self._layout.addStretch(1)

    # -- Windows -----------------------------------------------------------------------

    def _build_windows(self) -> None:
        self.status = Notice()
        self.result = Notice()
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setAccessibleName("Driver setup is running")
        self.progress.hide()
        self.install_button = action_button(
            "Set up the USB driver", "Installs WinUSB for the scope. Windows asks for permission",
            self.install, emphasis="primary",
        )  # fmt: skip
        shield = self.style().standardIcon(QStyle.StandardPixmap.SP_VistaShield)
        self.install_button.setIcon(shield)
        self.remove_button = action_button(
            "Remove driver",
            "Removes the driver and the certificate of this program from Windows",
            self.uninstall,
        )
        self.remove_button.setIcon(shield)
        self.check_button = action_button(
            "Check again", "Ask Windows again which driver the scope uses", self.check
        )
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(theme.mono_font())
        self.log_view.setAccessibleName("Log of the driver setup")
        self.log_view.setMinimumHeight(self.fontMetrics().height() * 10)
        buttons = QHBoxLayout()
        for button in (self.install_button, self.remove_button, self.check_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        self._layout.addWidget(label(_DRIVER_INTRO))
        self._layout.addWidget(self.status)
        self._layout.addLayout(buttons)
        self._layout.addWidget(self.progress)
        self._layout.addWidget(self.result)
        self._sections = QVBoxLayout()
        self._sections.setSpacing(0)
        self._layout.addLayout(self._sections)
        self._add_section("What is done", _DRIVER_STEPS, open_=True)
        self._add_section("By hand with Zadig", _ZADIG)
        self._add_section("By hand with the Device Manager", _DEVICE_MANAGER)
        self._add_section("Back to the driver from Hantek", _VENDOR)
        self.log_section = Section("Log")
        self.log_section.add_wide(self.log_view)
        self.log_section.set_collapsed(True)
        self._sections.addWidget(self.log_section)
        self._show_log()

    def _add_section(self, title: str, text: str, open_: bool = False) -> None:
        section = Section(title)
        body = label(text)
        body.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        section.add_wide(body)
        section.set_collapsed(not open_)
        self._sections.addWidget(section)

    def activated(self) -> None:
        """Ask Windows once when the page is opened first; that takes a few seconds."""
        if self.driver.platform == "win32" and not self._checked:
            self.check()

    def check(self) -> None:
        if self.driver.problem:
            self.status.show_message("warn", self.driver.problem, "The manual ways below work without it.")
            self.install_button.setEnabled(False)
            self.remove_button.setEnabled(False)
            return
        self._checked = True
        self.check_button.setEnabled(False)
        self.status.show_message("info", "Asking Windows about the driver…")
        self._dialog.run_in_background(self.driver.status, self._show_status, self._status_failed)

    def _show_status(self, status: DriverStatus) -> None:
        self.check_button.setEnabled(not self.busy)
        good = all(d.usable for d in status.devices) and bool(status.devices or status.own_packages)
        hint = ""
        if status.is_arm:
            good = False
            hint = "This is Windows for ARM, which refuses this kind of signature. Use the Device Manager."
        elif status.other_packages and not good:
            hint = f"Drivers of other programs for this scope: {', '.join(status.other_packages)}."
        self.status.show_message("ok" if good else "warn", status.summary, hint)
        self.remove_button.setEnabled(bool(status.own_packages) and not self.busy)
        self.install_button.setText(
            "Set up the driver again" if status.own_packages else "Set up the USB driver"
        )

    def _status_failed(self, error: Exception) -> None:
        self.check_button.setEnabled(not self.busy)
        self.status.show_message("warn", str(error), getattr(error, "hint", ""))

    def install(self) -> None:
        self._run(self.driver.install, "Installing the driver. Answer the question from Windows with Yes.")

    def uninstall(self) -> None:
        answer = QMessageBox.question(
            self,
            "Remove driver",
            "Remove the USB driver of this program? The scope cannot be used here until a driver is set up again.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._run(
                self.driver.uninstall, "Removing the driver. Answer the question from Windows with Yes."
            )

    def _run(self, action: Callable[[int], DriverResult], text: str) -> None:
        self._set_busy(True)
        self.result.show_message("info", text, "This can take a minute.")
        self._dialog.run_in_background(
            partial(action, int(self.window().winId())), self._finished, self._failed
        )

    def _finished(self, result: DriverResult) -> None:
        self._set_busy(False)
        kind = {
            Outcome.DONE: "ok",
            Outcome.RESTART: "warn",
            Outcome.CANCELLED: "info",
            Outcome.FAILED: "error",
        }
        self.result.show_message(kind[result.outcome], result.title, result.hint)
        self._show_log()
        self.log_section.set_collapsed(result.outcome is not Outcome.FAILED)
        if result.outcome is not Outcome.CANCELLED:
            self.check()
        self._dialog.start_search()

    def _failed(self, error: Exception) -> None:
        self._set_busy(False)
        self.result.show_error(error)

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.progress.setVisible(busy)
        for button in (self.install_button, self.remove_button, self.check_button):
            button.setEnabled(not busy)

    def _show_log(self) -> None:
        text = self.driver.log_tail()
        self.log_view.setPlainText(text or "The driver setup did not run yet.")
        self.log_view.moveCursor(self.log_view.textCursor().MoveOperation.End)

    # -- other systems -----------------------------------------------------------------

    def _build_linux(self) -> None:
        self._layout.addWidget(label("This system needs no driver", "heading"))
        self._layout.addWidget(
            label(
                "Linux only has to allow your user account to use the scope. If connecting fails with a message "
                f"about permissions, save these lines as <b>{_UDEV_FILE}</b>, then unplug the scope and plug it "
                "in again:"
            )
        )
        self.rules = QPlainTextEdit(udev_rules())
        self.rules.setReadOnly(True)
        self.rules.setFont(theme.mono_font())
        self.rules.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.rules.setAccessibleName("udev rules")
        self.rules.setFixedHeight(self.fontMetrics().height() * 8)
        copy = action_button(
            "Copy the lines",
            "Copy the udev rules to the clipboard",
            lambda: QGuiApplication.clipboard().setText(self.rules.toPlainText()),
        )
        self._layout.addWidget(self.rules)
        self._layout.addWidget(copy, 0, Qt.AlignmentFlag.AlignLeft)


def udev_rules() -> str:
    lines = [
        f'SUBSYSTEM=="usb", ATTR{{idVendor}}=="{vid:04x}", ATTR{{idProduct}}=="{pid:04x}", TAG+="uaccess"'
        for vid, pid in sorted(protocol.SCOPE_IDS)
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Dialog
# --------------------------------------------------------------------------------------


class DeviceDialog(Dialog):
    """Choose a scope, look at its details, set up the USB driver.

    ``page`` is "devices", "details" or "driver".  ``backend``, ``driver`` and ``platform`` replace the USB
    library, the driver setup and the operating system in tests.
    """

    help_anchor = "connecting-the-scope"
    PAGES = ("devices", "details", "driver")

    def __init__(
        self,
        state: AppState,
        parent: QWidget | None = None,
        *,
        page: str = "devices",
        backend: UsbBackend | None = None,
        driver: DriverSetup | None = None,
        platform: str = sys.platform,
    ) -> None:
        super().__init__(state, "Oscilloscope", (720, 540), parent)
        self.search: SearchResult | None = None
        self.busy = False
        self.failure: Exception | None = None
        self._backend = backend
        self._platform = platform
        self._searching = False
        self.devices = DevicesPage(self)
        self.details = DetailsPage(self)
        self.driver = DriverPage(self, driver or DriverSetup(platform=platform))
        self.tabs = QTabWidget()
        self.tabs.addTab(self.devices, "Devices")
        self.tabs.addTab(self.details, "Details")
        self.tabs.addTab(self.driver, "USB driver")
        self.body.addWidget(self.tabs, 1)
        self._make_buttons()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self.tabs.currentChanged.connect(self._page_changed)
        state.device_changed.connect(self._device_changed)
        self.show_page(page)
        self.update_buttons()

    def _make_buttons(self) -> None:
        action = QDialogButtonBox.ButtonRole.ActionRole
        self.copy_button = self.add_button("Copy report", action, "Copy all facts, for a bug report")
        self.copy_button.clicked.connect(self.copy_report)
        self.disconnect_button = self.add_button(
            "Disconnect", action, "Release the device for other programs"
        )
        self.disconnect_button.clicked.connect(self.disconnect_device)
        self.connect_button = self.add_button(
            "Connect", QDialogButtonBox.ButtonRole.AcceptRole, "Use the selected device", primary=True
        )
        self.connect_button.clicked.connect(self.connect_selected)
        self.add_close_button()

    def show_page(self, page: str) -> None:
        self.tabs.setCurrentIndex(self.PAGES.index(page))
        self._page_changed()

    def _page_changed(self, *_: object) -> None:
        page = self.PAGES[self.tabs.currentIndex()]
        self._timer.setInterval(_DETAILS_INTERVAL if page == "details" else _SEARCH_INTERVAL)
        self.copy_button.setVisible(page == "details")
        for button in (self.connect_button, self.disconnect_button):
            button.setVisible(page == "devices")
        if page == "details":
            self.details.refresh()
        elif page == "driver":
            self.driver.activated()

    # -- searching ---------------------------------------------------------------------

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.start_search()
        self._timer.start()

    def hideEvent(self, event: QHideEvent) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def _tick(self) -> None:
        if self.tabs.currentWidget() is self.details:
            self.details.refresh()
        elif self.tabs.currentWidget() is self.devices and not self.busy:
            self.start_search()

    def start_search(self) -> None:
        if self._searching:
            return
        self._searching = True
        self.run_in_background(
            partial(search_devices, self._backend, self._platform), self._search_done, self._search_failed
        )

    def _search_done(self, result: SearchResult) -> None:
        self._searching = False
        self.search = result
        self.devices.show_search(result)
        if self.tabs.currentWidget() is self.details:
            self.details.refresh()

    def _search_failed(self, error: Exception) -> None:
        self._searching = False
        self.devices.notice.show_error(error)

    # -- connecting --------------------------------------------------------------------

    def connect_selected(self) -> None:
        row = self.devices.selected
        if row is None or not row.usable or self.busy:
            return
        self.failure = None
        self._set_busy(True)
        first = row.state in (DeviceState.NO_FIRMWARE, DeviceState.FOREIGN_FIRMWARE)
        self.devices.notice.show_message(
            "info",
            f"Connecting to {row.found.label}…",
            "The firmware is loaded, which takes about two seconds. The first time on this PC, Windows needs up "
            "to a minute to set up the scope again."
            if first
            else "",
        )
        connect_device(
            self.state,
            row.found,
            self.if_alive(self._connected),
            self.if_alive(self._connect_failed),
            again=True,
            backend=self._backend,
        )

    def _connected(self, info: DeviceInfo) -> None:
        self._set_busy(False)
        self.start_search()
        self.devices.refresh()
        self.state.message.emit(f"Connected to {info.model}", 4000)

    def _connect_failed(self, error: Exception) -> None:
        self._set_busy(False)
        self.failure = error
        self.devices.refresh()
        self.devices.notice.show_error(error)
        self.devices.driver_button.setVisible(isinstance(error, DeviceDriverMissing))
        self.start_search()

    def disconnect_device(self) -> None:
        self.failure = None
        # The main window has to know that this is the user's wish, or it connects the scope again at once.
        connector = getattr(self.parent(), "connector", None)
        if connector is not None:
            connector.disconnect()
            return
        self._set_busy(True)
        self.run_in_background(
            self.state.instrument.disconnect, lambda _: self._set_busy(False), self._connect_failed
        )

    def _device_changed(self, _info: Any) -> None:
        self.devices.refresh()
        self.details.refresh()

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.devices.set_busy(busy)
        if not busy:
            self.devices.refresh()
        self.update_buttons()

    def update_buttons(self) -> None:
        instrument, row = self.state.instrument, self.devices.selected
        used = row is not None and row.found is not None and is_connected(instrument, row.found)
        self.connect_button.setEnabled(not self.busy and row is not None and row.usable)
        self.connect_button.setText("Connect again" if used else "Connect")
        self.disconnect_button.setEnabled(
            not self.busy and (instrument.device is not None or instrument.reconnecting)
        )

    def copy_report(self) -> None:
        QGuiApplication.clipboard().setText(report_text(self.state, self.search))
        self.state.message.emit("The device report is in the clipboard", 4000)
        self.copy_button.setText("Copied")
        QTimer.singleShot(2000, self.copy_button, lambda: self.copy_button.setText("Copy report"))

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.driver.busy:
            self.show_page("driver")
            event.ignore()
            return
        super().closeEvent(event)

    def reject(self) -> None:
        if not self.driver.busy:
            super().reject()
