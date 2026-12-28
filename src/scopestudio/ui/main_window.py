# SPDX-License-Identifier: GPL-3.0-or-later
"""The main window: menus, toolbar, waveform, docks, status bar, and the way to a connected scope.

Nothing here talks to the USB port on the GUI thread, and nothing that is restored from the last session can
prevent the start: damaged settings, layouts and positions are replaced by defaults.
"""

from __future__ import annotations

import enum
import importlib
import logging
import queue
import traceback
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from PySide6.QtCore import QBuffer, QByteArray, QEvent, QObject, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QActionGroup,
    QCloseEvent,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QGuiApplication,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QResizeEvent,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStatusBar,
    QTabBar,
    QTabWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from scopestudio import APP_NAME
from scopestudio.core.types import (
    CHANNELS,
    MeasurementRequest,
    RunState,
    ScopeSettings,
    TriggerCoupling,
    TriggerMode,
    TriggerType,
)
from scopestudio.core.units import format_compact, format_si
from scopestudio.device import discovery
from scopestudio.device.base import RANGES, DeviceDisconnected, DeviceError, DeviceInfo
from scopestudio.device.discovery import DeviceState, Diagnosis, FoundDevice
from scopestudio.dsp.measurements import GROUPS, REGISTRY
from scopestudio.io import paths
from scopestudio.io.presets import Preset, PresetStore, StateStore
from scopestudio.ui import icons, theme
from scopestudio.ui.actions import (
    DOCK_PREFIX,
    ActionSet,
    FileCommands,
    KeyGuard,
    Loaded,
    ShortcutDialog,
    takes_text,
)
from scopestudio.ui.control_panel import ControlPanel
from scopestudio.ui.docks.registry import SPECS, DockTitle, PanelDock, Placeholder, load_object
from scopestudio.ui.files import folder, open_path
from scopestudio.ui.info_strip import MODE_NAMES, RUN_STATES, InfoStrip
from scopestudio.ui.state import AppState
from scopestudio.ui.undo import UndoHistory
from scopestudio.ui.widgets import (
    ElidedLabel,
    Lamp,
    SiSpinBox,
    action_button,
    set_role,
)

log = logging.getLogger(__name__)

BOTTOM = Qt.DockWidgetArea.BottomDockWidgetArea

_DIALOGS = "scopestudio.ui.dialogs"
#: name -> (module:class, arguments)
DIALOGS: dict[str, tuple[str, dict[str, Any]]] = {
    "device": (f"{_DIALOGS}.device:DeviceDialog", {}),
    "driver": (f"{_DIALOGS}.device:DeviceDialog", {"page": "driver"}),
    "calibration": (f"{_DIALOGS}.calibration:CalibrationWizard", {}),
    "export": (f"{_DIALOGS}.export:ExportDialog", {}),
    "report": (f"{_DIALOGS}.report:ReportDialog", {}),
    "preferences": (f"{_DIALOGS}.preferences:PreferencesDialog", {}),
    "presets": (f"{_DIALOGS}.presets:PresetsDialog", {}),
    "probe": (f"{_DIALOGS}.probe:ProbeDialog", {}),
    "help": (f"{_DIALOGS}.help:HelpWindow", {}),
    "welcome": (f"{_DIALOGS}.welcome:WelcomeDialog", {}),
    "about": (f"{_DIALOGS}.about:AboutDialog", {}),
}
SCOPE_AREA = "scopestudio.ui.scope_view:ScopeArea"
#: Raise this when docks or toolbars change so much that old layouts are of no use.
LAYOUT_VERSION = 1
#: Scenario of the demo mode if the user did not ask for a particular one.
FIRST_SCENARIO = "RC low pass"


def show_error(parent: QWidget | None, title: str, error: BaseException) -> QMessageBox:
    """Tell what happened and what to do, without stopping the program.

    Errors of the core carry a finished text and a hint; for all others the technical details are added.
    """
    log.warning("%s: %s", title, error)
    box = QMessageBox(QMessageBox.Icon.Warning, title, str(error) or type(error).__name__, parent=parent)
    box.setInformativeText(getattr(error, "hint", ""))
    if not isinstance(error, (paths.FileError, DeviceError)):
        box.setDetailedText("".join(traceback.format_exception(error)))
    box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    box.setModal(False)
    box.show()
    return box


# --------------------------------------------------------------------------------------
# Connecting
# --------------------------------------------------------------------------------------


class Phase(enum.Enum):
    IDLE = enum.auto()  # connected, or nobody asked for a scope yet
    SEARCHING = enum.auto()
    CONNECTING = enum.auto()
    ABSENT = enum.auto()
    CHOOSE = enum.auto()  # several usable scopes
    RELEASED = enum.auto()  # usable, but the user disconnected it
    FAILED = enum.auto()


class Connector(QObject):
    """Finds and connects a scope in the background and notices when one is plugged in."""

    changed = Signal()  # phase or its texts
    listed = Signal()  # devices, after refresh_list()

    INTERVAL_MS = 2000
    #: QSettings key that the device dialog uses as well: serial number, or "demo".
    LAST_DEVICE = "device/last"

    def __init__(self, state: AppState, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self._instrument = state.instrument
        self.phase = Phase.IDLE
        self.title = ""
        self.hint = ""
        self.obstacle = DeviceState.NOT_ATTACHED  # why there is no usable scope, for Phase.ABSENT
        self.devices: list[FoundDevice] = []
        self._looking = False  # a search is under way
        self._busy = False  # a scope is being connected
        self._ignored: set[str] = set()  # not connected by itself until it is plugged in again
        self._timer = QTimer(self)
        self._timer.setInterval(self.INTERVAL_MS)
        self._timer.timeout.connect(self._poll)
        state.device_changed.connect(self._device_changed)

    @property
    def busy(self) -> bool:
        return self._busy

    def start(self) -> None:
        """Look for a scope now and from time to time while none is connected."""
        self.search()

    def stop(self) -> None:
        self._timer.stop()

    def _set(self, phase: Phase, title: str = "", hint: str = "") -> None:
        if (phase, title, hint) != (self.phase, self.title, self.hint):
            self.phase, self.title, self.hint = phase, title, hint
            self.changed.emit()

    # -- searching -----------------------------------------------------------------------

    def search(self) -> None:
        """Look for scopes because the user wants one: earlier failures are forgotten."""
        self._timer.start()
        self._ignored.clear()
        if not self._busy and self._instrument.device is None:
            self._set(Phase.SEARCHING, "Looking for an oscilloscope…")
            if not self._looking:
                self._look()

    def refresh_list(self) -> None:
        """Update :attr:`devices` for a menu, whatever is connected."""
        self._state.run_in_background(discovery.find_devices, self._list_ready, lambda _: None, owner=self)

    def _list_ready(self, devices: list[FoundDevice]) -> None:
        self.devices = devices
        self.listed.emit()

    def _poll(self) -> None:
        waiting = self._instrument.device is None and not self._instrument.reconnecting
        if waiting and not self._busy and not self._looking:
            self._look()

    def _look(self) -> None:
        self._looking = True

        def work() -> tuple[list[FoundDevice], Diagnosis | None]:
            devices = discovery.find_devices()
            return devices, None if any(d.state.usable for d in devices) else discovery.diagnose()

        self._state.run_in_background(work, self._looked, self._search_failed, owner=self)

    def _search_failed(self, error: Exception) -> None:
        self._looking = False
        if not self._busy:
            self._set(Phase.FAILED, "The search for oscilloscopes failed.", str(error))

    def _looked(self, outcome: tuple[list[FoundDevice], Diagnosis | None]) -> None:
        self._looking = False
        self.devices, diagnosis = outcome
        usable = [d for d in self.devices if d.state.usable]
        self._ignored &= {_identity(d) for d in usable}  # unplugged ones may come back
        if self._busy or self._instrument.device is not None:
            return  # the user was faster and has chosen one, or the demo mode
        wanted = [d for d in usable if _identity(d) not in self._ignored]
        last = self._state.preference(self.LAST_DEVICE, "")
        if len(wanted) == 1:
            self.connect(wanted[0])
        elif wanted:
            known = next((d for d in wanted if d.serial and d.serial == last), None)
            if known is not None:
                self.connect(known)
            else:
                self._set(
                    Phase.CHOOSE, f"{len(wanted)} oscilloscopes are connected.", "Choose the one to use."
                )
        elif usable:
            if self.phase is not Phase.FAILED:
                self._set(
                    Phase.RELEASED, f"The {usable[0].model} is not in use.", "Connect it to go on measuring."
                )
        elif diagnosis is not None:
            self.obstacle = diagnosis.state
            self._set(Phase.ABSENT, diagnosis.title, diagnosis.hint)
            if diagnosis.state is DeviceState.LIBUSB_MISSING:
                self._timer.stop()  # it will not appear by itself

    # -- connecting ----------------------------------------------------------------------

    def _begin_connecting(self) -> bool:
        if self._busy:
            self._state.message.emit("Please wait until the present connection is ready.", 5000)
            return False
        self._busy = True
        return True

    def connect(self, found: FoundDevice) -> None:
        """Use ``found`` from now on and start acquiring."""
        if not self._begin_connecting():
            return
        first = found.state is not DeviceState.READY
        self._set(
            Phase.CONNECTING,
            f"Connecting to the {found.model}…",
            "Its firmware is loaded, which takes about two seconds." if first else "",
        )

        def work() -> DeviceInfo:
            device = discovery.open_device(found)
            try:
                info = self._instrument.connect(device)
            except Exception:
                device.close()
                raise
            self._instrument.run()
            return info

        self._state.run_in_background(work, self._connected, partial(self._connect_failed, found), owner=self)

    def _connected(self, info: DeviceInfo) -> None:
        self._busy = False
        self._state.preferences.setValue(self.LAST_DEVICE, info.serial)
        self._set(Phase.IDLE)
        self._state.message.emit(f"Connected to the {info.model} {info.serial}".rstrip() + ".", 6000)

    def _connect_failed(self, found: FoundDevice, error: Exception) -> None:
        self._busy = False
        self._ignored.add(_identity(found))
        self._set(Phase.FAILED, str(error) or type(error).__name__, getattr(error, "hint", ""))

    def connect_demo(self, scenario: str, done: Callable[[], None] | None = None) -> None:
        """Use the demo device (if it is not in use yet) with the signals of ``scenario``."""
        if not self._begin_connecting():
            return
        self._set(Phase.CONNECTING, "Starting the demo device…")
        instrument = self._instrument

        def work() -> None:
            info = instrument.device_info
            if info is None or not info.is_demo:
                instrument.connect(discovery.open_device(FoundDevice("Demo device", is_demo=True)))
            instrument.load_scenario(scenario)

        def finished(_: None) -> None:
            self._busy = False
            self._set(Phase.IDLE)
            if done is not None:
                done()

        def failed(error: Exception) -> None:
            self._busy = False
            self._set(Phase.FAILED, "The demo device cannot be used.", str(error))

        self._state.run_in_background(work, finished, failed, owner=self)

    def disconnect(self) -> None:
        """Release the scope, or stop waiting for one that was unplugged."""
        info = self._instrument.device_info
        if info is not None and not info.is_demo:
            self._ignored |= {name for name in (info.serial, info.location) if name}
        after = self._after_disconnect
        self._state.run_in_background(self._instrument.disconnect, after, after, owner=self)

    def _after_disconnect(self, _: object) -> None:
        self._set(Phase.ABSENT, "No oscilloscope is connected.", "The last waveform stays on the screen.")
        if self._timer.isActive():
            self._poll()

    def _device_changed(self, info: DeviceInfo | None) -> None:
        if info is not None and self.phase is not Phase.CONNECTING:
            self._set(Phase.IDLE)
        self.changed.emit()


def _identity(found: FoundDevice) -> str:
    """The serial number, or the USB port of a scope that has not told it yet."""
    return found.serial or found.location


# --------------------------------------------------------------------------------------
# Parts of the window
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Choice:
    """A button of the banner."""

    text: str
    tooltip: str
    clicked: Callable[[], None]


class Banner(QWidget):
    """Message between toolbar and waveform that stays until the matter is settled."""

    _ICONS = {"info": "info", "busy": "wait", "warn": "warning", "error": "error"}
    _ROLES = {"info": "accent", "busy": "accent", "warn": "warn", "error": "error"}

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.kind = "info"
        self._choices: tuple[Choice, ...] = ()
        self._sign = QLabel()
        self.title = QLabel()
        self.title.setStyleSheet("font-weight: 600;")
        self.title.setWordWrap(True)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        column = QVBoxLayout()
        column.setSpacing(2)
        column.addWidget(self.title)
        column.addWidget(self.text)
        self._buttons = QHBoxLayout()
        self._buttons.setSpacing(8)
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 8, 12, 8)
        row.setSpacing(12)
        row.addWidget(self._sign)
        row.addLayout(column, 1)
        row.addLayout(self._buttons)
        theme.notifier.changed.connect(self._recolor)
        self.hide()

    def show_message(self, kind: str, title: str, text: str, choices: Iterable[Choice]) -> None:
        choices = tuple(choices)
        labels = [choice.text for choice in choices]
        if labels != [choice.text for choice in self._choices] or not self._buttons.count():
            self._set_buttons(choices)
        self.kind = kind
        self.title.setText(title)
        self.text.setText(text)
        self.text.setVisible(bool(text))
        self.setAccessibleName(f"{title} {text}")
        self._recolor()
        self.show()

    def _set_buttons(self, choices: tuple[Choice, ...]) -> None:
        self._choices = choices
        while self._buttons.count():
            widget = self._buttons.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        for index, choice in enumerate(choices):
            emphasis = "primary" if index == 0 else ""
            self._buttons.addWidget(
                action_button(choice.text, choice.tooltip, choice.clicked, emphasis=emphasis)
            )

    def buttons(self) -> dict[str, QPushButton]:
        found = (self._buttons.itemAt(i).widget() for i in range(self._buttons.count()))
        return {button.text(): button for button in found}

    def _color(self) -> str:
        return getattr(theme.current(), self._ROLES[self.kind])

    def _recolor(self, *_: object) -> None:
        self._sign.setPixmap(
            icons.pixmap(self._ICONS[self.kind], self._color(), 24, self.devicePixelRatioF())
        )
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        t = theme.current()
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor(t.panel))
            painter.fillRect(QRect(0, 0, 4, self.height()), QColor(self._color()))
            painter.fillRect(QRect(0, self.height() - 1, self.width(), 1), QColor(t.border))


class RunButton(QToolButton):
    """Says what a press does: a green "Run" with a triangle or a red "Stop" with a square."""

    def __init__(self) -> None:
        super().__init__()
        self._running = False
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.setIconSize(QSize(18, 18))
        theme.notifier.changed.connect(self._restyle)
        self._restyle()

    def set_running(self, running: bool) -> None:
        if running != self._running:
            self._running = running
            self._restyle()

    @property
    def running(self) -> bool:
        return self._running

    def _restyle(self, *_: object) -> None:
        t = theme.current()
        color = QColor(t.error if self._running else t.ok)
        text = theme.ink_on(color).name()
        self.setText("Stop" if self._running else "Run")
        self.setIcon(icons.pixmap("stop" if self._running else "run", text, 18, 3.0))
        self.setAccessibleName("Stop the acquisition" if self._running else "Start the acquisition")
        self.setToolTip(f"{self.accessibleName()}  (Space)")
        self.setStyleSheet(
            f"QToolButton {{ background: {color.name()}; border-color: {color.name()}; color: {text};"
            f" font-weight: 600; }} QToolButton:hover {{ background: {color.lighter(112).name()}; }}"
            f" QToolButton:focus {{ border: 1px solid {t.text}; }}"
        )

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        # Room for either word, so that the toolbar does not jump.
        widest = max(self.fontMetrics().horizontalAdvance(word) for word in ("Stop", "Run"))
        own = self.fontMetrics().horizontalAdvance(self.text())
        return QSize(hint.width() + widest - own + 10, hint.height())


class StateBadge(QWidget):
    """Lamp and word for the state of the acquisition."""

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self._state = state
        self._lamp = Lamp()
        self.word = QLabel()
        self.word.setStyleSheet("font-weight: 600;")
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 0, 6, 0)
        row.setSpacing(6)
        row.addWidget(self._lamp)
        row.addWidget(self.word)
        state.run_state.connect(self.refresh)
        theme.notifier.changed.connect(self.refresh)
        self.refresh()

    def refresh(self, *_: object) -> None:
        word, role, explanation = RUN_STATES[self._state.state]
        self._lamp.set_color(getattr(theme.current(), role))
        self.word.setText(word)
        self.setToolTip(explanation)
        self.setAccessibleName(f"State: {word}")
        longest = max(self.word.fontMetrics().horizontalAdvance(w) for w, _, _ in RUN_STATES.values())
        self.word.setMinimumWidth(round(longest * 1.12))


class MainToolBar(QToolBar):
    """Toolbar that drops the words beside the icons, group by group, before anything is hidden."""

    #: Groups that lose their words first to last.
    _ORDER = ("docks", "view", "acquire")

    def __init__(self, parent: QWidget) -> None:
        super().__init__("Toolbar", parent)
        self.setObjectName("toolbar")
        self.setMovable(False)
        self.setFloatable(False)
        self.setIconSize(QSize(18, 18))
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self._groups: dict[str, list[QToolButton]] = {name: [] for name in self._ORDER}

    def add(self, group: str, action: Any) -> QToolButton:
        """Add ``action``; members of ``group`` keep or lose their words together."""
        self.addAction(action)
        button = self.widgetForAction(action)
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        button.setAccessibleName(action.text().replace("&", "").rstrip("…"))
        if group:
            self._groups[group].append(button)
        return button

    def add_stretch(self) -> None:
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.addWidget(spacer)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.fit()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            side = max(18, round(self.fontMetrics().height() * 1.15))
            self.setIconSize(QSize(side, side))

    def fit(self) -> None:
        """Show as many words as the width allows."""
        for count in range(len(self._ORDER) + 1):
            for index, name in enumerate(self._ORDER):
                style = (
                    Qt.ToolButtonStyle.ToolButtonIconOnly
                    if index < count
                    else Qt.ToolButtonStyle.ToolButtonTextBesideIcon
                )
                for button in self._groups[name]:
                    if button.toolButtonStyle() != style:
                        button.setToolButtonStyle(style)
            self.layout().invalidate()
            if self.sizeHint().width() <= self.width():
                return


class StatusBar(QStatusBar):
    """Notes about the acquisition at the left, facts about signal path and speed at the right."""

    REFRESH_MS = 400
    HINT = "Space runs and stops, Enter takes a single record, F1 opens the manual"

    def __init__(self, state: AppState, parent: QWidget) -> None:
        super().__init__(parent)
        self._state = state
        self.channel = "CH1"
        self._skipped = 0.0
        self.setSizeGripEnabled(False)
        self.note = ElidedLabel()
        self.note.setContentsMargins(8, 0, 0, 0)
        self.addWidget(self.note, 1)
        self.resolution = self._fact("Input range and resolution of the active channel")
        self.speed = self._fact("Pictures and trigger events per second")
        self.lost = self._fact("Interruptions of the data stream since the start")
        self.lamp = Lamp()
        self.link = self._fact("", self.lamp)
        self.device = self._fact("The oscilloscope in use")
        self._timer = QTimer(self)
        self._timer.setInterval(self.REFRESH_MS)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        state.message.connect(self._show_message)
        # Turning a knob makes many changes in a row; one look at the end of them is enough.
        self._soon = QTimer(self)
        self._soon.setSingleShot(True)
        self._soon.setInterval(30)
        self._soon.timeout.connect(self.refresh)
        state.run_state.connect(self.refresh)
        state.device_changed.connect(self.refresh)
        state.watch("", self._soon.start, now=False)
        theme.notifier.changed.connect(self.refresh)
        self.refresh()

    def _fact(self, tooltip: str, lamp: QWidget | None = None) -> QLabel:
        label = QLabel()
        label.setToolTip(tooltip)
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(8, 0, 8, 0)
        row.setSpacing(6)
        if lamp is not None:
            row.addWidget(lamp)
        row.addWidget(label)
        self.addPermanentWidget(box)
        return label

    def _show_message(self, text: str, milliseconds: int) -> None:
        if text:
            self.showMessage(text, milliseconds)
        else:
            self.clearMessage()

    def refresh(self, *_: object) -> None:
        engine = self._state.instrument.engine
        plan, statistics = engine.plan, engine.statistics
        info = self._state.instrument.device_info
        self._show_notes(plan.notes)
        self._show_resolution(plan)
        running = self._state.instrument.running
        if running:
            triggers = format_compact(float(f"{statistics.triggers_per_second:.3g}"))
            self.speed.setText(f"{statistics.fps:.0f} frames/s   {triggers} triggers/s")
            # Room for the longest numbers: the texts beside it must not move all the time.
            room = self.fontMetrics().horizontalAdvance("60 frames/s   1.88 k triggers/s")
            self.speed.setMinimumWidth(room)
        else:
            self.speed.setText("0 frames/s")
        self._show_losses(statistics, plan.block > 0)
        self._show_link(statistics.link_quality, running, plan.block > 0)
        name = f"{info.model} {info.serial}".strip() if info is not None else "No oscilloscope"
        self.device.setText(name)

    def _show_notes(self, notes: tuple[str, ...]) -> None:
        self.note.setText(" ".join(notes) or self.HINT)
        self.note.setToolTip("\n".join(notes) or self.HINT)
        set_role(self.note, "warn" if notes else "dim")

    def _show_resolution(self, plan: Any) -> None:
        text, details = resolution(self._state, self.channel, plan)
        self.resolution.setText(text)
        self.resolution.setToolTip(details)

    def _show_losses(self, statistics: Any, blocks: bool) -> None:
        dropped = 0 if blocks else statistics.gaps  # blocks are separate by nature
        skipped = max(0.0, statistics.skipped_s - self._skipped)
        self._skipped = statistics.skipped_s
        # Skipping a little is normal at high rates; a third of the time is worth a word.
        busy = skipped > self.REFRESH_MS / 3000
        self.lost.setText(f"{dropped} dropped, PC busy" if busy else f"{dropped} dropped")
        self.lost.setToolTip(
            f"Interruptions of the data stream since the start: {dropped}.\n"
            f"Signal that was not searched for triggers because the computer was busy: "
            f"{format_compact(float(f'{statistics.skipped_s:.2g}'), 's')}."
        )

    def _show_link(self, quality: float, running: bool, blocks: bool) -> None:
        t = theme.current()
        if not running:
            color, text, details = t.dim, "Link idle", "No samples are being transferred."
        elif blocks:
            color, text = t.accent, "Link: bursts"
            details = "The scope is armed again for every block, so there is no continuous stream to judge."
        elif quality <= 0:
            color, text, details = t.dim, "Link…", "The link quality is being measured."
        else:
            share = min(quality, 1.0)
            # The lamp is never the only sign: the text gives the number.
            color = t.ok if share >= 0.985 else t.warn if share >= 0.9 else t.error
            text = f"Link {100 * share:.0f} %"
            details = f"{100 * share:.1f} % of the expected samples arrive."
            if share < 0.985:
                details += (
                    "\nConnect the scope directly to the computer, choose a lower sample rate,"
                    "\nor use one channel instead of two."
                )
        self.lamp.set_color(color)
        self.link.setText(text)
        self.link.setToolTip(details)


def resolution(state: AppState, key: str, plan: Any) -> tuple[str, str]:
    """What the converter resolves: short text and details for a tooltip (VRT-04)."""
    channel = state.settings.channel(key)
    code = plan.range_of(key)
    factor = abs(channel.scale) or 1.0
    step = state.instrument.engine.calibration.volts_per_count(key, code) * factor
    latest = state.latest
    trace = latest.frame.traces.get(key) if latest is not None else None
    bits = 8 + (trace.enob_gain if trace is not None else plan.bits_gained)
    span = format_compact(RANGES[code] * factor, channel.unit)
    text = f"{key} ±{span}, {format_si(step, channel.unit, 3)}/step, {bits:.3g} bit"
    details = (
        f"{key}: input amplifier ×{code}, range ±{span}, one step of the 8-bit converter is "
        f"{format_si(step, channel.unit, 3)}.\n"
    )
    if bits > 8.05:
        details += f"Averaging {plan.decimation} samples or several records gives {bits:.1f} effective bits."
    else:
        details += "High resolution or averaging (Acquisition) gives more bits."
    return text, details


# --------------------------------------------------------------------------------------
# The window
# --------------------------------------------------------------------------------------


class MainWindow(QMainWindow):
    """Everything on the screen.  It works on the given state; :meth:`start` begins with real life.

    ``safe_mode`` neither reads nor writes the saved settings and layout.
    """

    _picture_wanted = Signal(object)  # queue for the answer

    AUTOSAVE_MS = 5000
    _GEOMETRY = "window/geometry"
    _LAYOUT = "window/layout"
    _STARTING = "window/starting"  # set while a layout is being restored, see _restore_layout()

    def __init__(self, state: AppState, parent: QWidget | None = None, *, safe_mode: bool = False) -> None:
        super().__init__(parent)
        self.state = state
        self.safe_mode = safe_mode
        self.active_channel = "CH1"
        self._dialogs: dict[str, QWidget] = {}
        self._fault: Exception | None = None  # why the acquisition ended
        self._stopping = False
        self._closed = False
        self._was_maximized = False
        self._panels_sized = False  # the panels at the bottom have the height that suits this window
        self._remote: Any = None  # SCPI server, see dialogs.preferences
        self._last_persistence = "phosphor"
        self._last_cursors = "both"
        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)
        self.keys = KeyGuard(self)
        self.actions_ = ActionSet(self, state.preferences)
        self.files = FileCommands(state, self)
        self.undo = UndoHistory(state, self)
        self.connector = Connector(state, self)
        self._build_center()
        self._build_docks()
        self._build_toolbar()
        self._build_menus()
        self.status = StatusBar(state, self)
        self.setStatusBar(self.status)
        self._connect_actions()
        self._connect_state()
        self.default_layout()
        self.resize(self._default_size())
        self.set_active_channel("CH1")
        self._update_banner()

    # -- construction --------------------------------------------------------------------

    def _build_center(self) -> None:
        center = QWidget()
        layout = QVBoxLayout(center)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.strip = InfoStrip(self.state)
        self.strip.channel_clicked.connect(self._channel_badge_clicked)
        self.strip.section_clicked.connect(self._show_controls)
        self.banner = Banner()
        self.scope_area = self._make_scope_area()
        layout.addWidget(self.strip)
        layout.addWidget(self.banner)
        layout.addWidget(self.scope_area, 1)
        center.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setCentralWidget(center)

    def _make_scope_area(self) -> QWidget:
        try:
            area = load_object(SCOPE_AREA)(self.state)
        except Exception as error:
            log.exception("the waveform display cannot be created")
            placeholder = Placeholder("The waveform", error)
            placeholder.retry.connect(self._replace_scope_area)
            return placeholder
        area.active_channel = self.active_channel
        area.active_channel_changed.connect(self.set_active_channel)
        area.auto_set_wanted.connect(self.autoset)
        return area

    def _replace_scope_area(self) -> None:
        old, self.scope_area = self.scope_area, self._make_scope_area()
        self.centralWidget().layout().replaceWidget(old, self.scope_area)
        old.hide()
        old.deleteLater()

    def _build_docks(self) -> None:
        self.setDockOptions(
            QMainWindow.DockOption.AnimatedDocks
            | QMainWindow.DockOption.AllowTabbedDocks
            | QMainWindow.DockOption.AllowNestedDocks
        )
        self.setTabPosition(Qt.DockWidgetArea.AllDockWidgetAreas, QTabWidget.TabPosition.North)
        # The controls keep the full height; the panels share the space below the waveform.
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
        self.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea)
        self.controls = ControlPanel(self.state)
        self.controls.force_requested.connect(self.force_trigger)
        self.controls.half_requested.connect(self.level_to_half)
        self.controls.channel_used.connect(self.set_active_channel)
        self.controls.width_needed.connect(self._widen_controls, Qt.ConnectionType.QueuedConnection)
        self.controls_dock = QDockWidget("Controls", self)
        self.controls_dock.setObjectName("controls")
        self.controls_dock.setTitleBarWidget(DockTitle(self.controls_dock, "Controls"))
        self.controls_dock.setWidget(self.controls)
        self.docks: dict[str, PanelDock] = {}
        for spec in SPECS:
            dock = PanelDock(spec, self.state, self, self.keys.filter)
            dock.visibilityChanged.connect(self._sync_dock_actions)
            self.docks[spec.key] = dock

    def _build_toolbar(self) -> None:
        bar = MainToolBar(self)
        actions = self.actions_
        self.run_button = RunButton()
        self.run_button.clicked.connect(self.toggle_run)
        bar.addWidget(self.run_button)
        for key in ("single", "force", "autoset"):
            bar.add("acquire", actions[key])
        bar.addSeparator()
        for key in ("open", "save", "screenshot"):
            bar.add("", actions[key]).setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        bar.addSeparator()
        for key in ("cursors", "zoom", f"{DOCK_PREFIX}xy", "persistence"):
            bar.add("view", actions[key])
        bar.addSeparator()
        for spec in SPECS:
            if spec.toolbar and spec.key != "xy":  # that one is among the views
                bar.add("docks", actions[DOCK_PREFIX + spec.key])
        bar.add_stretch()
        self.badge = StateBadge(self.state)
        bar.addWidget(self.badge)
        self.device_button = QToolButton()
        self.device_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.device_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.device_button.setIcon(icons.icon("device"))
        self.device_button.setIconSize(QSize(18, 18))
        self.device_button.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        self.device_button.setToolTip("Choose, connect or release the oscilloscope")
        self.device_menu = QMenu(self.device_button)
        self.device_menu.aboutToShow.connect(self._open_device_menu)
        self.device_button.setMenu(self.device_menu)
        bar.addWidget(self.device_button)
        for button in (self.run_button, self.device_button):
            bar.iconSizeChanged.connect(button.setIconSize)
        self.addToolBar(bar)
        self.toolbar = bar

    # -- menus ---------------------------------------------------------------------------

    def _build_menus(self) -> None:
        bar, a = self.menuBar(), self.actions_
        self.menus: dict[str, QMenu] = {}
        for name in ("&File", "&View", "&Acquire", "T&rigger", "&Measure", "A&nalyse", "&Tools", "&Help"):
            menu = bar.addMenu(name)
            menu.setToolTipsVisible(True)
            self.menus[name.replace("&", "").lower()] = menu
        m = self.menus
        _fill(m["file"], a, "open", "import")
        self.recent_menu = m["file"].addMenu("Open &recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        _fill(m["file"], a, "save", None, "export", "report", None, "screenshot", "copy_screen",
              "screenshot_folder", None, "quit")  # fmt: skip
        _fill(m["view"], a, "cursors", "zoom", f"{DOCK_PREFIX}xy", "persistence", None)
        self._add_panel_menu(m["view"])
        self._add_choices(
            m["view"].addMenu("&Theme"), "display.theme", [(t.name, t.label) for t in theme.THEMES.values()]
        )
        _fill(m["view"], a, None, "full_screen", "reset_layout")
        self._build_acquire_menu(m["acquire"])
        self._build_trigger_menu(m["trigger"])
        self._build_measure_menu(m["measure"])
        self._add_docks(m["analyse"], "analyse")
        self._build_tools_menu(m["tools"])
        _fill(m["help"], a, "manual", "shortcuts", "safety", None)
        _fill(m["help"], a, "driver", "log_folder", None, "about")

    def _build_acquire_menu(self, menu: QMenu) -> None:
        a = self.actions_
        _fill(menu, a, "run", "single", "autoset", None)
        self._add_choices(menu.addMenu("&Mode"), "acquisition.mode", MODE_NAMES.items())
        _fill(menu, a, "ch1", "ch2", None)
        scales = menu.addMenu("Sc&ales")
        _fill(scales, a, "time_faster", "time_slower", "time_faster_fine", "time_slower_fine", None)
        _fill(scales, a, "volts_up", "volts_down", "volts_up_fine", "volts_down_fine")
        _fill(menu, a, None, "clear", "defaults")

    def _build_trigger_menu(self, menu: QMenu) -> None:
        _fill(menu, self.actions_, "force", "half", "center", None)
        modes = {TriggerMode.FREE: "Free run"}
        self._add_choices(
            menu.addMenu("&Mode"),
            "trigger.mode",
            [(mode, modes.get(mode, mode.value.capitalize())) for mode in TriggerMode],
        )
        types = self.controls.trigger.type
        self._add_choices(
            menu.addMenu("&Type"),
            "trigger.type",
            [(TriggerType(types.itemData(i)), types.itemText(i)) for i in range(types.count())],
        )
        self._add_choices(
            menu.addMenu("&Coupling"), "trigger.coupling", [(c, c.value) for c in TriggerCoupling]
        )

    def _build_measure_menu(self, menu: QMenu) -> None:
        self._add_docks(menu, "measure")
        menu.addSeparator()
        add = menu.addMenu("&Add measurement")
        add.setToolTipsVisible(True)
        for group in GROUPS:
            submenu = add.addMenu(group)
            submenu.setToolTipsVisible(True)
            for definition in REGISTRY.values():
                if definition.group == group:
                    action = submenu.addAction(definition.label)
                    action.setToolTip(definition.description)
                    action.triggered.connect(lambda _=False, kind=definition.kind: self.add_measurement(kind))
        remove = menu.addAction("&Remove all measurements")
        remove.setToolTip("Empty the list of automatic measurements")
        remove.triggered.connect(lambda: self.state.set("measurements", []))

    def _build_tools_menu(self, menu: QMenu) -> None:
        a = self.actions_
        _fill(menu, a, "undo", "redo", None)
        self.preset_menu = menu.addMenu("&Presets")
        self.preset_menu.setToolTipsVisible(True)
        self.preset_menu.aboutToShow.connect(self._fill_preset_menu)
        self.scenario_menu = menu.addMenu("Demo si&gnals")
        self.scenario_menu.setToolTipsVisible(True)
        self._fill_scenario_menu()
        menu.addSeparator()
        self._add_docks(menu, "tools")
        _fill(
            menu, a, None, "connect", "disconnect", "demo", None, "probe", "calibration", None, "preferences"
        )

    def _add_docks(self, menu: QMenu, group: str) -> None:
        for spec in SPECS:
            if spec.group == group:
                menu.addAction(self.actions_[DOCK_PREFIX + spec.key])

    def _add_panel_menu(self, menu: QMenu) -> None:
        panels = menu.addMenu("&Panels")
        controls = self.controls_dock.toggleViewAction()
        controls.setToolTip("Knobs and settings of the scope")
        panels.addAction(controls)
        panels.addSeparator()
        for spec in SPECS:
            panels.addAction(self.actions_[DOCK_PREFIX + spec.key])

    def _add_choices(self, menu: QMenu, path: str, choices: Iterable[tuple[Any, str]]) -> None:
        """Menu with exclusive entries that follows and changes a setting."""
        group = QActionGroup(menu)
        entries = {}
        for value, text in choices:
            action = menu.addAction(text)
            action.setCheckable(True)
            group.addAction(action)
            action.triggered.connect(lambda _=False, value=value: self.state.set(path, value))
            entries[value] = action

        def refresh() -> None:
            action = entries.get(self.state.get(path))
            if action is not None:
                action.setChecked(True)

        self.state.watch(path, refresh)

    def _fill_recent_menu(self) -> None:
        self.recent_menu.clear()
        recent = self.files.recent()
        for path in recent:
            action = self.recent_menu.addAction(path.name.replace("&", "&&"))
            action.setToolTip(str(path))
            action.triggered.connect(lambda _=False, path=path: self.files.open_path(path))
        self.recent_menu.setToolTipsVisible(True)
        if recent:
            self.recent_menu.addSeparator()
            self.recent_menu.addAction("Clear this list").triggered.connect(lambda: self.files.forget())
        else:
            self.recent_menu.addAction("No files yet").setEnabled(False)

    def _fill_preset_menu(self) -> None:
        self.preset_menu.clear()
        try:
            presets = PresetStore().presets()
        except paths.FileError as error:
            self.preset_menu.addAction(str(error)).setEnabled(False)
            presets = []
        groups: dict[str, QMenu] = {}
        for preset in presets:
            if preset.group not in groups:
                groups[preset.group] = self.preset_menu.addMenu(preset.group)
                groups[preset.group].setToolTipsVisible(True)
            action = groups[preset.group].addAction(preset.name.replace("&", "&&"))
            action.setToolTip(preset.description)
            action.triggered.connect(lambda _=False, preset=preset: self.apply_preset(preset))
        _fill(self.preset_menu, self.actions_, None, "save_preset", "presets")

    def _fill_scenario_menu(self) -> None:
        from scopestudio.device.demo import SCENARIOS

        groups: dict[str, QMenu] = {}
        for name, scenario in SCENARIOS.items():
            if scenario.group not in groups:
                groups[scenario.group] = self.scenario_menu.addMenu(scenario.group)
                groups[scenario.group].setToolTipsVisible(True)
            action = groups[scenario.group].addAction(name)
            action.setToolTip(scenario.description)
            action.triggered.connect(lambda _=False, name=name: self.load_scenario(name))

    def _open_device_menu(self) -> None:
        """Show what is known and look again; the menu is corrected when the answer comes."""
        self._fill_device_menu()
        self.connector.refresh_list()

    def _refresh_device_menu(self) -> None:
        if self.device_menu.isVisible():
            self._fill_device_menu()

    def _fill_device_menu(self) -> None:
        menu, info = self.device_menu, self.state.instrument.device_info
        menu.clear()
        for found in self.connector.devices:
            action = menu.addAction(found.label)
            action.setCheckable(True)
            current = info is not None and bool(found.serial) and found.serial == info.serial
            action.setChecked(current)
            action.setEnabled(found.state.usable and not current)
            action.setToolTip(found.message or f"Use the {found.model}")
            action.triggered.connect(lambda _=False, found=found: self.connector.connect(found))
        if not self.connector.devices:
            menu.addAction("No oscilloscope found").setEnabled(False)
        menu.addSeparator()
        _fill(menu, self.actions_, "demo", "connect", "disconnect", None, "calibration", "driver")

    # -- connections ---------------------------------------------------------------------

    def _connect_actions(self) -> None:
        s, controls = self.state, self.controls
        handlers: dict[str, Callable[[], object]] = {
            "open": self.files.open,
            "import": self.files.import_waveform,
            "save": self.files.save_session,
            "export": partial(self.open_dialog, "export"),
            "report": partial(self.open_dialog, "report"),
            "screenshot": lambda: self.files.save_picture(self.picture(), self.strip.summary()),
            "copy_screen": lambda: self.files.copy_picture(self.picture()),
            "screenshot_folder": lambda: self._open_folder(partial(folder, self.state)),
            "quit": self.close,
            "cursors": self.toggle_cursors,
            "zoom": lambda: s.set("timebase.zoom_enabled", not s.settings.timebase.zoom_enabled),
            "persistence": self.toggle_persistence,
            "full_screen": self.toggle_full_screen,
            "reset_layout": self.reset_layout,
            "run": self.toggle_run,
            "single": self.single,
            "autoset": self.autoset,
            "defaults": self.load_defaults,
            "clear": self.clear_accumulated,
            "time_faster": partial(controls.horizontal.turn, -1, False),
            "time_slower": partial(controls.horizontal.turn, 1, False),
            "time_faster_fine": partial(controls.horizontal.turn, -1, True),
            "time_slower_fine": partial(controls.horizontal.turn, 1, True),
            "volts_up": partial(self.step_vertical, 1),
            "volts_down": partial(self.step_vertical, -1),
            "volts_up_fine": partial(self.step_vertical, 1, fine=True),
            "volts_down_fine": partial(self.step_vertical, -1, fine=True),
            "ch1": partial(self.toggle_channel, "CH1"),
            "ch2": partial(self.toggle_channel, "CH2"),
            "force": self.force_trigger,
            "half": self.level_to_half,
            "center": self.trigger_to_center,
            "undo": self.undo.undo,
            "redo": self.undo.redo,
            "save_preset": self.save_preset,
            "presets": partial(self.open_dialog, "presets"),
            "connect": partial(self.open_dialog, "device"),
            "disconnect": self.connector.disconnect,
            "demo": self.start_demo,
            "calibration": partial(self.open_dialog, "calibration"),
            "probe": partial(self.open_dialog, "probe"),
            "driver": partial(self.open_dialog, "driver"),
            "preferences": partial(self.open_dialog, "preferences"),
            "manual": partial(self.open_dialog, "help"),
            "shortcuts": self.edit_shortcuts,
            "safety": partial(self.open_dialog, "welcome"),
            "log_folder": lambda: self._open_folder(paths.log_dir),
            "about": partial(self.open_dialog, "about"),
        }
        for key in self.docks:
            handlers[DOCK_PREFIX + key] = partial(self.toggle_dock, key)
        self.actions_.connect(handlers)

    def _connect_state(self) -> None:
        s = self.state
        s.run_state.connect(self._run_state_changed)
        s.device_changed.connect(self._device_changed)
        s.error.connect(self._instrument_error)
        self.connector.changed.connect(self._update_banner)
        self.connector.listed.connect(self._refresh_device_menu)
        self._picture_wanted.connect(self._take_picture)
        self.undo.changed.connect(self._update_undo)
        self.files.opened.connect(self._file_opened)
        self.files.failed.connect(lambda title, error: show_error(self, title, error))
        s.watch("display", self._display_changed)
        s.watch("cursors.mode", self._cursors_changed)
        s.watch("timebase.zoom_enabled", self._zoom_changed)
        for key in CHANNELS:
            s.watch(f"{key.lower()}.enabled", partial(self._channel_changed, key))
        s.settings_changed.connect(self._settings_changed)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(self.AUTOSAVE_MS)
        self._save_timer.timeout.connect(self._autosave)
        self._started_timer = QTimer(self)
        self._started_timer.setSingleShot(True)
        self._started_timer.timeout.connect(lambda: s.preferences.remove(self._STARTING))
        self._update_undo()
        self._run_state_changed(s.state)
        self._device_changed(s.instrument.device_info)

    # -- reactions -----------------------------------------------------------------------

    def _run_state_changed(self, state: RunState) -> None:
        running = self.state.instrument.running
        self.run_button.set_running(running)
        if running and self._fault is not None:
            self._fault = None
            self._update_banner()

    def _device_changed(self, info: DeviceInfo | None) -> None:
        name = "No scope" if info is None else "Demo" if info.is_demo else info.model
        self.device_button.setText(f"{name}  ▾")
        self.device_button.setAccessibleName(f"Oscilloscope: {name}")
        self.actions_["disconnect"].setEnabled(info is not None or self.state.instrument.reconnecting)
        for key in ("calibration", "probe"):
            self.actions_[key].setEnabled(info is not None)
        self.setWindowTitle(f"{APP_NAME} (demo)" if info is not None and info.is_demo else APP_NAME)
        self._fault = None
        self.toolbar.fit()
        self._update_banner()

    def _instrument_error(self, error: Exception) -> None:
        """Errors of the device stay in the banner, everything else is a passing message."""
        if isinstance(error, DeviceDisconnected):
            self._update_banner()
        elif isinstance(error, DeviceError):
            self._fault = error
            self._update_banner()
        else:
            hint = getattr(error, "hint", "")
            self.state.message.emit(f"{error} {hint}".strip(), 10_000)

    def _display_changed(self) -> None:
        display = self.state.settings.display
        if display.theme != theme.current().name and display.theme in theme.THEMES:
            theme.apply(QApplication.instance(), display.theme)
        if display.persistence != "off":
            self._last_persistence = display.persistence
        self.actions_["persistence"].setChecked(display.persistence != "off")
        # The XY mode of presets, demo signals and remote control is the XY panel.
        if display.xy_mode == self.docks["xy"].isHidden():
            if display.xy_mode:
                self.show_dock("xy")
            else:
                self.docks["xy"].close()

    def _cursors_changed(self) -> None:
        mode = self.state.settings.cursors.mode
        if mode != "off":
            self._last_cursors = mode
        self.actions_["cursors"].setChecked(mode != "off")

    def _zoom_changed(self) -> None:
        self.actions_["zoom"].setChecked(self.state.settings.timebase.zoom_enabled)

    def _channel_changed(self, key: str) -> None:
        self.actions_[key.lower()].setChecked(self.state.settings.channel(key).enabled)

    def _settings_changed(self, changed: set[str]) -> None:
        # Whoever turns a knob of a channel or drags its trace wants the arrow keys to go on with it.
        used = {path.split(".")[0].upper() for path in changed} & set(CHANNELS)
        if len(used) == 1 and len(changed) == 1:
            self.set_active_channel(used.pop())
        if not self.safe_mode and not self._closed:
            self._save_timer.start()

    def _update_undo(self) -> None:
        for key, text, word in (
            ("undo", self.undo.undo_text, "Undo"),
            ("redo", self.undo.redo_text, "Redo"),
        ):
            self.actions_[key].setEnabled(bool(text))
            self.actions_[key].setText(f"&{word} {text}".rstrip())

    # -- banner --------------------------------------------------------------------------

    def _update_banner(self) -> None:
        """Say what stands between the user and a running scope, with a button for every way out."""
        instrument, connector = self.state.instrument, self.connector
        demo = Choice("Demo mode", "Try the program with simulated signals", self.start_demo)
        driver = Choice(
            "Driver assistant", "Check and set up the USB driver", partial(self.open_dialog, "driver")
        )
        if instrument.reconnecting:
            stop = Choice("Stop waiting", "Do not wait for this scope any longer", connector.disconnect)
            self.banner.show_message(
                "warn",
                "The oscilloscope was disconnected.",
                "The last waveform stays on the screen. Plug the scope in again and the measurement goes on.",
                (stop, demo),
            )
        elif instrument.device is not None:
            self._show_fault()
        elif connector.phase in (Phase.SEARCHING, Phase.CONNECTING):
            self.banner.show_message("busy", connector.title, connector.hint, ())
        elif connector.phase is Phase.CHOOSE:
            choose = Choice("Choose scope", "List of the scopes", partial(self.open_dialog, "device"))
            self.banner.show_message("info", connector.title, connector.hint, (choose, demo))
        else:
            failed, no_driver = connector.phase is Phase.FAILED, connector.obstacle is DeviceState.NO_DRIVER
            absent = connector.phase is Phase.ABSENT
            again = "Try again" if failed else "Connect"
            connect = Choice(again, "Look for an oscilloscope and connect it", connector.search)
            # The first button is the one that helps.
            choices = (driver, connect, demo) if absent and no_driver else (connect, driver, demo)
            noticed = absent and connector.obstacle is not DeviceState.NOT_ATTACHED
            self.banner.show_message(
                "error" if failed else "warn" if noticed else "info",
                connector.title or "No oscilloscope is connected.",
                connector.hint
                or "Connect the scope to a USB port, or try the program with simulated signals.",
                (connect, demo) if connector.phase is Phase.RELEASED else choices,
            )

    def _show_fault(self) -> None:
        if self._fault is None:
            self.banner.hide()
            return
        self.banner.show_message(
            "error",
            str(self._fault) or type(self._fault).__name__,
            getattr(self._fault, "hint", ""),
            (
                Choice("Run again", "Start the acquisition once more", self.run),
                Choice("Device", "Details of the connection", partial(self.open_dialog, "device")),
            ),
        )

    # -- acquisition ---------------------------------------------------------------------

    def _guarded(self, call: Callable[[], object]) -> None:
        """Start something on the scope; without one, look for it instead."""
        if self.state.instrument.device is None:
            self.connector.search()
            return
        try:
            call()
        except DeviceError as error:
            self._instrument_error(error)

    def run(self) -> None:
        self._guarded(self.state.instrument.run)

    def stop(self) -> None:
        """Stopping waits for the USB transfer to end, so it happens in the background."""
        if not self._stopping:
            self._stopping = True
            self.state.run_in_background(self.state.instrument.stop, self._stopped, self._stopped, owner=self)

    def _stopped(self, _: object) -> None:
        self._stopping = False

    def toggle_run(self) -> None:
        if self.state.instrument.running:
            self.stop()
        else:
            self.run()

    def single(self) -> None:
        self._guarded(self.state.instrument.single)

    def force_trigger(self) -> None:
        self._guarded(self.state.instrument.force_trigger)

    def autoset(self) -> None:
        if self.state.instrument.device is None:
            self.connector.search()
            return
        action = self.actions_["autoset"]
        action.setEnabled(False)
        self.state.message.emit("Looking for signals…", 0)

        def finished(found: bool) -> None:
            action.setEnabled(True)
            text = "Auto set is done." if found else (
                "No signal found on CH1 or CH2. Check the probe and its ground clip."
            )  # fmt: skip
            self.state.message.emit(text, 4000 if found else 10_000)

        def failed(error: Exception) -> None:
            action.setEnabled(True)
            self.state.message.emit("", 0)
            self._instrument_error(error)

        self.state.run_in_background(self.state.instrument.autoset, finished, failed, owner=self)

    def clear_accumulated(self) -> None:
        """Forget averages, history, statistics and old traces on the screen."""
        instrument = self.state.instrument
        instrument.engine.clear()
        instrument.reset_statistics()
        if not isinstance(self.scope_area, Placeholder):
            self.scope_area.clear_persistence()
        self.state.message.emit("History, averages and statistics start again.", 4000)

    def toggle_channel(self, key: str) -> None:
        self.state.set(f"{key.lower()}.enabled", not self.state.settings.channel(key).enabled)

    def set_active_channel(self, key: str) -> None:
        """The trace that the arrow keys and new measurements refer to: an input, MATHn or REFn."""
        if key not in theme.current().traces:
            return
        self.active_channel = key
        if isinstance(self.scope_area, Placeholder):
            pass  # there is no display to tell
        elif self.scope_area.active_channel != key:
            self.scope_area.active_channel = key
        self.strip.set_active_channel(key)
        if key in CHANNELS:  # calculated and stored traces have no input range
            self.status.channel = key
            self.status.refresh()

    def step_vertical(self, steps: int, *, fine: bool = False) -> None:
        """Change the scale of the active trace; positive steps show more volts."""
        section = self.controls.channels.get(self.active_channel)
        if section is not None:
            section.turn(steps, fine)
        elif not isinstance(self.scope_area, Placeholder):
            self.scope_area.step_vertical(steps, fine=fine)

    def _channel_badge_clicked(self, key: str) -> None:
        """Select a channel; one that is off is switched on, like the button of a bench scope does."""
        if not self.state.settings.channel(key).enabled:
            self.state.set(f"{key.lower()}.enabled", True)
        self.set_active_channel(key)
        self._show_controls(key.lower())

    def _show_controls(self, section: str) -> None:
        if not self.controls_dock.isHidden():
            self.controls.reveal(section)

    # -- trigger -------------------------------------------------------------------------

    def level_to_half(self) -> None:
        if not isinstance(self.scope_area, Placeholder):
            self.scope_area.trigger_level_to_half()

    def trigger_to_center(self) -> None:
        if not isinstance(self.scope_area, Placeholder):
            self.scope_area.trigger_to_center()

    # -- display -------------------------------------------------------------------------

    def toggle_cursors(self) -> None:
        if self.state.settings.cursors.mode != "off":
            self.state.set("cursors.mode", "off")
            return
        self.state.set("cursors.mode", self._last_cursors)

    def toggle_persistence(self) -> None:
        off = self.state.settings.display.persistence == "off"
        self.state.set("display.persistence", self._last_persistence if off else "off")

    def toggle_full_screen(self) -> None:
        full = not self.isFullScreen()
        self.menuBar().setVisible(not full)
        self.statusBar().setVisible(not full)
        if full:
            self.showFullScreen()
            self.state.message.emit("", 0)
        elif self._was_maximized:
            self.showMaximized()
        else:
            self.showNormal()
        self.actions_["full_screen"].setChecked(full)

    def picture(self) -> QImage:
        """The waveform with the line of settings above it, as it is on the screen."""
        banner = self.banner.isVisible()
        self.banner.setHidden(True)
        self.centralWidget().layout().activate()
        image = self.centralWidget().grab().toImage()
        self.banner.setVisible(banner)
        return image

    # -- docks ---------------------------------------------------------------------------

    def default_layout(self) -> None:
        """Controls at the right, panels as tabs below the waveform, only the measurements open."""
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.controls_dock)
        self.controls_dock.setFloating(False)
        self.controls_dock.show()
        # XY plots want to be square, which the flat space below the waveform is not.
        plot = self.docks["xy"]
        plot.setFloating(False)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, plot)
        plot.setVisible(self.state.settings.display.xy_mode)
        first: QDockWidget | None = None
        for key, dock in self.docks.items():
            if dock is plot:
                continue
            dock.setFloating(False)
            self.addDockWidget(BOTTOM, dock)
            if first is None:
                first = dock
            else:
                self.tabifyDockWidget(first, dock)
            dock.setVisible(key == "measurements")
        first.raise_()
        self.resizeDocks([self.controls_dock], [self.controls.sizeHint().width()], Qt.Orientation.Horizontal)
        self.resizeDocks([first], [self._panel_height()], Qt.Orientation.Vertical)

    def _panel_height(self) -> int:
        return max(150, min(320, round(self.height() * 0.28)))

    def reset_layout(self) -> None:
        """Bring everything back, also a window that is somewhere outside of the screens."""
        for name in (self._GEOMETRY, self._LAYOUT):
            self.state.preferences.remove(name)
        self.default_layout()
        if not self.isMaximized() and not self.isFullScreen():
            self.resize(self._default_size())
            self._move_onto_screen()
        self.state.message.emit("The original layout is back.", 4000)

    def show_dock(self, key: str) -> QWidget:
        """Open a panel, bring it to the front and return it."""
        dock = self.docks[key]
        if dock.isHidden():
            dock.show()
            if self.dockWidgetArea(dock) == BOTTOM and not dock.isFloating() and not self._panels_sized:
                QTimer.singleShot(0, self, partial(self._size_panels, dock))
            if key == "xy" and not dock.isFloating():
                # A hidden dock cannot be given a size, and Qt makes it as narrow as possible.
                QTimer.singleShot(0, self, self._widen_plot)
        dock.raise_()
        self._sync_dock_actions()
        return dock.build()

    def _size_panels(self, dock: PanelDock) -> None:
        """Without a saved layout, Qt gives the panels at the bottom too little of a large window."""
        self._panels_sized = True
        if dock.height() < self._panel_height():
            self.resizeDocks([dock], [self._panel_height()], Qt.Orientation.Vertical)

    def _widen_controls(self, width: int) -> None:
        # A dock does not grow by itself when its content needs more space.
        if self.controls_dock.width() < width and not self.controls_dock.isFloating():
            self.resizeDocks([self.controls_dock], [width], Qt.Orientation.Horizontal)

    def _widen_plot(self) -> None:
        wanted = round(self.width() * 0.34)
        if self.docks["xy"].width() < wanted:
            self.resizeDocks([self.docks["xy"]], [wanted], Qt.Orientation.Horizontal)

    def toggle_dock(self, key: str) -> None:
        """Open a panel, raise it if another tab covers it, close it if it is in front."""
        dock = self.docks[key]
        if dock.isHidden() or dock.visibleRegion().isEmpty():
            self.show_dock(key)
        else:
            dock.close()
        self._sync_dock_actions()

    def _sync_dock_actions(self, *_: object) -> None:
        self._follow_xy_dock()
        for key, dock in self.docks.items():
            self.actions_[DOCK_PREFIX + key].setChecked(not dock.isHidden())
        # Qt makes these tab bars on demand and draws a bright line below them.
        for tabs in self.findChildren(QTabBar, options=Qt.FindChildOption.FindDirectChildrenOnly):
            tabs.setDrawBase(False)
            tabs.setElideMode(Qt.TextElideMode.ElideNone)

    def _follow_xy_dock(self) -> None:
        shown = not self.docks["xy"].isHidden()
        if self.isVisible() and shown != self.state.settings.display.xy_mode:
            self.state.set("display.xy_mode", shown)

    # -- dialogs -------------------------------------------------------------------------

    def open_dialog(self, name: str, **arguments: Any) -> QWidget | None:
        """Open a dialog of :data:`DIALOGS`, or raise it if it is open.  None if it cannot be shown."""
        target, preset = DIALOGS[name]
        arguments = {**preset, **arguments}
        known = self._dialogs.get(name)
        if known is not None:
            if not arguments:
                _raise(known)
                return known
            known.close()
            self._dialogs.pop(name, None)
        try:
            dialog = load_object(target)(self.state, self, **arguments)
        except Exception as error:
            log.exception("dialog %r cannot be created", name)
            show_error(self, "This window cannot be opened", error)
            return None
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._dialogs[name] = dialog
        dialog.destroyed.connect(partial(self._dialog_gone, name, id(dialog)))
        _raise(dialog)
        return dialog

    def _dialog_gone(self, name: str, identity: int, *_: object) -> None:
        if id(self._dialogs.get(name)) == identity:
            del self._dialogs[name]

    def edit_shortcuts(self) -> None:
        ShortcutDialog(self.actions_, self).show()

    def _open_folder(self, folder: Callable[[], Path]) -> None:
        try:
            opened = open_path(folder())
        except paths.FileError as error:
            show_error(self, "The folder cannot be opened", error)
            return
        if not opened:
            self.state.message.emit(f"The folder is {folder()}", 15_000)

    # -- settings as a whole -------------------------------------------------------------

    def _apply(self, make: Callable[[], ScopeSettings], text: str) -> None:
        """Replace all settings in the background: it can involve the device."""
        instrument = self.state.instrument

        def work() -> ScopeSettings:
            settings = make()
            instrument.apply_settings(settings)
            return settings

        def finished(settings: ScopeSettings) -> None:
            self.state.message.emit(text, 5000)
            self._reveal(settings)

        self.state.run_in_background(
            work, finished, lambda error: show_error(self, "Not possible", error), owner=self
        )

    def apply_preset(self, preset: Preset) -> None:
        self._apply(lambda: preset.apply(self.state.settings), f"Preset “{preset.name}” is active.")

    def load_defaults(self) -> None:
        self._apply(
            lambda: PresetStore().get("Default").apply(self.state.settings),
            "Factory settings are active. Ctrl+Z brings the old ones back.",
        )

    def save_preset(self) -> None:
        name, accepted = QInputDialog.getText(self, "Save settings as preset", "Name of the preset:")
        if not accepted or not name.strip():
            return
        store = PresetStore()
        taken = any(p.name.lower() == name.strip().lower() for p in store.user_presets())
        if taken:
            question = f"There is already a preset “{name.strip()}”. Replace it?"
            if (
                QMessageBox.question(self, "Save settings as preset", question)
                != QMessageBox.StandardButton.Yes
            ):
                return
        try:
            stored = store.save(name, self.state.settings, overwrite=taken)
        except paths.FileError as error:
            show_error(self, "The preset was not saved", error)
            return
        self.state.message.emit(f"Saved the preset “{stored.name}”, see Tools > Presets.", 6000)

    def load_scenario(self, name: str) -> None:
        """Switch to the demo device with the signals of a scenario."""
        info = self.state.instrument.device_info
        if info is not None and not info.is_demo:
            question = "The demo signals need the demo device. Release the oscilloscope and use it?"
            if QMessageBox.question(self, "Demo signals", question) != QMessageBox.StandardButton.Yes:
                return
        self.connector.connect_demo(name, partial(self._scenario_loaded, name))

    def _scenario_loaded(self, name: str) -> None:
        self.state.message.emit(f"Demo signal: {name}", 5000)
        self._reveal(self.state.settings)

    def start_demo(self) -> None:
        self.load_scenario(FIRST_SCENARIO)

    def _file_opened(self, loaded: Loaded) -> None:
        self._reveal(loaded.settings)

    def _reveal(self, settings: ScopeSettings) -> None:
        """Open the panels of the functions that ``settings`` switch on, the most special one in front."""
        front = None
        for key, wanted in (
            ("measurements", bool(settings.measurements)),
            ("spectrum", settings.spectrum.enabled),
            ("mask", settings.mask.enabled),
            ("decoder", any(decoder.enabled for decoder in settings.decoders)),
        ):
            if wanted:
                if self.docks[key].isHidden():
                    self.docks[key].show()
                front = key
        if front is not None:
            self.show_dock(front)

    def add_measurement(self, kind: str) -> None:
        """Measure ``kind`` on the active channel from now on."""
        source = self.active_channel
        second = next(c for c in CHANNELS if c != source) if REGISTRY[kind].two_channel else ""
        request = MeasurementRequest(kind, source, second)
        present = list(self.state.settings.measurements)
        if request not in present:
            self.state.set("measurements", [*present, request])
        self.show_dock("measurements")

    # -- start and end -------------------------------------------------------------------

    def start(self, *, demo: str | None = None, path: Path | None = None) -> None:
        """Begin after the window was shown: safety notice, then file, demo signals or a real scope.

        ``demo`` is the name of a scenario, or "" for the usual one.
        """
        self._start_services()
        if not self.safe_mode and self.state.preferences.value("welcome/show", True, bool):
            self.open_dialog("welcome")  # it remembers by itself that it was seen
        if path is not None:
            self.files.open_path(path)
        if demo is not None:
            self.connector.connect_demo(
                demo or FIRST_SCENARIO, partial(self._scenario_loaded, demo or FIRST_SCENARIO)
            )
        elif path is None and self.state.instrument.device is None:
            self.connector.start()

    def _start_services(self) -> None:
        """Text size and remote control as the preferences ask for them."""
        try:
            preferences = importlib.import_module("scopestudio.ui.dialogs.preferences")
            preferences.apply_font_size(QApplication.instance(), self.state.preferences)
            self._remote = preferences.remote_control(self.state)
            self._remote.screenshot = self.remote_picture
            self._remote.apply()
        except Exception as error:  # neither is worth a start that fails
            log.exception("the services of the preferences are not available")
            self.state.message.emit(f"Remote control is not available: {error}", 8000)

    def remote_picture(self) -> bytes:
        """PNG of the screen for a remote client.  Call it on any thread but the GUI thread."""
        order: queue.Queue[bytes] = queue.Queue()
        self._picture_wanted.emit(order)
        return order.get(timeout=5.0)

    def _take_picture(self, order: queue.Queue[bytes]) -> None:
        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.WriteOnly)
        self.picture().save(buffer, "PNG")
        order.put(bytes(buffer.data()))

    def restore(self) -> None:
        """Settings, layout and position of the last session.  Never raises."""
        if self.safe_mode:
            return
        try:
            saved = StateStore().load()
        except Exception as error:
            log.warning("the last state cannot be read: %s", error)
        else:
            if saved.source != "default":
                # Nothing is connected yet, so this does not wait for a device.
                self.state.instrument.apply_settings(saved.settings)
                self.undo.clear()
            if saved.source == "backup":
                self.state.message.emit("The settings file was damaged. A backup copy is in use.", 10_000)
        self._restore_layout()

    def _restore_layout(self) -> None:
        """Position and docks.  A layout that did not survive the last start is not tried again."""
        preferences = self.state.preferences
        if preferences.value(self._STARTING, False, bool):
            log.warning("the last start did not finish; the window layout is left out")
            for name in (self._GEOMETRY, self._LAYOUT, self._STARTING):
                preferences.remove(name)
            return
        geometry, layout = preferences.value(self._GEOMETRY), preferences.value(self._LAYOUT)
        preferences.setValue(self._STARTING, True)
        preferences.sync()
        if isinstance(geometry, QByteArray) and self.restoreGeometry(geometry):
            self._move_onto_screen()
        if isinstance(layout, QByteArray):
            self._panels_sized = self.restoreState(layout, LAYOUT_VERSION)
            if not self._panels_sized:
                log.warning("the saved window layout cannot be used")
                self.default_layout()
        self._sync_dock_actions()

    def _default_size(self) -> QSize:
        screen = QGuiApplication.primaryScreen().availableGeometry()
        return QSize(min(1440, screen.width()), min(900, screen.height()))

    def _move_onto_screen(self) -> None:
        """Make sure that the title bar can be reached with the mouse."""
        frame = self.frameGeometry()
        title = QRect(frame.left(), frame.top(), frame.width(), 40)
        for screen in QGuiApplication.screens():
            seen = screen.availableGeometry().intersected(title)
            if seen.width() >= min(200, title.width()) and seen.height() >= 20:
                return
        area = QGuiApplication.primaryScreen().availableGeometry()
        self.resize(self.size().boundedTo(area.size()))
        self.move(area.center() - self.rect().center())

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if QApplication.focusWidget() is None or not self.isAncestorOf(QApplication.focusWidget()):
            self.centralWidget().setFocus()  # nothing is chosen yet, all keys are shortcuts
        # The window is on the screen and still alive: the layout is good.
        self._started_timer.start(1500)

    def _autosave(self) -> None:
        settings, store = self.state.settings, StateStore
        self.state.run_in_background(
            lambda: store().save(settings),
            lambda _: None,
            lambda error: self.state.message.emit(f"The settings were not saved: {error}", 8000),
            owner=self,
        )

    def save(self) -> None:
        """Write settings and layout now.  Problems are logged: they must not keep the window open."""
        if self.safe_mode:
            return
        preferences = self.state.preferences
        try:
            StateStore().save(self.state.settings)
        except Exception as error:
            log.warning("the state was not saved: %s", error)
        if not self.isFullScreen():
            preferences.setValue(self._GEOMETRY, self.saveGeometry())
            preferences.setValue(self._LAYOUT, self.saveState(LAYOUT_VERSION))
        preferences.remove(self._STARTING)
        preferences.sync()

    def _may_close(self) -> bool:
        """Ask before a recording to disk is cut short."""
        if not any(getattr(dock.panel, "recording", False) for dock in self.docks.values()):
            return True
        question = "A recording is running. Finish the file and close the program?"
        return QMessageBox.question(self, APP_NAME, question) == QMessageBox.StandardButton.Yes

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._closed and not self._may_close():
            event.ignore()
            return
        if not self._closed:
            self._closed = True
            self._save_timer.stop()
            self._started_timer.stop()
            self.connector.stop()
            self.save()
            if self._remote is not None:
                self._remote.stop()
            for dialog in tuple(self._dialogs.values()):
                dialog.close()
        super().closeEvent(event)

    # -- events --------------------------------------------------------------------------

    def event(self, event: QEvent) -> bool:
        # Python sees events also while the constructor is still running.
        guard = getattr(self, "keys", None)
        if guard is not None and guard.filter(event):
            return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            self._escape()
            return
        # Whoever clicked into a field and confirmed the value wants to use the shortcuts again.  With the
        # Tab key somebody is on the way through the form and stays.
        field = QApplication.focusWidget()
        confirmed = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and takes_text(field)
        if confirmed and self.controls.isAncestorOf(field) and not self.keys.tabbed:
            self.centralWidget().setFocus()
        super().keyPressEvent(event)

    def _escape(self) -> None:
        """Leave a text field without taking its content, or else the full screen."""
        widget = QApplication.focusWidget()
        parent = widget.parent() if widget is not None else None
        field = widget if isinstance(widget, SiSpinBox) else parent if isinstance(parent, SiSpinBox) else None
        if field is not None:
            field.revert()
        if widget is not None and widget is not self:
            widget.clearFocus()
        if field is None and self.isFullScreen():
            self.toggle_full_screen()

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.WindowStateChange and not self.isFullScreen():
            self._was_maximized = self.isMaximized()
        super().changeEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        # A click on an empty area ends typing, so that the shortcuts work again.
        widget = QApplication.focusWidget()
        if widget is not None:
            widget.clearFocus()
        super().mousePressEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if _dropped_files(event):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        files = _dropped_files(event)
        if not files:
            return
        event.acceptProposedAction()
        self.files.open_path(files[0])
        if len(files) > 1:
            self.state.message.emit(f"Only {files[0].name} is opened, one file at a time.", 8000)


def _dropped_files(event: QDropEvent) -> list[Path]:
    urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
    local = [Path(url.toLocalFile()) for url in urls if url.isLocalFile()]
    return [path for path in local if path.is_file()]


def _fill(menu: QMenu, actions: ActionSet, *keys: str | None) -> None:
    """Append actions; None is a separator."""
    for key in keys:
        if key is None:
            menu.addSeparator()
        else:
            menu.addAction(actions[key])


def _raise(dialog: QWidget) -> None:
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
