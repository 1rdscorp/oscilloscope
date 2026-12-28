# SPDX-License-Identifier: GPL-3.0-or-later
"""Preferences of the program, and the two services that depend on them.

Settings of the instrument (theme, colours, device options) stay in ``ScopeSettings``.  What belongs to
the PC or to the user is stored in ``QSettings``:

=======================  =======  ==========================================================
``ui/font_percent``      int      size of all texts, 100 = normal
``welcome/show``         bool     show the welcome window at the next start
``folders/export``       str      folder that file dialogs offer
``remote/enabled``       bool     SCPI server
``remote/port``          int      its TCP port
``remote/network``       bool     accept connections from other computers
=======================  =======  ==========================================================

:func:`apply_font_size` and :func:`remote_control` make them effective; the main window calls both once
at the start, this dialog after every change.
"""

from __future__ import annotations

import logging
import socket
import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QSettings, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from scopestudio.core.units import format_compact
from scopestudio.device import protocol
from scopestudio.io import paths
from scopestudio.ui import theme
from scopestudio.ui.dialogs.export import (
    add_row,
    make_form,
    wide_label,
)
from scopestudio.ui.dialogs.help import Dialog, Notice, label, scrolled
from scopestudio.ui.files import EXPORT_FOLDER, folder, open_path
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ColorButton,
    ComboBox,
    CountField,
    Segmented,
    SiSpinBox,
    action_button,
)

log = logging.getLogger(__name__)

FONT_KEY = "ui/font_percent"
WELCOME_KEY = "welcome/show"
REMOTE_ENABLED_KEY = "remote/enabled"
REMOTE_PORT_KEY = "remote/port"
REMOTE_NETWORK_KEY = "remote/network"
DEFAULT_PORT = 5025  # registered for "scpi-raw"
FONT_PERCENTS = (90, 100, 110, 125, 150, 175)

_TRACES = (
    ("CH1", "ch1.color"),
    ("CH2", "ch2.color"),
    *((f"MATH{n}", f"math.{n - 1}.color") for n in range(1, 5)),
)


# --------------------------------------------------------------------------------------
# Font size
# --------------------------------------------------------------------------------------


class _FontScaler(QObject):
    """Sets the size of the application font, again after every change of the theme."""

    def __init__(self, app: QApplication, preferences: QSettings) -> None:
        super().__init__(app)
        self._app, self._preferences = app, preferences
        self._base = app.font().pointSizeF()
        theme.notifier.changed.connect(self.apply)

    def use(self, preferences: QSettings) -> None:
        self._preferences = preferences
        self.apply()

    def apply(self, *_: object) -> None:
        percent = max(50, min(300, int(self._preferences.value(FONT_KEY, 100, int))))
        font = self._app.font()
        font.setPointSizeF(self._base * percent / 100)
        if font != self._app.font():
            self._app.setFont(font)
            # Widgets with a style sheet keep their old font until it is set again, and headings are made to fit.
            self._app.setStyleSheet(theme.stylesheet(theme.current()))


_scaler: _FontScaler | None = None


def apply_font_size(app: QApplication, preferences: QSettings) -> None:
    """Use the font size from the preferences.  Call it after the first ``theme.apply``."""
    global _scaler
    if _scaler is None:
        _scaler = _FontScaler(app, preferences)
    _scaler.use(preferences)


# --------------------------------------------------------------------------------------
# SCPI server
# --------------------------------------------------------------------------------------


class RemoteControl(QObject):
    """The SCPI server as the preferences ask for it."""

    changed = Signal()

    def __init__(self, state: AppState) -> None:
        super().__init__(state)
        self._state = state
        self._server = None
        self._lock = threading.Lock()
        self._running_as: tuple[str, int] | None = None
        self.screenshot: Callable[[], bytes] | None = None
        self.error = ""

    @property
    def address(self) -> tuple[str, int] | None:
        """Host and port while the server runs."""
        server = self._server
        return server.address if server is not None else None

    @property
    def clients(self) -> tuple[str, ...]:
        server = self._server
        return server.clients if server is not None else ()

    def wanted(self) -> tuple[str, int] | None:
        """Host and port according to the preferences, None = off."""
        value = self._state.preferences.value
        if not value(REMOTE_ENABLED_KEY, False, bool):
            return None
        network = value(REMOTE_NETWORK_KEY, False, bool)
        return "0.0.0.0" if network else "127.0.0.1", int(value(REMOTE_PORT_KEY, DEFAULT_PORT, int))

    def apply(self) -> None:
        """Start, stop or move the server in the background; ``changed`` follows."""
        wanted = self.wanted()
        self._state.run_in_background(
            lambda: self._switch(wanted), lambda _: self.changed.emit(), self._failed
        )

    def _failed(self, error: Exception) -> None:
        log.warning("remote control: %s", error)
        self.error = f"The server could not be started: {error}."
        self.changed.emit()

    def _switch(self, wanted: tuple[str, int] | None) -> None:
        with self._lock:
            if wanted == self._running_as and not self.error:
                return
            self.stop()
            if wanted is None:
                return
            from scopestudio.automation.scpi import ScpiServer

            host, port = wanted
            server = ScpiServer(self._state.instrument, host, port, self.screenshot)
            try:
                server.start()
            except OSError as error:
                log.warning("the SCPI server cannot listen on port %d: %s", port, error)
                self.error = f"Port {port} is used by another program or not allowed. Choose another one."
                return
            self._server, self._running_as = server, wanted

    def stop(self) -> None:
        """Close the port and all connections at once, e.g. when the program ends."""
        server, self._server, self._running_as, self.error = self._server, None, None, ""
        if server is not None:
            server.stop()


def remote_control(state: AppState) -> RemoteControl:
    """The one :class:`RemoteControl` of the program."""
    existing = state.findChild(RemoteControl)
    return existing if existing is not None else RemoteControl(state)


def own_address() -> str:
    """Address of this PC in the local network, "" if it has none."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))  # documentation address; UDP connect sends nothing
            return probe.getsockname()[0]
    except OSError:
        return ""


# --------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------


class _Page(QWidget):
    """A page with a heading and a form."""

    title = ""

    def __init__(self, dialog: PreferencesDialog) -> None:
        super().__init__()
        self.dialog = dialog
        self.state = dialog.state
        self.form = make_form()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 0, 12, 12)
        layout.setSpacing(12)
        layout.addWidget(label(self.title, "heading"))
        layout.addLayout(self.form)
        self.build()
        layout.addStretch(1)

    def build(self) -> None:
        raise NotImplementedError

    def add(self, caption: str, widget: QWidget, tooltip: str) -> QWidget:
        widget.setToolTip(tooltip)
        add_row(self.form, caption, widget)
        return widget

    def add_text(self, text: str, role: str = "dim") -> QLabel:
        note = wide_label(role)
        note.setText(text)
        self.form.addRow("", note)
        return note

    def store(self, key: str, value: object) -> None:
        self.state.preferences.setValue(key, value)
        self.dialog.changed.emit(key)

    def stored_check(self, text: str, key: str, default: bool, tooltip: str) -> QCheckBox:
        box = QCheckBox(text)
        box.setChecked(self.state.preference(key, default))
        box.toggled.connect(lambda on: self.store(key, on))
        box.setToolTip(tooltip)
        return box


def _left(widget: QWidget) -> QWidget:
    """``widget`` at its natural width at the left of the row."""
    holder = QWidget()
    row = QHBoxLayout(holder)
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(widget)
    row.addStretch(1)
    return holder


class GeneralPage(_Page):
    title = "General"

    def build(self) -> None:
        self.welcome = self.stored_check(
            "Show the welcome window at the next start", WELCOME_KEY, True,
            "Safety notes, connecting the scope and the first measurement",
        )  # fmt: skip
        add_row(self.form, "Start", self.welcome)
        reset = action_button(
            "Restore the original preferences",
            "Text size, folders and remote control. Settings of the scope stay as they are",
            self.dialog.restore_defaults,
        )
        add_row(self.form, "Reset", _left(reset))
        self.add_text(
            "Changes in this window take effect at once. Your data stay on this PC: the program never sends "
            "anything to the internet."
        )


class DisplayPage(_Page):
    title = "Display"

    def build(self) -> None:
        self.theme = ComboBox([(t.name, t.label) for t in theme.THEMES.values()])
        self.add("Theme", self.theme, "Colours of the whole program")
        self.state.bind(self.theme, "display.theme")
        self.font_size = ComboBox([(p, f"{p} %") for p in FONT_PERCENTS])
        self.font_size.set_data(self.state.preference(FONT_KEY, 100))
        self.font_size.picked.connect(self._font_picked)
        self.add("Text size", self.font_size, "Size of all texts, in addition to the scaling of Windows")
        self.colors: dict[str, ColorButton] = {}
        self.reset_buttons: dict[str, QPushButton] = {}
        for key, path in _TRACES:
            add_row(self.form, key, self._color_row(key, path))
        self.add_text("The colours of the themes can be told apart with red-green colour blindness.")
        theme.notifier.changed.connect(self._refresh_colors)
        for path in ("ch1.color", "ch2.color", "math"):
            self.state.watch(path, self._refresh_colors, now=False)
        self._refresh_colors()

    def _color_row(self, key: str, path: str) -> QWidget:
        button = ColorButton()
        button.setToolTip(f"Choose a colour for {key}")
        button.setAccessibleName(f"Colour of {key}")
        button.picked.connect(lambda color: self.state.set(path, color))
        reset = action_button(
            "Colour of the theme",
            f"Use the colour that the theme has for {key}",
            lambda: self.state.set(path, ""),
        )
        self.colors[key], self.reset_buttons[key] = button, reset
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(button)
        row.addWidget(reset)
        row.addStretch(1)
        return holder

    def _refresh_colors(self, *_: object) -> None:
        for key, path in _TRACES:
            self.colors[key].set_color(theme.trace_color(self.state.settings, key).name())
            self.reset_buttons[key].setEnabled(bool(self.state.get(path)))

    def _font_picked(self, percent: int) -> None:
        self.store(FONT_KEY, percent)
        apply_font_size(QApplication.instance(), self.state.preferences)


class DevicePage(_Page):
    title = "Device"

    def build(self) -> None:
        bind = self.state.bind
        self.cal = SiSpinBox(
            "Hz", 32, 100e3, sequence=(32, 50, 100, 200, 500, 1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5)
        )
        self.add("Calibration output", self.cal, "Square wave at the test terminal, 32 Hz to 100 kHz")
        self.real = self.add_text("")
        bind(self.cal, "device.cal_frequency_hz")
        self.state.watch("device.cal_frequency_hz", self._show_real)
        self.mode = Segmented([("auto", "Automatic"), ("continuous", "Continuous"), ("burst", "Blocks")])
        self.add("Streaming", self.mode, "How samples come from the scope")
        for key, text in (
            ("auto", "Without gaps up to 24 MS/s, in blocks above"),
            ("continuous", "Never in blocks: no gaps, but at most 24 MS/s"),
            ("burst", "Always in blocks: helps if the USB port loses samples"),
        ):
            self.mode.button(key).setToolTip(text)
        bind(self.mode, "device.stream_mode")
        self.experimental = QCheckBox("Allow 48 MS/s (experimental)")
        self.experimental.setToolTip("CH1 alone, about 2000 samples per record")
        add_row(self.form, "", self.experimental)
        bind(self.experimental, "device.allow_experimental_rates")
        self.add_text(
            "At 48 MS/s the scope has memory for about 2000 samples only, and samples may be missing without "
            "a warning. Do not rely on times measured this way.",
            "warn",
        )
        self.ac = QCheckBox("This scope has the AC/DC modification")
        self.ac.setToolTip("Only for scopes that were changed with a soldering iron")
        add_row(self.form, "Input coupling", self.ac)
        bind(self.ac, "device.has_ac_mod")
        self.add_text(
            "An unmodified 6022BE has no AC coupling; the program then removes the DC part by calculation. "
            "Tick this only if capacitors and relays were added to your scope."
        )
        sizes = [(0, "Automatic")] + [(n * 1024, f"{n} KiB") for n in (16, 32, 64, 128, 256, 512, 1024)]
        self.transfer_size = ComboBox(sizes)
        self.add(
            "USB transfer size",
            self.transfer_size,
            "Larger transfers help slow PCs, smaller ones react faster",
        )
        bind(self.transfer_size, "device.transfer_size")
        self.transfer_count = CountField(0, 128, special="Automatic")
        self.add(
            "Queued transfers", self.transfer_count, "0 = automatic, up to 128. More bridge longer pauses"
        )
        bind(self.transfer_count, "device.transfer_count")

    def _show_real(self) -> None:
        wanted = self.state.settings.device.cal_frequency_hz
        real = protocol.encode_cal_frequency(wanted)[1]
        self.real.setText(f"The scope produces {format_compact(float(f'{real:.6g}'), 'Hz')}, 0 to 2 V.")


class FilesPage(_Page):
    title = "Files"

    def build(self) -> None:
        self.folder = QLineEdit(str(folder(self.state)))
        self.folder.setReadOnly(True)
        browse = action_button("Change…", "Choose another folder", self._browse)
        show = action_button("Open", "Show the folder", lambda: self._open(folder(self.state)))
        add_row(self.form, "Exports", self._row(self.folder, browse, show))
        self.folder.setAccessibleName("Folder for exports")
        self.folder.setToolTip("For exports, reports, screenshots and other files that you save")
        self.add_text("File windows start here. The program also remembers the last folder you used.")
        for caption, function, tooltip in (
            ("Presets", paths.preset_dir, "Your named set-ups"),
            ("Calibration", paths.calibration_dir, "Calibration of every scope and backups of its memory"),
            ("Program state", paths.config_dir, "Settings of the last session"),
            ("Log files", paths.log_dir, "For bug reports"),
        ):
            add_row(self.form, caption, self._folder_row(caption, function, tooltip))
        self.notice = Notice()
        self.form.addRow(self.notice)

    @staticmethod
    def _row(*widgets: QWidget) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        for index, widget in enumerate(widgets):
            row.addWidget(widget, 0 if index else 1)
        return holder

    def _folder_row(self, caption: str, function: Callable[[], Path], tooltip: str) -> QWidget:
        try:
            folder = function()
        except paths.FileError as error:
            return label(str(error), "error")
        edit = QLineEdit(str(folder))
        edit.setReadOnly(True)
        edit.setCursorPosition(0)
        edit.setAccessibleName(f"Folder: {caption}")
        edit.setToolTip(f"{tooltip}\n{folder}")
        show = action_button("Open", f"Show the folder: {caption}", lambda: self._open(folder))
        return self._row(edit, show)

    def _browse(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Folder for exports", self.folder.text())
        if chosen:
            self.set_folder(Path(chosen))

    def set_folder(self, folder: Path) -> None:
        self.folder.setText(str(folder))
        self.store(EXPORT_FOLDER, str(folder))

    def _open(self, folder: Path) -> None:
        if not open_path(folder):
            self.notice.show_message(
                "info", "The folder could not be opened. This is where it is:", str(folder)
            )


_EXAMPLE = """import socket
scope = socket.create_connection(("{host}", {port}), timeout=5)
scope.sendall(b"*IDN?\\n")
print(scope.recv(1000).decode())
"""


class AutomationPage(_Page):
    title = "Automation"

    def build(self) -> None:
        self.remote = remote_control(self.state)
        self.enabled = self.stored_check(
            "Let other programs control the scope (SCPI server)", REMOTE_ENABLED_KEY, False,
            "For Python, LabVIEW, MATLAB and other programs that speak SCPI over TCP",
        )  # fmt: skip
        add_row(self.form, "Server", self.enabled)
        self.port = CountField(1024, 65535)
        self.port.setValue(self.state.preference(REMOTE_PORT_KEY, DEFAULT_PORT))
        self.port.valueChanged.connect(lambda port: self.store(REMOTE_PORT_KEY, port))
        self.add("Port", self.port, f"TCP port, 1024 to 65535. Usual for instruments: {DEFAULT_PORT}")
        self.network = self.stored_check(
            "Allow connections from other computers", REMOTE_NETWORK_KEY, False,
            "Off: only programs on this PC can connect",
        )  # fmt: skip
        add_row(self.form, "", self.network)
        self.warning = self.add_text(
            "There is no password. Everybody in the same network can then change settings, read waveforms and "
            "switch the scope off. Use it only in a network you trust. Windows may ask for a firewall rule.",
            "warn",
        )
        self.notice = Notice()
        add_row(self.form, "State", self.notice, tall=True)
        self.example = label("", wrap=False)
        self.example.setFont(theme.mono_font())
        self.example.setTextFormat(Qt.TextFormat.PlainText)
        self.example.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.example.setAccessibleName("Example in Python")
        add_row(self.form, "Python example", self.example, tall=True)
        copy = action_button(
            "Copy the example",
            "Copy the Python lines to the clipboard",
            lambda: QGuiApplication.clipboard().setText(self.example.text()),
        )
        add_row(self.form, "", _left(copy))
        self.dialog.changed.connect(self._preference_changed)
        self.remote.changed.connect(self.refresh)
        self.refresh()

    def _preference_changed(self, key: str) -> None:
        if key.startswith("remote/"):
            self.remote.apply()
            self.refresh()

    def refresh(self) -> None:
        network = self.network.isChecked()
        self.form.setRowVisible(self.warning, network)
        address, host = self.remote.address, (own_address() if network else "") or "127.0.0.1"
        self.example.setText(_EXAMPLE.format(host=host, port=self.port.value()).strip())
        if self.remote.error:
            self.notice.show_message("error", "The server does not run.", self.remote.error)
        elif address is None:
            self.notice.show_message(
                "info", "The server is off." if not self.enabled.isChecked() else "Starting…"
            )
        else:
            clients = len(self.remote.clients)
            text = f"{clients} program{'s' if clients != 1 else ''} connected."
            self.notice.show_message("ok", f"The server listens on {host}, port {address[1]}.", text)


# --------------------------------------------------------------------------------------
# Dialog
# --------------------------------------------------------------------------------------


class PreferencesDialog(Dialog):
    """Pages with a list on the left.  Every change is stored and used at once.

    ``changed(key)`` is emitted for keys in ``QSettings``; settings of the instrument go through ``AppState``.
    """

    help_anchor = "preferences"
    changed = Signal(str)

    PAGES: dict[str, type[_Page]] = {
        "general": GeneralPage,
        "display": DisplayPage,
        "device": DevicePage,
        "files": FilesPage,
        "automation": AutomationPage,
    }

    def __init__(self, state: AppState, parent: QWidget | None = None, *, page: str = "general") -> None:
        self.pages: dict[str, _Page] = {}
        super().__init__(state, "Preferences", (760, 540), parent)
        self.list = QListWidget()
        self.list.setAccessibleName("Groups of preferences")
        self.list.setToolTip("Choose a group")
        self.list.setStyleSheet("QListView::item { padding: 4px 8px; }")
        self.stack = QStackedWidget()
        row = QHBoxLayout()
        row.setSpacing(0)
        row.addWidget(self.list)
        row.addWidget(self.stack, 1)
        self.body.addLayout(row, 1)
        self._build_pages()
        self.list.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.show_page(page)
        self.add_close_button()

    def _build_pages(self) -> None:
        for key, factory in self.PAGES.items():
            page = self.pages[key] = factory(self)
            self.list.addItem(factory.title)
            self.stack.addWidget(scrolled(page))
        self._fit_list()

    def _fit_list(self) -> None:
        widest = max(self.fontMetrics().horizontalAdvance(p.title) for p in self.PAGES.values())
        self.list.setFixedWidth(widest + 56)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange and self.pages:
            self._fit_list()

    def show_page(self, key: str) -> None:
        self.list.setCurrentRow(list(self.PAGES).index(key))

    def restore_defaults(self) -> None:
        """Forget the preferences of this dialog and show the original ones."""
        for key in (
            FONT_KEY,
            WELCOME_KEY,
            EXPORT_FOLDER,
            REMOTE_ENABLED_KEY,
            REMOTE_PORT_KEY,
            REMOTE_NETWORK_KEY,
        ):
            self.state.preferences.remove(key)
        apply_font_size(QApplication.instance(), self.state.preferences)
        remote_control(self.state).apply()
        current = self.list.currentRow()
        for page in self.pages.values():
            page.setParent(None)
            page.deleteLater()
        while self.stack.count():
            holder = self.stack.widget(0)
            self.stack.removeWidget(holder)
            holder.deleteLater()
        self.list.clear()
        self._build_pages()
        self.list.setCurrentRow(current)
