# SPDX-License-Identifier: GPL-3.0-or-later
"""The commands of the main window: names, icons, shortcuts, file commands, and the rule that typing comes first.

Shortcuts are ordinary single keys such as Space, T or 1.  A key goes to the focused widget instead when that
widget needs it: always while text is typed, for arrows on knobs and tables, and for Space or Enter on a
button that was reached with the Tab key.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QObject, QSettings, Qt, Signal
from PySide6.QtGui import QAction, QGuiApplication, QImage, QKeyEvent, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QInputDialog,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from scopestudio.acquisition.history import frame_bytes
from scopestudio.core.types import (
    CHANNELS,
    H_DIVS,
    SECONDS_PER_DIV,
    V_DIVS,
    VOLTS_PER_DIV,
    Coupling,
    Frame,
    ScopeSettings,
    Trace,
)
from scopestudio.core.units import parse_si
from scopestudio.dsp.mask import Mask
from scopestudio.io import paths
from scopestudio.io.importers import ImportOptions, MissingSampleRate, file_filters, import_file
from scopestudio.io.presets import SUFFIX as PRESET_SUFFIX
from scopestudio.io.presets import PresetStore
from scopestudio.io.session import SUFFIX as SESSION_SUFFIX
from scopestudio.io.session import Session, load_session, pack_mask, save_session, unpack_mask
from scopestudio.ui import icons
from scopestudio.ui.borrow import looking_at_file
from scopestudio.ui.docks.registry import SPECS
from scopestudio.ui.files import SESSION_FOLDER, ask_open_path, ask_save_path, folder, timestamp
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import Knob

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ActionSpec:
    key: str
    text: str
    tooltip: str
    shortcuts: tuple[str, ...] = ()
    icon: str = ""
    checkable: bool = False
    toolbar: str = ""  # short text for the toolbar


ACTIONS: tuple[ActionSpec, ...] = (
    # File
    ActionSpec("open", "&Open…", "Open a session, a recording or a waveform file", ("Ctrl+O",), "open"),
    ActionSpec("import", "&Import waveform…", "Load a waveform: CSV, WAV, NumPy, MATLAB, sigrok,…", (), "import"),
    ActionSpec("save", "&Save session…", "Save settings, waveforms, references and history", ("Ctrl+S",), "save"),
    ActionSpec("export", "&Export…", "Write waveforms or measurements for other programs", ("Ctrl+E",), "export"),
    ActionSpec("report", "PDF &report…", "Make a report with picture, settings and measurements", ("Ctrl+P",), "report"),
    ActionSpec("screenshot", "S&creenshot", "Save a picture of the screen and copy it to the clipboard", ("F12",), "camera"),
    ActionSpec("copy_screen", "Copy picture", "Copy a picture of the screen to the clipboard", ("Ctrl+Shift+C",), "camera"),
    ActionSpec("screenshot_folder", "Open file folder", "Show the folder with screenshots, sessions and exports"),
    ActionSpec("quit", "E&xit", "Close the program", ("Ctrl+Q",)),
    # View
    ActionSpec("cursors", "&Cursors", "Cursors for time and level", ("C",), "cursors", True, "Cursors"),
    ActionSpec("zoom", "&Zoom window", "Magnify a part of the record in a second window", ("Z",), "zoom", True, "Zoom"),
    ActionSpec("persistence", "&Persistence", "Let old traces fade slowly", ("F9",), "persistence", True, "Persist"),
    ActionSpec("full_screen", "&Full screen", "Use the whole screen. Esc returns", ("F11",), "", True),
    ActionSpec("reset_layout", "&Reset layout", "Put all panels back to their original places"),
    # Acquire
    ActionSpec("run", "&Run / stop", "Start or stop the acquisition", ("Space",), "run"),
    ActionSpec("single", "&Single", "Wait for one trigger event, then stop", ("Return", "Enter"), "single", False, "Single"),
    ActionSpec("autoset", "&Auto set", "Find the signals and choose range, time base and trigger", ("Ctrl+A",), "autoset", False, "Auto set"),
    ActionSpec("defaults", "&Default set-up", "Factory settings; probes, names and colours stay as they are"),
    ActionSpec("clear", "&Clear history and averages", "Start averaging, envelope, persistence and statistics again"),
    ActionSpec("time_faster", "Time base &faster", "One step less time per division", ("Left",)),
    ActionSpec("time_slower", "Time base s&lower", "One step more time per division", ("Right",)),
    ActionSpec("time_faster_fine", "Time base faster, fine", "Two percent less time per division", ("Shift+Left",)),
    ActionSpec("time_slower_fine", "Time base slower, fine", "Two percent more time per division", ("Shift+Right",)),
    ActionSpec("volts_up", "More volts per division", "One step for the active channel", ("Up",)),
    ActionSpec("volts_down", "Fewer volts per division", "One step for the active channel", ("Down",)),
    ActionSpec("volts_up_fine", "More volts per division, fine", "Two percent for the active channel", ("Shift+Up",)),
    ActionSpec("volts_down_fine", "Fewer volts per division, fine", "Two percent for the active channel", ("Shift+Down",)),
    ActionSpec("ch1", "Channel &1", "Switch channel 1 on or off", ("1",), "", True),
    ActionSpec("ch2", "Channel &2", "Switch channel 2 on or off", ("2",), "", True),
    # Trigger
    ActionSpec("force", "&Force trigger", "Take a record now without a trigger event", ("T",), "force", False, "Force"),
    ActionSpec("half", "Level to &50 %", "Set the trigger level to the middle of the signal", ("Ctrl+T",)),
    ActionSpec("center", "Trigger point to &centre", "Show as much before as after the trigger", ("Ctrl+H",), "center"),
    # Tools
    ActionSpec("undo", "&Undo", "Take back the last change of the settings", ("Ctrl+Z",), "undo"),
    ActionSpec("redo", "&Redo", "Repeat the change that was taken back", ("Ctrl+Y", "Ctrl+Shift+Z"), "redo"),
    ActionSpec("save_preset", "Save settings as &preset…", "Give the present settings a name"),
    ActionSpec("presets", "&Manage presets…", "Rename, delete, import and export presets"),
    ActionSpec("connect", "&Connect or change scope…", "Choose an oscilloscope and see its details", (), "device"),
    ActionSpec("disconnect", "D&isconnect", "Release the oscilloscope for other programs"),
    ActionSpec("demo", "D&emo mode", "Try every function with simulated signals, without a scope", (), "generator"),
    ActionSpec("probe", "Pr&obe assistant…", "Adjust the trimmer of a ×10 probe with the test signal of the scope"),
    ActionSpec("calibration", "Ca&libration…", "Correct zero error and gain of the oscilloscope"),
    ActionSpec("driver", "USB d&river assistant…", "Set up the USB driver and find connection problems"),
    ActionSpec("preferences", "&Preferences…", "Appearance, folders, remote control", ("Ctrl+,",), "controls"),
    # Help
    ActionSpec("manual", "&Manual", "The manual of this program", ("F1",), "help"),
    ActionSpec("shortcuts", "&Keyboard shortcuts…", "See and change the keys of all commands"),
    ActionSpec("safety", "&Safety notice", "What must not be connected to this oscilloscope", (), "warning"),
    ActionSpec("log_folder", "Open &log folder", "Show the log files, e.g. for a bug report"),
    ActionSpec("about", "&About", "Version, licence and system information"),
)  # fmt: skip

DOCK_PREFIX = "dock."


def _dock_actions() -> tuple[ActionSpec, ...]:
    return tuple(
        ActionSpec(
            f"{DOCK_PREFIX}{spec.key}",
            spec.menu,
            spec.tooltip,
            (spec.shortcut,) if spec.shortcut else (),
            spec.icon,
            True,
            spec.toolbar,
        )
        for spec in SPECS
    )


class ActionSet(QObject):
    """All :class:`QAction` objects by key.  The user can give them other shortcuts."""

    _GROUP = "shortcuts"

    def __init__(self, owner: QWidget, preferences: QSettings) -> None:
        super().__init__(owner)
        self._preferences = preferences
        self.specs = {spec.key: spec for spec in (*ACTIONS, *_dock_actions())}
        self._actions = {key: self._create(spec, owner) for key, spec in self.specs.items()}
        # Actions that are only in a menu lose their shortcut when the menu bar is hidden.
        owner.addActions(list(self._actions.values()))

    def _create(self, spec: ActionSpec, owner: QWidget) -> QAction:
        action = QAction(spec.text, owner)
        action.setObjectName(f"action.{spec.key}")
        action.setCheckable(spec.checkable)
        if spec.toolbar:
            action.setIconText(spec.toolbar)
        if spec.icon:
            action.setIcon(icons.icon(spec.icon))
        # A column of icons for half of the entries makes menus harder to read, not easier.
        action.setIconVisibleInMenu(False)
        stored = self._preferences.value(f"{self._GROUP}/{spec.key}", None)
        self._apply(action, spec, str(stored).split("\t") if stored is not None else list(spec.shortcuts))
        return action

    @staticmethod
    def _apply(action: QAction, spec: ActionSpec, keys: list[str]) -> None:
        sequences = [QKeySequence(key) for key in keys if key]
        action.setShortcuts([sequence for sequence in sequences if not sequence.isEmpty()])
        shown = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
        action.setToolTip(f"{spec.tooltip}  ({shown})" if shown else spec.tooltip)

    def __getitem__(self, key: str) -> QAction:
        return self._actions[key]

    def __iter__(self):
        return iter(self._actions)

    def connect(self, handlers: dict[str, Callable[[], object]]) -> None:
        """Give every command its function.  Raises KeyError if one was forgotten or does not exist."""
        if handlers.keys() != self._actions.keys():
            raise KeyError(f"commands without function or name: {handlers.keys() ^ self._actions.keys()}")
        for key, handler in handlers.items():
            self._actions[key].triggered.connect(lambda _checked=False, handler=handler: handler())

    # -- shortcuts ---------------------------------------------------------------------

    def set_shortcut(self, key: str, sequence: str) -> None:
        """Use ``sequence`` ("" = none) for a command from now on and remember it."""
        spec = self.specs[key]
        name = f"{self._GROUP}/{key}"
        if QKeySequence(sequence) == QKeySequence(spec.shortcuts[0] if spec.shortcuts else ""):
            self._preferences.remove(name)
            self._apply(self._actions[key], spec, list(spec.shortcuts))
        else:
            self._preferences.setValue(name, sequence)
            self._apply(self._actions[key], spec, [sequence])

    def reset_shortcuts(self) -> None:
        self._preferences.remove(self._GROUP)
        for key, spec in self.specs.items():
            self._apply(self._actions[key], spec, list(spec.shortcuts))

    def user_of(self, sequence: str, except_key: str = "") -> str:
        """Key of the command that already has this shortcut, or ""."""
        wanted = QKeySequence(sequence)
        if wanted.isEmpty():
            return ""
        return next(
            (k for k, action in self._actions.items() if k != except_key and wanted in action.shortcuts()), ""
        )


# --------------------------------------------------------------------------------------
# Keys that belong to the focused widget
# --------------------------------------------------------------------------------------

_ARROWS = {
    Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_PageUp,
    Qt.Key.Key_PageDown, Qt.Key.Key_Home, Qt.Key.Key_End,
}  # fmt: skip
_CONFIRM = {Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter}
_COMMAND = (
    Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier
)


def takes_text(widget: QWidget | None) -> bool:
    """Whether the user types into ``widget``."""
    if isinstance(widget, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
        return not widget.isReadOnly()
    return isinstance(widget, QKeySequenceEdit) or (isinstance(widget, QComboBox) and widget.isEditable())


def widget_wants(widget: QWidget | None, key: int, command: bool, tabbed: bool) -> bool:
    """Whether a key press goes to the focused ``widget`` although it is a shortcut.

    ``command`` is True with Ctrl, Alt or Meta held down, ``tabbed`` if the widget got the focus with Tab.
    """
    if widget is None or command or Qt.Key.Key_F1 <= key <= Qt.Key.Key_F35 or key == Qt.Key.Key_Escape:
        return False
    if takes_text(widget):
        return True
    if key in _ARROWS:
        return tabbed or isinstance(widget, (Knob, QAbstractItemView, QAbstractSlider))
    return key in _CONFIRM and tabbed


class KeyGuard(QObject):
    """Decides for every key press between shortcut and focused widget.

    Qt asks with a ``ShortcutOverride`` event before it looks for a shortcut.  Widgets that do not answer
    pass it on to their window, which forwards it here.
    """

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._tab_pressed = False
        self._tabbed: QWidget | None = None
        QApplication.instance().focusChanged.connect(self._focus_changed)

    @property
    def tabbed(self) -> bool:
        """The focused widget was reached with the Tab key."""
        widget = QApplication.focusWidget()
        return widget is not None and widget is self._tabbed

    def _focus_changed(self, _old: QWidget | None, new: QWidget | None) -> None:
        self._tabbed = new if self._tab_pressed else None
        self._tab_pressed = False

    def filter(self, event: QEvent) -> bool:
        """Handle ``event`` of a window; True if there is nothing left to do."""
        if event.type() != QEvent.Type.ShortcutOverride or not isinstance(event, QKeyEvent):
            return False
        self._tab_pressed = event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab)
        widget = QApplication.focusWidget()
        if not widget_wants(widget, event.key(), bool(event.modifiers() & _COMMAND), self.tabbed):
            return False
        event.accept()
        return True


# --------------------------------------------------------------------------------------
# Editor for the shortcuts
# --------------------------------------------------------------------------------------


class ShortcutDialog(QDialog):
    """Table of all commands in which every shortcut can be changed."""

    changed = Signal()

    def __init__(self, actions: ActionSet, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._actions = actions
        self.setWindowTitle("Keyboard shortcuts")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 12)
        layout.setSpacing(12)
        intro = QLabel("Click a shortcut and press the new keys. Delete the entry to have no shortcut.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.table = QTableWidget(len(actions.specs), 2)
        self.table.setHorizontalHeaderLabels(["Command", "Shortcut"])
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.horizontalHeader().setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(1, self.fontMetrics().horizontalAdvance("Ctrl+Shift+Backspace") + 56)
        self.editors: dict[str, QKeySequenceEdit] = {}
        for row, spec in enumerate(actions.specs.values()):
            self._add_row(row, spec)
        self.table.resizeRowsToContents()
        layout.addWidget(self.table, 1)
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        self.notice.hide()
        layout.addWidget(self.notice)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        reset = buttons.addButton("Restore defaults", QDialogButtonBox.ButtonRole.ResetRole)
        reset.setToolTip("Give all commands their original shortcuts")
        reset.clicked.connect(self._reset)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._refresh()
        line = self.fontMetrics().height()
        self.resize(36 * line, 38 * line)

    def _add_row(self, row: int, spec: ActionSpec) -> None:
        name = QTableWidgetItem(spec.text.replace("&", "").rstrip("…"))
        name.setToolTip(spec.tooltip)
        self.table.setItem(row, 0, name)
        editor = QKeySequenceEdit()
        editor.setMaximumSequenceLength(1)
        editor.setClearButtonEnabled(True)
        editor.setToolTip(f"Shortcut for: {spec.tooltip}")
        editor.setAccessibleName(f"Shortcut for {name.text()}")
        editor.editingFinished.connect(lambda key=spec.key: self._edited(key))
        self.editors[spec.key] = editor
        self.table.setCellWidget(row, 1, editor)

    def _refresh(self) -> None:
        for key, editor in self.editors.items():
            editor.blockSignals(True)
            editor.setKeySequence(self._actions[key].shortcut())
            editor.blockSignals(False)

    def _edited(self, key: str) -> None:
        sequence = self.editors[key].keySequence().toString()
        if QKeySequence(sequence) == self._actions[key].shortcut():
            return
        other = self._actions.user_of(sequence, key)
        if other:
            name = self._actions.specs[other].text.replace("&", "").rstrip("…")
            self._note(f"{sequence} already belongs to “{name}”. Change that one first.")
        else:
            self._actions.set_shortcut(key, sequence)
            self._note("")
            self.changed.emit()
        self._refresh()

    def _note(self, text: str) -> None:
        self.notice.setText(text)
        self.notice.setVisible(bool(text))

    def _reset(self) -> None:
        self._actions.reset_shortcuts()
        self._note("All shortcuts have their original keys again.")
        self._refresh()
        self.changed.emit()


# --------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------


@dataclass
class Loaded:
    """What was read from a file, ready to be shown."""

    path: Path
    settings: ScopeSettings
    frame: Frame | None = None
    history: list[Frame] = field(default_factory=list)
    references: dict[str, Trace] = field(default_factory=dict)
    notices: list[str] = field(default_factory=list)
    mask: Mask | None = None
    session: bool = False  # the file says what was in the memory of the scope, not only a waveform


def _next_step(value: float, steps: tuple[float, ...]) -> float:
    return next((step for step in steps if step >= value * 0.999), steps[-1])


def fit_settings(settings: ScopeSettings, frame: Frame) -> ScopeSettings:
    """Scales that show the whole of a waveform from another program."""
    fitted = settings.copy()
    channels = {key: frame.traces[key] for key in CHANNELS if key in frame.traces}
    for index, key in enumerate(CHANNELS):
        channel = fitted.channel(key)
        channel.enabled = key in channels
        if not channel.enabled:
            continue
        trace = channels[key]
        finite = trace.y[np.isfinite(trace.y)]
        low, high = (float(finite.min()), float(finite.max())) if len(finite) else (-1.0, 1.0)
        channel.probe = channel.unit_per_volt = 1.0
        channel.unit_offset, channel.invert, channel.coupling = 0.0, False, Coupling.DC
        channel.unit, channel.label = trace.unit or "V", trace.label
        # Imported data is not limited to the range of the scope: a probe factor makes room.
        room = V_DIVS * (0.8 if len(channels) == 1 else 0.4)
        needed = max((high - low) / room, 1e-9)
        while needed / channel.probe > VOLTS_PER_DIV[-1]:
            channel.probe *= 10.0
        while needed / channel.probe < VOLTS_PER_DIV[0] and channel.probe > 1e-6:
            channel.probe /= 10.0
        channel.volts_per_div = _next_step(needed / channel.probe, VOLTS_PER_DIV)
        centre = 0.0 if len(channels) == 1 else (2.0, -2.0)[index]
        channel.position_div = round(centre - (high + low) / 2 / channel.units_per_div, 2)
    trace = next(iter(channels.values()), None) or next(iter(frame.traces.values()))
    if trace.dt > 0 and len(trace.y):
        fitted.timebase.seconds_per_div = _next_step(trace.duration / H_DIVS, SECONDS_PER_DIV)
        fitted.timebase.zoom_enabled = False
        span = fitted.timebase.seconds_per_div * H_DIVS
        fitted.trigger.position = min(1.0, max(0.0, -trace.t0 / span))
    return fitted


def keep_bench(loaded: ScopeSettings, present: ScopeSettings) -> ScopeSettings:
    """``loaded`` without what belongs to this computer: options of the scope and the colours."""
    settings = loaded.copy()
    settings.device = present.copy().device
    settings.display.theme = present.display.theme
    return settings


def read_file(path: Path, present: ScopeSettings, options: ImportOptions | None = None) -> Loaded:
    """Read a session or a waveform in any known format.  Blocks; raises FileError."""
    if path.suffix.lower() == SESSION_SUFFIX:
        session = load_session(path)
        settings, mask = keep_bench(session.settings, present), unpack_mask(session.extra)
        settings.mask.enabled = settings.mask.enabled and mask is not None
        return Loaded(
            path, settings, session.frame, session.history, session.references, session.warnings, mask, True
        )
    imported = import_file(path, options)
    settings = (
        keep_bench(imported.settings, present) if imported.settings else fit_settings(present, imported.frame)
    )
    return Loaded(path, settings, imported.frame, notices=imported.notices)


class FileCommands(QObject):
    """Open, import, save and take pictures.  All reading and writing happens in the background."""

    opened = Signal(object)  # Loaded
    failed = Signal(str, object)  # what was attempted, exception
    recent_changed = Signal()

    MAX_RECENT = 10
    HISTORY_BYTES = 64 * 1024**2  # past waveforms that go into a session file
    _RECENT = "files/recent"

    def __init__(self, state: AppState, window: QWidget) -> None:
        super().__init__(window)
        self._state = state
        self._window = window

    # -- folders and recent files --------------------------------------------------------

    def recent(self) -> list[Path]:
        stored = self._state.preferences.value(self._RECENT, [])
        names = [stored] if isinstance(stored, str) else stored if isinstance(stored, list) else []
        return [Path(str(name)) for name in names if name][: self.MAX_RECENT]

    def _remember(self, path: Path) -> None:
        """Put ``path`` at the top of the list."""
        path = path.absolute()
        entries = [path, *(p for p in self.recent() if p != path)][: self.MAX_RECENT]
        self._state.preferences.setValue(self._RECENT, [str(p) for p in entries])
        self.recent_changed.emit()

    def forget(self, path: Path | None = None) -> None:
        """Take one file, or all, off the list of recent files."""
        entries = [] if path is None else [str(p) for p in self.recent() if p != path]
        self._state.preferences.setValue(self._RECENT, entries)
        self.recent_changed.emit()

    # -- opening -------------------------------------------------------------------------

    def open(self) -> None:
        filters = f"Sessions (*{SESSION_SUFFIX});;{file_filters()}"
        path = ask_open_path(self._state, self._window, "Open", filters, SESSION_FOLDER)
        if path is not None:
            self.open_path(path)

    def import_waveform(self) -> None:
        path = ask_open_path(self._state, self._window, "Import waveform", file_filters())
        if path is not None:
            self.open_path(path)

    def open_path(self, path: Path, options: ImportOptions | None = None) -> None:
        """Show the content of ``path``; :attr:`opened` or :attr:`failed` tells the end."""
        if path.suffix.lower() == PRESET_SUFFIX:
            self._import_presets(path)
            return
        self._state.message.emit(f"Reading {path.name}…", 0)
        present = self._state.settings
        self._state.run_in_background(
            lambda: self._read_and_show(path, present, options),
            self._was_opened,
            lambda error: self._could_not_open(path, error),
            owner=self,
        )

    def _read_and_show(self, path: Path, present: ScopeSettings, options: ImportOptions | None) -> Loaded:
        loaded = read_file(path, present, options)
        instrument = self._state.instrument
        # A file without references, such as a CSV, leaves the present ones alone.
        references = loaded.references or dict(instrument.references)
        # A session without a waveform is nothing to look at, but settings to work with.
        only_settings = loaded.frame is None
        with contextlib.nullcontext() if only_settings else looking_at_file(self._state):
            if loaded.session:
                instrument.set_mask(loaded.mask)
            instrument.show_session(loaded.settings, loaded.frame, references, loaded.history)
        return loaded

    def _was_opened(self, loaded: Loaded) -> None:
        self._remember(loaded.path)
        self._state.message.emit(" ".join([f"Opened {loaded.path.name}.", *loaded.notices]), 10_000)
        self.opened.emit(loaded)

    def _could_not_open(self, path: Path, error: Exception) -> None:
        self._state.message.emit("", 0)
        if isinstance(error, MissingSampleRate):
            self._ask_sample_rate(path, error)
            return
        if not path.exists():
            self.forget(path)
        self.failed.emit(f"{path.name} was not opened", error)

    def _ask_sample_rate(self, path: Path, error: Exception) -> None:
        text, accepted = QInputDialog.getText(
            self._window, "Sample rate", f"{error}\nSample rate, e.g. 1 MS/s or 44.1k:", text="1 MS/s"
        )
        if not accepted:
            return
        try:
            rate = parse_si(text, "S/s")
        except ValueError:
            rate = 0.0
        if rate > 0:
            self.open_path(path, ImportOptions(sample_rate=rate))
        else:
            self.failed.emit(
                f"{path.name} was not opened",
                paths.FileError(
                    f"“{text}” is no sample rate.", "Enter samples per second, e.g. 1M or 48 kS/s."
                ),
            )

    def _import_presets(self, path: Path) -> None:
        self._state.run_in_background(
            lambda: PresetStore().import_file(path),
            lambda added: self._state.message.emit(
                f"Added {len(added)} preset{'s' if len(added) != 1 else ''}, see Tools > Presets.", 8000
            ),
            lambda error: self.failed.emit(f"{path.name} was not imported", error),
            owner=self,
        )

    # -- saving --------------------------------------------------------------------------

    def save_session(self) -> None:
        name, filters = f"Session {timestamp()}{SESSION_SUFFIX}", f"Sessions (*{SESSION_SUFFIX})"
        path = ask_save_path(self._state, self._window, "Save session", name, filters, SESSION_FOLDER)
        if path is not None:
            self.save_to(path)

    def save_to(self, path: Path) -> None:
        session = self._session()
        self._state.message.emit(f"Saving {path.name}…", 0)
        self._state.run_in_background(
            lambda: save_session(path, session),
            self._was_saved,
            lambda error: self.failed.emit(f"{path.name} was not saved", error),
            owner=self,
        )

    def _session(self) -> Session:
        instrument, latest = self._state.instrument, self._state.latest
        info = instrument.device_info
        history, size = [], 0
        for frame in reversed(instrument.engine.history.snapshot()):
            size += frame_bytes(frame)
            if size > self.HISTORY_BYTES:
                break
            history.append(frame)
        return Session(
            settings=instrument.settings.copy(),
            frame=latest.frame if latest is not None else None,
            history=history[::-1],
            references=dict(instrument.references),
            annotations=latest.annotations if latest is not None else [],
            device=f"{info.model} {info.serial}".strip() if info is not None else "",
            extra=pack_mask(instrument.mask),
        )

    def _was_saved(self, path: Path) -> None:
        self._remember(path)
        self._state.message.emit(f"Saved {path}", 8000)

    # -- pictures ------------------------------------------------------------------------

    def save_picture(self, image: QImage, description: str) -> None:
        """Copy ``image`` to the clipboard and write it as PNG into the folder for screenshots."""
        QGuiApplication.clipboard().setImage(image)
        image.setText("Description", description)

        directory = folder(self._state)

        def write() -> Path:
            target = paths.make_dir(directory / "Screenshots")
            path = paths.unique_path(target / f"Scope {timestamp()}.png")
            with paths.atomic_path(path) as temporary:
                if not image.save(str(temporary), "PNG"):
                    raise paths.FileError(f"{path.name} was not saved.", "Check the free space of the disk.")
            return path

        self._state.run_in_background(
            write,
            lambda path: self._state.message.emit(f"Copied to the clipboard and saved as {path}", 10_000),
            lambda error: self.failed.emit("The picture was not saved", error),
            owner=self,
        )

    def copy_picture(self, image: QImage) -> None:
        QGuiApplication.clipboard().setImage(image)
        self._state.message.emit("Picture copied to the clipboard.", 5000)
