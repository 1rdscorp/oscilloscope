# SPDX-License-Identifier: GPL-3.0-or-later
"""Start of the graphical program: log file, error reports, Windows integration, application object.

The packaged program has no console: ``sys.stdout`` and ``sys.stderr`` are None there.  Everything worth
knowing goes to a log file, and an unexpected error is shown in a window that does not stop the program.
"""

from __future__ import annotations

import argparse
import faulthandler
import gc
import logging
import logging.handlers
import platform
import shutil
import sys
import threading
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from types import TracebackType
from typing import IO, Any

from PySide6.QtCore import QObject, QSettings, Qt, QTimer, Signal, qInstallMessageHandler, qVersion
from PySide6.QtGui import QGuiApplication, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from scopestudio import APP_ID, APP_NAME, __version__
from scopestudio.io import paths
from scopestudio.ui import icons, theme
from scopestudio.ui.files import open_path
from scopestudio.ui.widgets import action_button, set_role

log = logging.getLogger(__name__)

LOG_FILE = "scopestudio.log"
_LOG_FORMAT = "%(asctime)s %(levelname)-7s %(threadName)s %(name)s: %(message)s"


# --------------------------------------------------------------------------------------
# Log file
# --------------------------------------------------------------------------------------


def set_up_logging(level: str = "INFO") -> Path | None:
    """Log to a rotating file (and to the console if there is one).  Returns the file, None without one.

    A folder that cannot be written is no reason not to start.
    """
    root = logging.getLogger()
    root.setLevel(level.upper())
    formatter = logging.Formatter(_LOG_FORMAT)
    path: Path | None = None
    if not any(isinstance(h, logging.handlers.RotatingFileHandler) for h in root.handlers):
        try:
            path = paths.log_dir() / LOG_FILE
            handler: logging.Handler = logging.handlers.RotatingFileHandler(
                path, maxBytes=1_000_000, backupCount=3, encoding="utf-8", delay=True
            )
        except (OSError, paths.FileError):
            path, handler = None, logging.NullHandler()
        handler.setFormatter(formatter)
        root.addHandler(handler)
    if sys.stderr is not None and not any(type(h) is logging.StreamHandler for h in root.handlers):
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        console.setLevel(logging.WARNING)
        root.addHandler(console)
    qInstallMessageHandler(_log_qt_message)
    log.info("%s %s, Python %s, Qt %s, %s", APP_NAME, __version__, platform.python_version(), qVersion(),
             platform.platform())  # fmt: skip
    return path


def _log_qt_message(kind: Any, _context: Any, message: str) -> None:
    level = {"QtDebugMsg": logging.DEBUG, "QtInfoMsg": logging.INFO}.get(kind.name, logging.WARNING)
    logging.getLogger("qt").log(level, "%s", message)


_crash_log: IO[str] | None = None  # has to stay open for as long as the program runs


def watch_for_crashes() -> None:
    """Let Python write the stacks of all threads if a library brings the process down.

    What the last run left is kept as ``crash.last.log``.
    """
    global _crash_log
    try:
        path = paths.log_dir() / "crash.log"
        if path.exists() and path.stat().st_size:
            path.replace(path.with_name("crash.last.log"))
            log.warning("the program crashed the last time, see crash.last.log")
        _crash_log = open(path, "w", encoding="utf-8")
        faulthandler.enable(_crash_log)
    except (OSError, paths.FileError, RuntimeError) as error:
        log.info("no crash log: %s", error)


# --------------------------------------------------------------------------------------
# Unexpected errors
# --------------------------------------------------------------------------------------


class ErrorWindow(QDialog):
    """Explains an unexpected error and offers its details.  The program goes on behind it."""

    def __init__(self, summary: str, details: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME}: unexpected error")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setModal(False)
        self._details = details
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 12)
        layout.setSpacing(12)
        head = QHBoxLayout()
        head.setSpacing(12)
        sign = QLabel()
        sign.setPixmap(icons.pixmap("error", theme.current().error, 32, self.devicePixelRatioF()))
        text = QLabel(
            "Something went wrong that should not happen. The program keeps running, but save your work and "
            "restart it if it behaves strangely.\n\nTo help with a repair, copy the details into a bug report."
        )
        text.setWordWrap(True)
        head.addWidget(sign, 0, Qt.AlignmentFlag.AlignTop)
        head.addWidget(text, 1)
        layout.addLayout(head)
        self.summary = QLabel(summary)
        self.summary.setWordWrap(True)
        set_role(self.summary, "error")
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.summary)
        view = QPlainTextEdit(details)
        view.setReadOnly(True)
        view.setFont(theme.mono_font())
        view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        view.setAccessibleName("Technical details")
        layout.addWidget(view, 1)
        layout.addLayout(self._make_buttons())
        line = self.fontMetrics().height()
        self.resize(42 * line, 26 * line)

    def _make_buttons(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        for text, tooltip, clicked in (
            ("Copy details", "Copy everything that is needed for a bug report", self.copy_details),
            ("Open log folder", "Show the log files", open_log_folder),
        ):
            row.addWidget(action_button(text, tooltip, clicked))
        row.addStretch(1)
        self.close_button = action_button(
            "Continue", "Close this window and go on working  (Esc)", self.close, emphasis="primary"
        )
        self.close_button.setDefault(True)
        row.addWidget(self.close_button)
        return row

    def copy_details(self) -> None:
        QGuiApplication.clipboard().setText(self._details)


def open_log_folder() -> None:
    try:
        open_path(paths.log_dir())
    except paths.FileError as error:
        log.warning("%s", error)


class ErrorReporter(QObject):
    """Receives unexpected errors of all threads, logs them and shows one window at a time."""

    _arrived = Signal(str, str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.window: ErrorWindow | None = None
        self.count = 0
        self._previous: tuple[Any, Any] | None = None
        self._arrived.connect(self._show, Qt.ConnectionType.QueuedConnection)

    def install(self) -> None:
        self._previous = sys.excepthook, threading.excepthook
        sys.excepthook = self._python_hook
        threading.excepthook = self._thread_hook

    def remove(self) -> None:
        if self._previous is not None:
            sys.excepthook, threading.excepthook = self._previous
            self._previous = None

    def _python_hook(
        self, kind: type[BaseException], error: BaseException, trace: TracebackType | None
    ) -> None:
        if issubclass(kind, KeyboardInterrupt):
            QApplication.quit()
            return
        self.report(kind, error, trace, threading.current_thread().name)

    def _thread_hook(self, arguments: threading.ExceptHookArgs) -> None:
        if arguments.exc_type is not SystemExit:
            name = arguments.thread.name if arguments.thread is not None else "unknown thread"
            self.report(arguments.exc_type, arguments.exc_value, arguments.exc_traceback, name)

    def report(
        self,
        kind: type[BaseException],
        error: BaseException | None,
        trace: TracebackType | None,
        thread: str,
    ) -> None:
        """Log an error and show it as soon as the GUI thread has time.  Works on any thread."""
        log.critical("unexpected error in %s", thread, exc_info=(kind, error, trace))
        stack = "".join(traceback.format_exception(kind, error, trace))
        details = (
            f"{APP_NAME} {__version__}\nPython {platform.python_version()}, Qt {qVersion()}, "
            f"{platform.platform()}\nThread: {thread}\n\n{stack}"
        )
        self._arrived.emit(f"{kind.__name__}: {error}", details)

    def _show(self, summary: str, details: str) -> None:
        self.count += 1
        if self.window is not None:
            return  # an error in a paint event would open a new window sixty times per second
        self.window = ErrorWindow(summary, details, QApplication.activeWindow())
        self.window.finished.connect(self._closed)
        self.window.show()

    def _closed(self, _result: int) -> None:
        self.window = None


# --------------------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------------------

_mutex: Any = None  # the handle has to live as long as the process


def integrate_with_windows() -> None:
    """Own taskbar group, and a mutex by which the installer recognises the running program."""
    global _mutex
    if sys.platform != "win32":
        return
    import ctypes

    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        create = ctypes.windll.kernel32.CreateMutexW
        create.restype = ctypes.c_void_p
        create.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        _mutex = create(None, False, f"{APP_ID}-running")
    except (AttributeError, OSError) as error:
        log.warning("Windows integration is incomplete: %s", error)


class SleepBlocker:
    """Keeps the computer awake while samples are being recorded.  The display may still turn off."""

    _CONTINUOUS, _SYSTEM_REQUIRED = 0x80000000, 0x00000001

    def __init__(self, set_state: Callable[[int], object] | None = None) -> None:
        self.active = False
        self._set_state = set_state if set_state is not None else self._system_call()

    @staticmethod
    def _system_call() -> Callable[[int], object] | None:
        if sys.platform != "win32":
            return None
        import ctypes

        function = ctypes.windll.kernel32.SetThreadExecutionState
        function.argtypes = [ctypes.c_uint]
        function.restype = ctypes.c_uint
        return function

    def set_active(self, active: bool) -> None:
        """Always call this on the same thread: Windows keeps the request per thread."""
        if active == self.active or self._set_state is None:
            return
        self.active = active
        self._set_state(self._CONTINUOUS | (self._SYSTEM_REQUIRED if active else 0))


# --------------------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------------------


def preferences_file() -> Path:
    return paths.config_dir() / "preferences.ini"


def open_preferences() -> QSettings:
    """Preferences of the program in an INI file, so that a portable copy takes them along."""
    try:
        return QSettings(str(preferences_file()), QSettings.Format.IniFormat)
    except paths.FileError as error:
        log.warning("preferences cannot be stored: %s", error)
        return QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, APP_ID, APP_ID)


def forget_everything() -> None:
    """``--reset``: put settings, preferences and layout aside.  Presets and calibration stay."""
    folder = paths.config_dir()
    for name in ("state.json", "state.bak.json", preferences_file().name):
        path = folder / name
        if path.exists():
            shutil.move(path, path.with_name(f"{name}.old"))
            log.info("%s was reset; the old file is %s.old", name, name)


class Housekeeper(QObject):
    """Destroys objects that refer to each other and that nobody needs any more, on the GUI thread only.

    Python does this by itself, but on any thread that happens to create an object.  If a forgotten widget
    is among them, a worker thread destroys it: it holds a lock of Qt and waits for the interpreter, while
    the GUI thread has the interpreter and waits for that lock.  The program then stands still for good.
    """

    INTERVAL_MS = 100
    SETTLED_MS = 5000  # after the start
    LIMITS = 2000, 10, 10  # as in Python: new objects, then rounds of the younger generation

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        gc.disable()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.tidy_up)
        self._timer.start(self.INTERVAL_MS)
        QTimer.singleShot(self.SETTLED_MS, self, self._settle)

    def tidy_up(self) -> None:
        young, middle, old = (n > limit for n, limit in zip(gc.get_count(), self.LIMITS, strict=True))
        if young:
            gc.collect((2 if old else 1) if middle else 0)

    def _settle(self) -> None:
        """Do not search the program itself again every time: that would stop the display for 0.1 s."""
        gc.collect()
        gc.freeze()


def create_application(argv: Sequence[str]) -> QApplication:
    """The QApplication with name, icon, font scaling and the default theme."""
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough  # 125 % and 150 % are common on laptops
    )
    app = QApplication(list(argv))
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    app.setOrganizationName(APP_ID)
    app.setDesktopFileName(APP_ID.lower())
    app.setWindowIcon(QIcon(str(theme.RESOURCES / "icon.svg")))
    theme.apply(app, "dark")
    Housekeeper(app)
    return app


def _explain_failed_start(error: Exception) -> None:
    """Without a console nobody would learn why there is no window."""
    log.critical("the program cannot start", exc_info=error)
    details = "".join(traceback.format_exception(error))
    window = ErrorWindow(
        f"{APP_NAME} cannot start: {error}\n\nStart it with the option --safe-mode, which leaves out the saved "
        "settings, or with --reset, which puts them aside.",
        details,
    )
    window.exec()


def run(args: argparse.Namespace) -> int:
    """Show the main window and stay until it is closed.  Returns the exit code."""
    set_up_logging(args.log_level)
    watch_for_crashes()
    integrate_with_windows()
    if args.reset:
        try:
            forget_everything()
        except (OSError, paths.FileError) as error:
            log.warning("the reset is incomplete: %s", error)
    app = create_application(sys.argv[:1])
    reporter = ErrorReporter(app)
    reporter.install()

    # Not before the hooks are in place: these imports pull in most of the program.
    from scopestudio.core.types import RunState
    from scopestudio.instrument import Instrument
    from scopestudio.ui.main_window import MainWindow
    from scopestudio.ui.state import AppState

    instrument = Instrument()
    state = AppState(instrument, open_preferences())
    blocker = SleepBlocker()
    idle = (RunState.DISCONNECTED, RunState.STOPPED, RunState.ERROR)
    state.run_state.connect(lambda run_state: blocker.set_active(run_state not in idle))
    try:
        window = MainWindow(state, safe_mode=args.safe_mode)
        window.restore()
        if args.theme:
            state.set("display.theme", args.theme)
        window.show()
        window.start(demo=args.demo, path=args.file)
    except Exception as error:
        _explain_failed_start(error)
        return 1
    else:
        return app.exec()
    finally:
        blocker.set_active(False)
        state.close()
        instrument.close()
        reporter.remove()
        log.info("the program ends")
