# SPDX-License-Identifier: GPL-3.0-or-later
"""Bridge between the headless :class:`Instrument` and Qt.

Every panel gets the one :class:`AppState`.  It re-emits instrument events as Qt signals on the GUI
thread and binds widgets to settings paths in both directions::

    state.bind(combo, "trigger.source")
    state.bind(knob, "ch1.volts_per_div")
    state.watch("timebase", self.update_axis)      # called for any change below "timebase"

Widgets never store settings themselves.  They show what the instrument says and ask it to change.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from functools import partial
from typing import Any

import shiboken6
from PySide6.QtCore import QObject, QSettings, Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import QAbstractButton, QLineEdit, QSpinBox, QWidget

from scopestudio.core.types import RunState, ScopeSettings
from scopestudio.instrument import EVENTS, AnalysisResult, Instrument
from scopestudio.ui.widgets import ColorButton, ComboBox, KnobField, Segmented, SiSpinBox

log = logging.getLogger(__name__)

MIN_BREATHER_MS = 15  # between two deliveries of settings that other threads have changed


class AppState(QObject):
    result = Signal(object)  # AnalysisResult; at most one per event-loop pass, always the newest
    run_state = Signal(object)  # RunState
    settings_changed = Signal(object)  # set[str] of dotted paths, {"*"} = everything
    device_changed = Signal(object)  # DeviceInfo | None
    references_changed = Signal(str)
    mask_changed = Signal(object)  # MaskCounters
    mask_failed = Signal(object)  # Frame
    error = Signal(object)  # Exception
    message = Signal(str, int)  # status bar text, milliseconds

    # Everything that can happen on a worker thread goes through this signal.  Its receiver is a slot
    # of this object, so Qt runs it on the GUI thread; connecting plain functions would not.
    _incoming = Signal(str, object)

    def __init__(self, instrument: Instrument, preferences: QSettings, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.instrument = instrument
        self.preferences = preferences
        self.latest: AnalysisResult | None = None
        self.display_fps = 0.0
        self._pending: AnalysisResult | None = None
        self._watchers: list[tuple[str, Callable[[], None]]] = []
        self._last_shown = 0.0
        self._gui_thread = threading.get_ident()
        self._changes_lock = threading.Lock()
        self._changes: set[str] = set()  # paths changed by other threads that nobody has heard of yet
        self._changes_announced = False  # they will be delivered without another event
        self._breather = QTimer(self, singleShot=True, timerType=Qt.TimerType.PreciseTimer)
        self._breather.timeout.connect(self._deliver_changes)
        self._incoming.connect(self._dispatch)
        self.settings_changed.connect(self._notify_watchers)
        self._unsubscribe = [
            instrument.subscribe("result", self._result_arrived),
            *(
                instrument.subscribe(name, partial(self._incoming.emit, name))
                for name in EVENTS
                if name not in ("result", "settings")
            ),
            instrument.subscribe("settings", self._settings_arrived),
        ]

    # -- results -----------------------------------------------------------------------

    def _result_arrived(self, result: AnalysisResult) -> None:
        # Worker thread.  If the GUI is still busy with an older result, replace it.
        self._pending = result
        self._incoming.emit("result", None)

    def _settings_arrived(self, paths: set[str]) -> None:
        if threading.get_ident() == self._gui_thread:
            self.settings_changed.emit(paths)
            return
        # A script or a remote program can change settings much faster than the panels follow.  One event for
        # each would fill the event queue, and Stop would have to wait behind all of them.
        with self._changes_lock:
            self._changes |= paths
            if self._changes_announced:
                return
            self._changes_announced = True
        self._incoming.emit("changes", None)

    def _deliver_changes(self) -> None:
        """Tell the panels what other threads have changed, then leave the window time for its user."""
        begin = time.perf_counter()
        if self._flush_changes():
            self._breather.start(max(MIN_BREATHER_MS, round(1000 * (time.perf_counter() - begin))))
            return
        with self._changes_lock:
            self._changes_announced = bool(self._changes)
            again = self._changes_announced
        if again:  # one came in at this very moment
            self._breather.start(MIN_BREATHER_MS)

    def _flush_changes(self) -> bool:
        with self._changes_lock:
            paths, self._changes = self._changes, set()
        if paths:
            self.settings_changed.emit(paths)
        return bool(paths)

    @Slot(str, object)
    def _dispatch(self, event: str, payload: Any) -> None:
        if event == "changes":
            self._deliver_changes()
            return
        self._flush_changes()  # they came before this event
        if event == "result":
            self._deliver()
        elif event == "job":
            callback, outcome = payload
            callback(outcome)
        else:
            signals = {
                "state": self.run_state,
                "device": self.device_changed,
                "references": self.references_changed,
                "mask": self.mask_changed,
                "mask_fail": self.mask_failed,
                "error": self.error,
            }
            signals[event].emit(payload)

    def _deliver(self) -> None:
        result, self._pending = self._pending, None
        if result is None:
            return
        self.latest = result
        now = time.perf_counter()
        interval = now - self._last_shown
        self._last_shown = now
        if 0 < interval < 2:
            self.display_fps += 0.1 * (1 / interval - self.display_fps)
        self.result.emit(result)

    # -- settings ----------------------------------------------------------------------

    @property
    def settings(self) -> ScopeSettings:
        return self.instrument.settings

    @property
    def state(self) -> RunState:
        return self.instrument.state

    def get(self, path: str) -> Any:
        return self.instrument.get(path)

    def set(self, path: str, value: Any) -> None:
        self.set_many({path: value})

    def set_many(self, changes: dict[str, Any]) -> None:
        try:
            self.instrument.update_many(changes)
        except (KeyError, ValueError) as error:
            log.warning("setting rejected: %s", error)
            self.message.emit(str(error), 5000)
            self.settings_changed.emit(set(changes))  # let the widgets show the old value again

    def watch(self, prefix: str, callback: Callable[[], None], *, now: bool = True) -> None:
        """Call ``callback`` whenever a setting at or below ``prefix`` changes ("" = any)."""
        self._watchers.append((prefix, callback))
        if now:
            callback()

    def _notify_watchers(self, paths: set[str]) -> None:
        for prefix, callback in tuple(self._watchers):
            if not prefix or "*" in paths or any(_related(prefix, p) for p in paths):
                try:
                    callback()
                except RuntimeError:  # the widget behind it was deleted
                    self._watchers.remove((prefix, callback))

    def bind(self, widget: QWidget, path: str) -> QWidget:
        """Two-way binding of an input widget to a setting."""
        if isinstance(widget, (KnobField, SiSpinBox)):
            widget.valueChanged.connect(lambda value: self.set(path, value))
            self.watch(path, lambda: widget.setValue(float(self.get(path))))
        elif isinstance(widget, (ComboBox, Segmented)):
            widget.picked.connect(lambda data: self.set(path, data))
            self.watch(path, lambda: widget.set_data(self.get(path)))
        elif isinstance(widget, ColorButton):
            widget.picked.connect(lambda color: self.set(path, color))
        elif isinstance(widget, QAbstractButton):
            widget.clicked.connect(lambda: self.set(path, widget.isChecked()))
            self.watch(path, lambda: widget.setChecked(bool(self.get(path))))
        elif isinstance(widget, QSpinBox):
            widget.valueChanged.connect(lambda value: self.set(path, value))
            self.watch(path, lambda: _silently(widget, widget.setValue, int(self.get(path))))
        elif isinstance(widget, QLineEdit):
            widget.editingFinished.connect(lambda: self.set(path, widget.text()))
            self.watch(path, lambda: widget.hasFocus() or widget.setText(str(self.get(path))))
        else:
            raise TypeError(f"cannot bind {type(widget).__name__}")
        return widget

    # -- preferences -------------------------------------------------------------------

    def preference(self, key: str, default: Any) -> Any:
        """Stored choice of the user that is not a setting of the instrument, in the type of ``default``.

        A damaged or missing entry gives ``default``.
        """
        value = self.preferences.value(key, default)
        if isinstance(default, bool):
            return value if isinstance(value, bool) else str(value).lower() == "true"
        try:
            return type(default)(value)
        except (TypeError, ValueError):
            return default

    # -- background work ---------------------------------------------------------------

    def run_in_background(
        self,
        work: Callable[[], Any],
        done: Callable[[Any], None],
        failed: Callable[[Exception], None] | None = None,
        *,
        owner: QObject | None = None,
    ) -> None:
        """Run ``work`` on a thread and deliver its result on the GUI thread.

        Without ``failed`` an exception goes to :attr:`error`.  Nothing is delivered if ``owner``, usually the
        widget that asked, has been deleted by then.
        """

        def deliver(callback: Callable[[Any], None], outcome: Any) -> None:
            if owner is None or shiboken6.isValid(owner):
                callback(outcome)

        def body() -> None:
            try:
                answer = (partial(deliver, done), work())
            except Exception as error:
                log.debug("background job failed", exc_info=True)
                answer = (partial(deliver, failed or self.error.emit), error)
            try:
                self._incoming.emit("job", answer)
            except RuntimeError:  # the program ended in the meantime
                log.debug("nobody is waiting for the background job any more")

        threading.Thread(target=body, daemon=True, name="job").start()

    def close(self) -> None:
        for unsubscribe in self._unsubscribe:
            unsubscribe()


def _related(prefix: str, path: str) -> bool:
    return path == prefix or path.startswith(prefix + ".") or prefix.startswith(path + ".")


def _silently(widget: QObject, setter: Callable[[Any], None], value: Any) -> None:
    widget.blockSignals(True)
    setter(value)
    widget.blockSignals(False)
