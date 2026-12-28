# SPDX-License-Identifier: GPL-3.0-or-later
"""Whose settings are in use: those of the user, or others for a while.

What the user set up for the scope is precious: probe factors, units and scales decide whether a reading is
right.  Two things put other settings into their place, and this module brings the user's back:

*Looking at something else.*  Demo signals and files come with settings of their own.  Those of the user are put
aside when the demo device is connected, or a file is shown, and return with the next acquisition of the real scope.
Code that shows a file does so inside of :func:`looking_at_file`::

    with looking_at_file(state):
        instrument.show_session(...)            # or update_many() and show_frame()

*Tools that drive the scope.*  They borrow the settings, on any thread::

    loan = borrow_settings(state)               # on the GUI thread
    loan.change({"trigger.mode": "free"})       # as often as necessary, instead of state.set_many()
    ...
    loan.give_back()                            # in any case, also after an error; or use ``with loan:``

Meanwhile neither the undo history nor the saved state see the changes of the tool.  Only what was changed
through the loan is put back, so the user may change other settings while a sweep is running.

:attr:`SettingsKeeper.own` is what belongs to the user whatever is on display; this is what gets saved.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any

from PySide6.QtCore import QObject, Qt, Signal

from scopestudio.core.types import RunState, ScopeSettings, to_dict
from scopestudio.device.base import DeviceInfo
from scopestudio.dsp.mask import Mask
from scopestudio.ui.state import AppState

log = logging.getLogger(__name__)

_RUNNING = (RunState.ARMED, RunState.TRIGGERED, RunState.AUTO, RunState.ROLL)


def differences(old: Any, new: Any, prefix: str = "") -> dict[str, Any]:
    """Dotted paths whose values differ, with the new values, of two settings in the form of ``to_dict``.

    A list or dictionary that changed its shape is reported as a whole.
    """
    if isinstance(old, dict) and isinstance(new, dict) and old.keys() == new.keys():
        pairs = [(key, old[key], new[key]) for key in new]
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        pairs = [(str(i), a, b) for i, (a, b) in enumerate(zip(old, new, strict=True))]
    else:
        return {} if old == new else {prefix: new}
    found: dict[str, Any] = {}
    for key, a, b in pairs:
        if a != b:
            found.update(differences(a, b, f"{prefix}.{key}" if prefix else key))
    return found


def value_at(settings: ScopeSettings, path: str) -> Any:
    """The object at a dotted path of ``settings``.  Raises KeyError if there is none."""
    target: Any = settings
    try:
        for part in path.split("."):
            if isinstance(target, (list, dict)):
                target = target[int(part) if isinstance(target, list) else part]
            else:
                target = getattr(target, part)
    except (AttributeError, LookupError, ValueError):
        raise KeyError(f"no setting {path!r}") from None
    return target


def _put(settings: ScopeSettings, path: str, value: Any) -> None:
    """Set a dotted path; one that does not exist any more is left out."""
    parent, _, name = path.rpartition(".")
    try:
        target = value_at(settings, parent) if parent else settings
        if isinstance(target, list):
            target[int(name)] = value
        elif isinstance(target, dict):
            target[name] = value
        else:
            setattr(target, name, value)
    except LookupError:
        log.debug("%s does not exist any more", path)


def _is_look(path: str) -> bool:
    """The user changes the look of the screen and the options of the scope for good, whatever is on display."""
    if path in ("display.xy_mode", "display.persistence"):
        return False  # demo signals and files switch these on as a part of what they show
    return path.startswith(("display.", "device."))


@dataclass
class OwnState:
    """What belongs to the user and is there again at the next start."""

    settings: ScopeSettings
    mask: Mask | None = None


@dataclass(frozen=True)
class Swap:
    """Other settings are in use now."""

    #: "demo" or "file": the settings came with it.  "scope" after a demo and "live" after a file: the user's are back.
    kind: str
    text: str  # for the status bar, "" if there is nothing worth to be told
    settings: ScopeSettings | None = None  # after "scope" and "live"


_TEXTS = {
    "demo": "Your settings for the scope are put aside. They come back when you connect it.",
    "file": "Your settings for the live signal are put aside. They come back with Run.",
    "scope": "Your settings from before the demo signals are back.",
    "live": "Your settings from before the file are back. Ctrl+Z uses those of the file instead.",
}


@dataclass
class _Aside:
    """Settings of the user while something else is on display."""

    settings: ScopeSettings
    mask: Mask | None
    base: dict[str, Any] = field(default_factory=dict)  # what replaced them, before the user changed anything
    replaced: bool = False  # and that has been replaced as a whole too, e.g. by *RST of a remote client

    def merged(self, present: ScopeSettings, keep_changes: bool = False) -> ScopeSettings:
        """The user's settings, with changes since then that are independent of what is on display.

        ``keep_changes`` adds all other changes, for a script or a remote client.
        """
        result = present.copy() if keep_changes and self.replaced else self.settings.copy()
        if keep_changes:
            # A client may have set these to the very values that came with the file, which leaves no trace.
            now = present.copy()
            result.timebase, result.trigger, result.acquisition = now.timebase, now.trigger, now.acquisition
        for path in differences(self.base, to_dict(present)):
            if keep_changes or _is_look(path):
                _put(result, path, value_at(present, path))
        result.timebase.view_offset_s = 0.0
        return result

    def keep_look(self, present: ScopeSettings) -> None:
        """Take over what the user has changed for good, before something else is put on display."""
        for path in filter(_is_look, differences(self.base, to_dict(present))):
            _put(self.settings, path, value_at(present, path))


class Loan:
    """Settings of the scope in the hands of a tool, see :func:`borrow_settings`."""

    def __init__(self, keeper: SettingsKeeper) -> None:
        self._keeper = keeper
        self._before: dict[str, Any] = {}

    @property
    def active(self) -> bool:
        return self._keeper.is_active(self)

    def change(self, changes: Mapping[str, Any]) -> None:
        """Like ``Instrument.update_many``; remembers what the settings were."""
        self._keeper.change(self, changes)

    def give_back(self) -> None:
        """Put back what the tool has changed.  Further calls do nothing."""
        self._keeper.end(self)

    def __enter__(self) -> Loan:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self.give_back()


class SettingsKeeper(QObject):
    """Knows the settings of the user while others are in use.  One per :class:`AppState`, see :func:`keeper_of`.

    Two locks: ``_lock`` protects the list of loans for a moment.  ``_showing`` is held for as long as it takes to show a
    file, or to go back to the live signal, so that one of them is complete before the other begins.  The engine
    thread never waits for it, because a stop of the scope waits for that thread.
    """

    swapped = Signal(object)  # Swap, in the right order with the settings events of the state
    lent_changed = Signal()  # a loan has begun or ended

    def __init__(self, state: AppState) -> None:
        super().__init__(state)
        self._instrument = state.instrument
        self._lock = threading.Lock()
        self._showing = threading.RLock()
        self._loans: list[Loan] = []
        self._epoch = 0  # of the loans
        self._scope: _Aside | None = None  # for the real scope, while the demo device is or was in use
        self._live: _Aside | None = None  # for the device, while a file is on display
        self._instrument.subscribe("settings", self._settings_changed)
        self._instrument.subscribe("device", self._device_changed)
        self._instrument.subscribe("state", self._state_changed)
        self._instrument.before_autoset = self.back_to_live  # also when a script or remote client asks for it

    # -- what belongs to whom ------------------------------------------------------------

    @property
    def lent(self) -> bool:
        """A tool drives the scope."""
        return bool(self._loans)

    @property
    def demo(self) -> bool:
        """The settings in use are those of demo signals."""
        return self._scope is not None

    @property
    def file(self) -> bool:
        """The settings in use are those of a file on display."""
        return self._live is not None

    @property
    def untouched(self) -> ScopeSettings:
        """A copy of the settings in use, without the changes of tools."""
        while True:
            with self._lock:
                epoch = self._epoch
                borrowed = [dict(loan._before) for loan in reversed(self._loans)]
            settings = self._instrument.settings.copy()
            for before in borrowed:
                for path, value in before.items():
                    _put(settings, path, value)
            if epoch == self._epoch:  # else a tool has changed something in between
                return settings

    @property
    def own(self) -> OwnState:
        """The settings and the mask of the user for the real scope."""
        settings, mask = self.untouched, self._instrument.mask
        for aside in (self._live, self._scope):
            if aside is not None:
                settings, mask = aside.merged(settings), aside.mask
        settings.timebase.view_offset_s = 0.0
        return OwnState(settings, mask)

    # -- looking at something else -------------------------------------------------------

    @contextlib.contextmanager
    def looking_at_file(self) -> Iterator[None]:
        """Show a file inside of this block.  If that fails, the settings are what they were."""
        with self._showing:
            # The engine reports the states of a running acquisition until it has stopped.
            self._instrument.stop()
            first = self._live is None
            if first:
                settings = self.untouched
                self._live = _Aside(settings, self._instrument.mask, to_dict(settings))
            else:
                self._live.keep_look(self._instrument.settings)
            try:
                yield
            except BaseException:
                if first:
                    self.back_to_live(quietly=True)
                raise
            aside = self._live
            aside.base, aside.replaced = to_dict(self._instrument.settings), False
            if first:
                self._report("file", aside.settings, self._instrument.settings)

    @contextlib.contextmanager
    def live(self) -> Iterator[bool]:
        """Block that works with the settings of the live signal, and in which no file can take its place.

        The value is whether settings changed, because a file was on display.
        """
        with self._showing:
            yield self.back_to_live(quietly=True)

    def back_to_live(self, *, quietly: bool = False) -> bool:
        """End looking at a file: use the settings of the live signal again.  Call it before the scope is started.

        Returns whether settings changed.
        """
        if self._live is None:
            return False
        with self._showing:
            return self._end_file(False, quietly)

    def _end_file(self, keep_changes: bool, quietly: bool = False) -> bool:
        aside = self._live
        if aside is None:
            return False
        present = self._instrument.settings
        wanted = aside.merged(present, keep_changes)
        self._use(wanted, aside)
        self._live = None
        if quietly:
            return bool(differences(to_dict(present), to_dict(wanted)))
        return self._report("live", present, wanted)

    def _device_changed(self, info: DeviceInfo | None) -> None:
        """Runs on the thread that connects, before anybody starts the device or loads demo signals."""
        if info is None or info.is_demo == (self._scope is not None):
            return  # after a disconnection the last waveform stays on the screen, and so do its settings
        with self.live():
            present = self._instrument.settings
            if info.is_demo:
                settings = self.untouched
                self._scope = _Aside(settings, self._instrument.mask, to_dict(settings))
                self.swapped.emit(Swap("demo", _TEXTS["demo"]))
            else:
                wanted = self._scope.merged(present)
                self._use(wanted, self._scope)
                self._scope = None
                self._report("scope", present, wanted)

    def _settings_changed(self, paths: set[str]) -> None:
        aside = self._live
        if aside is not None and "*" in paths:
            aside.replaced = True

    def _state_changed(self, state: RunState) -> None:
        """A script or a remote client has started the scope: what it has set up before has to stay."""
        if self._live is None or state not in _RUNNING or not self._showing.acquire(blocking=False):
            return
        try:
            if self._instrument.running:
                self._end_file(keep_changes=True)
        finally:
            self._showing.release()

    def _use(self, settings: ScopeSettings, aside: _Aside) -> None:
        """Make ``settings`` out of those in ``aside`` the present ones."""
        instrument = self._instrument
        if aside.mask is not instrument.mask:
            instrument.set_mask(aside.mask)
        changes = differences(to_dict(instrument.settings), to_dict(settings))
        # Without the paths that are equal, no device and no statistics are touched in vain.
        instrument.update_many({path: value_at(settings, path) for path in changes})
        with self._lock:
            for loan in self._loans:  # what they would give back belongs to the settings that are gone
                loan._before = {path: value_at(aside.settings, path) for path in loan._before}
            self._epoch += 1

    def _report(self, kind: str, before: ScopeSettings, after: ScopeSettings) -> bool:
        changed = bool(differences(to_dict(before), to_dict(after)))
        self.swapped.emit(Swap(kind, _TEXTS[kind] if changed else "", after.copy()))
        return changed

    # -- loans ---------------------------------------------------------------------------

    def borrow(self) -> Loan:
        self.back_to_live()  # a tool measures the live signal
        loan = Loan(self)
        with self._lock:
            self._loans.append(loan)
            self._epoch += 1
        self.lent_changed.emit()
        return loan

    def is_active(self, loan: Loan) -> bool:
        return loan in self._loans

    def change(self, loan: Loan, changes: Mapping[str, Any]) -> None:
        if not self.is_active(loan):
            raise RuntimeError("these settings have been given back")
        present = self._instrument.settings
        with self._lock:
            for path in changes:
                if path not in loan._before:
                    loan._before[path] = value_at(present, path)
            self._epoch += 1
        self._instrument.update_many(dict(changes))

    def end(self, loan: Loan) -> None:
        if not self.is_active(loan):
            return
        try:
            self._give_back(loan)
        finally:
            with self._lock:
                self._loans.remove(loan)
                self._epoch += 1
            self.lent_changed.emit()

    def _give_back(self, loan: Loan) -> None:
        if not loan._before:
            return
        try:
            self._instrument.update_many(loan._before)
        except (KeyError, ValueError):
            # Something else has replaced the settings meanwhile, and one of the paths has gone with them.
            for path, value in loan._before.items():
                try:
                    self._instrument.update(path, value)
                except (KeyError, ValueError) as error:
                    log.warning("%s was not put back: %s", path, error)


def keeper_of(state: AppState) -> SettingsKeeper:
    """The one keeper of ``state``.  The first call has to come from the GUI thread."""
    found = state.findChild(SettingsKeeper, options=Qt.FindChildOption.FindDirectChildrenOnly)
    return found if found is not None else SettingsKeeper(state)


def borrow_settings(state: AppState) -> Loan:
    """Take the settings over for a tool that drives the scope, until :meth:`Loan.give_back`.

    A file that is on display makes way for the live signal first.
    """
    return keeper_of(state).borrow()


def looking_at_file(state: AppState) -> contextlib.AbstractContextManager[None]:
    """Block in which something is shown that did not come from the connected device.  Works on any thread."""
    return keeper_of(state).looking_at_file()
