# SPDX-License-Identifier: GPL-3.0-or-later
"""Undo and redo of settings.

The history compares snapshots of the complete settings instead of recording commands, so it also covers
changes made by the auto set-up, a preset, a demo scenario or a script.  Turning a knob produces many small
changes; those that follow each other quickly and touch the same settings become one step.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, Signal

from scopestudio.core.types import to_dict
from scopestudio.io.session import settings_from_json
from scopestudio.ui.state import AppState

_SECTIONS = {
    "ch1": "CH1", "ch2": "CH2", "timebase": "horizontal", "trigger": "trigger", "acquisition": "acquisition",
    "display": "display", "cursors": "cursors", "spectrum": "spectrum", "device": "device",
    "analysis": "measurement", "mask": "mask", "xy": "XY", "power": "power", "jitter": "jitter",
    "bode": "Bode", "math": "math", "references": "reference", "measurements": "measurements",
    "decoders": "decoder",
}  # fmt: skip
_NAMES = {
    "volts_per_div": "V/div", "seconds_per_div": "time/div", "position_div": "position",
    "position": "trigger point", "enabled": "on/off", "sample_rate": "sample rate", "unit_per_volt": "scale",
    "zoom_enabled": "zoom", "zoom_seconds_per_div": "zoom", "zoom_center": "zoom", "xy_mode": "XY mode",
}  # fmt: skip


@dataclass
class _Step:
    before: dict[str, Any]
    after: dict[str, Any]
    changes: dict[str, Any]  # dotted path -> value after the step
    time: float


def differences(old: Any, new: Any, prefix: str = "") -> dict[str, Any]:
    """Dotted paths whose values differ, with the new values.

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


def describe(paths: list[str]) -> str:
    """What a step changed, for the menu: "CH1 V/div", "trigger", "several settings"."""
    sections = {path.split(".")[0] for path in paths}
    if len(sections) != 1:
        return "several settings"
    section = _SECTIONS.get(next(iter(sections)), "settings")
    names = {_NAMES.get(path.split(".")[-1], path.split(".")[-1].replace("_", " ")) for path in paths}
    if len(names) != 1 or all("." not in path for path in paths):
        return section
    return f"{section} {next(iter(names))}"


class UndoHistory(QObject):
    """Remembers the last :attr:`LIMIT` changes of the settings of ``state``."""

    changed = Signal()  # what can be undone or redone is different now

    LIMIT = 100
    MERGE_SECONDS = 0.8

    def __init__(
        self, state: AppState, parent: QObject | None = None, clock: Callable[[], float] = time.monotonic
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._clock = clock
        self._done: list[_Step] = []
        self._undone: list[_Step] = []
        self._known = to_dict(state.settings)
        state.settings_changed.connect(self._record)

    def _record(self, _paths: object) -> None:
        now = to_dict(self._state.settings)
        changes = differences(self._known, now)
        if not changes:  # nothing new, or the result of our own undo
            return
        moment = self._clock()
        last = self._done[-1] if self._done else None
        if (
            last is not None
            and not self._undone
            and moment - last.time <= self.MERGE_SECONDS
            and changes.keys() == last.changes.keys()
        ):
            last.after, last.changes, last.time = now, changes, moment
        else:
            self._done.append(_Step(self._known, now, changes, moment))
            del self._done[: -self.LIMIT]
        self._undone.clear()
        self._known = now
        self.changed.emit()

    @property
    def undo_text(self) -> str:
        """Description of the step that :meth:`undo` would take back, "" if there is none."""
        return describe(list(self._done[-1].changes)) if self._done else ""

    @property
    def redo_text(self) -> str:
        return describe(list(self._undone[-1].changes)) if self._undone else ""

    def undo(self) -> None:
        if self._done:
            step = self._done.pop()
            self._undone.append(step)
            self._restore(step.before)

    def redo(self) -> None:
        if self._undone:
            step = self._undone.pop()
            self._done.append(step)
            self._restore(step.after)

    def clear(self) -> None:
        self._done.clear()
        self._undone.clear()
        self._known = to_dict(self._state.settings)
        self.changed.emit()

    def _restore(self, target: dict[str, Any]) -> None:
        """Go to ``target``, touching only what differs so that statistics and averages survive."""
        changes = differences(self._known, target)
        # Known before the settings change, so that _record() sees nothing new.
        self._known = target
        if self._done:
            self._done[-1].time = float("-inf")  # the next change is a step of its own
        shapes = any(isinstance(value, (dict, list)) for value in changes.values())
        if shapes or any(path.startswith("device.") for path in changes):
            instrument = self._state.instrument
            settings = settings_from_json(target)
            # Replacing everything can involve the device, which must not hold up the window.
            self._state.run_in_background(lambda: instrument.apply_settings(settings), lambda _: None)
        else:
            self._state.set_many(changes)
        self.changed.emit()
