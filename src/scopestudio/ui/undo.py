# SPDX-License-Identifier: GPL-3.0-or-later
"""Undo and redo of settings.

The history compares snapshots of the complete settings instead of recording commands, so it also covers
changes made by the auto set-up, a preset, a demo scenario or a script.  Turning a knob produces many small
changes; those that follow each other quickly and touch the same settings become one step.

Not part of it are what a tool changes while it has borrowed the settings (see :mod:`scopestudio.ui.borrow`), and
where the screen looks at a stopped record.  Demo signals get a history of their own, so that Ctrl+Z on the real
scope never brings the probe factors of a demo.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, Signal

from scopestudio.core.types import ScopeSettings, to_dict
from scopestudio.io.session import settings_from_json
from scopestudio.ui.borrow import Swap, differences, keeper_of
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


def _comparable(settings: ScopeSettings) -> dict[str, Any]:
    """The settings as JSON, without what is no step for the user."""
    data = to_dict(settings)
    data["timebase"]["view_offset_s"] = 0.0
    data["spectrum"]["enabled"] = False  # follows the Spectrum panel, which comes and goes
    return data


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
        self._keeper = keeper_of(state)
        self._done: list[_Step] = []
        self._undone: list[_Step] = []
        self._aside: tuple[list[_Step], list[_Step]] | None = None  # steps on the real scope, during a demo
        self._known = _comparable(self._keeper.untouched)
        state.settings_changed.connect(self._record)
        self._keeper.swapped.connect(self._swapped)
        self._keeper.lent_changed.connect(self.changed)

    def _swapped(self, swap: Swap) -> None:
        if swap.kind == "demo":
            self._put_aside()
        elif swap.kind == "scope" and self._aside is not None:
            (self._done, self._undone), self._aside = self._aside, None
            self._known = _comparable(swap.settings)
        self.changed.emit()

    def _put_aside(self) -> None:
        if self._aside is None:
            self._aside, self._done, self._undone = (self._done, self._undone), [], []

    def _record(self, _paths: object) -> None:
        now = _comparable(self._keeper.untouched)
        changes = differences(self._known, now)
        if not changes:  # nothing new, or the result of our own undo
            return
        if self._keeper.demo:  # the first settings of the demo can be here before the news of the swap
            self._put_aside()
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
        """Description of the step that :meth:`undo` would take back, "" if there is none.

        There is none while a tool works with the settings, because it puts back what it found.
        """
        return describe(list(self._done[-1].changes)) if self._done and not self._keeper.lent else ""

    @property
    def redo_text(self) -> str:
        return describe(list(self._undone[-1].changes)) if self._undone and not self._keeper.lent else ""

    def undo(self) -> None:
        if self._done and not self._keeper.lent:
            step = self._done.pop()
            self._undone.append(step)
            self._restore(step.before)

    def redo(self) -> None:
        if self._undone and not self._keeper.lent:
            step = self._undone.pop()
            self._done.append(step)
            self._restore(step.after)

    def clear(self) -> None:
        self._done.clear()
        self._undone.clear()
        self._known = _comparable(self._keeper.untouched)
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
            settings.timebase.view_offset_s = instrument.settings.timebase.view_offset_s
            settings.spectrum.enabled = instrument.settings.spectrum.enabled
            # Replacing everything can involve the device, which must not hold up the window.
            self._state.run_in_background(lambda: instrument.apply_settings(settings), lambda _: None)
        else:
            self._state.set_many(changes)
        self.changed.emit()
