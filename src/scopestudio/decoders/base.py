# SPDX-License-Identifier: GPL-3.0-or-later
"""Protocol decoder framework.

A decoder turns one or more *logic* signals into a list of :class:`Annotation`.  Analog
to logic conversion (threshold + hysteresis) happens once in :mod:`decoders.logic`.
Decoders are pure functions of their input: no state survives between calls.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np


@dataclass
class LogicSignal:
    """A digitised line, stored as edges so that long idle times cost nothing."""

    initial: bool  # level before the first edge
    edges: np.ndarray  # float64 seconds, ascending; the level toggles at every edge
    t_start: float
    t_stop: float
    dt: float  # sample interval of the source, i.e. the timing uncertainty

    def level_at(self, t: np.ndarray | float) -> np.ndarray | bool:
        """Level at time(s) ``t`` (the new level applies at the edge itself)."""
        n = np.searchsorted(self.edges, t, side="right")
        result = (n % 2 == 1) != self.initial
        return bool(result) if np.isscalar(t) else result

    @property
    def rising(self) -> np.ndarray:
        return self.edges[(1 if self.initial else 0) :: 2]

    @property
    def falling(self) -> np.ndarray:
        return self.edges[(0 if self.initial else 1) :: 2]


@dataclass
class Annotation:
    t_start: float
    t_stop: float
    kind: str  # machine-readable, e.g. "start", "data", "address", "ack", "crc", "error"
    text: str  # shown when there is room, e.g. "Address: 0x50 W"
    short: str = ""  # shown when there is little room, e.g. "50W"
    value: int | None = None
    #: bits | data | frame | warning; annotations of one row do not overlap.  A decoder with a second
    #: data line adds its key, e.g. "data/rx".
    row: str = "data"
    error: bool = False
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Option:
    """Describes one user option; the UI builds its form from this."""

    key: str
    label: str
    default: Any  # its type (bool, int, float, str) selects the editor
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    unit: str = ""
    help: str = ""


@dataclass(frozen=True)
class Line:
    key: str  # e.g. "scl"
    label: str
    optional: bool = False


class Decoder(abc.ABC):
    id: ClassVar[str]
    name: ClassVar[str]
    description: ClassVar[str] = ""
    lines: ClassVar[tuple[Line, ...]]
    options: ClassVar[tuple[Option, ...]] = ()
    #: Annotation kinds usable as a serial trigger event -> label.
    trigger_events: ClassVar[dict[str, str]] = {}

    def __init__(self, **options: Any) -> None:
        known = {o.key: o.default for o in self.options}
        for key, value in options.items():
            if key in known:
                known[key] = value
        self.opt = known

    @abc.abstractmethod
    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        """Decode and return annotations sorted by ``t_start``.

        Must never raise on garbage input: noise, truncated frames and wrong options
        yield error annotations or an empty list.
        """


REGISTRY: dict[str, type[Decoder]] = {}


def register(cls: type[Decoder]) -> type[Decoder]:
    if cls.id in REGISTRY:
        raise ValueError(f"duplicate decoder id {cls.id}")
    REGISTRY[cls.id] = cls
    return cls
