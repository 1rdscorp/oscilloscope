# SPDX-License-Identifier: GPL-3.0-or-later
"""Two lines read as a two-bit bus: the state of a small state machine, a mode selector,
a half bridge, a stepper phase pair."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from scopestudio.core.units import format_si
from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register


def _number(value: Any, default: float, low: float, high: float) -> float:
    """``value`` as a float limited to ``low .. high``; anything unusable becomes ``default``."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(max(number, low), high) if math.isfinite(number) else default


@register
class Parallel2Decoder(Decoder):
    id = "parallel2"
    name = "Two-line state"
    description = (
        "Shows both lines as a value from 0 to 3. States shorter than the minimum duration, such as the skew "
        "between two lines that switch together, are reported separately and not shown as states."
    )
    lines = (Line("d0", "Bit 0"), Line("d1", "Bit 1"))
    options = (
        Option(
            "min_us",
            "Minimum duration",
            0.0,
            minimum=0.0,
            maximum=1e6,
            unit="\N{MICRO SIGN}s",
            help="Shorter states are glitches. 0 = show everything longer than one sample",
        ),
        Option("names", "State names", "", help="Four names for the values 0, 1, 2, 3, separated by commas"),
        Option("invert", "Active low lines", False),
        Option(
            "show_glitches", "Show glitches", True, help="Report states shorter than the minimum duration"
        ),
    )
    trigger_events = {"state": "State (0-3)", "glitch": "State too short"}

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        d0, d1 = signals.get("d0"), signals.get("d1")
        if d0 is None or d1 is None:
            return []
        t_start, t_stop = max(d0.t_start, d1.t_start), min(d0.t_stop, d1.t_stop)
        if not t_stop > t_start:
            return []
        times = np.unique(np.concatenate((d0.edges, d1.edges)))
        times = np.concatenate(([t_start], times[(times > t_start) & (times < t_stop)]))
        value = (
            np.asarray(d0.level_at(times), dtype=np.int64)
            | np.asarray(d1.level_at(times), dtype=np.int64) << 1
        )
        if self.opt["invert"]:
            value ^= 3
        minimum = _number(self.opt["min_us"], 0.0, 0.0, 1e12) * 1e-6
        shortest = minimum or max(d0.dt, d1.dt)

        # The first and the last state are cut by the record, so their length proves nothing.
        stable = np.diff(np.append(times, t_stop)) >= shortest * (1 - 1e-9)
        stable[0] = stable[-1] = True
        kept = np.flatnonzero(stable)
        # A state that returns after a glitch goes on.
        changed = np.concatenate(([True], np.diff(value[kept]) != 0))
        begin = kept[changed]
        last = np.append(kept[np.flatnonzero(changed)[1:] - 1], kept[-1])  # the last interval of each state
        ends = np.append(times, t_stop)
        start, stop, values = times[begin], ends[last + 1], value[begin]

        out: list[Annotation] = []
        labels = [name.strip() for name in str(self.opt["names"]).split(",")]
        labels = [labels[v] if v < len(labels) and labels[v] else "" for v in range(4)]
        texts = [f"{label} ({v:02b})" if label else f"{v} ({v:02b})" for v, label in enumerate(labels)]
        shorts = [label or str(v) for v, label in enumerate(labels)]
        for a, b, v in zip(start.tolist(), stop.tolist(), values.tolist(), strict=True):
            out.append(Annotation(a, b, "state", texts[v], shorts[v], v))
        if self.opt["show_glitches"] and minimum:
            short = np.flatnonzero(~stable)
            for a, b, v in zip(
                times[short].tolist(), ends[short + 1].tolist(), value[short].tolist(), strict=True
            ):
                text = f"{texts[v]} for only {format_si(b - a, 's', 3)}"
                out.append(Annotation(a, b, "glitch", text, "Glitch", v, "warning", True))
            out.sort(key=lambda a: a.t_start)
        return out
