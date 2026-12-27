# SPDX-License-Identifier: GPL-3.0-or-later
"""Incremental (quadrature) encoder: position, direction, speed and illegal transitions.

Forward means that line A leads line B: (A, B) = 00, 10, 11, 01, 00.  All counting modes are
derived from the x4 position, so an edge that chatters is counted forth and back and never
adds up.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from scopestudio.core.units import format_si
from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register

#: With more counts than this, neighbouring counts share one annotation.
MAX_COUNTS = 50_000

#: Position within the cycle of four states, indexed by A + 2 * B.
_PHASE = np.array([0, 1, 3, 2])


def _number(value: Any, default: float, low: float, high: float) -> float:
    """``value`` as a float limited to ``low .. high``; anything unusable becomes ``default``."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(max(number, low), high) if math.isfinite(number) else default


@register
class QuadratureDecoder(Decoder):
    id = "quadrature"
    name = "Quadrature encoder"
    description = (
        "Position, direction and speed of an incremental encoder with x1, x2 or x4 counting. The position "
        "starts at zero at the beginning of the record."
    )
    lines = (Line("a", "A"), Line("b", "B"))
    options = (
        Option("mode", "Counting", "x4", choices=("x1", "x2", "x4"), help="Counts per encoder line"),
        Option(
            "lines_per_rev",
            "Lines per revolution",
            0,
            minimum=0,
            maximum=10_000_000,
            help="Cycles of A per revolution, for angle and rpm; 0 = unknown",
        ),
        Option("invert", "Reverse direction", False),
        Option(
            "pause_ms",
            "Standstill after",
            100.0,
            minimum=0.001,
            maximum=1e6,
            unit="ms",
            help="A longer time without a count ends a movement",
        ),
    )
    trigger_events = {
        "position": "Position count",
        "forward": "Forward movement starts",
        "reverse": "Reverse movement starts",
        "error": "Illegal transition",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        a, b = signals.get("a"), signals.get("b")
        if a is None or b is None or len(a.edges) + len(b.edges) == 0:
            return []
        dt = max(a.dt, b.dt, 0.0)
        t = np.sort(np.concatenate((a.edges, b.edges)))
        # Edges closer than one sample have no known order: they are one transition.
        first = np.flatnonzero(np.concatenate(([True], np.diff(t) >= dt * (1 - 1e-9))))
        last = np.append(first[1:], len(t)) - 1
        t, settled = t[first], t[last]
        state = (
            np.asarray(a.level_at(settled), dtype=np.int64)
            | np.asarray(b.level_at(settled), dtype=np.int64) << 1
        )
        phase = _PHASE[np.concatenate(([int(a.initial) | int(b.initial) << 1], state))]
        delta = (np.diff(phase) + 1) % 4 - 1  # -1, 0, 1 or 2 = both lines changed

        out: list[Annotation] = []
        illegal = delta == 2
        for x in np.flatnonzero(illegal).tolist():
            text = "Illegal transition: A and B changed together"
            end = max(float(settled[x]), float(t[x]) + dt)
            end = min(end, float(t[x + 1])) if x + 1 < len(t) else end
            out.append(Annotation(float(t[x]), end, "error", text, "Both", None, "warning", True))
        if np.any(illegal):
            # The encoder has moved two steps; most likely it went on in the same direction.
            legal = np.where(np.abs(delta) == 1, np.arange(1, len(delta) + 1), 0)
            before = np.maximum.accumulate(legal)
            direction = np.where(before > 0, delta[np.maximum(before - 1, 0)], 1)
            delta = np.where(illegal, 2 * direction, delta)
        if self.opt["invert"]:
            delta = -delta
            phase = -phase

        step = {"x1": 4, "x2": 2}.get(str(self.opt["mode"]), 1)
        origin = int(phase[0]) % 4
        # x1 counts where A rises while B is low, x2 at every edge of A.  Reversed counting
        # mirrors the cycle, which moves these edges to the other side of the grid points.
        shift = {4: 3, 2: 1, 1: 0}[step] if not self.opt["invert"] else 0
        absolute = (origin + np.concatenate(([0], np.cumsum(delta))) + shift) // step
        position = absolute - absolute[0]
        counts = np.flatnonzero(np.diff(position))
        if len(counts):
            end = max(min(a.t_stop, b.t_stop), float(t[-1]))
            self._report(t[counts], position[counts + 1], np.diff(position)[counts], end, step, out)
        out.sort(key=lambda x: x.t_start)
        return out

    def _report(
        self,
        t: np.ndarray,
        position: np.ndarray,
        change: np.ndarray,
        t_stop: float,
        step: int,
        out: list[Annotation],
    ) -> None:
        """``position`` holds from ``t`` on, reached by a ``change`` of usually +1 or -1."""
        lines = int(_number(self.opt["lines_per_rev"], 0, 0, 1e9))
        per_turn = lines * 4 // step
        group = math.ceil(len(t) / MAX_COUNTS)
        shown = np.append(np.arange(0, len(t), group)[1:] - 1, len(t) - 1)  # the last count of each group
        starts = t[np.arange(0, len(t), group)]
        stops = np.append(starts[1:], t_stop)
        for x, y, p in zip(starts.tolist(), stops.tolist(), position[shown].tolist(), strict=True):
            text = f"Position {p}"
            if per_turn:
                text += f" ({360 * p / per_turn:.2f}\N{DEGREE SIGN})"
            out.append(Annotation(x, y, "position", text, str(p), p))

        pause = _number(self.opt["pause_ms"], 100.0, 1e-6, 1e9) * 1e-3
        sign = np.sign(change)
        begin = np.flatnonzero(np.concatenate(([True], (np.diff(sign) != 0) | (np.diff(t) > pause))))
        final = np.append(begin[1:], len(t)) - 1
        total = np.add.reduceat(change, begin)
        for i, j, n in zip(begin.tolist(), final.tolist(), total.tolist(), strict=True):
            seconds = float(t[j] - t[i])
            # The speed is known between counts, so the first count of a movement adds no distance.
            travelled = abs(n) - abs(int(change[i]))
            rate = travelled / seconds if seconds > 0 else 0.0
            name = "Forward" if n > 0 else "Reverse"
            text = f"{name} {abs(n)} counts"
            detail: dict[str, Any] = {"counts": n, "counts_per_s": rate}
            if rate:
                text += f", {format_si(rate, 'counts/s')}"
                if per_turn:
                    detail["rpm"] = 60 * rate / per_turn
                    text += f", {detail['rpm']:.4g} rpm"
            stop = float(t[j])
            if i == j:  # a single count: give it some width without touching the next movement
                following = float(t[j + 1]) if j + 1 < len(t) else t_stop
                stop = min(following, stop + pause)
            short = f"{'+' if n > 0 else '-'}{abs(n)}"
            out.append(Annotation(float(t[i]), stop, name.lower(), text, short, n, "frame", detail=detail))
