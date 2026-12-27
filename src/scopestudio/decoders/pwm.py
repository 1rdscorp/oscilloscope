# SPDX-License-Identifier: GPL-3.0-or-later
"""Pulse-width modulation: period, frequency, width and duty cycle of every cycle.

A cycle runs from one active edge to the next.  In servo mode the pulse width is shown as
the angle of a hobby servo.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from scopestudio.core.units import format_si
from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register

#: With more cycles than this, neighbouring cycles share one annotation (mean values).
MAX_CYCLES = 50_000


def _number(value: Any, default: float, low: float, high: float) -> float:
    """``value`` as a float limited to ``low .. high``; anything unusable becomes ``default``."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(max(number, low), high) if math.isfinite(number) else default


@register
class PwmDecoder(Decoder):
    id = "pwm"
    name = "PWM"
    description = (
        "Frequency, duty cycle and pulse width of every cycle, or the angle of a hobby servo. Very long records "
        "are shown as mean values over several cycles."
    )
    lines = (Line("data", "PWM signal"),)
    options = (
        Option("mode", "Mode", "Duty cycle", choices=("Duty cycle", "Servo")),
        Option("polarity", "Active level", "High", choices=("High", "Low")),
        Option(
            "group", "Cycles per value", 1, minimum=1, maximum=100000, help="Mean value of so many cycles"
        ),
        Option(
            "servo_min_us",
            "Servo: shortest pulse",
            1000.0,
            minimum=100.0,
            maximum=5000.0,
            unit="\N{MICRO SIGN}s",
        ),
        Option(
            "servo_max_us",
            "Servo: longest pulse",
            2000.0,
            minimum=100.0,
            maximum=5000.0,
            unit="\N{MICRO SIGN}s",
        ),
        Option(
            "servo_min_deg",
            "Servo: angle at shortest",
            0.0,
            minimum=-360.0,
            maximum=360.0,
            unit="\N{DEGREE SIGN}",
        ),
        Option(
            "servo_max_deg",
            "Servo: angle at longest",
            180.0,
            minimum=-360.0,
            maximum=360.0,
            unit="\N{DEGREE SIGN}",
        ),
    )
    trigger_events = {
        "duty": "Duty cycle (percent)",
        "servo": "Servo pulse (\N{MICRO SIGN}s)",
        "static": "No pulses (constant level)",
        "error": "Servo pulse out of range",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        signal = signals.get("data")
        if signal is None:
            return []
        active = self.opt["polarity"] != "Low"
        edges = signal.edges
        if not len(edges):
            if signal.t_stop <= signal.t_start:
                return []
            duty = 100 if signal.initial == active else 0
            text = f"Constant {'high' if signal.initial else 'low'}, {duty} %"
            return [Annotation(signal.t_start, signal.t_stop, "static", text, f"{duty} %", duty)]
        first = 0 if signal.initial != active else 1  # the first edge that starts a pulse
        on, off = edges[first::2], edges[first + 1 :: 2]
        n = len(on) - 1
        servo = self.opt["mode"] == "Servo"
        out: list[Annotation] = []
        if n > 0:
            group = max(int(_number(self.opt["group"], 1, 1, 1e9)), math.ceil(n / MAX_CYCLES))
            begin = np.arange(0, n, group)
            size = np.diff(np.append(begin, n))
            start, stop = on[begin], on[begin + size]
            period = (stop - start) / size
            width = np.add.reduceat(off[:n] - on[:n], begin) / size
            if servo:
                self._servo(start, stop, width, out)
            else:
                self._duty(start, stop, period, width, out)
            for a, b, p in zip(start.tolist(), stop.tolist(), period.tolist(), strict=True):
                text = format_si(1 / p, "Hz") if p > 0 else "---"
                out.append(Annotation(a, b, "period", text, text, None, "frame", detail={"period": p}))
        if servo and 0 <= n < len(off):
            # A servo pulse is complete without the one that follows.
            self._servo(on[n : n + 1], off[n : n + 1], off[n : n + 1] - on[n : n + 1], out)
        out.sort(key=lambda a: a.t_start)
        return out

    @staticmethod
    def _duty(
        start: np.ndarray, stop: np.ndarray, period: np.ndarray, width: np.ndarray, out: list[Annotation]
    ) -> None:
        duty = np.divide(100 * width, period, out=np.zeros_like(period), where=period > 0)
        for a, b, d, w in zip(start.tolist(), stop.tolist(), duty.tolist(), width.tolist(), strict=True):
            detail = {"duty": d, "width": w}
            out.append(
                Annotation(
                    a, b, "duty", f"{d:.1f} % ({format_si(w, 's')})", f"{d:.0f} %", round(d), detail=detail
                )
            )

    def _servo(self, start: np.ndarray, stop: np.ndarray, width: np.ndarray, out: list[Annotation]) -> None:
        first_us = _number(self.opt["servo_min_us"], 1000.0, 0.0, 1e5)
        last_us = _number(self.opt["servo_max_us"], 2000.0, 0.0, 1e5)
        first_angle = _number(self.opt["servo_min_deg"], 0.0, -1e4, 1e4)
        last_angle = _number(self.opt["servo_max_deg"], 180.0, -1e4, 1e4)
        slope = (last_angle - first_angle) / (last_us - first_us) if last_us != first_us else 0.0
        low, high = min(first_us, last_us), max(first_us, last_us)
        # Trimmed servos and receivers go a little beyond the nominal end points.
        margin = max(0.25 * (high - low), 50.0)
        for a, b, us in zip(start.tolist(), stop.tolist(), (width * 1e6).tolist(), strict=True):
            degrees = first_angle + (us - first_us) * slope
            bad = not low - margin <= us <= high + margin
            text = f"{degrees:.1f}\N{DEGREE SIGN} ({us:.0f} \N{MICRO SIGN}s)"
            detail = {"angle": degrees, "width": us * 1e-6}
            out.append(
                Annotation(
                    a, b, "servo", text, f"{degrees:.0f}\N{DEGREE SIGN}", round(us), "data", bad, detail
                )
            )
            if bad:
                text = f"No servo pulse: {us:.0f} \N{MICRO SIGN}s"
                out.append(Annotation(a, b, "error", text, "Range", None, "warning", True))
