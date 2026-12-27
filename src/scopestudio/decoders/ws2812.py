# SPDX-License-Identifier: GPL-3.0-or-later
"""WS2812, WS2811, SK6812 and compatible addressable LEDs.

Every bit is one high pulse; a long pulse is a 1.  24 or 32 bits make a pixel, a long low
time (50 us for the first types, 280 us for newer ones) latches the data.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from scopestudio.core.units import format_si
from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register

#: Above this number of bits the single bit cells are left out unless they are asked for:
#: they would be far narrower than a pixel and cost more time than the decoding itself.
BIT_LIMIT = 20_000

ORDERS = ("GRB", "RGB", "BRG", "BGR", "GBR", "RBG", "GRBW", "RGBW", "WRGB")


def _number(value: Any, default: float, low: float, high: float) -> float:
    """``value`` as a float limited to ``low .. high``; anything unusable becomes ``default``."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(max(number, low), high) if math.isfinite(number) else default


def _pulse_threshold(high: np.ndarray, period: np.ndarray) -> float:
    """High time that separates a 0 from a 1, in seconds.

    0 and 1 take about 25-33 % and 48-65 % of the bit period with all known types, so 40 %
    is a safe first guess; the middle between both groups of pulses is better.
    """
    guess = 0.4 * float(np.median(period)) if len(period) else 0.5e-6
    short, long = high[high < guess], high[high >= guess]
    if len(short) and len(long):
        return (float(np.median(short)) + float(np.median(long))) / 2
    return guess


def _show_bits(mode: Any, count: int) -> bool:
    return mode == "on" or (mode != "off" and count <= BIT_LIMIT)


@register
class Ws2812Decoder(Decoder):
    id = "ws2812"
    name = "WS2812 / SK6812 LEDs"
    description = (
        "Addressable RGB and RGBW LEDs (WS2811, WS2812, SK6812): colour of every pixel, reset pulses."
    )
    lines = (Line("data", "Data"),)
    options = (
        Option(
            "order", "Colour order", "GRB", choices=ORDERS, help="Four letters = LEDs with a white channel"
        ),
        Option(
            "reset_us",
            "Reset time",
            50.0,
            minimum=5.0,
            maximum=10000.0,
            unit="\N{MICRO SIGN}s",
            help="A low time at least this long starts again at the first LED",
        ),
        Option(
            "threshold_ns",
            "Pulse threshold",
            0.0,
            minimum=0.0,
            maximum=5000.0,
            unit="ns",
            help="Longer high pulses are a 1; 0 = automatic",
        ),
        Option(
            "invert", "Inverted input", False, help="For signals taken in front of an inverting level shifter"
        ),
        Option(
            "bits",
            "Show single bits",
            "auto",
            choices=("auto", "on", "off"),
            help=f"auto hides them when the record contains more than {BIT_LIMIT} bits",
        ),
    )
    trigger_events = {
        "data": "Pixel colour (0xRRGGBB, white in bits 24-31)",
        "reset": "Reset",
        "frame": "Start of a frame",
        "error": "Incomplete pixel",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        signal = signals.get("data")
        if signal is None or len(signal.edges) < 2:
            return []
        first = 0 if signal.initial == bool(self.opt["invert"]) else 1  # the first edge that starts a pulse
        rise, fall = signal.edges[first::2], signal.edges[first + 1 :: 2]
        if not len(fall):
            return []
        # A pulse that is still high when the record ends has no value, but it ends the low time before.
        following = np.append(rise[1:], max(signal.t_stop, fall[-1]))[: len(fall)]
        rise = rise[: len(fall)]
        reset = _number(self.opt["reset_us"], 50.0, 1.0, 1e6) * 1e-6
        high = fall - rise
        period = np.diff(rise)
        in_frame = period[period < high[:-1] + reset]
        threshold = _number(self.opt["threshold_ns"], 0.0, 0.0, 1e6) * 1e-9 or _pulse_threshold(
            high, in_frame
        )
        bits = high > threshold
        bit_time = float(np.median(in_frame)) if len(in_frame) else 2 * threshold

        # A bit ends where the next begins; the last one before a reset has the usual length.
        ends_frame = following - fall >= reset
        usual = np.minimum(np.maximum(rise + bit_time, fall), following)
        stop = np.where(ends_frame, usual, following)
        stop[-1] = usual[-1]

        out: list[Annotation] = []
        if _show_bits(self.opt["bits"], len(bits)):
            for a, b, v in zip(rise.tolist(), stop.tolist(), bits.astype(int).tolist(), strict=True):
                out.append(Annotation(a, b, "bit", "01"[v], "01"[v], v, "bits"))
        for a, b in zip(stop[ends_frame].tolist(), following[ends_frame].tolist(), strict=True):
            out.append(Annotation(a, b, "reset", f"Reset ({format_si(b - a, 's', 3)})", "R"))

        quiet_start = float(rise[0] - (signal.edges[0] if first else signal.t_start))
        first_bits = [0, *(np.flatnonzero(ends_frame[:-1]) + 1).tolist(), len(bits)]
        for i, (lo, hi) in enumerate(itertools.pairwise(first_bits)):
            whole_start = i > 0 or quiet_start >= reset
            whole_end = bool(ends_frame[hi - 1])
            self._frame(bits, rise, stop, lo, hi, whole_start, whole_end, out)
        out.sort(key=lambda a: a.t_start)
        return out

    def _frame(
        self,
        bits: np.ndarray,
        rise: np.ndarray,
        stop: np.ndarray,
        lo: int,
        hi: int,
        whole_start: bool,
        whole_end: bool,
        out: list[Annotation],
    ) -> None:
        """Pixels of the bits ``lo:hi``.  If the record begins inside the frame, count from its end."""
        order = self.opt["order"] if self.opt["order"] in ORDERS else "GRB"
        width = 8 * len(order)
        rest = (hi - lo) % width
        aligned_at_end = not whole_start and whole_end
        begin = lo + rest if aligned_at_end else lo
        count = (hi - begin) // width
        if rest and whole_start and whole_end:
            a, b = float(rise[hi - rest]), float(stop[hi - 1])
            text = f"Incomplete pixel: {rest} of {width} bits"
            out.append(Annotation(a, b, "error", text, f"{rest} bit", None, "warning", True))
        if not count:
            return

        pixels = np.packbits(bits[begin : begin + count * width]).reshape(count, len(order)).astype(np.int64)
        channel = {name: pixels[:, k] for k, name in enumerate(order)}
        value = channel["R"] << 16 | channel["G"] << 8 | channel["B"]
        if "W" in channel:
            value = value | channel["W"] << 24
        starts = rise[begin : begin + count * width : width].tolist()
        stops = stop[begin + width - 1 : begin + count * width : width].tolist()
        numbered = whole_start  # otherwise the position in the chain is unknown
        for k, (a, b, v) in enumerate(zip(starts, stops, value.tolist(), strict=True)):
            rgb = f"#{v & 0xFFFFFF:06X}"
            text = f"LED {k}: {rgb}" if numbered else rgb
            if width == 32:
                text += f" W{v >> 24}"
            detail = {"index": k if numbered else None, "color": rgb}
            out.append(Annotation(a, b, "data", text, rgb, v, "data", detail=detail))
        text = f"{count} LEDs" if whole_start and whole_end else f"{count} LEDs of a longer frame"
        if not whole_start and not whole_end:
            text += ", pixel limits unknown"
        detail = {"pixels": count, "complete": whole_start and whole_end}
        out.append(Annotation(starts[0], stops[-1], "frame", text, str(count), count, "frame", detail=detail))
