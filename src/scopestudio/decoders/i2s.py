# SPDX-License-Identifier: GPL-3.0-or-later
"""I2S and its left- and right-justified relatives.

The scope has two inputs, so the word select line is optional: with bit clock and data alone
the decoder finds the word limits from the samples themselves, because neighbouring audio
samples differ little when, and only when, the words are cut at the right place.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, NamedTuple

import numpy as np

from scopestudio.core.units import format_si
from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register

#: Above this number of bits the single bit cells are left out unless they are asked for:
#: they would be far narrower than a pixel and cost more time than the decoding itself.
BIT_LIMIT = 20_000

I2S, LEFT, RIGHT = "I2S (Philips)", "Left justified", "Right justified"
_AUTO_WIDTHS = (16, 24, 32)


def _number(value: Any, default: float, low: float, high: float) -> float:
    """``value`` as a float limited to ``low .. high``; anything unusable becomes ``default``."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(max(number, low), high) if math.isfinite(number) else default


def _words(bits: np.ndarray, start: np.ndarray, width: int) -> np.ndarray:
    """Unsigned values (uint64) of the words of ``width`` bits, MSB first, at ``start``."""
    weights = np.uint64(1) << np.arange(width, dtype=np.uint64)[::-1]
    return bits[start[:, None] + np.arange(width)].astype(np.uint64) @ weights


def _signed(value: np.ndarray, width: int) -> np.ndarray:
    """Two's complement interpretation of ``width``-bit words."""
    shift = np.uint64(64 - width)
    return (value << shift).astype(np.int64) >> np.int64(64 - width)


def find_alignment(bits: np.ndarray, width: int) -> tuple[int, float]:
    """Position of the first word limit (0 .. width-1) and how rough the samples are (0 = smooth).

    The roughness is the mean step between samples of the same channel divided by the spread
    of all samples; about 1 means that the data look random with every alignment.
    """
    n_words = min(len(bits) // width - 1, 600)
    if n_words < 8:
        return 0, math.inf
    part = bits[: (n_words + 1) * width]
    value = _signed(_words(part, np.arange(n_words * width), width), width).astype(np.float64)
    table = value.reshape(n_words, width)
    spread = np.abs(table - table.mean(axis=0)).mean(axis=0)
    step = np.abs(table[2:] - table[:-2]).mean(axis=0)
    if not np.any(spread > 0):
        return 0, math.inf  # silence fits everywhere
    rough = np.divide(step, spread, out=np.full(width, math.inf), where=spread > 0)
    best = int(np.argmin(rough))
    if np.all(rough <= 2 * rough[best]):
        return 0, math.inf  # every alignment is as good
    # Quiet samples have several equal sign bits: starting later by some of them looks as smooth.
    # Only one more step to the front takes in a bit of the previous word.
    offset = best
    for _ in range(width - 1):
        if rough[(offset - 1) % width] > 2 * rough[best]:
            break
        offset = (offset - 1) % width
    # Samples shorter than their slot are followed by zeros, which belong to the end of the word.
    column = part[: n_words * width].reshape(n_words, width)
    empty = ~column.any(axis=0)
    for _ in range(width - 1):
        if not empty[offset]:
            break
        offset = (offset + 1) % width
    return offset, float(rough[best])


def _alternates(bits: np.ndarray, width: int) -> bool:
    """Do words of ``width`` bits come from two channels in turn, with the same sample in both or
    with half of the word or less in use?

    The other possibility is two shorter samples in one word.  Then all words are alike: left, right,
    left, right would be one smooth sequence.
    """
    n_words = min(len(bits) // width - 1, 600)
    if n_words < 16:
        return False
    used = np.flatnonzero(bits[: n_words * width].reshape(n_words, width).mean(axis=0) > 0.01)
    if not used.size:
        return False
    # Padding is a run of bits that are always 0; the word starts behind it.
    zeros = np.diff(np.append(used, used[0] + width)) - 1
    k = int(np.argmax(zeros))
    padded = zeros[k] >= width // 4
    start = int(used[(k + 1) % used.size]) if padded else find_alignment(bits, width)[0]
    value = _signed(_words(bits, start + width * np.arange(n_words), width), width).astype(np.float64)
    step = np.diff(value) ** 2
    even, odd = float(step[0::2].mean()), float(step[1::2].mean())
    if not padded:
        return min(even, odd) < 1e-6 * max(even, odd)  # every sample comes twice
    # Every other step is smaller if left and right are similar.  If they are not, samples two apart,
    # which are from the same channel, differ less than neighbours do.
    same = float(np.mean((value[2:] - value[:-2]) ** 2))
    chance = math.exp(3.2 / math.sqrt(n_words))  # the ratio of two such means that is likely to be chance
    return max(even, odd) > max(2.0, chance**2) * min(even, odd) or even + odd > 2 * max(1.5, chance) * same


class _Clocked(NamedTuple):
    bits: np.ndarray  # bool
    time: np.ndarray  # sampling instants (s)
    start: np.ndarray  # cell limits (s)
    stop: np.ndarray
    burst: np.ndarray  # index of the first bit of each run without a clock pause


def _show_bits(mode: Any, count: int) -> bool:
    return mode == "on" or (mode != "off" and count <= BIT_LIMIT)


@register
class I2sDecoder(Decoder):
    id = "i2s"
    name = "I\N{SUPERSCRIPT TWO}S audio"
    description = (
        "Serial audio with bit clock and data; the word select line is optional. Without it the word limits "
        "are found from the smoothness of the audio samples, but left and right cannot be told apart."
    )
    lines = (
        Line("sck", "Bit clock (SCK)"),
        Line("sd", "Data (SD)"),
        Line("ws", "Word select (WS)", optional=True),
    )
    options = (
        Option("format", "Format", I2S, choices=(I2S, LEFT, RIGHT), help="Needs word select"),
        Option(
            "word_bits",
            "Bits per sample",
            0,
            minimum=0,
            maximum=64,
            help="0 = automatic: all bits of a slot, or 16, 24 or 32 without word select",
        ),
        Option(
            "slot",
            "Clocks per slot",
            0,
            minimum=0,
            maximum=64,
            help="Only without word select: clocks from one sample to the next, 0 = automatic",
        ),
        Option(
            "offset",
            "First bit",
            -1,
            minimum=-1,
            maximum=63,
            help="Only without word select: clocks before the first word in the record or after a clock pause, "
            "-1 = automatic",
        ),
        Option("edge", "Data valid at", "Rising edge", choices=("Rising edge", "Falling edge")),
        Option("ws_invert", "Swap left and right", False),
        Option(
            "number_format", "Show samples as", "Signed", choices=("Signed", "Hexadecimal", "Volume (dBFS)")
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
        "data": "Sample (without word select)",
        "left": "Left sample",
        "right": "Right sample",
        "error": "Bad slot length",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        sck, sd = signals.get("sck"), signals.get("sd")
        if sck is None or sd is None or len(sck.edges) < 4:
            return []
        clocked = self._sample(sck, sd)
        if len(clocked.bits) < 2:
            return []
        out: list[Annotation] = []
        ws = signals.get("ws")
        if ws is not None:
            level = np.asarray(ws.level_at(clocked.time), dtype=bool)
            self._with_word_select(clocked, level, out)
        else:
            self._without_word_select(clocked, out)
        if _show_bits(self.opt["bits"], len(clocked.bits)):
            for a, b, v in zip(
                clocked.start.tolist(), clocked.stop.tolist(), clocked.bits.astype(int).tolist(), strict=True
            ):
                out.append(Annotation(a, b, "bit", "01"[v], "01"[v], v, "bits"))
        out.sort(key=lambda a: a.t_start)
        return out

    def _sample(self, sck: LogicSignal, sd: LogicSignal) -> _Clocked:
        """Read the data line at every active clock edge.  A cell lasts from one shifting edge
        to the next, except that a paused clock does not stretch it."""
        edges = sck.edges
        falling = self.opt["edge"] == "Falling edge"
        active = np.arange(0 if sck.initial == falling else 1, len(edges), 2)
        time = edges[active]
        if len(time) < 2:
            return _Clocked(np.empty(0, dtype=bool), time, time, time, np.empty(0, dtype=int))
        gaps = np.diff(time)
        period = float(np.median(gaps))
        # One more edge at both ends, so that every active edge has a neighbour.
        padded = np.concatenate((edges[:1] - period / 2, edges, edges[-1:] + period / 2))
        start = np.maximum(padded[active], time - period)
        stop = np.minimum(padded[active + 2], time + period)
        burst = np.concatenate(([0], np.flatnonzero(gaps > 2.5 * period) + 1))
        return _Clocked(np.asarray(sd.level_at(time), dtype=bool), time, start, stop, burst)

    def _emit(
        self,
        clocked: _Clocked,
        start: np.ndarray,
        width: int,
        kinds: np.ndarray | None,
        out: list[Annotation],
    ) -> None:
        """Annotate the samples at ``start``; ``kinds`` is True for left, None if unknown."""
        if not len(start):
            return
        raw = _words(clocked.bits, start, width)
        signed = _signed(raw, width).tolist()
        full_scale = 2.0 ** (width - 1)
        style = self.opt["number_format"]
        digits = (width + 3) // 4
        sides = ["data"] * len(start) if kinds is None else np.where(kinds, "left", "right").tolist()
        prefix = {"data": "", "left": "L ", "right": "R "}
        for a, b, v, s, side in zip(
            clocked.start[start].tolist(),
            clocked.stop[start + width - 1].tolist(),
            raw.tolist(),
            signed,
            sides,
            strict=True,
        ):
            if style == "Hexadecimal":
                text = f"0x{v:0{digits}X}"
            elif style == "Volume (dBFS)":
                text = f"{round(20 * math.log10(abs(s) / full_scale), 1) + 0.0:.1f} dBFS" if s else "silence"
            else:
                text = f"{s:+d}"
            text = prefix[side] + text
            out.append(Annotation(a, b, side, text, text, v, detail={"signed": s}))

    def _summary(
        self,
        clocked: _Clocked,
        lo: int,
        hi: int,
        slot: float,
        width: int,
        words: int,
        note: str,
        out: list[Annotation],
    ) -> None:
        """One frame annotation for an unbroken run of the clock."""
        seconds = float(clocked.time[hi - 1] - clocked.time[lo])
        clock = (hi - 1 - lo) / seconds if seconds > 0 else 0.0
        rate = clock / (2 * slot) if slot else 0.0
        text = f"{format_si(rate, 'Hz')} stereo, {width} of {slot:g} bits{note}"
        detail = {"sample_rate": rate, "bit_clock": clock, "slot": slot, "bits": width, "words": words}
        t0, t1 = float(clocked.start[lo]), float(clocked.stop[hi - 1])
        out.append(Annotation(t0, t1, "stream", text, format_si(rate, "Hz"), None, "frame", detail=detail))

    def _with_word_select(self, clocked: _Clocked, ws: np.ndarray, out: list[Annotation]) -> None:
        change = np.flatnonzero(np.diff(ws)) + 1  # first bit clocked with the new level
        if len(change) < 2:
            return
        length = np.diff(change)
        slot = int(np.median(length))
        width = min(int(_number(self.opt["word_bits"], 0, 0, 64)) or 64, slot, 64)
        kind = self.opt["format"]
        delay = 0 if kind in (LEFT, RIGHT) else 1  # Philips: the MSB comes one clock after the change
        begin, end = change[:-1] + delay, change[1:] + delay
        start = end - width if kind == RIGHT else begin
        wrong = length != slot
        usable = (length >= width) & (start + width <= len(ws))
        left = ws[change[:-1]] != (kind not in (LEFT, RIGHT))  # low = left with I2S, high = left otherwise
        if self.opt["ws_invert"]:
            left = ~left
        self._emit(clocked, start[usable], width, left[usable], out)
        for a, b, n in zip(
            change[:-1][wrong].tolist(), change[1:][wrong].tolist(), length[wrong].tolist(), strict=True
        ):
            text = f"Slot of {n} clocks, expected {slot}"
            t0, t1 = float(clocked.start[a]), float(clocked.start[b])
            out.append(Annotation(t0, t1, "error", text, "Slot", None, "warning", True))
        lo, hi = int(change[0]), int(change[-1])
        self._summary(clocked, lo, hi, slot, width, int(np.count_nonzero(usable)), "", out)

    def _without_word_select(self, clocked: _Clocked, out: list[Annotation]) -> None:
        width = int(_number(self.opt["word_bits"], 0, 0, 64))
        slot = int(_number(self.opt["slot"], 0, 0, 64))
        offset = int(_number(self.opt["offset"], -1, -1, 63))
        limits = np.append(clocked.burst, len(clocked.bits)).tolist()
        spans = list(itertools.pairwise(limits))
        longest = max(spans, key=lambda s: s[1] - s[0])
        sample = clocked.bits[longest[0] : longest[1]]

        if slot:
            candidates = [slot]
        elif width:
            candidates = sorted({width, *(w for w in _AUTO_WIDTHS if w > width)})
        else:
            candidates = list(_AUTO_WIDTHS)
        rough = [find_alignment(sample, w)[1] for w in candidates]
        # Two short words also look smooth when read as one long word: prefer the shorter one.
        slot = next(w for w, r in zip(candidates, rough, strict=True) if r <= 3 * min(rough))
        certain = min(rough) < 0.7
        # Half a slot looks smooth too if both channels carry the same or the second half is empty.
        if certain and 2 * slot in candidates and _alternates(sample, 2 * slot):
            slot *= 2
        width = min(width or slot, slot)

        for number, (lo, hi) in enumerate(spans):
            if offset >= 0:
                shift = offset
            elif number or not certain:
                shift = 0  # after a pause the clock starts with a word
            else:
                shift = find_alignment(clocked.bits[lo:hi], slot)[0]
            count = (hi - lo - shift - width) // slot + 1 if hi - lo >= shift + width else 0
            if not count:
                continue
            self._emit(clocked, lo + shift + slot * np.arange(count), width, None, out)
            note = "" if offset >= 0 or number or certain else ", word limits unknown"
            self._summary(clocked, lo, hi, slot, width, count, note, out)
