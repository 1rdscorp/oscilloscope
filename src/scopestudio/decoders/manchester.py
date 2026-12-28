# SPDX-License-Identifier: GPL-3.0-or-later
"""Manchester and other biphase line codes.

All five codes share one property: edges lie on a half-bit grid, and every second grid
point always carries one.  Two neighbouring edges are therefore one or two half bits apart,
and an interval of two half bits can only run between guaranteed edges.  That is what fixes
the bit phase; no preamble is needed.  Everything is computed on whole arrays.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from scopestudio.core.units import format_si
from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register

IEEE = "IEEE 802.3"
THOMAS = "G.E. Thomas"
MARK = "Biphase mark"
SPACE = "Biphase space"
DIFFERENTIAL = "Differential"

#: Above this number of bits the single bit cells are left out unless they are asked for:
#: they would be far narrower than a pixel and cost more time than the decoding itself.
BIT_LIMIT = 20_000


def _number(value: Any, default: float, low: float, high: float) -> float:
    """``value`` as a float limited to ``low .. high``; anything unusable becomes ``default``."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(max(number, low), high) if math.isfinite(number) else default


def parse_bits(text: Any) -> bytes:
    """``"1010 1011"``, ``"0b1101"`` or ``"0xD5"`` -> one byte (0 or 1) per bit, first bit first.

    Hex digits stand for four bits each, most significant first.  Unusable text gives ``b""``.
    """
    digits = str(text).strip().lower().replace(" ", "").replace("_", "")
    try:
        if digits.startswith("0x"):
            digits = "".join(f"{int(c, 16):04b}" for c in digits[2:])
        elif digits.startswith("0b"):
            digits = digits[2:]
    except ValueError:
        return b""
    return bytes(int(c) for c in digits) if digits and set(digits) <= {"0", "1"} else b""


def _remove_glitches(edges: np.ndarray, shortest: float) -> np.ndarray:
    """Drop pulses shorter than ``shortest`` seconds without changing the levels around them."""
    if len(edges) < 2:
        return edges
    first = np.concatenate(([True], np.diff(edges) >= shortest))
    size = np.diff(np.append(np.flatnonzero(first), len(edges)))
    return edges[np.flatnonzero(first)[size % 2 == 1]]


def _estimate_half_bit(widths: np.ndarray) -> float:
    """Half-bit time in seconds, or 0.0 if there is nothing to measure.

    The best candidate explains the most intervals as one or two half bits.  Glitches and
    idle gaps are outliers that no candidate explains, so they do not matter.
    """
    w = np.sort(widths[:200_000])
    w = w[w > 0]
    if len(w) < 2:
        return 0.0
    candidates = np.geomspace(w[0], w[-1], 400)

    def count(low: float, high: float) -> np.ndarray:
        return np.searchsorted(w, candidates * high) - np.searchsorted(w, candidates * low)

    singles = count(0.75, 1.25)
    # With a single cluster of widths "one half bit each" is preferred over "two each".
    score = (singles + count(1.6, 2.4)) * (singles > 0) + singles / (len(w) + 1)
    # Several neighbouring candidates see the same intervals: take the middle one.
    best = np.flatnonzero(score >= score.max() - 1e-9)
    h = float(candidates[best[len(best) // 2]])
    # The widths are whole samples if the edges are steep.  Only their mean is exact.
    for _ in range(2):
        one, two = w[(w > 0.6 * h) & (w < 1.5 * h)], w[(w >= 1.5 * h) & (w < 2.5 * h)]
        if len(one) + len(two):
            h = float((one.sum() + two.sum()) / (len(one) + 2 * len(two)))
    return h


def _show_bits(mode: Any, count: int) -> bool:
    return mode == "on" or (mode != "off" and count <= BIT_LIMIT)


@register
class ManchesterDecoder(Decoder):
    id = "manchester"
    name = "Manchester / biphase"
    description = (
        "Manchester (IEEE 802.3 and G.E. Thomas), biphase mark/space and differential Manchester. "
        "The bit rate is measured. Words can start after a sync pattern."
    )
    lines = (Line("data", "Data"),)
    options = (
        Option(
            "code",
            "Line code",
            IEEE,
            choices=(IEEE, THOMAS, MARK, SPACE, DIFFERENTIAL),
            help="IEEE 802.3: rising mid-bit edge = 1. Thomas: falling = 1. Biphase mark: extra "
            "mid-bit edge = 1. Differential (802.5): edge at the bit start = 0.",
        ),
        Option("bitrate", "Bit rate", 0.0, minimum=0.0, maximum=50e6, unit="bit/s", help="0 = automatic"),
        Option(
            "tolerance",
            "Timing tolerance",
            25.0,
            minimum=5.0,
            maximum=25.0,
            unit="%",
            help="Largest deviation of an edge interval, in percent of a bit",
        ),
        Option("word_bits", "Bits per word", 8, minimum=1, maximum=64),
        Option("order", "Bit order", "MSB first", choices=("MSB first", "LSB first")),
        Option(
            "sync",
            "Sync pattern",
            "",
            help="Bits in the order of transmission, e.g. 10101011 or 0xAB. Words start after it. "
            "Empty = words start at the first bit of each burst",
        ),
        Option("skip", "Skip bits", 0, minimum=0, maximum=4096, help="Ignored at the start of each burst"),
        Option(
            "frame_words",
            "Words per frame",
            0,
            minimum=0,
            maximum=65536,
            help="After that many words the next sync pattern is searched; 0 = until the burst ends",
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
        "data": "Data word",
        "sync": "Sync pattern",
        "frame": "Start of a burst",
        "error": "Code violation",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        signal = signals.get("data")
        if signal is None or len(signal.edges) < 3:
            return []
        rate = _number(self.opt["bitrate"], 0.0, 0.0, 1e9)
        half = 0.5 / rate if rate > 0 else _estimate_half_bit(np.diff(signal.edges))
        if half <= 0:
            return []
        edges = _remove_glitches(signal.edges, 0.3 * half)
        if len(edges) < 3:
            return []

        out: list[Annotation] = []
        bits, start, stop, segment = self._bits(signal, edges, half, out)
        if len(bits):
            self._words(bits, start, stop, segment, out)
        out.sort(key=lambda a: a.t_start)
        return out

    def _bits(
        self, signal: LogicSignal, edges: np.ndarray, half: float, out: list[Annotation]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Bit values, cell limits (seconds) and the number of the unbroken run each bit is in."""
        ratio = np.diff(edges) / half
        margin = _number(self.opt["tolerance"], 25.0, 5.0, 25.0) / 50.0
        units = np.where(np.abs(ratio - 1) <= margin, 1, np.where(np.abs(ratio - 2) <= margin, 2, 0))

        n = len(edges)
        position = np.concatenate(([0], np.cumsum(units)))
        starts = np.concatenate(([True], units == 0))
        # An interval of two half bits must start at a guaranteed edge.  When two of them in
        # one burst disagree about the phase, the code is violated: start again at the later.
        long = np.flatnonzero(units == 2)
        phase = position[long] & 1
        burst = np.cumsum(starts)[long]
        slipped = np.flatnonzero((np.diff(phase) != 0) & (np.diff(burst) == 0)) + 1
        starts[long[slipped]] = True
        segment = np.cumsum(starts) - 1
        # Without any long interval the first edge of the run is taken as a guaranteed one.
        segment_phase = position[starts] & 1
        segment_phase[segment[long]] = phase
        clock = np.flatnonzero((position & 1) == segment_phase[segment])

        for t0, t1 in zip(edges[long[slipped]].tolist(), edges[long[slipped] + 1].tolist(), strict=True):
            out.append(Annotation(t0, t1, "error", "Code violation", "Viol", None, "warning", True))
        broken = np.flatnonzero((units == 0) & (ratio < 2 + margin))
        for t0, t1 in zip(edges[broken].tolist(), edges[broken + 1].tolist(), strict=True):
            out.append(Annotation(t0, t1, "error", "Bad bit timing", "Time", None, "warning", True))

        t = edges[clock]
        run = segment[clock]
        joined = np.flatnonzero(np.diff(run) == 0)  # clock edges with a successor in the same run
        code = self.opt["code"]
        if code in (MARK, SPACE, DIFFERENTIAL):
            extra = np.diff(clock)[joined] == 2
            bits = extra if code == MARK else ~extra
            run = run[joined]
            begin, end = t[joined], t[joined + 1]
            if code == DIFFERENTIAL:  # the cell is centred on the later clock edge
                begin, end = (begin + end) / 2, end + half
        else:
            level = (np.arange(n) % 2 == 0) != signal.initial  # level after each edge
            bits = ~level[clock] if code == THOMAS else level[clock]
            begin, end = t - half, t + half
            middle = (t[:-1] + t[1:]) / 2
            begin[1:] = np.maximum(begin[1:], middle)
            begin[joined + 1] = middle[joined]
            end[joined] = middle[joined]
        end[:-1] = np.minimum(end[:-1], begin[1:])
        return bits, begin, end, run

    def _words(
        self,
        bits: np.ndarray,
        start: np.ndarray,
        stop: np.ndarray,
        segment: np.ndarray,
        out: list[Annotation],
    ) -> None:
        width = int(_number(self.opt["word_bits"], 8, 1, 64))
        skip = int(_number(self.opt["skip"], 0, 0, 1 << 20))
        limit = int(_number(self.opt["frame_words"], 0, 0, 1 << 30)) or 1 << 62
        sync = parse_bits(self.opt["sync"])
        t0, t1 = start.tolist(), stop.tolist()

        if _show_bits(self.opt["bits"], len(bits)):
            for a, b, v in zip(t0, t1, bits.astype(int).tolist(), strict=True):
                out.append(Annotation(a, b, "bit", "01"[v], "01"[v], v, "bits"))

        stream = bits.astype(np.uint8).tobytes()
        first_bits = np.flatnonzero(np.concatenate(([True], np.diff(segment) != 0)))
        limits = np.append(first_bits, len(bits)).tolist()
        word_starts: list[np.ndarray] = []
        for lo, hi in itertools.pairwise(limits):
            if hi - lo < 2:
                continue
            seconds = t1[hi - 1] - t0[lo]
            n_words = 0
            at = lo + skip
            while at < hi:
                if sync:
                    found = stream.find(sync, at, hi)
                    if found < 0:
                        break
                    at = found + len(sync)
                    out.append(Annotation(t0[found], t1[at - 1], "sync", "Sync", "S"))
                count = min((hi - at) // width, limit)
                word_starts.append(at + width * np.arange(count))
                n_words += count
                at += count * width
                if count < limit and at < hi:
                    text = f"Incomplete word: {hi - at} of {width} bits"
                    out.append(Annotation(t0[at], t1[hi - 1], "partial", text, "?", None, "data"))
                if count < limit or not sync:
                    break
            rate = (hi - lo) / seconds if seconds > 0 else 0.0
            out.append(
                Annotation(
                    t0[lo],
                    t1[hi - 1],
                    "frame",
                    f"{hi - lo} bits, {n_words} words, {format_si(rate, 'bit/s')}",
                    f"{n_words} words",
                    None,
                    "frame",
                    detail={"bits": hi - lo, "words": n_words, "bitrate": rate},
                )
            )

        index = np.concatenate(word_starts) if word_starts else np.empty(0, dtype=np.int64)
        if not len(index):
            return
        weights = np.uint64(1) << np.arange(width, dtype=np.uint64)
        if self.opt["order"] != "LSB first":
            weights = weights[::-1]
        values = bits[index[:, None] + np.arange(width)].astype(np.uint64) @ weights
        digits = (width + 3) // 4
        for a, b, v in zip(
            start[index].tolist(), stop[index + width - 1].tolist(), values.tolist(), strict=True
        ):
            text = f"{v:0{digits}X}"
            out.append(Annotation(a, b, "data", "0x" + text, text, v))
