# SPDX-License-Identifier: GPL-3.0-or-later
"""UART / RS-232 / RS-485 decoder and the character framer used by MIDI, DMX512, LIN and Modbus."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register
from scopestudio.decoders.logic import (
    BITS_OPTION,
    FORMATS,
    STANDARD_BAUD_RATES,
    clean_options,
    crop,
    deglitch,
    format_sequence,
    format_value,
    invert,
    pulses,
    show_bits,
    snap_rate,
    sort_annotations,
    unit_interval,
)

PARITIES = ("none", "even", "odd", "mark", "space")


@dataclass(frozen=True)
class UartFormat:
    data_bits: int = 8
    parity: str = "none"
    stop_bits: float = 1.0
    msb_first: bool = False

    @property
    def payload(self) -> int:
        """Data and parity bits."""
        return self.data_bits + (self.parity != "none")

    @property
    def length(self) -> float:
        """Whole character in bit times."""
        return 1 + self.payload + self.stop_bits


@dataclass
class Chars:
    """Decoded characters as parallel arrays; times in seconds."""

    bit_time: float
    format: UartFormat
    start: np.ndarray = field(default_factory=lambda: np.empty(0))  # falling edge of the start bit
    value: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    levels: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=bool))  # data + parity
    parity_error: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    frame_error: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    is_break: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    low_end: np.ndarray = field(default_factory=lambda: np.empty(0))  # end of the first low pulse

    def __len__(self) -> int:
        return len(self.start)

    def select(self, index: np.ndarray | slice) -> Chars:
        """A subset of the characters."""
        columns = ("start", "value", "levels", "parity_error", "frame_error", "is_break", "low_end")
        return replace(self, **{name: getattr(self, name)[index] for name in columns})

    @property
    def data_start(self) -> np.ndarray:
        return self.start + self.bit_time

    @property
    def data_stop(self) -> np.ndarray:
        return self.start + (1 + self.format.data_bits) * self.bit_time

    @property
    def stop(self) -> np.ndarray:
        """Nominal end of the characters, at most the start of the next one; breaks end where the
        line goes high."""
        end = np.where(self.is_break, self.low_end, self.start + self.format.length * self.bit_time)
        end[:-1] = np.minimum(end[:-1], self.start[1:])
        return end


def _sample(
    signal: LogicSignal, falls: np.ndarray, rises: np.ndarray, bit_time: float, fmt: UartFormat
) -> Chars:
    payload = fmt.payload
    centres = falls[:, None] + (np.arange(1, payload + 1) + 0.5) * bit_time
    levels = np.asarray(signal.level_at(centres.ravel())).reshape(centres.shape)
    weights = 1 << np.arange(fmt.data_bits, dtype=np.int64)
    if fmt.msb_first:
        weights = weights[::-1]
    value = levels[:, : fmt.data_bits] @ weights
    parity_error = np.zeros(len(falls), dtype=bool)
    if fmt.parity != "none":
        ones = levels.sum(axis=1)
        parity_error = {
            "even": ones % 2 == 1,
            "odd": ones % 2 == 0,
            "mark": ~levels[:, -1],
            "space": levels[:, -1],
        }[fmt.parity]
    first_stop = falls + (payload + 1.5) * bit_time
    stop_low = (first_stop < signal.t_stop) & ~np.asarray(signal.level_at(first_stop))
    is_break = stop_low & (rises >= first_stop)
    frame_error = stop_low & ~is_break
    if fmt.stop_bits > 1:
        last_stop = falls + (payload + fmt.stop_bits + 0.5) * bit_time
        frame_error |= (last_stop < signal.t_stop) & ~np.asarray(signal.level_at(last_stop)) & ~is_break
    return Chars(
        bit_time=bit_time,
        format=fmt,
        start=falls,
        value=value,
        levels=levels,
        parity_error=parity_error & ~is_break,
        frame_error=frame_error,
        is_break=is_break,
        low_end=np.minimum(rises, signal.t_stop),
    )


def _follow(jump: list[int], first: int, limit: int | None = None) -> list[int]:
    """Indices visited when starting at ``first`` and always moving on to ``jump[i]``."""
    chain = []
    i, n = first, len(jump)
    while i < n and (limit is None or len(chain) < limit):
        chain.append(i)
        i = jump[i]
    return chain


def decode_chars(
    signal: LogicSignal,
    bit_time: float,
    fmt: UartFormat | None = None,
    *,
    align: bool = True,
) -> Chars:
    """Frame asynchronous characters on an idle-high line.

    Every character is timed from its own start edge and sampled in the bit centres.  If the
    record begins inside a character (no idle time before the first edge) and ``align`` is
    set, the start edge is chosen that leads to the fewest errors.  Characters cut off by the
    end of the record are dropped, and so is a low phase that may still become a break.
    """
    fmt = fmt or UartFormat()
    if not (math.isfinite(bit_time) and bit_time > 0):
        return Chars(math.nan, fmt)
    signal = deglitch(signal, 0.25 * bit_time)
    falls, rises = pulses(signal, False)
    keep = rises - falls >= 0.5 * bit_time  # anything shorter is not a start bit
    falls, rises = falls[keep], rises[keep]
    seen = (signal.t_stop - falls) / bit_time
    complete = seen > np.where(rises > signal.t_stop, fmt.payload + 1.5, fmt.payload + 0.5)
    falls, rises = falls[complete], rises[complete]
    if falls.size == 0:
        return Chars(bit_time, fmt)
    # A receiver looks for the next start bit from the middle of the first stop bit on.
    jump = np.searchsorted(falls, falls + (fmt.payload + 1.5) * bit_time).tolist()
    first = 0
    if align and falls[0] - signal.t_start < fmt.length * bit_time:
        candidates = int(np.searchsorted(falls, signal.t_start + fmt.length * bit_time))
        best = math.inf
        for candidate in range(min(candidates + 1, falls.size)):
            chain = _follow(jump, candidate, 64)
            trial = _sample(signal, falls[chain], rises[chain], bit_time, fmt)
            score = float(np.mean(trial.frame_error | trial.parity_error))
            if score < best - 1e-9:
                best, first = score, candidate
            if best == 0:
                break
    chain = _follow(jump, first)
    return _sample(signal, falls[chain], rises[chain], bit_time, fmt)


def _is_standard(rate: float) -> bool:
    return any(math.isclose(rate, s) for s in STANDARD_BAUD_RATES)


def _uncertainty(signal: LogicSignal, unit: float) -> float:
    """Relative error that the bit time ``unit`` may have, at most 0.2.

    A row of pulses is measured to one sample as a whole, so the longest one counts.  But the number
    of bits in a pulse is only known if the error does not add up to half a bit.
    """
    bits = np.rint(np.diff(signal.edges[:65536]) / unit)
    error = 0.2
    for _ in range(8):
        known = (bits >= 1) & (bits < 9.5) & (bits * error < 0.5)
        row = np.cumsum(~known)
        longest = float(np.bincount(row, np.where(known, bits, 0)).max()) if row.size else 0.0
        smaller = 1.05 * signal.dt / (max(longest, 1.0) * unit)
        if smaller >= error:
            break
        error = smaller
    return error


def detect_baud(signal: LogicSignal, fmt: UartFormat | None = None) -> float:
    """Baud rate of an idle-high UART line, NaN if it cannot be measured.

    The pulse widths give the rate only roughly if there are few of them and few samples per bit, so
    the standard rates in reach are compared by the characters they give.  They are also ambiguous when
    no pulse is one bit long (``0xF0`` repeated): multiples of the measured rate are taken into account
    too, but only those at which the record makes sense.
    """
    unit = unit_interval(signal)
    if not unit > 0:
        return math.nan
    fmt = fmt or UartFormat()
    measured = snap_rate(1 / unit)
    if _is_standard(measured):
        return measured
    spread = max(_uncertainty(signal, unit), 0.02)
    near = [r for r in STANDARD_BAUD_RATES if abs(r * unit - 1) <= spread]
    near.sort(key=lambda r: abs(r * unit - 1))
    multiples = [r for k in range(2, 10) if _is_standard(r := snap_rate(k / unit))]
    if not near and not multiples:
        return measured
    sample = crop(signal, signal.t_start, float(signal.edges[0]) + 2000 * unit)

    def bad(rate: float) -> float:
        """Share of the characters that are errors or breaks, in steps of a tenth."""
        chars = decode_chars(sample, 1 / rate, fmt)
        errors = chars.frame_error | chars.parity_error | chars.is_break
        return round(float(np.mean(errors)), 1) if len(chars) else 1.0

    best = min([*near, measured], key=bad)
    accepted = bad(best)
    if multiples and not (near and accepted <= 0.1):
        other = min(multiples, key=bad)
        if bad(other) <= min(accepted, 0.1):
            return other
    return float(best)


def bit_annotations(chars: Chars, mode: str, suffix: str = "") -> list[Annotation]:
    """Annotations for the ``bits`` row.  Start bits are always included, the rest depends on
    the ``bits`` option ``mode``."""
    row = "bits" + suffix
    t = chars.bit_time
    starts = chars.start.tolist()
    normal = (~chars.is_break).tolist()
    result = [
        Annotation(s, s + t, "start", "Start", "S", None, row)
        for s, ok in zip(starts, normal, strict=True)
        if ok
    ]
    fmt = chars.format
    if not show_bits(mode, len(chars) * fmt.payload):
        return result
    levels = chars.levels.astype(int).tolist()
    n = fmt.data_bits
    for s, stop, ok, bits in zip(starts, chars.stop.tolist(), normal, levels, strict=True):
        if not ok:
            continue
        result.extend(
            Annotation(s + (k + 1) * t, s + (k + 2) * t, "bit", str(b), str(b), b, row)
            for k, b in enumerate(bits[:n])
        )
        if fmt.payload > n:
            p = bits[n]
            result.append(Annotation(s + (n + 1) * t, s + (n + 2) * t, "parity", f"Parity {p}", "P", p, row))
        result.append(Annotation(s + (fmt.payload + 1) * t, stop, "stop", "Stop", "T", None, row))
    return result


def error_annotations(chars: Chars, suffix: str = "") -> list[Annotation]:
    """Parity errors, framing errors and breaks for the ``warning`` row."""
    row = "warning" + suffix
    t, fmt, stops = chars.bit_time, chars.format, chars.stop
    result = []
    for i in np.flatnonzero(chars.parity_error).tolist():
        s = float(chars.start[i]) + (1 + fmt.data_bits) * t
        result.append(Annotation(s, s + t, "parity_error", "Parity error", "PE", None, row, True))
    for i in np.flatnonzero(chars.frame_error).tolist():
        s = float(chars.start[i]) + (1 + fmt.payload) * t
        text = "Framing error: stop bit low"
        result.append(Annotation(s, float(stops[i]), "frame_error", text, "FE", None, row, True))
    for i in np.flatnonzero(chars.is_break).tolist():
        s, e = float(chars.start[i]), float(chars.low_end[i])
        text = f"Break ({(e - s) / t:.1f} bits)"
        result.append(Annotation(s, e, "break", text, "BRK", None, row, detail={"duration": e - s}))
    return result


@register
class UartDecoder(Decoder):
    id = "uart"
    name = "UART / RS-232 / RS-485"
    description = "Asynchronous serial, 5 to 9 data bits, with automatic baud rate"
    lines = (Line("tx", "TX", optional=True), Line("rx", "RX", optional=True))
    options = (
        Option("baud", "Baud rate", 0.0, minimum=0.0, maximum=50e6, unit="Bd", help="0 = automatic"),
        Option("data_bits", "Data bits", 8, (5, 6, 7, 8, 9)),
        Option("parity", "Parity", "none", PARITIES),
        Option("stop_bits", "Stop bits", 1.0, (1.0, 1.5, 2.0)),
        Option("bit_order", "Bit order", "lsb", ("lsb", "msb")),
        Option("inverted", "Inverted (RS-232 levels)", False, help="Idle low, as on an RS-232 connector"),
        Option("format", "Show data as", "ascii", FORMATS),
        Option(
            "packet_gap",
            "Packet gap",
            3.0,
            minimum=0.0,
            maximum=1e6,
            unit="characters",
            help="Idle time that ends a packet; 0 = no packets",
        ),
        BITS_OPTION,
    )
    trigger_events = {
        "start": "Start bit",
        "data": "Data byte",
        "packet": "Packet (value = first byte)",
        "parity_error": "Parity error",
        "frame_error": "Framing error",
        "break": "Break",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        opt = clean_options(self.options, self.opt)
        fmt = UartFormat(opt["data_bits"], opt["parity"], opt["stop_bits"], opt["bit_order"] == "msb")
        result: list[Annotation] = []
        used = [line.key for line in self.lines if signals.get(line.key) is not None]
        for number, key in enumerate(used):
            signal = signals[key]
            if opt["inverted"]:
                signal = invert(signal)
            baud = opt["baud"] or detect_baud(signal, fmt)
            if not baud > 0:
                continue
            chars = decode_chars(signal, 1 / baud, fmt)
            suffix = f"/{key}" if number else ""
            result += bit_annotations(chars, opt["bits"], suffix)
            result += error_annotations(chars, suffix)
            result += self._data(chars, key, opt["format"], suffix)
            if opt["packet_gap"] > 0:
                result += self._packets(chars, key, opt, suffix)
        return sort_annotations(result)

    @staticmethod
    def _data(chars: Chars, line: str, fmt: str, suffix: str) -> list[Annotation]:
        bits, row = chars.format.data_bits, "data" + suffix
        ok = ~chars.is_break
        texts: dict[int, tuple[str, str]] = {
            v: format_value(v, bits, fmt) for v in np.unique(chars.value[ok]).tolist()
        }
        bad = (chars.parity_error | chars.frame_error)[ok].tolist()
        return [
            Annotation(s, e, "data", *texts[v], v, row, b, {"line": line})
            for s, e, v, b in zip(
                chars.data_start[ok].tolist(),
                chars.data_stop[ok].tolist(),
                chars.value[ok].tolist(),
                bad,
                strict=True,
            )
        ]

    @staticmethod
    def _packets(chars: Chars, line: str, opt: dict, suffix: str) -> list[Annotation]:
        ok = ~chars.is_break
        start, value = chars.start[ok], chars.value[ok]
        if start.size == 0:
            return []
        stop = chars.stop[ok]
        bad = (chars.parity_error | chars.frame_error)[ok]
        gap = opt["packet_gap"] * chars.format.length * chars.bit_time
        first = np.concatenate(([0], np.flatnonzero(start[1:] - stop[:-1] > gap) + 1))
        last = np.append(first[1:], start.size)
        result = []
        for a, b in zip(first.tolist(), last.tolist(), strict=True):
            data = value[a:b].tolist()
            text = format_sequence(data, chars.format.data_bits, opt["format"])
            noun = "byte" if len(data) == 1 else "bytes"
            result.append(
                Annotation(
                    float(start[a]),
                    float(stop[b - 1]),
                    "packet",
                    f"{text} ({len(data)} {noun})",
                    text,
                    data[0],
                    "frame" + suffix,
                    bool(bad[a:b].any()),
                    {"line": line, "data": data, "baud": 1 / chars.bit_time},
                )
            )
        return result
