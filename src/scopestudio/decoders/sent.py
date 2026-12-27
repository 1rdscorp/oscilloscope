# SPDX-License-Identifier: GPL-3.0-or-later
"""SENT (SAE J2716), the one-wire sensor bus of the car industry.

Information is in the time between falling edges, counted in ticks of nominally 3-90 us:
a calibration pulse of 56 ticks, then nibbles of 12 + value ticks (status, up to eight data
nibbles, CRC) and optionally a pause pulse.  Two bits of the status nibble carry a slow
serial message that is spread over 16 (short) or 18 (enhanced) frames.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

import numpy as np

from scopestudio.core.units import format_si
from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register

CRC_AUTO = "Automatic"
CRC_RECOMMENDED = "Recommended (2010)"
CRC_LEGACY = "Legacy (2008)"
CRC_STATUS = "With status nibble (TLE4998)"
CRC_OFF = "Do not check"

_CRC4_TABLE = (0, 13, 7, 10, 14, 3, 9, 4, 1, 12, 6, 11, 15, 2, 8, 5)  # x^4 + x^3 + x^2 + 1
_SYNC_TICKS = 56
_MIN_DATA, _MAX_DATA = 1, 8


def _number(value: Any, default: float, low: float, high: float) -> float:
    """``value`` as a float limited to ``low .. high``; anything unusable becomes ``default``."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(max(number, low), high) if math.isfinite(number) else default


def crc4_legacy(nibbles: Iterable[int]) -> int:
    """CRC-4 of J2716 FEB2008 and before (seed 5, no final zero nibble)."""
    crc = 5
    for nibble in nibbles:
        crc = nibble ^ _CRC4_TABLE[crc]
    return crc


def crc4_recommended(nibbles: Iterable[int]) -> int:
    """CRC-4 of J2716 JAN2010: as before, then one more zero nibble."""
    return _CRC4_TABLE[crc4_legacy(nibbles)]


def crc4_with_status(status: int, nibbles: Iterable[int]) -> int:
    """The variant of Infineon's TLE4998S: seed 5, status nibble included."""
    crc = 5
    for nibble in (status, *nibbles):
        crc = _CRC4_TABLE[crc ^ nibble]
    return crc


def crc6_enhanced(bits: Iterable[int]) -> int:
    """CRC-6 of the enhanced serial message: x^6 + x^4 + x^3 + 1, seed 0x15, six zero bits appended.

    ``bits`` are the 24 status bits of frames 7 to 18, bit 2 before bit 3 of each frame.
    """
    crc = 0x15
    for bit in (*bits, 0, 0, 0, 0, 0, 0):
        crc = (crc << 1) | bit
        if crc & 0x40:
            crc ^= 0x59
    return crc


def _crc_ok(mode: str, status: int, data: Sequence[int], crc: int) -> bool:
    if mode == CRC_RECOMMENDED:
        return crc == crc4_recommended(data)
    if mode == CRC_LEGACY:
        return crc == crc4_legacy(data)
    if mode == CRC_STATUS:
        return crc == crc4_with_status(status, data)
    return True


@register
class SentDecoder(Decoder):
    id = "sent"
    name = "SENT (SAE J2716)"
    description = (
        "Single-edge nibble transmission of automotive sensors: tick time, number of nibbles, CRC variant "
        "and pause pulse are detected. Fast channel, short and enhanced serial messages."
    )
    lines = (Line("data", "SENT"),)
    options = (
        Option(
            "tick_us",
            "Tick time",
            0.0,
            minimum=0.0,
            maximum=200.0,
            unit="\N{MICRO SIGN}s",
            help="0 = automatic",
        ),
        Option("nibbles", "Data nibbles", 0, minimum=0, maximum=_MAX_DATA, help="0 = automatic"),
        Option(
            "crc",
            "CRC",
            CRC_AUTO,
            choices=(CRC_AUTO, CRC_RECOMMENDED, CRC_LEGACY, CRC_STATUS, CRC_OFF),
        ),
        Option("serial", "Serial message", "Automatic", choices=("Automatic", "Short", "Enhanced", "Off")),
        Option(
            "signal2_reversed",
            "Signal 2 low nibble first",
            True,
            help="Frames with six data nibbles often hold two 12-bit signals. "
            "Many sensors send the second one with its least significant nibble first",
        ),
        Option("invert", "Inverted input", False, help="For signals taken behind an inverting stage"),
    )
    trigger_events = {
        "data": "Fast channel value",
        "status": "Status nibble",
        "serial": "Serial message (data)",
        "error": "CRC or framing error",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        signal = signals.get("data")
        if signal is None:
            return []
        edges = signal.rising if self.opt["invert"] else signal.falling
        if len(edges) < 5:
            return []
        period = np.diff(edges)
        tick, syncs = self._find_syncs(period)
        if not len(syncs):
            return []
        out: list[Annotation] = []
        frames = self._frames(edges, period, syncs, tick, signal.dt, out)
        if self.opt["serial"] != "Off":
            self._serial(frames, out)
        out.sort(key=lambda a: a.t_start)
        return out

    def _find_syncs(self, period: np.ndarray) -> tuple[float, np.ndarray]:
        """Tick time (seconds) and the indices of all calibration pulses in ``period``.

        A calibration pulse is recognised by what follows it: at least three nibbles that are
        valid when measured with its own length.
        """
        tick = _number(self.opt["tick_us"], 0.0, 0.0, 1e3) * 1e-6
        ratio = np.full((3, len(period)), np.inf)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for k in range(3):
                ratio[k, : len(period) - 1 - k] = (
                    period[k + 1 :] / period[: len(period) - 1 - k] * _SYNC_TICKS
                )
        plausible = np.all((ratio > 11.4) & (ratio < 27.6), axis=0)
        candidates = np.flatnonzero(plausible)
        if not len(candidates):
            return tick, candidates
        ticks = period[candidates] / _SYNC_TICKS
        if tick <= 0:
            # A long nibble followed by short ones looks like a calibration pulse with half the
            # tick, so the longest tick time that occurs regularly is the right one.
            order = np.sort(ticks)
            near = np.searchsorted(order, order * 1.1) - np.searchsorted(order, order / 1.1)
            common = order[near >= max(1.0, 0.3 * near.max())]
            tick = float(np.median(order[(order > common[-1] / 1.2) & (order < common[-1] * 1.1)]))
        candidates = candidates[(ticks > tick * 0.75) & (ticks < tick * 1.3)]
        if len(candidates):
            # A damaged nibble right behind it must not hide a calibration pulse.  Its length is
            # known now, and one good nibble tells it from a pause pulse of the same length.
            usual = float(np.median(period[candidates]))
            same = np.abs(period - usual) < 1.5 * usual / _SYNC_TICKS
            more = np.flatnonzero(same & (ratio[0] > 11.4) & (ratio[0] < 27.6))
            candidates = np.union1d(candidates, more)
        return tick, candidates

    def _layout(self, nibbles: np.ndarray, count: np.ndarray, first: np.ndarray) -> tuple[int, str]:
        """Number of data nibbles and CRC variant, chosen by what makes the most frames valid."""
        wanted = int(_number(self.opt["nibbles"], 0, 0, _MAX_DATA))
        mode = str(self.opt["crc"])
        modes = (CRC_RECOMMENDED, CRC_LEGACY, CRC_STATUS) if mode == CRC_AUTO else (mode,)
        usual = np.bincount(count).argsort()[::-1][:2] if len(count) else np.empty(0, dtype=int)
        sizes = [wanted] if wanted else [int(c) - k for c in usual for k in (2, 3)]
        sizes = [s for s in dict.fromkeys(sizes) if _MIN_DATA <= s <= _MAX_DATA] or [6]
        # A few hundred frames decide as well as all of them.  A later layout must win clearly,
        # because one frame in sixteen has a matching CRC by chance.
        sample = [nibbles[a : a + c].tolist() for a, c in zip(first[:300], count[:300], strict=True)]
        best, choice = -float(len(sample)) - 1, (sizes[0], modes[0])
        for size in sizes:
            frames = [f for f in sample if len(f) in (size + 2, size + 3) and min(f[: size + 2]) >= 0]
            for m in modes:
                good = sum(_crc_ok(m, f[0], f[1 : size + 1], f[size + 1]) for f in frames)
                if good > best + 0.1 * len(sample):
                    best, choice = good, (size, m)
        return choice if mode == CRC_AUTO else (choice[0], mode)

    def _frames(
        self,
        edges: np.ndarray,
        period: np.ndarray,
        syncs: np.ndarray,
        tick: float,
        dt: float,
        out: list[Annotation],
    ) -> list[tuple[float, float, int, int]]:
        """Decode the fast channel.  Returns (start, stop, status, frame number) of good frames;
        the numbers have a gap where a frame was lost."""
        # Every period is measured with the calibration pulse in front of it.
        owner = np.maximum(np.searchsorted(syncs, np.arange(len(period)), side="right") - 1, 0)
        ticks = period * _SYNC_TICKS / period[syncs][owner]
        nibbles = np.where((ticks > 11.4) & (ticks < 27.6), np.clip(np.rint(ticks) - 12, 0, 15), -1).astype(
            int
        )
        following = np.append(syncs[1:], len(period))
        count = following - syncs - 1
        complete = np.append(np.ones(len(syncs) - 1, dtype=bool), False)
        known = complete if len(syncs) > 1 else ~complete  # a single frame must do if there is no other
        size, crc_mode = self._layout(nibbles, count[known], syncs[known] + 1)

        t = edges.tolist()
        digits = nibbles.tolist()
        length = period.tolist()
        good: list[tuple[float, float, int, int]] = []
        previous = 0.0
        number = lost = 0
        for s, n, whole in zip(syncs.tolist(), count.tolist(), complete.tolist(), strict=True):
            number += 1 + lost
            lost = 0
            own_tick = length[s] / _SYNC_TICKS
            out.append(
                Annotation(
                    t[s],
                    t[s + 1],
                    "sync",
                    f"Sync, tick {format_si(own_tick, 's')}",
                    "Sync",
                    None,
                    "bits",
                    detail={"tick": own_tick},
                )
            )
            # J2716: consecutive calibration pulses may differ by 1/64.  Allow for sampling, too.
            limit = length[s] / 64 + 2 * dt
            if previous and abs(length[s] - previous) > limit:
                change = (length[s] / previous - 1) * 100
                text = f"Calibration pulse changed by {change:+.1f} %"
                out.append(Annotation(t[s], t[s + 1], "error", text, "Cal", None, "warning", True))
            previous = length[s] if n <= _MAX_DATA + 3 else 0.0  # not across a gap

            values = digits[s + 1 : s + 1 + min(n, size + 2)]
            valid = len(values) == size + 2 and min(values) >= 0
            for i, v in enumerate(values):
                a, b = t[s + 1 + i], t[s + 2 + i]
                if v < 0:
                    if whole:
                        text = f"Bad nibble length ({length[s + 1 + i] / own_tick:.1f} ticks)"
                        out.append(Annotation(a, b, "error", text, "Len", None, "warning", True))
                    break
                if i == 0:
                    out.append(Annotation(a, b, "status", f"Status: {v:04b}", f"{v:X}", v, "bits"))
                elif i <= size:
                    out.append(Annotation(a, b, "nibble", f"D{i}: {v:X}", f"{v:X}", v, "bits"))
            if not valid:
                if whole and len(values) < size + 2 and min(values, default=0) >= 0:
                    text = f"Frame has {len(values)} instead of {size + 2} nibbles"
                    out.append(
                        Annotation(t[s + 1], t[s + 1 + n], "error", text, "Short", None, "warning", True)
                    )
                continue

            status, data, crc = values[0], values[1:-1], values[-1]
            end = s + size + 3  # index of the edge that ends the CRC nibble
            ok = _crc_ok(crc_mode, status, data, crc)
            out.append(
                Annotation(
                    t[end - 1],
                    t[end],
                    "crc",
                    f"CRC: {crc:X}" + ("" if ok else " wrong"),
                    f"{crc:X}",
                    crc,
                    "bits",
                    not ok,
                )
            )
            if not ok:
                out.append(Annotation(t[end - 1], t[end], "error", "CRC error", "CRC", None, "warning", True))
            if n > size + 2 and whole:
                pause = length[end] / own_tick
                out.append(
                    Annotation(t[end], t[end + 1], "pause", f"Pause {pause:.0f} ticks", "P", None, "bits")
                )
                if n > size + 3:
                    lost = 1  # most likely the calibration pulse of the next frame was not found
                    text = f"{n - size - 3} unexpected pulses"
                    out.append(
                        Annotation(t[end + 1], t[s + 1 + n], "error", text, "Extra", None, "warning", True)
                    )
            out.append(self._fast_channel(t[s + 2], t[end - 1], data, ok, crc_mode, own_tick))
            if ok:
                good.append((t[s], t[end], status, number))
        return good

    def _fast_channel(
        self, t0: float, t1: float, data: list[int], ok: bool, crc_mode: str, tick: float
    ) -> Annotation:
        value = 0
        for nibble in data:
            value = value << 4 | nibble
        detail: dict[str, Any] = {"nibbles": data, "crc_mode": crc_mode, "tick": tick}
        text = short = f"0x{value:0{len(data)}X}"
        if len(data) == 6:
            second = data[:2:-1] if self.opt["signal2_reversed"] else data[3:]
            signal1 = value >> 12
            signal2 = second[0] << 8 | second[1] << 4 | second[2]
            detail |= {"signal1": signal1, "signal2": signal2}
            text += f"  S1 {signal1}  S2 {signal2}"
        return Annotation(t0, t1, "data", text, short, value, "data", not ok, detail)

    def _serial(self, frames: list[tuple[float, float, int, int]], out: list[Annotation]) -> None:
        """Assemble slow messages from status bits 3 (start pattern) and 2 (data)."""
        mode = self.opt["serial"]
        start_bits = "".join("1" if f[2] & 8 else "0" for f in frames)
        data_bits = [f[2] >> 2 & 1 for f in frames]
        numbers = [f[3] for f in frames]
        i = 0
        while i < len(frames):
            message = None
            if mode != "Short" and start_bits.startswith("1111110", i):
                message = _enhanced_message(start_bits[i : i + 18], data_bits[i : i + 18])
            if message is None and mode != "Enhanced" and start_bits.startswith("1" + "0" * 15, i):
                message = _short_message(data_bits[i : i + 16])
            if message is None:
                i += 1
                continue
            # A lost frame shifts all later bits, so the message must be unbroken.
            last = i + message.frames - 1
            if numbers[last] - numbers[i] != message.frames - 1:
                i += 1
                continue
            text = f"Serial ID 0x{message.id:X} = 0x{message.value:0{message.digits}X}"
            short = f"{message.id:X}:{message.value:0{message.digits}X}"
            if not message.ok:
                text += " (CRC error)"
            detail = {"id": message.id, "format": message.format}
            t0, t1 = frames[i][0], frames[last][1]
            out.append(
                Annotation(t0, t1, "serial", text, short, message.value, "frame", not message.ok, detail)
            )
            i = last + 1


def _int(bits: Sequence[int]) -> int:
    value = 0
    for bit in bits:
        value = value << 1 | bit
    return value


class _Message(NamedTuple):
    frames: int  # number of SENT frames the message is spread over
    id: int
    value: int
    digits: int  # hex digits of the value
    ok: bool
    format: str


def _short_message(data: list[int]) -> _Message:
    """4-bit ID, 8-bit data, 4-bit CRC (either CRC revision)."""
    word = _int(data)
    nibbles = (word >> 12, word >> 8 & 15, word >> 4 & 15)
    ok = word & 15 in (crc4_recommended(nibbles), crc4_legacy(nibbles))
    return _Message(16, word >> 12, word >> 4 & 0xFF, 2, ok, "short")


def _enhanced_message(start: str, data: list[int]) -> _Message | None:
    """12-bit data with 8-bit ID, or 16-bit data with 4-bit ID, and a 6-bit CRC."""
    if len(start) < 18 or start[12] != "0" or start[17] != "0":
        return None
    side = [int(c) for c in start]
    interleaved = [b for pair in zip(data[6:], side[6:], strict=True) for b in pair]
    ok = crc6_enhanced(interleaved) == _int(data[:6])
    high, low, value = _int(side[8:12]), _int(side[13:17]), _int(data[6:])
    if side[7]:
        return _Message(18, high, low << 12 | value, 4, ok, "enhanced, 16-bit data")
    return _Message(18, high << 4 | low, value, 3, ok, "enhanced, 12-bit data")
