# SPDX-License-Identifier: GPL-3.0-or-later
"""Infrared remote controls: NEC and RC-5.

Both decoders accept the 30-60 kHz carrier itself (a photodiode in front of the remote) as
well as the demodulated output of a receiver module, which is normally active low.  The
signal is first reduced to *marks* (carrier present) and spaces.

The tables of RC-5 systems and commands follow the ``ir_rc5`` decoder of libsigrokdecode
(GPL-2.0-or-later, copyright 2014 Uwe Hermann).
"""

from __future__ import annotations

import itertools
import math
from typing import Any, NamedTuple

import numpy as np

from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register

POLARITIES = ("Automatic", "Active low", "Active high")

_CARRIER_PULSE = 45e-6  # longest pulse or gap inside a burst of carrier (s)
_SHORTEST_MARK = 100e-6  # shorter pulses are noise (s)


def _number(value: Any, default: float, low: float, high: float) -> float:
    """``value`` as a float limited to ``low .. high``; anything unusable becomes ``default``."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(max(number, low), high) if math.isfinite(number) else default


class Marks(NamedTuple):
    """Times in which the transmitter is on, in seconds."""

    start: np.ndarray
    stop: np.ndarray
    carrier: float  # Hz, 0 = the signal was already demodulated
    quiet_from: float  # start of the space in front of the first mark
    quiet_until: float  # end of the space after the last mark


def _remove_glitches(edges: np.ndarray, shortest: float) -> np.ndarray:
    """Drop pulses shorter than ``shortest`` seconds without changing the levels around them."""
    if len(edges) < 2:
        return edges
    first = np.concatenate(([True], np.diff(edges) >= shortest))
    size = np.diff(np.append(np.flatnonzero(first), len(edges)))
    return edges[np.flatnonzero(first)[size % 2 == 1]]


def _longest_level(signal: LogicSignal, edges: np.ndarray) -> bool:
    """The level of the longest quiet time, i.e. the idle level."""
    bounds = np.concatenate(([min(signal.t_start, edges[0])], edges, [max(signal.t_stop, edges[-1])]))
    return bool(np.argmax(np.diff(bounds)) % 2 == 0) == bool(signal.initial)


def find_marks(signal: LogicSignal, polarity: str = "Automatic") -> Marks:
    """Remove the carrier, if there is one, and return the marks."""
    edges = signal.edges
    empty = Marks(np.empty(0), np.empty(0), 0.0, signal.t_start, signal.t_stop)
    if len(edges) < 2:
        return empty
    width = np.diff(edges)
    if np.count_nonzero(width < _CARRIER_PULSE) > len(width) / 2:
        return _demodulate(signal, width) or empty

    edges = _remove_glitches(edges, _SHORTEST_MARK)
    if len(edges) < 2:
        return empty
    if polarity == "Automatic":
        active = not _longest_level(signal, edges)
    else:
        active = polarity == "Active high"
    # Marks begin at the edges that lead to the active level.
    first = 0 if signal.initial != active else 1
    start, stop = edges[first::2], edges[first + 1 :: 2]
    quiet_from = float(edges[0]) if first else signal.t_start
    quiet_until = float(start[-1]) if len(start) > len(stop) else signal.t_stop
    return Marks(start[: len(stop)], stop, 0.0, quiet_from, quiet_until)


def _demodulate(signal: LogicSignal, width: np.ndarray) -> Marks | None:
    """Join carrier cycles.  A mark ends one full cycle after its last cycle began."""
    edges = signal.edges
    if len(edges) < 4:
        return None
    cycles = edges[2:] - edges[:-2]
    inside = (width[:-1] < _CARRIER_PULSE) & (width[1:] < _CARRIER_PULSE)
    if not np.any(inside):
        return None
    cycle = float(np.median(cycles[inside]))
    first = np.flatnonzero(np.concatenate(([True], width > 2.5 * cycle)))
    last = np.append(first[1:], len(edges)) - 1
    # The group ends with the last falling (on -> off) edge; add the off time of that cycle.
    on_time = float(np.median(np.minimum(width[first[first < last]], cycle))) if np.any(first < last) else 0.0
    start, stop = edges[first], edges[last] + max(0.0, cycle - on_time)
    long = stop - start > _SHORTEST_MARK
    if not np.any(long):
        return None
    return Marks(start[long], stop[long], 1.0 / cycle if cycle > 0 else 0.0, signal.t_start, signal.t_stop)


# --------------------------------------------------------------------------------------
# NEC
# --------------------------------------------------------------------------------------

NEC, SAMSUNG = "NEC (9 ms)", "Samsung (4.5 ms)"


@register
class NecDecoder(Decoder):
    id = "ir_nec"
    name = "Infrared NEC"
    description = (
        "NEC remote control protocol with 8-bit and extended 16-bit addresses, repeat codes and the Samsung "
        "variant. Carrier or receiver output of either polarity."
    )
    lines = (Line("data", "Infrared signal"),)
    options = (
        Option(
            "polarity", "Polarity", "Automatic", choices=POLARITIES, help="Ignored if a carrier is present"
        ),
        Option("leader", "Leader", NEC, choices=(NEC, SAMSUNG)),
        Option(
            "unit_us",
            "Unit time",
            0.0,
            minimum=0.0,
            maximum=2000.0,
            unit="\N{MICRO SIGN}s",
            help="0 = measured from each leader (nominal 562.5 \N{MICRO SIGN}s)",
        ),
        Option(
            "check",
            "Check inverted command",
            True,
            help="Report an error if the fourth byte is not the complement of the third. "
            "Some makers use it for more data",
        ),
    )
    trigger_events = {
        "command": "Command",
        "address": "Address",
        "frame": "Frame (32-bit value)",
        "repeat": "Repeat code",
        "error": "Error",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        signal = signals.get("data")
        if signal is None:
            return []
        polarity = str(self.opt["polarity"])
        marks = find_marks(signal, polarity)
        if polarity == "Automatic" and not marks.carrier:
            # A record that holds little more than one frame has no idle time to judge by:
            # the polarity that shows more leaders wins.
            options = [find_marks(signal, p) for p in ("Active low", "Active high")]
            marks = max((marks, *options), key=lambda m: len(self._leaders(m)[0]))
        out = self._decode_marks(marks)
        out.sort(key=lambda a: a.t_start)
        return out

    def _leaders(self, marks: Marks) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Indices of the leader marks, whether they start a repeat code, and the unit time."""
        if len(marks.start) < 2:
            return np.empty(0, dtype=int), np.empty(0, dtype=bool), np.empty(0)
        mark = (marks.stop - marks.start)[:-1]
        space = marks.start[1:] - marks.stop[:-1]
        samsung = self.opt["leader"] == SAMSUNG
        on, off = (8, 8) if samsung else (16, 8)
        fixed = _number(self.opt["unit_us"], 0.0, 0.0, 1e4) * 1e-6
        full_unit = np.full(len(mark), fixed) if fixed else (mark + space) / (on + off)
        repeat_unit = np.full(len(mark), fixed) if fixed else (mark + space) / (on + off / 2)

        def matches(unit: np.ndarray, spaces: float) -> np.ndarray:
            nominal = (unit > 350e-6) & (unit < 850e-6) | bool(fixed)
            return (
                nominal
                & (np.abs(mark - on * unit) < 0.12 * on * unit)
                & (np.abs(space / unit - spaces) < 1.2)
            )

        full = matches(full_unit, off)
        repeat = matches(repeat_unit, off / 2) & ~full
        index = np.flatnonzero(full | repeat)
        return index, repeat[index], np.where(repeat, repeat_unit, full_unit)[index]

    def _decode_marks(self, marks: Marks) -> list[Annotation]:
        out: list[Annotation] = []
        index, repeats, units = self._leaders(marks)
        starts, stops = marks.start.tolist(), marks.stop.tolist()
        last: tuple[float, int] | None = None  # end of the last good frame, its command
        count = 0
        busy_until = -1
        for i, is_repeat, unit in zip(index.tolist(), repeats.tolist(), units.tolist(), strict=True):
            if i <= busy_until:
                continue
            t0 = starts[i]
            out.append(Annotation(t0, starts[i + 1], "leader", "Leader", "L"))
            if is_repeat:
                if stops[i + 1] - starts[i + 1] > 2.2 * unit:
                    t1 = starts[i + 1]
                    out.append(Annotation(t0, t1, "error", "Bad repeat code", "Rep", None, "warning", True))
                    continue
                t1 = stops[i + 1]
                # Repeats follow every 108 ms; after a longer pause they belong to nothing we saw.
                command = last[1] if last and t0 - last[0] < 0.25 else None
                count = count + 1 if command is not None else 1
                text = "Repeat" if command is None else f"Repeat {count}, command 0x{command:02X}"
                detail = {"count": count}
                out.append(Annotation(t0, t1, "repeat", text, "Rep", command, "frame", detail=detail))
                last = (t1, command) if command is not None else None
                busy_until = i + 1
                continue
            command = self._frame(i, unit, starts, stops, marks.quiet_until, out)
            count = 0
            last = None
            if command is not None:
                last = (stops[i + 33], command)
                busy_until = i + 33
        return out

    def _frame(
        self,
        i: int,
        unit: float,
        starts: list[float],
        stops: list[float],
        quiet_until: float,
        out: list[Annotation],
    ) -> int | None:
        """Decode 32 bits after the leader mark ``i``; returns the command of a whole frame."""
        available = min(32, len(starts) - i - 2)
        bits: list[int] = []
        for k in range(i + 1, i + 1 + available):
            # Receivers stretch marks and shorten spaces; the sum of both stays correct.
            mark, period = (stops[k] - starts[k]) / unit, (starts[k + 1] - starts[k]) / unit
            if not (0.25 < mark < 2.2 and 1.2 < period < 5.2):
                break
            bits.append(int(period > 3))
        n = len(bits)
        out.extend(
            Annotation(starts[i + 1 + k], starts[i + 2 + k], "bit", str(b), str(b), b, "bits")
            for k, b in enumerate(bits)
        )
        if n < 32:
            k = i + 1 + n
            t1 = stops[k] if stops[k] - starts[k] < 2.2 * unit else starts[k]
            if n == available and quiet_until - t1 < 6 * unit:
                return None  # the record ends inside the frame
            out.append(
                Annotation(
                    starts[i], t1, "error", f"Frame ends after {n} bits", f"{n} bit", None, "warning", True
                )
            )
            return None
        out.append(Annotation(starts[i + 33], stops[i + 33], "stop", "Stop", "T", None, "bits"))

        raw = sum(b << k for k, b in enumerate(bits))
        low, high, command, check = raw.to_bytes(4, "little")
        samsung = self.opt["leader"] == SAMSUNG
        extended = high != (low if samsung else low ^ 0xFF)
        address = high << 8 | low if extended else low
        good = check == command ^ 0xFF
        error = bool(self.opt["check"]) and not good

        def edge(bit: int) -> float:
            return starts[i + 1 + bit]

        name = f"0x{address:04X}" if extended else f"0x{address:02X}"
        if extended:
            out.append(
                Annotation(edge(0), edge(16), "address", f"Extended address: {name}", name[2:], address)
            )
        else:
            out.append(Annotation(edge(0), edge(8), "address", f"Address: {name}", name[2:], address))
            what = "Address repeated" if samsung else "Address inverted"
            out.append(Annotation(edge(8), edge(16), "address_check", f"{what}: 0x{high:02X}", f"{high:02X}"))
        out.append(
            Annotation(edge(16), edge(24), "command", f"Command: 0x{command:02X}", f"{command:02X}", command)
        )
        out.append(
            Annotation(
                edge(24),
                edge(32),
                "command_check",
                f"Command inverted: 0x{check:02X}",
                f"{check:02X}",
                error=error,
            )
        )
        if error:
            text = "Command and inverted command do not match"
            out.append(Annotation(edge(16), edge(32), "error", text, "Inv", None, "warning", True))
        kind = "Samsung" if samsung else "NEC extended" if extended else "NEC"
        detail = {"address": address, "command": command, "extended": extended, "valid": good, "unit": unit}
        text = f"{kind}: address {name}, command 0x{command:02X}"
        short = f"{name[2:]}:{command:02X}"
        out.append(Annotation(starts[i], stops[i + 33], "frame", text, short, raw, "frame", error, detail))
        return command


# --------------------------------------------------------------------------------------
# RC-5
# --------------------------------------------------------------------------------------

_RC5_HALF = 889e-6  # half a bit, 32 periods of 36 kHz (s)

RC5_SYSTEMS = {
    0: "TV 1", 1: "TV 2", 2: "Teletext", 3: "Extension to TV 1 and 2", 4: "LaserVision", 5: "VCR 1",
    6: "VCR 2", 7: "Experimental", 8: "Satellite 1", 9: "Extension to VCR 1 and 2", 10: "Satellite 2",
    12: "CD video", 13: "Camcorder", 14: "Photo CD", 16: "Preamplifier 1", 17: "Tuner", 18: "Recorder 1",
    19: "Preamplifier 2", 20: "CD player", 21: "Audio combination", 22: "Audio satellite", 23: "Recorder 2",
    26: "CD recorder", 29: "Lighting 1", 30: "Lighting 2", 31: "Telephone",
}  # fmt: skip

_DIGITS = {n: str(n) for n in range(10)}
RC5_COMMANDS = {
    "tv": _DIGITS | {
        10: "-/--", 11: "Channel/program", 12: "Standby", 13: "Mute", 14: "Personal preference", 15: "Display",
        16: "Volume up", 17: "Volume down", 18: "Brightness up", 19: "Brightness down", 20: "Saturation up",
        21: "Saturation down", 32: "Program up", 33: "Program down",
    },
    "vcr": _DIGITS | {
        10: "-/--", 12: "Standby", 32: "Program up", 33: "Program down", 50: "Fast rewind", 52: "Fast forward",
        53: "Play", 54: "Stop", 55: "Record",
    },
}  # fmt: skip


def _rc5_command_name(system: int, command: int) -> str:
    family = "tv" if system in (0, 1) else "vcr" if system in (5, 6) else ""
    return RC5_COMMANDS.get(family, {}).get(command, "")


@register
class Rc5Decoder(Decoder):
    id = "ir_rc5"
    name = "Infrared RC-5"
    description = (
        "Philips RC-5 and extended RC-5X (7-bit command) with toggle bit. Carrier or receiver output of "
        "either polarity."
    )
    lines = (Line("data", "Infrared signal"),)
    options = (
        Option(
            "polarity", "Polarity", "Automatic", choices=POLARITIES, help="Ignored if a carrier is present"
        ),
        Option(
            "half_bit_us",
            "Half bit time",
            0.0,
            minimum=0.0,
            maximum=5000.0,
            unit="\N{MICRO SIGN}s",
            help="0 = measured from each frame (nominal 889 \N{MICRO SIGN}s)",
        ),
        Option("names", "Show names", True, help="Names of the usual systems and commands"),
    )
    trigger_events = {
        "command": "Command",
        "address": "System address",
        "frame": "Frame (14-bit value)",
        "error": "Error",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        signal = signals.get("data")
        if signal is None:
            return []
        marks = find_marks(signal, str(self.opt["polarity"]))
        n = len(marks.start)
        if not n:
            return []
        half = _number(self.opt["half_bit_us"], 0.0, 0.0, 1e4) * 1e-6 or _RC5_HALF
        # No space inside a frame is longer than two half bits.
        gap = np.flatnonzero(marks.start[1:] - marks.stop[:-1] > 3.2 * half) + 1
        limits = [0, *gap.tolist(), n]
        starts, stops = marks.start.tolist(), marks.stop.tolist()
        out: list[Annotation] = []
        for a, b in itertools.pairwise(limits):
            before = starts[a] - (stops[a - 1] if a else marks.quiet_from)
            after = (starts[b] if b < n else marks.quiet_until) - stops[b - 1]
            if before > 2.2 * half:  # else the record starts inside this frame
                self._frame(starts[a:b], stops[a:b], half, after < 2.2 * half, out)
        out.sort(key=lambda a: a.t_start)
        return out

    def _frame(
        self, starts: list[float], stops: list[float], half: float, cut: bool, out: list[Annotation]
    ) -> None:
        """Decode one group of marks; ``cut``: the record may end inside this frame."""
        edges = [t for pair in zip(starts, stops, strict=True) for t in pair]
        widths = [b - a for a, b in itertools.pairwise(edges)]
        units = [min(max(round(w / half), 1), 9) for w in widths]
        if not self.opt["half_bit_us"]:
            for _ in range(2):  # refine the bit time with everything that is in the frame
                scale = sum(widths) / sum(units)
                if not 0.7 * _RC5_HALF < scale < 1.4 * _RC5_HALF:
                    scale = half
                half = scale
                units = [min(max(round(w / half), 1), 9) for w in widths]
        error = ""
        if max(units) > 2 or any(abs(w / half - u) > 0.45 for w, u in zip(widths, units, strict=True)):
            error = "Bad bit timing"
        # The first bit is always 1: its first half is a space that cannot be seen.
        halves = [0]
        for k, u in enumerate(units):
            halves += [1 - k % 2] * u
        if not error and len(halves) < 27:
            if cut:
                return
            error = f"Frame ends after {len(halves) // 2} bits"
        elif not error and len(halves) > 28:
            error = "More than 14 bits"
        halves += [0] * (28 - len(halves))
        if not error and any(halves[k] == halves[k + 1] for k in range(0, 28, 2)):
            error = "Missing mid-bit transition"
        if error:
            out.append(
                Annotation(starts[0], stops[-1], "error", f"No RC-5: {error}", "Err", None, "warning", True)
            )
            return

        # Cell limits: measured where there is an edge, interpolated elsewhere.
        grid = np.interp(np.arange(29), 1 + np.cumsum([0, *units]), edges).tolist()
        grid[0] = grid[1] - half
        for k in range(1 + sum(units), 29):
            grid[k] = edges[-1] + (k - 1 - sum(units)) * half
        bits = [halves[2 * k + 1] for k in range(14)]
        for k, bit in enumerate(bits):
            out.append(Annotation(grid[2 * k], grid[2 * k + 2], "bit", str(bit), str(bit), bit, "bits"))

        raw = 0
        for bit in bits:
            raw = raw << 1 | bit
        toggle, system = bits[2], raw >> 6 & 31
        extended = not bits[1]  # RC-5X uses the second start bit as inverted command bit 6
        command = raw & 63 | extended << 6
        out.append(Annotation(grid[0], grid[4], "start", "Start, field bit " + str(bits[1]), "S", bits[1]))
        out.append(Annotation(grid[4], grid[6], "toggle", f"Toggle: {toggle}", f"T{toggle}", toggle))
        named = bool(self.opt["names"])
        system_name = RC5_SYSTEMS.get(system, "") if named else ""
        command_name = _rc5_command_name(system, command) if named else ""
        text = f"System: {system}" + (f" ({system_name})" if system_name else "")
        out.append(Annotation(grid[6], grid[16], "address", text, str(system), system))
        text = f"Command: {command}" + (f" ({command_name})" if command_name else "")
        out.append(Annotation(grid[16], grid[28], "command", text, str(command), command))
        text = f"{'RC-5X' if extended else 'RC-5'}: system {system}, command {command}, toggle {toggle}"
        if command_name:
            text += f" ({command_name})"
        detail = {
            "system": system,
            "command": command,
            "toggle": toggle,
            "extended": extended,
            "half_bit": half,
        }
        out.append(
            Annotation(grid[0], grid[28], "frame", text, f"{system}:{command}", raw, "frame", detail=detail)
        )
