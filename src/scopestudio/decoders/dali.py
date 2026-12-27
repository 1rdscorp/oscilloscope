# SPDX-License-Identifier: GPL-3.0-or-later
"""DALI (IEC 62386) lighting control bus.

1200 bit/s Manchester code on a bus that idles high: a start bit (logical 1, low then high),
8, 16 or 24 data bits with the most significant bit first, and at least 2.4 ms of idle.
Command names follow IEC 62386-102; those of colour control (device type 8) and part of the
address rules follow the ``dali`` decoder of libsigrokdecode (GPL-2.0-or-later, copyright
Jeremy Swanson).
"""

from __future__ import annotations

import itertools
import math
from typing import Any, NamedTuple

import numpy as np

from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register

_HALF_BIT = 416.67e-6  # s
_IDLE = 2.9  # half bits; nothing inside a frame is longer than two
_SEND_TWICE = 0.105  # s, configuration commands count only if repeated within 100 ms

COMMANDS = {
    0x00: "OFF", 0x01: "UP", 0x02: "DOWN", 0x03: "STEP UP", 0x04: "STEP DOWN", 0x05: "RECALL MAX LEVEL",
    0x06: "RECALL MIN LEVEL", 0x07: "STEP DOWN AND OFF", 0x08: "ON AND STEP UP", 0x09: "ENABLE DAPC SEQUENCE",
    0x0A: "GO TO LAST ACTIVE LEVEL",
    0x20: "RESET", 0x21: "STORE ACTUAL LEVEL IN DTR0", 0x22: "SAVE PERSISTENT VARIABLES",
    0x23: "SET OPERATING MODE (DTR0)", 0x24: "RESET MEMORY BANK (DTR0)", 0x25: "IDENTIFY DEVICE",
    0x2A: "SET MAX LEVEL (DTR0)", 0x2B: "SET MIN LEVEL (DTR0)", 0x2C: "SET SYSTEM FAILURE LEVEL (DTR0)",
    0x2D: "SET POWER ON LEVEL (DTR0)", 0x2E: "SET FADE TIME (DTR0)", 0x2F: "SET FADE RATE (DTR0)",
    0x30: "SET EXTENDED FADE TIME (DTR0)", 0x80: "SET SHORT ADDRESS (DTR0)", 0x81: "ENABLE WRITE MEMORY",
    0x90: "QUERY STATUS", 0x91: "QUERY CONTROL GEAR PRESENT", 0x92: "QUERY LAMP FAILURE",
    0x93: "QUERY LAMP POWER ON", 0x94: "QUERY LIMIT ERROR", 0x95: "QUERY RESET STATE",
    0x96: "QUERY MISSING SHORT ADDRESS", 0x97: "QUERY VERSION NUMBER", 0x98: "QUERY CONTENT DTR0",
    0x99: "QUERY DEVICE TYPE", 0x9A: "QUERY PHYSICAL MINIMUM", 0x9B: "QUERY POWER FAILURE",
    0x9C: "QUERY CONTENT DTR1", 0x9D: "QUERY CONTENT DTR2", 0x9E: "QUERY OPERATING MODE",
    0x9F: "QUERY LIGHT SOURCE TYPE", 0xA0: "QUERY ACTUAL LEVEL", 0xA1: "QUERY MAX LEVEL",
    0xA2: "QUERY MIN LEVEL", 0xA3: "QUERY POWER ON LEVEL", 0xA4: "QUERY SYSTEM FAILURE LEVEL",
    0xA5: "QUERY FADE TIME/FADE RATE", 0xA6: "QUERY MANUFACTURER SPECIFIC MODE",
    0xA7: "QUERY NEXT DEVICE TYPE", 0xA8: "QUERY EXTENDED FADE TIME", 0xAA: "QUERY CONTROL GEAR FAILURE",
    0xC0: "QUERY GROUPS 0-7", 0xC1: "QUERY GROUPS 8-15", 0xC2: "QUERY RANDOM ADDRESS (H)",
    0xC3: "QUERY RANDOM ADDRESS (M)", 0xC4: "QUERY RANDOM ADDRESS (L)", 0xC5: "READ MEMORY LOCATION",
    0xFF: "QUERY EXTENDED VERSION NUMBER",
}  # fmt: skip

#: Commands with a scene or group number in the lower four bits.
NUMBERED_COMMANDS = {
    0x10: "GO TO SCENE", 0x40: "SET SCENE (DTR0)", 0x50: "REMOVE FROM SCENE", 0x60: "ADD TO GROUP",
    0x70: "REMOVE FROM GROUP", 0xB0: "QUERY SCENE LEVEL",
}  # fmt: skip

#: First byte -> name; the second byte is data.
SPECIAL_COMMANDS = {
    0xA1: "TERMINATE", 0xA3: "DTR0", 0xA5: "INITIALISE", 0xA7: "RANDOMISE", 0xA9: "COMPARE", 0xAB: "WITHDRAW",
    0xAD: "PING", 0xB1: "SEARCH ADDRESS (H)", 0xB3: "SEARCH ADDRESS (M)", 0xB5: "SEARCH ADDRESS (L)",
    0xB7: "PROGRAM SHORT ADDRESS", 0xB9: "VERIFY SHORT ADDRESS", 0xBB: "QUERY SHORT ADDRESS",
    0xC1: "ENABLE DEVICE TYPE", 0xC3: "DTR1", 0xC5: "DTR2", 0xC7: "WRITE MEMORY LOCATION",
    0xC9: "WRITE MEMORY LOCATION - NO REPLY",
}  # fmt: skip
_NO_DATA = {0xA1, 0xA7, 0xA9, 0xAB, 0xAD, 0xBB}
_YES_NO_QUERIES = {0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x9B, 0xAA}
_SPECIAL_WITH_REPLY = {0xA9, 0xB9, 0xBB, 0xC7}

COLOUR_COMMANDS = {
    0xE0: "SET TEMPORARY X-COORDINATE", 0xE2: "ACTIVATE", 0xE7: "SET TEMPORARY COLOUR TEMPERATURE",
    0xF9: "QUERY COLOUR TYPE FEATURES", 0xFA: "QUERY COLOUR VALUE",
}  # fmt: skip


def _number(value: Any, default: float, low: float, high: float) -> float:
    """``value`` as a float limited to ``low .. high``; anything unusable becomes ``default``."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(max(number, low), high) if math.isfinite(number) else default


def _remove_glitches(edges: np.ndarray, shortest: float) -> np.ndarray:
    """Drop pulses shorter than ``shortest`` seconds without changing the levels around them."""
    if len(edges) < 2:
        return edges
    first = np.concatenate(([True], np.diff(edges) >= shortest))
    size = np.diff(np.append(np.flatnonzero(first), len(edges)))
    return edges[np.flatnonzero(first)[size % 2 == 1]]


def address_name(byte: int) -> str:
    """Meaning of the address byte of a command or level frame."""
    if byte < 0x80:
        return f"Address {byte >> 1}"
    if byte < 0xA0:
        return f"Group {byte >> 1 & 15}"
    if byte >= 0xFE:
        return "Broadcast"
    if byte >= 0xFC:
        return "Broadcast unaddressed"
    return f"Reserved 0x{byte:02X}"


def command_name(code: int, device_type: int | None = None) -> str:
    """Name of a standard command; ``device_type`` is that of a preceding ENABLE DEVICE TYPE."""
    if code in COMMANDS:
        return COMMANDS[code]
    if code & 0xF0 in NUMBERED_COMMANDS:
        return f"{NUMBERED_COMMANDS[code & 0xF0]} {code & 15}"
    if code >= 0xE0:
        name = COLOUR_COMMANDS.get(code, "") if device_type == 8 else ""
        suffix = f" (DT{device_type})" if device_type is not None else ""
        return f"{name or f'APPLICATION EXTENDED 0x{code:02X}'}{suffix}"
    return f"RESERVED 0x{code:02X}"


def level_text(level: int) -> str:
    """Arc power level on the logarithmic dimming curve, 1 = 0.1 %, 254 = 100 %."""
    if level == 0:
        return "OFF"
    if level == 255:
        return "MASK (stop fading)"
    return f"Level {level} ({10 ** ((level - 1) / (253 / 3) - 1):.3g} %)"


class _Frame(NamedTuple):
    start: float
    stop: float
    value: int
    bits: int
    cells: list[float]  # limits of the data bits, one more than there are bits


@register
class DaliDecoder(Decoder):
    id = "dali"
    name = "DALI (IEC 62386)"
    description = (
        "Lighting control bus: forward frames (16 bit), frames of control devices (24 bit) and backward frames, "
        "with addresses, levels and command names."
    )
    lines = (Line("data", "DALI bus"),)
    options = (
        Option(
            "polarity",
            "Idle level",
            "Automatic",
            choices=("Automatic", "High", "Low"),
            help="The bus itself idles high; behind an optocoupler it can be low",
        ),
        Option(
            "half_bit_us",
            "Half bit time",
            0.0,
            minimum=0.0,
            maximum=5000.0,
            unit="\N{MICRO SIGN}s",
            help="0 = measured from each frame (nominal 416.7 \N{MICRO SIGN}s)",
        ),
        Option(
            "check_twice", "Check repetition", True, help="Warn if a configuration command is not sent twice"
        ),
    )
    trigger_events = {
        "address": "Address byte",
        "command": "Command byte",
        "level": "Direct arc power level",
        "reply": "Backward frame",
        "frame": "Any frame (value)",
        "error": "Error",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        signal = signals.get("data")
        if signal is None:
            return []
        half = _number(self.opt["half_bit_us"], 0.0, 0.0, 1e4) * 1e-6 or _HALF_BIT
        edges = _remove_glitches(signal.edges, 0.4 * half)
        if len(edges) < 2:
            return []
        t_start, t_stop = min(signal.t_start, edges[0]), max(signal.t_stop, edges[-1])
        bounds = np.concatenate(([t_start], edges, [t_stop]))
        quiet = np.diff(bounds)
        level = (np.arange(len(quiet)) % 2 == 1) != signal.initial  # level in each interval
        idle = {"High": True, "Low": False}.get(str(self.opt["polarity"]))
        if idle is None:
            high, low = (
                quiet[level & (quiet > _IDLE * half)].sum(),
                quiet[~level & (quiet > _IDLE * half)].sum(),
            )
            idle = bool(high >= low)

        out: list[Annotation] = []
        frames: list[_Frame] = []
        # A frame is what lies between two idle times.
        limits = np.flatnonzero((quiet > _IDLE * half) & (level == idle)).tolist()
        for a, b in itertools.pairwise(limits):
            frame = self._frame(edges[a:b], half, out)
            if frame:
                frames.append(frame)
        for a, b in self._cut_frames(limits, len(edges)):
            out.append(
                Annotation(float(edges[a]), float(edges[b - 1]), "partial", "Cut frame", "Cut", None, "frame")
            )
        self._explain(frames, t_stop, out)
        out.sort(key=lambda a: a.t_start)
        return out

    @staticmethod
    def _cut_frames(limits: list[int], n: int) -> list[tuple[int, int]]:
        """Edge ranges at the ends of the record where only part of a frame was seen."""
        if not limits:
            return [(0, n)]
        return [(a, b) for a, b in ((0, limits[0]), (limits[-1], n)) if b - a > 1]

    def _frame(self, edges: np.ndarray, half: float, out: list[Annotation]) -> _Frame | None:
        """Decode the edges of one frame; the first one begins the start bit."""
        t = edges.tolist()
        width = np.diff(edges)
        units = np.clip(np.rint(width / half), 1, 9)
        if not self.opt["half_bit_us"] and len(width):
            for _ in range(2):  # refine the bit time with everything that is in the frame
                scale = float(width.sum() / units.sum())
                if 0.7 * _HALF_BIT < scale < 1.4 * _HALF_BIT:
                    half = scale
                    units = np.clip(np.rint(width / half), 1, 9)

        def fail(reason: str) -> None:
            out.append(Annotation(t[0], max(t[-1], t[0]), "error", reason, "Err", None, "warning", True))

        if not len(width) or units.max() > 2 or np.max(np.abs(width / half - units)) > 0.45:
            return fail("Bad bit timing")
        position = np.concatenate(([0], np.cumsum(units))).astype(int)
        halves = np.repeat(np.arange(len(units)) % 2, units.astype(int))  # 0 = active, 1 = idle level
        if len(halves) % 2:
            halves = np.append(halves, 1)  # the frame ends with a 1 and merges into the idle time
        pairs = halves.reshape(-1, 2)
        if np.any(pairs[:, 0] == pairs[:, 1]):
            return fail("Missing mid-bit transition")
        bits = pairs[:, 1].tolist()
        n = len(bits) - 1
        if bits[0] != 1:
            return fail("Bad start bit")
        if n not in (8, 16, 24):
            return fail(f"Frame with {n} data bits")
        grid = np.interp(np.arange(position[-1] + 1), position, edges)
        if len(grid) < len(halves) + 1:
            grid = np.append(grid, grid[-1] + half)
        cells = grid[::2].tolist()
        out.append(Annotation(cells[0], cells[1], "start", "Start", "S", None, "bits"))
        value = 0
        for k, bit in enumerate(bits[1:], 1):
            out.append(Annotation(cells[k], cells[k + 1], "bit", str(bit), str(bit), bit, "bits"))
            value = value << 1 | bit
        return _Frame(cells[0], cells[-1], value, n, cells[1:])

    def _explain(self, frames: list[_Frame], t_stop: float, out: list[Annotation]) -> None:
        device_type: int | None = None
        query: tuple[float, str, bool] | None = None  # end, name and kind of the last question
        single: _Frame | None = None  # a configuration command that waits for its repetition
        for frame in frames:
            if single is not None and not (
                frame.value == single.value and frame.start - single.stop < _SEND_TWICE
            ):
                self._not_repeated(single, out)
                single = None
            if frame.bits == 8:
                self._reply(frame, query, out)
                query = None
                continue
            query = None
            if frame.bits == 24:
                self._device_frame(frame, out)
                device_type = None
                continue
            text, asks, yes_no, twice = self._forward(frame, device_type, out)
            device_type = frame.value & 0xFF if frame.value >> 8 == 0xC1 else None
            if asks:
                query = (frame.stop, text, yes_no)
            single = frame if twice and single is None else None
        if single is not None and t_stop - single.stop > _SEND_TWICE:
            self._not_repeated(single, out)

    def _not_repeated(self, frame: _Frame, out: list[Annotation]) -> None:
        if self.opt["check_twice"]:
            text = "Configuration command was not sent twice, devices ignore it"
            out.append(Annotation(frame.start, frame.stop, "error", text, "Once", None, "warning", True))

    @staticmethod
    def _reply(frame: _Frame, query: tuple[float, str, bool] | None, out: list[Annotation]) -> None:
        value = frame.value
        text = f"Reply: 0x{value:02X} ({value})"
        detail: dict[str, Any] = {}
        # Control gear answers 5.5 to 10.5 ms after the question, older devices a little earlier.
        if query and frame.start - query[0] < 0.015:
            detail["query"] = query[1]
            if query[2]:
                text = "Reply: YES" if value == 0xFF else f"Reply: 0x{value:02X} (YES is 0xFF)"
        out.append(
            Annotation(frame.cells[0], frame.cells[8], "reply", text, f"{value:02X}", value, detail=detail)
        )
        summary = f"{detail['query']} -> {text[7:]}" if detail else text
        out.append(Annotation(frame.start, frame.stop, "frame", summary, f"{value:02X}", value, "frame"))

    @staticmethod
    def _device_frame(frame: _Frame, out: list[Annotation]) -> None:
        """24-bit frame of a control device (IEC 62386-103)."""
        first, second, third = frame.value >> 16, frame.value >> 8 & 255, frame.value & 255
        event = not first & 1
        if event:
            text = f"Input device event 0x{frame.value:06X}"
        else:
            text = f"{address_name(first)} (control device): instance 0x{second:02X}, command 0x{third:02X}"
        cells = frame.cells
        out.append(
            Annotation(cells[0], cells[8], "address", f"Address: 0x{first:02X}", f"{first:02X}", first)
        )
        out.append(
            Annotation(cells[8], cells[16], "instance", f"Instance: 0x{second:02X}", f"{second:02X}", second)
        )
        kind, label = ("event", "Event") if event else ("command", "Command")
        out.append(Annotation(cells[16], cells[24], kind, f"{label}: 0x{third:02X}", f"{third:02X}", third))
        out.append(
            Annotation(frame.start, frame.stop, "frame", text, f"{frame.value:06X}", frame.value, "frame")
        )

    @staticmethod
    def _forward(
        frame: _Frame, device_type: int | None, out: list[Annotation]
    ) -> tuple[str, bool, bool, bool]:
        """Explain a 16-bit frame.

        Returns its text, whether an answer is expected, whether that is yes/no, and whether the
        command must be sent twice.
        """
        first, second = frame.value >> 8, frame.value & 255
        cells = frame.cells
        asks = yes_no = twice = False
        if 0xA0 <= first <= 0xDF and first & 1:
            name = SPECIAL_COMMANDS.get(first, f"RESERVED SPECIAL 0x{first:02X}")
            text = name if first in _NO_DATA else f"{name}: 0x{second:02X} ({second})"
            out.append(Annotation(cells[0], cells[8], "special", name, f"{first:02X}", first))
            out.append(
                Annotation(cells[8], cells[16], "data", f"Data: 0x{second:02X}", f"{second:02X}", second)
            )
            asks = yes_no = first in _SPECIAL_WITH_REPLY
            yes_no = yes_no and first in (0xA9, 0xB9)
            twice = first in (0xA5, 0xA7)
        else:
            target = address_name(first)
            out.append(Annotation(cells[0], cells[8], "address", target, f"{first:02X}", first))
            if first & 1:
                name = command_name(second, device_type)
                out.append(Annotation(cells[8], cells[16], "command", name, f"{second:02X}", second))
                asks = 0x90 <= second < 0xD0 or second >= 0xF0
                yes_no = second in _YES_NO_QUERIES
                twice = 0x20 <= second <= 0x81
            else:
                name = level_text(second)
                out.append(Annotation(cells[8], cells[16], "level", name, str(second), second))
            text = f"{target}: {name}"
        out.append(
            Annotation(frame.start, frame.stop, "frame", text, f"{frame.value:04X}", frame.value, "frame")
        )
        return text, asks, yes_no, twice
