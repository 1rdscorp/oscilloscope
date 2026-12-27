# SPDX-License-Identifier: GPL-3.0-or-later
"""NMRA Digital Command Control (S-9.1, S-9.2, S-9.2.1) for model railways.

A 1 is two half bits of 58 us, a 0 two half bits of 100 us or more.  Track polarity does not
matter: after the preamble of ones the first long half bit always begins a bit.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register

# Limits for received half bits (s).  S-9.1 leaves 64 to 90 us undefined; decide in the middle.
_ONE_MIN, _ONE_MAX, _ZERO_MAX = 40e-6, 77e-6, 12e-3
_STRICT_ONE, _STRICT_ZERO = (52e-6, 64e-6), (90e-6, 10e-3)
_MAX_BYTES = 12  # the longest packets of S-9.2.1 (XPOM) with a long address

#: Feature expansion sub-instruction -> first function of the group of eight.
_FUNCTION_GROUPS = {0b11110: 13, 0b11111: 21, 0b11000: 29, 0b11001: 37, 0b11010: 45, 0b11011: 53, 0b11100: 61}
_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "")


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


class Part(NamedTuple):
    """Meaning of ``count`` consecutive packet bytes."""

    count: int
    kind: str
    text: str
    short: str
    value: int | None
    detail: dict[str, Any] = {}


# --------------------------------------------------------------------------------------
# Packet contents.  Every function takes the bytes that are left and returns Parts.
# --------------------------------------------------------------------------------------


def _speed_28(byte: int, steps: int) -> tuple[str, int, bool | None]:
    """(text, step, headlight) of the five-bit speed instructions."""
    code, fifth = byte & 15, byte >> 4 & 1
    if code == 0:
        text, step = "Stop", 0
    elif code == 1:
        text, step = "Emergency stop", 0
    else:
        step = code - 1 if steps == 14 else 2 * (code - 2) + fifth + 1
        text = f"Speed {step}/{steps}"
    return text, step, bool(fifth) if steps == 14 else None


def _functions(first: int, bits: int, count: int) -> tuple[str, dict[str, Any]]:
    """Text and detail for ``count`` function bits, the lowest bit is function ``first``."""
    states = {f"F{first + k}": bool(bits >> k & 1) for k in range(count)}
    on = [name for name, state in states.items() if state]
    text = f"F{first}-F{first + count - 1}: " + (" ".join(on) + " on" if on else "all off")
    return text, {"functions": states}


def _cv_access(data: list[int], sub: int, number: int, value: int) -> Part:
    """Long form of configuration variable access: 2-bit operation, CV number, data byte."""
    if sub == 0b01:
        text = f"Verify CV{number} = {value}"
    elif sub == 0b11:
        text = f"Write CV{number} = {value}"
    elif sub == 0b10:
        verb = "Write" if value & 16 else "Verify"
        text = f"{verb} CV{number} bit {value & 7} = {value >> 3 & 1}"
    else:
        text = f"CV{number}, reserved operation"
    return Part(len(data), "cv", text, f"CV{number}", number, {"cv": number, "data": value})


def _xpom(data: list[int]) -> Part:
    sub = data[0] >> 2 & 3
    number = data[1] << 16 | data[2] << 8 | data[3]
    verb = {1: "Read", 3: "Write", 2: "Write bit of"}.get(sub, "Reserved access to")
    text = f"{verb} indexed CV 0x{number:06X}"
    if data[4:]:
        text += ": " + " ".join(f"{b:02X}" for b in data[4:])
    return Part(len(data), "cv", text, f"CV {number:06X}", number, {"cv": number, "data": data[4:]})


def _control(data: list[int], steps: int) -> Part:
    """CCC = 000: decoder and consist control."""
    byte = data[0]
    if byte in (0x12, 0x13) and len(data) > 1:
        address = data[1] & 127
        if not address:
            text = "Consist off"
        else:
            text = f"Consist {address}" + (" reversed" if byte & 1 else "")
        return Part(2, "consist", text, f"C{address}", address)
    names = {
        0: "Decoder reset",
        1: "Hard reset",
        10: "Use short address",
        11: "Use long address",
        15: "Request ACK",
    }
    text = (
        names.get(byte & 15, f"Decoder control 0x{byte:02X}")
        if byte < 16
        else f"Consist control 0x{byte:02X}"
    )
    return Part(1, "instruction", text, f"{byte:02X}", byte)


def _advanced(data: list[int], steps: int) -> Part:
    """CCC = 001: 126 speed steps and analog functions."""
    sub = data[0] & 31
    if sub == 31 and len(data) > 1:
        code = data[1] & 127
        forward = bool(data[1] & 128)
        name = "Stop" if code == 0 else "Emergency stop" if code == 1 else f"Speed {code - 1}/126"
        step = max(code - 1, 0)
        text = f"{name}, {'forward' if forward else 'reverse'}"
        detail = {"step": step, "steps": 126, "forward": forward}
        return Part(2, "speed", text, f"{'+' if forward else '-'}{step}", step, detail)
    if sub == 29 and len(data) > 2:
        return Part(3, "analog", f"Analog output {data[1]} = {data[2]}", f"A{data[1]}={data[2]}", data[2])
    count = min(2, len(data))
    return Part(count, "instruction", f"Advanced operation 0x{data[0]:02X}", f"{data[0]:02X}", data[0])


def _speed(data: list[int], steps: int) -> Part:
    """CCC = 010 and 011: speed and direction."""
    text, step, light = _speed_28(data[0], steps)
    forward = bool(data[0] & 32)
    text += ", forward" if forward else ", reverse"
    detail: dict[str, Any] = {"step": step, "steps": steps, "forward": forward}
    if light is not None:
        text += ", light on" if light else ", light off"
        detail["light"] = light
    return Part(1, "speed", text, f"{'+' if forward else '-'}{step}", step, detail)


def _group_one(data: list[int], steps: int) -> Part:
    bits = data[0] & 31
    text, detail = _functions(1, bits & 15, 4)
    light = bool(bits & 16)
    detail["functions"] = {"FL": light} | detail["functions"]
    return Part(1, "function", f"Light {'on' if light else 'off'}, {text}", "FL-F4", bits, detail)


def _group_two(data: list[int], steps: int) -> Part:
    first = 5 if data[0] & 16 else 9
    text, detail = _functions(first, data[0] & 15, 4)
    return Part(1, "function", text, f"F{first}-{first + 3}", data[0] & 15, detail)


def _expansion(data: list[int], steps: int) -> Part:
    """CCC = 110: binary states, clock and functions above F12."""
    sub, rest = data[0] & 31, data[1:]
    if sub in _FUNCTION_GROUPS and rest:
        first = _FUNCTION_GROUPS[sub]
        text, detail = _functions(first, rest[0], 8)
        return Part(2, "function", text, f"F{first}-{first + 7}", rest[0], detail)
    if (sub == 0b11101 and rest) or (sub == 0 and len(rest) > 1):
        number = rest[0] & 127 | (rest[1] << 7 if sub == 0 else 0)
        state = "on" if rest[0] & 128 else "off"
        target = f"Binary state {number}" if number else "All binary states"
        return Part(2 if sub else 3, "function", f"{target} {state}", f"B{number}", number, {"state": state})
    if sub == 1 and len(rest) > 2 and rest[0] >> 6 == 0:
        text = (
            f"Clock {_DAYS[rest[1] >> 5]} {rest[1] & 31:02d}:{rest[0] & 63:02d}, rate {rest[2] & 63}".replace(
                "  ", " "
            )
        )
        return Part(4, "time", text, "Clock", None)
    if sub == 1 and len(rest) > 2 and rest[0] >> 6 == 1:
        year = (rest[1] & 15) << 8 | rest[2]
        return Part(4, "time", f"Date {year:04d}-{rest[1] >> 4:02d}-{rest[0] & 31:02d}", "Date", None)
    if sub == 2 and len(rest) > 1:
        milliseconds = rest[0] << 8 | rest[1]
        return Part(3, "time", f"System time {milliseconds} ms", "Time", milliseconds)
    return Part(len(data), "instruction", f"Feature expansion 0x{data[0]:02X}", f"{data[0]:02X}", data[0])


def _configuration(data: list[int], steps: int) -> Part:
    """CCC = 111: configuration variables."""
    byte = data[0]
    if byte & 0xF0 == 0xF0:
        short_forms = {2: "Acceleration CV23", 3: "Deceleration CV24", 4: "Long address CV17/18",
                       5: "Index CV31/32", 6: "Long consist address CV19/20"}  # fmt: skip
        name = short_forms.get(byte & 15, f"CV short form 0x{byte:02X}")
        values = " ".join(str(b) for b in data[1:3])
        return Part(min(len(data), 3), "cv", f"{name} = {values}" if values else name, name.split()[-1], None)
    if len(data) == 3:
        return _cv_access(data, byte >> 2 & 3, ((byte & 3) << 8 | data[1]) + 1, data[2])
    if len(data) >= 4:
        return _xpom(data)
    return Part(len(data), "instruction", f"CV access 0x{byte:02X}, too short", f"{byte:02X}", byte)


_INSTRUCTIONS: tuple[Callable[[list[int], int], Part], ...] = (
    _control, _advanced, _speed, _speed, _group_one, _group_two, _expansion, _configuration,
)  # fmt: skip


def _accessory(data: list[int]) -> list[Part]:
    """Packets of accessory decoders; ``data`` starts with the first address byte."""
    if len(data) < 2:
        return [Part(1, "address", f"Accessory 0x{data[0]:02X}", f"{data[0]:02X}", data[0])]
    first, second, rest = data[0], data[1], data[2:]
    high = ~second >> 4 & 7
    raw = high << 8 | (first & 63) << 2 | second >> 1 & 3
    user = (raw - 4) % 2048 + 1  # numbering of S-9.2.1, "linear" convention
    basic = bool(second & 128)
    if basic and not rest:
        on, right = bool(second & 8), second & 1
        text = f"Accessory {user}: {'straight/green' if right else 'diverging/red'} {'on' if on else 'off'}"
        if first == 0xBF and high == 7:
            text += " (older decoders: broadcast)"
        detail = {"address": user, "output": right, "active": on, "decoder": raw >> 2}
        return [Part(2, "accessory", text, f"{user}{'G' if right else 'R'}", user, detail)]
    if not basic and len(rest) == 1 and second & 1:
        text = f"Signal {user}: aspect {rest[0]}" + (" (stop)" if not rest[0] else "")
        return [Part(3, "accessory", text, f"{user}:{rest[0]}", user, {"address": user, "aspect": rest[0]})]
    if not basic and not rest:
        return [Part(2, "accessory", f"Accessory {user}: no operation", f"{user}", user, {"address": user})]
    name = f"{'Accessory' if basic else 'Signal'} {user}"
    if not basic and second & 0x0C == 0x0C and len(rest) == 2:  # legacy form, the CV number starts in byte 2
        number = ((second & 3) << 8 | rest[0]) + 1
        return [
            Part(1, "address", f"Accessory decoder {raw >> 2}", f"{raw >> 2}", raw >> 2),
            Part(
                3,
                "cv",
                f"Write CV{number} = {rest[1]}",
                f"CV{number}",
                number,
                {"cv": number, "data": rest[1]},
            ),
        ]
    parts = [Part(2, "address", name, str(user), user)]
    if rest[0] >> 4 == 0b1110:
        parts.append(_configuration(rest, 28))
    else:
        parts.append(Part(len(rest), "instruction", "Unknown instruction", f"{rest[0]:02X}", rest[0]))
    return parts


def _service_mode(data: list[int]) -> list[Part]:
    """Packets on the programming track (S-9.2.3): no address, direct or register access."""
    if len(data) == 3 and data[0] >> 4 == 7:
        return [_cv_access(data, data[0] >> 2 & 3, ((data[0] & 3) << 8 | data[1]) + 1, data[2])]
    if len(data) == 2 and data[0] >> 4 == 7:
        register_number = (data[0] & 7) + 1
        verb = "Write" if data[0] & 8 else "Verify"
        text = f"{verb} register {register_number} = {data[1]}"
        return [Part(2, "cv", text, f"R{register_number}", register_number, {"data": data[1]})]
    return [Part(len(data), "instruction", "Unknown service mode packet", f"{data[0]:02X}", data[0])]


def explain_packet(data: list[int], steps: int = 28, service_mode: bool = False) -> list[Part]:
    """Split the bytes of a packet, without the error byte, into address and instructions."""
    if not data:
        return []
    first = data[0]
    if data == [0, 0]:
        return [Part(2, "reset", "Reset all decoders", "Reset", 0)]
    if data == [255, 0]:
        return [Part(2, "idle", "Idle", "Idle", 255)]
    if service_mode:
        return _service_mode(data)
    if 128 <= first < 192:
        return _accessory(data)
    if first >= 232:
        name = "Advanced format" if first in (253, 254) else "Reserved"
        return [Part(len(data), "instruction", f"{name} address {first}", str(first), first)]
    if first >= 192 and len(data) > 1:
        address = (first & 63) << 8 | data[1]
        parts = [Part(2, "address", f"Loco {address} (long)", str(address), address)]
    else:
        parts = [Part(1, "address", f"Loco {first}" if first else "All locos", str(first), first)]
    at = parts[0].count
    while at < len(data):
        part = _INSTRUCTIONS[data[at] >> 5](data[at:], steps)
        parts.append(part)
        at += part.count
    return parts


@register
class DccDecoder(Decoder):
    id = "dcc"
    name = "DCC (NMRA)"
    description = (
        "Digital command control of model railways: loco and accessory addresses, speed, functions F0-F68, CV "
        "programming, checksum. Track voltage exceeds the input range of the scope: use a x10 probe."
    )
    lines = (Line("data", "Track signal"),)
    options = (
        Option(
            "speed_steps",
            "Speed steps",
            28,
            choices=(14, 28),
            help="Meaning of the short speed instruction; 126 steps have their own",
        ),
        Option("preamble", "Shortest preamble", 10, minimum=8, maximum=64, unit="bits"),
        Option("service_mode", "Programming track", False, help="Decode the service mode packets of S-9.2.3"),
        Option("strict", "Check bit timing", False, help="Report half bits outside the limits of S-9.1"),
    )
    trigger_events = {
        "address": "Loco address",
        "speed": "Speed (step)",
        "function": "Function group",
        "accessory": "Accessory address",
        "cv": "CV access (CV number)",
        "frame": "Any packet",
        "error": "Checksum or framing error",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        signal = signals.get("data")
        if signal is None:
            return []
        edges = _remove_glitches(signal.edges, 15e-6)
        if len(edges) < 4:
            return []
        width = np.diff(edges)
        # 1, 0 or -1 (neither) for each half bit
        half = np.where(
            (width >= _ONE_MIN) & (width < _ONE_MAX),
            1,
            np.where((width >= _ONE_MAX) & (width <= _ZERO_MAX), 0, -1),
        )
        ones = 2 * int(_number(self.opt["preamble"], 10, 1, 1000))
        other = np.flatnonzero(half != 1)
        run = np.diff(np.concatenate(([-1], other))) - 1  # ones in front of each other half bit
        begins = other[(half[other] == 0) & (run >= ones)]
        lengths = run[(half[other] == 0) & (run >= ones)]

        out: list[Annotation] = []
        halves, t = half.tolist(), edges.tolist()
        busy_until = 0
        for z, n in zip(begins.tolist(), lengths.tolist(), strict=True):
            if z < busy_until:
                continue
            start = max(z - n, busy_until)
            out.append(Annotation(t[start], t[z], "preamble", f"Preamble ({(z - start) // 2} bits)", "Pre"))
            busy_until = self._packet(halves, t, z, out)
        if self.opt["strict"]:
            self._check_timing(width, half, t, out)
        out.sort(key=lambda a: a.t_start)
        return out

    def _packet(self, halves: list[int], t: list[float], z: int, out: list[Annotation]) -> int:
        """Decode the packet whose start bit is half bit ``z``; returns the half bit after it."""
        data: list[int] = []
        spans: list[tuple[float, float]] = []
        n = len(halves)
        at = z
        error = ""
        ended = False
        while not ended:
            # One separator bit and, if it is 0, eight data bits.
            if at >= n or (at + 1 >= n and halves[at] != 1):
                return n  # the record ends inside the packet
            separator = halves[at]
            if separator == 1:
                # A cutout for feedback (RailCom) may follow within the end bit.
                stop = at + 2 if at + 1 < n and halves[at + 1] == 1 else at + 1
                out.append(Annotation(t[at], t[stop], "stop", "End", "E", 1, "bits"))
                at = stop
                ended = True
                break
            if separator != 0 or halves[at + 1] != 0:
                error = "Bad bit timing"
                break
            if len(data) >= _MAX_BYTES:
                error = "Packet is too long"
                break
            out.append(Annotation(t[at], t[at + 2], "start", "0", "0", 0, "bits"))
            byte = 0
            for k in range(at + 2, at + 18, 2):
                if k + 1 >= n:
                    return n
                bit = halves[k]
                if bit < 0 or halves[k + 1] != bit:
                    error = "Bad bit timing"
                    at = k
                    break
                byte = byte << 1 | bit
                out.append(Annotation(t[k], t[k + 2], "bit", str(bit), str(bit), bit, "bits"))
            if error:
                break
            data.append(byte)
            spans.append((t[at + 2], t[at + 18]))
            at += 18
        if error:
            out.append(Annotation(t[z], t[min(at + 1, n)], "error", error, "Err", None, "warning", True))
            return at + 1
        self._report(data, spans, t[z], t[at], out)
        return at

    def _report(
        self, data: list[int], spans: list[tuple[float, float]], t0: float, t1: float, out: list[Annotation]
    ) -> None:
        if len(data) < 3:
            text = f"Packet has only {len(data)} bytes"
            out.append(Annotation(t0, t1, "error", text, "Short", None, "warning", True))
            return
        steps = 14 if self.opt["speed_steps"] in (14, "14") else 28
        parts = explain_packet(data[:-1], steps, bool(self.opt["service_mode"]))
        at = 0
        for part in parts:
            a, b = spans[at][0], spans[at + part.count - 1][1]
            out.append(
                Annotation(a, b, part.kind, part.text, part.short, part.value, detail=dict(part.detail))
            )
            at += part.count
        expected = 0
        for byte in data[:-1]:
            expected ^= byte
        bad = data[-1] != expected
        text = f"Checksum: 0x{data[-1]:02X}" + (f", expected 0x{expected:02X}" if bad else "")
        out.append(Annotation(*spans[-1], "crc", text, f"{data[-1]:02X}", data[-1], "data", bad))
        if bad:
            out.append(Annotation(*spans[-1], "error", "Checksum error", "Sum", None, "warning", True))
        value = int.from_bytes(bytes(data[:-1][-7:]), "big")
        detail = {"bytes": data}
        text = ": ".join(filter(None, (parts[0].text, "; ".join(p.text for p in parts[1:]))))
        out.append(
            Annotation(t0, t1, "frame", text, " ".join(p.short for p in parts), value, "frame", bad, detail)
        )

    @staticmethod
    def _check_timing(width: np.ndarray, half: np.ndarray, t: list[float], out: list[Annotation]) -> None:
        one = (half == 1) & ((width < _STRICT_ONE[0]) | (width > _STRICT_ONE[1]))
        zero = (half == 0) & ((width < _STRICT_ZERO[0]) | (width > _STRICT_ZERO[1]))
        bad = one | zero
        for a in out:
            if a.row == "warning":  # the packet is reported already
                bad[np.searchsorted(t, a.t_start) : np.searchsorted(t, a.t_stop)] = False
        for k in np.flatnonzero(bad).tolist():
            us = float(width[k]) * 1e6
            text = f"Half bit of {us:.1f} \N{MICRO SIGN}s is out of tolerance"
            out.append(Annotation(t[k], t[k + 1], "timing", text, f"{us:.0f}", None, "warning", True))
