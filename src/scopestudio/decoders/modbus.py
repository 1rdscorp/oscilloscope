# SPDX-License-Identifier: GPL-3.0-or-later
"""Modbus RTU decoder: frames, CRC-16 and the fields of requests and responses."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register
from scopestudio.decoders.logic import BITS_OPTION, clean_options, crop, invert, sort_annotations
from scopestudio.decoders.uart import (
    Chars,
    UartFormat,
    bit_annotations,
    decode_chars,
    detect_baud,
    error_annotations,
)

FUNCTIONS = {
    1: "Read Coils", 2: "Read Discrete Inputs", 3: "Read Holding Registers", 4: "Read Input Registers",
    5: "Write Single Coil", 6: "Write Single Register", 7: "Read Exception Status", 8: "Diagnostics",
    11: "Get Comm Event Counter", 12: "Get Comm Event Log", 15: "Write Multiple Coils",
    16: "Write Multiple Registers", 17: "Report Server ID", 20: "Read File Record",
    21: "Write File Record", 22: "Mask Write Register", 23: "Read/Write Multiple Registers",
    24: "Read FIFO Queue", 43: "Encapsulated Interface",
}  # fmt: skip
EXCEPTIONS = {
    1: "Illegal Function", 2: "Illegal Data Address", 3: "Illegal Data Value", 4: "Server Device Failure",
    5: "Acknowledge", 6: "Server Device Busy", 8: "Memory Parity Error", 10: "Gateway Path Unavailable",
    11: "Gateway Target Failed to Respond",
}  # fmt: skip


def _crc_table() -> tuple[int, ...]:
    table = []
    for value in range(256):
        for _ in range(8):
            value = value >> 1 ^ (0xA001 if value & 1 else 0)
        table.append(value)
    return tuple(table)


_TABLE = _crc_table()


def crc16(data: list[int]) -> int:
    """CRC-16/MODBUS; the low byte is sent first."""
    crc = 0xFFFF
    for byte in data:
        crc = crc >> 8 ^ _TABLE[(crc ^ byte) & 0xFF]
    return crc


@dataclass
class _Fields:
    """Named byte ranges of a frame: (first, last + 1, kind, text, short, value)."""

    role: str = ""  # request | response | exception | ""
    items: list[tuple[int, int, str, str, str, int | None]] = field(default_factory=list)
    summary: str = ""

    def word(self, body: list[int], i: int, kind: str, name: str, *, hexadecimal: bool = False) -> int:
        value = body[i] << 8 | body[i + 1]
        shown = f"0x{value:04X}" if hexadecimal else str(value)
        self.items.append((i, i + 2, kind, f"{name}: {shown}", shown, value))
        return value

    def registers(self, body: list[int], start: int, stop: int, address: int | None) -> None:
        for n, i in enumerate(range(start, stop - 1, 2)):
            name = f"Register {address + n}" if address is not None else f"Value {n}"
            self.word(body, i, "value", name)

    def coils(self, body: list[int], start: int, stop: int, address: int | None) -> None:
        for n, i in enumerate(range(start, stop)):
            first = (address or 0) + 8 * n
            bits = f"{body[i]:08b}"[::-1]
            self.items.append((i, i + 1, "value", f"Coils {first}+: {bits}", bits, body[i]))


def _interpret(body: list[int], request: list[int] | None) -> _Fields:
    """Name the fields of ``body`` (address to last data byte, without CRC).

    ``request`` is the preceding frame if it was an unanswered request.  It decides between
    request and response where the bytes alone are ambiguous, and supplies the addresses that
    a read response does not repeat.
    """
    f = _Fields()
    unit, function, n = body[0], body[1], len(body)
    pending = request is not None and request[0] == unit and request[1] == function & 0x7F
    if function & 0x80:
        if n == 3:
            f.role = "exception"
            reason = EXCEPTIONS.get(body[2], f"code {body[2]}")
            f.items.append((2, 3, "exception", f"Exception: {reason}", f"EX{body[2]}", body[2]))
            f.summary = reason
        return f
    count_matches = n >= 3 and body[2] == n - 3
    if function in (1, 2, 3, 4):
        # Six bytes may be either; registers come in pairs, so an odd count is not theirs.
        if count_matches and (n != 6 or (pending and function in (1, 2))):
            f.role = "response"
            f.items.append((2, 3, "count", f"Byte count: {body[2]}", str(body[2]), body[2]))
            address = request[2] << 8 | request[3] if pending and request and len(request) >= 4 else None
            (f.registers if function in (3, 4) else f.coils)(body, 3, n, address)
            values = [item[4] for item in f.items[1:]]
            f.summary = ", ".join(values[:16]) + (" \N{HORIZONTAL ELLIPSIS}" if len(values) > 16 else "")
        elif n == 6:
            f.role = "request"
            a = f.word(body, 2, "register", "Start address")
            q = f.word(body, 4, "quantity", "Quantity")
            f.summary = f"{q} from {a}"
    elif function in (5, 6) and n == 6:
        f.role = "response" if pending and request == body else "request"
        a = f.word(body, 2, "register", "Address")
        v = f.word(body, 4, "value", "Value", hexadecimal=function == 5)
        f.summary = f"{a} = " + ({0xFF00: "ON", 0: "OFF"}.get(v, f"0x{v:04X}") if function == 5 else str(v))
    elif function in (15, 16):
        if n == 6:
            f.role = "response"
            a = f.word(body, 2, "register", "Start address")
            q = f.word(body, 4, "quantity", "Quantity")
            f.summary = f"{q} from {a}"
        elif n >= 7 and body[6] == n - 7:
            f.role = "request"
            a = f.word(body, 2, "register", "Start address")
            q = f.word(body, 4, "quantity", "Quantity")
            f.items.append((6, 7, "count", f"Byte count: {body[6]}", str(body[6]), body[6]))
            (f.registers if function == 16 else f.coils)(body, 7, n, a)
            f.summary = f"{q} from {a}"
    if not f.role:
        f.role = "response" if pending else ""
        f.items += [(i, i + 1, "data", f"0x{body[i]:02X}", f"{body[i]:02X}", body[i]) for i in range(2, n)]
        f.summary = " ".join(f"{v:02X}" for v in body[2:34])
    return f


@register
class ModbusDecoder(Decoder):
    id = "modbus"
    name = "Modbus RTU"
    description = "RS-485 or RS-232 frames with CRC check and named fields"
    lines = (Line("bus", "Bus (RS-485) or TX"), Line("rx", "RX (RS-232 only)", optional=True))
    options = (
        Option("baud", "Baud rate", 0.0, minimum=0.0, maximum=10e6, unit="Bd", help="0 = automatic"),
        Option("parity", "Parity", "auto", ("auto", "none", "even", "odd")),
        Option("stop_bits", "Stop bits", 1.0, (1.0, 2.0)),
        Option("inverted", "Inverted", False, help="RS-485 line B, or RS-232 levels"),
        Option(
            "gap",
            "Frame gap",
            3.5,
            minimum=1.0,
            maximum=100.0,
            unit="characters",
            help="Idle time that ends a frame",
        ),
        BITS_OPTION,
    )
    trigger_events = {
        "address": "Unit address",
        "function": "Function code",
        "frame": "Frame (value = unit address)",
        "register": "Register address",
        "value": "Register or coil value",
        "exception": "Exception response",
        "crc_error": "CRC error",
        "short_frame": "Incomplete frame",
        "parity_error": "Parity error",
        "frame_error": "Framing error",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        opt = clean_options(self.options, self.opt)
        out: list[Annotation] = []
        frames: list[tuple[str, Chars]] = []
        used = [line.key for line in self.lines if signals.get(line.key) is not None]
        for number, key in enumerate(used):
            signal = invert(signals[key]) if opt["inverted"] else signals[key]
            baud = opt["baud"] or detect_baud(signal)
            if not baud > 0:
                continue
            fmt = UartFormat(8, opt["parity"], opt["stop_bits"])
            if opt["parity"] == "auto":
                fmt = self._detect_parity(signal, baud, opt)
            chars = decode_chars(signal, 1 / baud, fmt)
            suffix = f"/{key}" if number else ""
            out += bit_annotations(chars, opt["bits"], suffix)
            out += error_annotations(chars, suffix)
            if len(chars) == 0:
                continue
            parts = self._split(chars, opt["gap"])
            # A frame that touches the start or end of the record may be cut off.  It only
            # counts if its CRC is right.
            limit = opt["gap"] * fmt.length * chars.bit_time
            if signal.t_stop - parts[-1].stop[-1] < limit and crc16(parts[-1].value.tolist()):
                parts.pop()
            if parts and chars.start[0] - signal.t_start < limit and crc16(parts[0].value.tolist()):
                parts.pop(0)
            frames += [(suffix, part) for part in parts]
        frames.sort(key=lambda item: item[1].start[0])
        request: list[int] | None = None
        for suffix, chars in frames:
            request = self._frame(out, chars, suffix, request)
        return sort_annotations(out)

    @staticmethod
    def _split(chars: Chars, gap: float) -> list[Chars]:
        """Frames, separated by ``gap`` idle characters.

        Above 19200 baud the standard fixes the gap at 1.75 ms, but devices are often faster,
        so the limit in characters is used at every rate.
        """
        limit = gap * chars.format.length * chars.bit_time
        first = np.flatnonzero(chars.start[1:] - chars.stop[:-1] > limit) + 1
        bounds = [0, *first.tolist(), len(chars)]
        return [chars.select(slice(a, b)) for a, b in itertools.pairwise(bounds)]

    def _detect_parity(self, signal: LogicSignal, baud: float, opt: dict) -> UartFormat:
        """The parity that gives the most correct CRCs at the start of the record, else the
        fewest character errors; "even", the standard, wins a draw."""
        sample = signal
        if signal.edges.size > 5000:
            sample = crop(signal, signal.t_start, float(signal.edges[5000]))
        best, best_score = UartFormat(8, "even", opt["stop_bits"]), (-1, 0.0)
        for parity in ("even", "none", "odd"):
            fmt = UartFormat(8, parity, opt["stop_bits"])
            chars = decode_chars(sample, 1 / baud, fmt)
            if len(chars) == 0:
                continue
            frames = self._split(chars, opt["gap"])
            # Without parity the values are right too, but a parity bit of 0 looks like a framing error.
            good = sum(
                len(f) >= 4 and not (f.frame_error | f.parity_error).any() and crc16(f.value.tolist()) == 0
                for f in frames
            )
            score = good, -float(np.mean(chars.frame_error | chars.parity_error))
            if score > best_score:
                best, best_score = fmt, score
        return best

    @staticmethod
    def _frame(
        out: list[Annotation], chars: Chars, suffix: str, request: list[int] | None
    ) -> list[int] | None:
        """Annotate one frame; returns it if it is a request that expects an answer."""
        value = chars.value.tolist()
        t0, t1 = chars.data_start.tolist(), chars.data_stop.tolist()
        begin, end = float(chars.start[0]), float(chars.stop[-1])
        row, warning = "data" + suffix, "warning" + suffix
        damaged = bool((chars.parity_error | chars.frame_error | chars.is_break).any())

        def raw(first: int, last: int) -> None:
            out.extend(
                Annotation(t0[i], t1[i], "data", f"0x{value[i]:02X}", f"{value[i]:02X}", value[i], row)
                for i in range(first, last)
            )

        if len(value) < 4:
            raw(0, len(value))
            if not damaged:
                text = f"Incomplete frame: {len(value)} bytes"
                out.append(Annotation(t0[0], t1[-1], "short_frame", text, "LEN", len(value), warning, True))
            return None
        body = value[:-2]
        received, expected = value[-1] << 8 | value[-2], crc16(body)
        crc_ok = received == expected
        unit, function = body[0], body[1]
        who = "Broadcast" if unit == 0 else f"Unit {unit}"
        name = FUNCTIONS.get(function & 0x7F, f"Function {function & 0x7F}")
        fields = _interpret(body, request) if crc_ok else _Fields()
        out.append(Annotation(t0[0], t1[0], "address", who, str(unit), unit, row))
        out.append(
            Annotation(t0[1], t1[1], "function", f"{function & 0x7F}: {name}", f"F{function}", function, row)
        )
        if crc_ok:
            for i, j, kind, text, short, v in fields.items:
                out.append(Annotation(t0[i], t1[j - 1], kind, text, short, v, row, kind == "exception"))
        else:
            raw(2, len(body))
        text = f"CRC: 0x{received:04X}" + (" OK" if crc_ok else "")
        out.append(Annotation(t0[-2], t1[-1], "crc", text, "CRC", received, row, not crc_ok))
        if not crc_ok:
            text = f"CRC error: 0x{expected:04X} expected"
            if not damaged:
                out.append(Annotation(t0[-2], t1[-1], "crc_error", text, "CRC", None, warning, True))
        role = {"request": "\N{RIGHTWARDS ARROW}", "response": "\N{LEFTWARDS ARROW}"}.get(fields.role, "")
        text = " ".join(part for part in (who, role, name) if part)
        if fields.role == "exception":
            text += f": EXCEPTION {fields.summary}"
        elif fields.summary:
            text += f": {fields.summary}"
        detail = {
            "unit": unit, "function": function, "role": fields.role, "data": body[2:], "crc_ok": crc_ok,
            "baud": 1 / chars.bit_time,
        }  # fmt: skip
        error = not crc_ok or fields.role == "exception"
        out.append(
            Annotation(
                begin, end, "frame", text, f"{unit}:F{function}", unit, "frame" + suffix, error, detail
            )
        )
        return body if crc_ok and fields.role == "request" and unit else None
