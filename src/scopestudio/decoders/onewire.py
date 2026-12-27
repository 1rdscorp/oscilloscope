# SPDX-License-Identifier: GPL-3.0-or-later
"""1-Wire decoder: resets, slots, ROM codes and the thermometer command set.

Slot timing follows Analog Devices application note 126, the command set the DS18B20,
DS18S20 and DS1822 data sheets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from scopestudio.core.units import format_si
from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register
from scopestudio.decoders.logic import (
    BITS_OPTION,
    FORMATS,
    clean_options,
    format_value,
    pulses,
    show_bits,
    sort_annotations,
)


@dataclass(frozen=True)
class _Timing:
    """Decision limits in seconds, halfway between what the standard allows."""

    reset: float  # a longer low pulse is a reset
    zero: float  # a longer low pulse is a 0 (written or read), a shorter one a 1
    presence_wait: float  # latest start of the presence pulse after the reset
    presence_window: float  # time the master has to wait after a reset
    slot: float  # nominal slot length, for drawing


_STANDARD = _Timing(reset=400e-6, zero=17e-6, presence_wait=80e-6, presence_window=480e-6, slot=65e-6)
_OVERDRIVE = _Timing(reset=40e-6, zero=3.5e-6, presence_wait=10e-6, presence_window=48e-6, slot=9e-6)

_ROM_COMMANDS = {
    0x33: "Read ROM", 0x0F: "Read ROM", 0x55: "Match ROM", 0xCC: "Skip ROM", 0xF0: "Search ROM",
    0xEC: "Alarm Search", 0x3C: "Overdrive Skip ROM", 0x69: "Overdrive Match ROM", 0xA5: "Resume",
}  # fmt: skip
_FAMILIES = {
    0x01: "DS1990A", 0x05: "DS2405", 0x10: "DS18S20", 0x12: "DS2406", 0x14: "DS2430A", 0x1D: "DS2423",
    0x20: "DS2450", 0x22: "DS1822", 0x23: "DS2433", 0x26: "DS2438", 0x28: "DS18B20", 0x29: "DS2408",
    0x2D: "DS2431", 0x3A: "DS2413", 0x3B: "MAX31850", 0x42: "DS28EA00",
}  # fmt: skip
_THERMOMETERS = (0x10, 0x22, 0x28, 0x3B, 0x42)
_FUNCTIONS = {
    0x44: "Convert Temperature",
    0x4E: "Write Scratchpad",
    0xBE: "Read Scratchpad",
    0x48: "Copy Scratchpad",
    0xB8: "Recall EEPROM",
    0xB4: "Read Power Supply",
}


def _crc_table() -> tuple[int, ...]:
    table = []
    for value in range(256):
        for _ in range(8):
            value = value >> 1 ^ (0x8C if value & 1 else 0)
        table.append(value)
    return tuple(table)


_TABLE = _crc_table()


def crc8(data: list[int]) -> int:
    """Dallas/Maxim CRC-8.  Zero over a block that includes its own CRC."""
    crc = 0
    for byte in data:
        crc = _TABLE[crc ^ byte]
    return crc


def temperature(scratchpad: list[int], family: int | None) -> float | None:
    """Temperature in degrees Celsius from a 9-byte scratchpad, None if it is no thermometer.

    Without a family code (Skip ROM) the constant bits of the scratchpad tell the type.
    """
    if family is None:
        if scratchpad[4] & 0x9F == 0x1F:
            family = 0x28
        elif scratchpad[4] == scratchpad[5] == 0xFF and scratchpad[7] == 0x10:
            family = 0x10
    if family not in _THERMOMETERS:
        return None
    raw = int.from_bytes(bytes(scratchpad[:2]), "little", signed=True)
    if family == 0x10:
        if scratchpad[7] == 0:
            return raw / 2
        return (raw >> 1) - 0.25 + (scratchpad[7] - scratchpad[6]) / scratchpad[7]
    if family == 0x3B:
        raw &= ~3  # the lowest bits are status flags
    return raw / 16


@dataclass
class _Transaction:
    """Everything between two resets."""

    start: float
    after_reset: float
    bits: list[int] = field(default_factory=list)
    t0: list[float] = field(default_factory=list)
    t1: list[float] = field(default_factory=list)
    stop: float | None = None  # start of the next reset

    def value(self, i: int, n: int = 8) -> int:
        """``n`` bits from ``i`` on, least significant first."""
        return sum(b << k for k, b in enumerate(self.bits[i : i + n]))


@register
class OneWireDecoder(Decoder):
    id = "onewire"
    name = "1-Wire"
    description = "Reset, presence, ROM codes with CRC and DS18x20 thermometers; standard and overdrive"
    lines = (Line("dq", "DQ"),)
    options = (
        Option(
            "speed",
            "Speed",
            "auto",
            ("auto", "standard", "overdrive"),
            help="auto follows the overdrive ROM commands",
        ),
        Option("format", "Show data as", "hex", FORMATS),
        BITS_OPTION,
    )
    trigger_events = {
        "reset": "Reset",
        "presence": "Presence pulse",
        "no_presence": "Missing presence pulse",
        "rom_command": "ROM command",
        "rom": "ROM code (value = family code)",
        "function": "Function command",
        "data": "Data byte",
        "crc_error": "CRC error",
        "transfer": "Transaction (value = function command)",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        signal = signals.get("dq")
        if signal is None or signal.edges.size < 2:
            return []
        opt = clean_options(self.options, self.opt)
        out: list[Annotation] = []
        with_bits = show_bits(opt["bits"], signal.edges.size // 2)
        for transaction in self._slots(signal, opt["speed"], with_bits, out):
            self._protocol(out, transaction, opt["format"])
        return sort_annotations(out)

    # -- link layer -----------------------------------------------------------------

    @staticmethod
    def _initial_timing(falls: np.ndarray, widths: np.ndarray, speed: str) -> _Timing:
        if speed != "auto":
            return _OVERDRIVE if speed == "overdrive" else _STANDARD
        # Before the first reset only the slot spacing tells the speed.
        resets = np.flatnonzero(widths >= _STANDARD.reset)
        n = int(resets[0]) if resets.size else falls.size
        spacing = float(np.median(np.diff(falls[:n]))) if n > 2 else np.inf
        return _OVERDRIVE if spacing < 35e-6 and widths[:n].max() < 100e-6 else _STANDARD

    def _slots(
        self, signal: LogicSignal, speed: str, with_bits: bool, out: list[Annotation]
    ) -> list[_Transaction]:
        """Classify every low pulse and collect the bits after each reset."""
        falls, rises = pulses(signal, False)
        rises = np.minimum(rises, signal.t_stop)
        if falls.size == 0:
            return []
        timing = self._initial_timing(falls, rises - falls, speed)
        next_fall = np.append(falls[1:], np.inf).tolist()
        transactions: list[_Transaction] = []
        current: _Transaction | None = None
        presence_due = False
        cut_off = float(rises[-1]) >= signal.t_stop
        last = falls.size - 1
        for i, (fall, rise, following) in enumerate(
            zip(falls.tolist(), rises.tolist(), next_fall, strict=True)
        ):
            width = rise - fall
            if width >= timing.reset or (speed == "auto" and width >= _STANDARD.reset):
                if speed == "auto" and width >= _STANDARD.reset:
                    timing = _STANDARD
                name = "Reset" if timing is _STANDARD else "Overdrive reset"
                out.append(
                    Annotation(
                        fall, rise, "reset", f"{name} {format_si(width, 's', 3)}", "RST",
                        detail={"duration": width},
                    )
                )  # fmt: skip
                if current is not None:
                    current.stop = fall
                current = _Transaction(fall, rise)
                transactions.append(current)
                presence_due = following - rise <= timing.presence_wait
                window_stop = rise + timing.presence_window
                if not presence_due and min(following, signal.t_stop) > rise + timing.presence_wait:
                    text = "No presence pulse: no device answered"
                    b = min(window_stop, following, signal.t_stop)
                    out.append(Annotation(rise, b, "no_presence", text, "?", None, "warning", True))
                continue
            if i == last and cut_off:
                break
            if presence_due:
                presence_due = False
                text = f"Presence {format_si(width, 's', 3)}"
                out.append(Annotation(fall, rise, "presence", text, "PRES", detail={"duration": width}))
                continue
            bit = int(width < timing.zero)
            cell_stop = max(rise, min(following, fall + timing.slot))
            if with_bits:
                out.append(Annotation(fall, cell_stop, "bit", str(bit), str(bit), bit, "bits"))
            if current is None:
                continue
            current.bits.append(bit)
            current.t0.append(fall)
            current.t1.append(cell_stop)
            if speed == "auto" and len(current.bits) == 8 and current.value(0) in (0x3C, 0x69):
                timing = _OVERDRIVE
        if not transactions:
            text = "No reset in the record, bytes cannot be aligned"
            a, b = float(falls[0]), float(rises[-1])
            out.append(Annotation(a, b, "no_reset", text, "no reset", None, "warning"))
        return transactions

    # -- network layer --------------------------------------------------------------

    def _protocol(self, out: list[Annotation], tr: _Transaction, fmt: str) -> None:
        n = len(tr.bits)
        if n < 8:
            if n and tr.stop is not None:
                self._incomplete(out, tr, 0)
            return
        command = tr.value(0)
        name = _ROM_COMMANDS.get(command, "Unknown ROM command")
        text = f"{name} (0x{command:02X})"
        out.append(Annotation(tr.t0[0], tr.t1[7], "rom_command", text, name, command))
        detail: dict = {"rom_command": command}
        parts: list[str] = []
        error = False
        pos = 8
        family: int | None = None
        if command in (0xF0, 0xEC):
            rom, error = self._search(out, tr, detail)
            pos = min(n, 8 + 192)
        elif command in (0x33, 0x0F, 0x55, 0x69):
            rom = [tr.value(8 + 8 * k) for k in range(8)] if n >= 72 else None
            if rom is not None:
                self._rom_fields(out, tr, rom)
            pos = 72
        else:
            rom = None
        if rom is not None:
            family = rom[0]
            code = f"{family:02X}-{bytes(rom[6:0:-1]).hex().upper()}"
            parts.append(f"{_FAMILIES.get(family, 'Device')} {code}")
            detail |= {"rom": code, "family": family}
            if crc8(rom):
                error = True
                a = 8 if command in (0xF0, 0xEC) else 64
                b = pos - 1
                text = f"ROM CRC error: 0x{rom[7]:02X}, expected 0x{crc8(rom[:7]):02X}"
                out.append(Annotation(tr.t0[a], tr.t1[b], "crc_error", text, "CRC", None, "warning", True))
        else:
            parts.append(name)
        value = command
        if n > pos and n - pos >= 8:
            value, summary, failed = self._function(out, tr, pos, family, fmt, detail)
            parts.append(summary)
            error |= failed
        elif n > pos and tr.stop is not None:
            self._incomplete(out, tr, pos)
        end = tr.t1[-1] if tr.stop is None else min(tr.t1[-1], tr.stop)
        text = ": ".join(parts)
        out.append(Annotation(tr.start, end, "transfer", text, parts[-1], value, "frame", error, detail))

    @staticmethod
    def _incomplete(out: list[Annotation], tr: _Transaction, pos: int) -> None:
        text = f"Incomplete byte: {len(tr.bits) - pos} of 8 bits"
        out.append(Annotation(tr.t0[pos], tr.t1[-1], "incomplete", text, "ERR", None, "warning", True))

    @staticmethod
    def _rom_fields(out: list[Annotation], tr: _Transaction, rom: list[int]) -> None:
        family = _FAMILIES.get(rom[0], "unknown family")
        serial = bytes(rom[6:0:-1]).hex().upper()
        ok = crc8(rom) == 0
        out.append(Annotation(tr.t0[8], tr.t1[15], "rom", f"Family 0x{rom[0]:02X}: {family}", family, rom[0]))
        out.append(Annotation(tr.t0[16], tr.t1[63], "serial", f"Serial {serial}", serial))
        text = f"CRC 0x{rom[7]:02X}" + (" OK" if ok else "")
        out.append(Annotation(tr.t0[64], tr.t1[71], "crc", text, "CRC", rom[7], "data", not ok))

    @staticmethod
    def _search(out: list[Annotation], tr: _Transaction, detail: dict) -> tuple[list[int] | None, bool]:
        """The 64 triplets (bit, complement, direction) of one search pass."""
        bits = tr.bits[8 : 8 + 192]
        silent = next((k for k in range(0, len(bits) - 1, 3) if bits[k] and bits[k + 1]), None)
        if silent is not None:
            a, b = tr.t0[8 + silent], tr.t1[9 + silent]
            text = f"Search: no device answered at bit {silent // 3}"
            out.append(Annotation(a, b, "no_device", text, "none", silent // 3, "warning", True))
            return None, True
        if len(bits) < 192:
            return None, False
        direction = bits[2::3]
        rom = [sum(b << k for k, b in enumerate(direction[i : i + 8])) for i in range(0, 64, 8)]
        conflicts = [k // 3 for k in range(0, 192, 3) if not bits[k] and not bits[k + 1]]
        detail["conflicts"] = conflicts
        code = f"{rom[0]:02X}-{bytes(rom[6:0:-1]).hex().upper()}"
        text = f"Found {_FAMILIES.get(rom[0], 'device')} {code}, {len(conflicts)} conflicts"
        out.append(Annotation(tr.t0[8], tr.t1[199], "rom", text, code, rom[0]))
        return rom, False

    def _function(
        self, out: list[Annotation], tr: _Transaction, pos: int, family: int | None, fmt: str, detail: dict
    ) -> tuple[int, str, bool]:
        """Function command and its data; returns (command, summary, error)."""
        n = len(tr.bits)
        command = tr.value(pos)
        thermometer = (family is None or family in _THERMOMETERS) and command in _FUNCTIONS
        name = _FUNCTIONS[command] if thermometer else f"Command 0x{command:02X}"
        text = f"{name} (0x{command:02X})" if thermometer else name
        out.append(Annotation(tr.t0[pos], tr.t1[pos + 7], "function", text, name, command))
        detail["function"] = command
        pos += 8
        if thermometer and command in (0x44, 0x48, 0xB8, 0xB4):
            # Single read slots: status instead of bytes.
            status = tr.bits[pos:]
            if not status:
                return command, name, False
            if command == 0xB4:
                result = "external supply" if status[0] else "parasite power"
            else:
                result = "done" if status[-1] else "busy"
            out.append(Annotation(tr.t0[pos], tr.t1[-1], "status", result.capitalize(), result, status[-1]))
            return command, f"{name}, {result}", False
        data = [tr.value(i) for i in range(pos, n - 7, 8)]
        detail["data"] = data
        checked = thermometer and command == 0xBE and len(data) >= 9
        for k, v in enumerate(data):
            i = pos + 8 * k
            if checked and k == 8:
                ok = crc8(data[:9]) == 0
                text = f"CRC 0x{v:02X}" + (" OK" if ok else "")
                out.append(Annotation(tr.t0[i], tr.t1[i + 7], "crc", text, "CRC", v, "data", not ok))
            else:
                out.append(Annotation(tr.t0[i], tr.t1[i + 7], "data", *format_value(v, 8, fmt), v))
        if (n - pos) % 8 and tr.stop is not None:
            self._incomplete(out, tr, pos + 8 * len(data))
        summary = name + (" " + " ".join(f"{v:02X}" for v in data[:32]) if data else "")
        if not checked:
            return command, summary, False
        if crc8(data[:9]):
            i = pos + 64
            text = f"Scratchpad CRC error: 0x{data[8]:02X}, expected 0x{crc8(data[:8]):02X}"
            out.append(Annotation(tr.t0[i], tr.t1[i + 7], "crc_error", text, "CRC", None, "warning", True))
            return command, summary, True
        degrees = temperature(data[:9], family)
        if degrees is not None:
            detail["temperature"] = degrees
            summary = f"{name}: {degrees:.4g} \N{DEGREE SIGN}C"
        return command, summary, False
