# SPDX-License-Identifier: GPL-3.0-or-later
"""PS/2 keyboard and mouse port, both directions.

The device always makes the clock (10-16.7 kHz).  Device to host: 11 bits (start, eight data
bits with the least significant first, odd parity, stop), valid while the clock is low.
Host to device: the host holds the clock low for at least 100 us, pulls data low as start
bit and releases the clock; it changes data while the clock is low, the device reads it at
the rising edge and confirms with a low data line in the eleventh clock.
"""

from __future__ import annotations

import itertools
from typing import NamedTuple

import numpy as np

from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register

SCAN_CODES = {
    0x01: "F9", 0x03: "F5", 0x04: "F3", 0x05: "F1", 0x06: "F2", 0x07: "F12", 0x09: "F10", 0x0A: "F8", 0x0B: "F6",
    0x0C: "F4", 0x0D: "Tab", 0x0E: "`", 0x11: "Left Alt", 0x12: "Left Shift", 0x14: "Left Ctrl", 0x15: "Q",
    0x16: "1", 0x1A: "Z", 0x1B: "S", 0x1C: "A", 0x1D: "W", 0x1E: "2", 0x21: "C", 0x22: "X", 0x23: "D", 0x24: "E",
    0x25: "4", 0x26: "3", 0x29: "Space", 0x2A: "V", 0x2B: "F", 0x2C: "T", 0x2D: "R", 0x2E: "5", 0x31: "N",
    0x32: "B", 0x33: "H", 0x34: "G", 0x35: "Y", 0x36: "6", 0x3A: "M", 0x3B: "J", 0x3C: "U", 0x3D: "7", 0x3E: "8",
    0x41: ",", 0x42: "K", 0x43: "I", 0x44: "O", 0x45: "0", 0x46: "9", 0x49: ".", 0x4A: "/", 0x4B: "L", 0x4C: ";",
    0x4D: "P", 0x4E: "-", 0x52: "'", 0x54: "[", 0x55: "=", 0x58: "Caps Lock", 0x59: "Right Shift", 0x5A: "Enter",
    0x5B: "]", 0x5D: "\\", 0x61: "<", 0x66: "Backspace", 0x69: "Keypad 1", 0x6B: "Keypad 4", 0x6C: "Keypad 7",
    0x70: "Keypad 0", 0x71: "Keypad .", 0x72: "Keypad 2", 0x73: "Keypad 5", 0x74: "Keypad 6", 0x75: "Keypad 8",
    0x76: "Esc", 0x77: "Num Lock", 0x78: "F11", 0x79: "Keypad +", 0x7A: "Keypad 3", 0x7B: "Keypad -",
    0x7C: "Keypad *", 0x7D: "Keypad 9", 0x7E: "Scroll Lock", 0x83: "F7", 0x84: "SysRq",
}  # fmt: skip

#: Scan codes after an 0xE0 prefix.
EXTENDED_CODES = {
    0x10: "Web Search", 0x11: "Right Alt", 0x12: "Print Screen (1)", 0x14: "Right Ctrl", 0x15: "Previous Track",
    0x18: "Web Favourites", 0x1F: "Left Windows", 0x20: "Web Refresh", 0x21: "Volume Down", 0x23: "Mute",
    0x27: "Right Windows", 0x28: "Web Stop", 0x2B: "Calculator", 0x2F: "Menu", 0x30: "Web Forward",
    0x32: "Volume Up", 0x34: "Play/Pause", 0x37: "Power", 0x38: "Web Back", 0x3A: "Web Home", 0x3B: "Stop",
    0x3F: "Sleep", 0x40: "My Computer", 0x48: "E-mail", 0x4A: "Keypad /", 0x4D: "Next Track",
    0x50: "Media Select", 0x5A: "Keypad Enter", 0x5E: "Wake", 0x69: "End", 0x6B: "Left", 0x6C: "Home",
    0x70: "Insert", 0x71: "Delete", 0x72: "Down", 0x74: "Right", 0x75: "Up", 0x7A: "Page Down",
    0x7C: "Print Screen", 0x7D: "Page Up",
}  # fmt: skip
_PAUSE = (0xE1, 0x14, 0x77, 0xE1, 0xF0, 0x14, 0xF0, 0x77)

_REPLIES = {
    0xAA: "Self test passed",
    0xEE: "Echo",
    0xFA: "Acknowledge",
    0xFC: "Self test failed",
    0xFE: "Resend",
}
_KEYBOARD_REPLIES = _REPLIES | {0x00: "Key buffer overflow", 0xFF: "Key error"}
_COMMON_COMMANDS = {
    0xEE: "Echo", 0xF2: "Read ID", 0xF4: "Enable", 0xF5: "Disable", 0xF6: "Set defaults", 0xFE: "Resend",
    0xFF: "Reset",
}  # fmt: skip
_KEYBOARD_COMMANDS = _COMMON_COMMANDS | {0xED: "Set LEDs", 0xF0: "Scan code set", 0xF3: "Typematic rate"}
_MOUSE_COMMANDS = _COMMON_COMMANDS | {
    0xE6: "Scaling 1:1", 0xE7: "Scaling 2:1", 0xE8: "Resolution", 0xE9: "Status request", 0xEA: "Stream mode",
    0xEB: "Read data", 0xEC: "Reset wrap mode", 0xEE: "Wrap mode", 0xF0: "Remote mode", 0xF3: "Sample rate",
}  # fmt: skip
_WITH_ARGUMENT = {"Set LEDs", "Scan code set", "Typematic rate", "Resolution", "Sample rate"}

KEYBOARD, MOUSE, RAW = "Keyboard", "Mouse", "Bytes only"


class _Byte(NamedTuple):
    start: float
    stop: float
    value: int
    from_host: bool


@register
class Ps2Decoder(Decoder):
    id = "ps2"
    name = "PS/2"
    description = (
        "Keyboard and mouse port in both directions: parity, acknowledge, key names (scan code set 2), "
        "commands and mouse movements."
    )
    lines = (Line("clk", "Clock"), Line("data", "Data"))
    options = (
        Option("device", "Device", KEYBOARD, choices=(KEYBOARD, MOUSE, RAW), help="How to explain the bytes"),
    )
    trigger_events = {
        "data": "Byte from the device",
        "command": "Byte from the host",
        "key": "Key pressed (scan code, 0xE0xx if extended)",
        "release": "Key released (scan code)",
        "error": "Error",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        clk, data = signals.get("clk"), signals.get("data")
        if clk is None or data is None:
            return []
        fall = clk.falling
        if len(fall) < 2:
            return []
        rise = clk.rising if clk.initial else clk.rising[1:]  # the end of every low pulse
        whole = len(rise) == len(fall)
        if not whole:  # the clock is still low when the record ends
            rise = np.append(rise, max(clk.t_stop, fall[-1]))
        low = rise - fall
        period = float(np.median(np.diff(fall)))
        low_time = float(np.median(low))

        out: list[Annotation] = []
        received = self._receive(fall, rise, low, period, low_time, whole, clk, data, out)
        if self.opt["device"] == MOUSE:
            _explain_mouse(received, out)
        elif self.opt["device"] != RAW:
            _explain_keyboard(received, out)
        out.sort(key=lambda a: a.t_start)
        return out

    def _receive(
        self,
        fall: np.ndarray,
        rise: np.ndarray,
        low: np.ndarray,
        period: float,
        low_time: float,
        whole: bool,
        clk: LogicSignal,
        data: LogicSignal,
        out: list[Annotation],
    ) -> list[_Byte]:
        """Find the frames of both directions."""
        n = len(fall)
        f, r = fall.tolist(), rise.tolist()
        at_low = np.asarray(data.level_at((fall + rise) / 2), dtype=int).tolist()  # what the host reads
        at_rise = np.asarray(data.level_at(rise), dtype=int).tolist()  # what the device reads
        held = low > 1.6 * low_time  # the host inhibits the clock
        gap = np.append(np.diff(fall), clk.t_stop - f[-1]) > 2.2 * period  # a pause follows this clock pulse
        breaks = (gap | held).tolist()

        received: list[_Byte] = []
        k = 0
        # Without an idle bus at the beginning the record may start inside a frame.
        synchronous = clk.initial and data.initial and f[0] - clk.t_start > 2.2 * period

        def intact(i: int) -> bool:
            """Are the eleven clock pulses from ``i`` on a byte from the device without any error?"""
            return bool(not at_low[i] and sum(at_low[i + 1 : i + 10]) % 2 and at_low[i + 10])

        while k < n:
            request = held[k] and not at_rise[k] and (whole or k < n - 1)
            if held[k] and not request:
                out.append(Annotation(f[k], r[k], "inhibit", "Host holds the clock", "Inh"))
                synchronous = True
                k += 1
                continue
            if not synchronous and not request:
                # The next pause shows where frames begin and end.  Only intact bytes right before it
                # are certain not to be a part of something else.
                pause = next((i for i in range(k, n) if breaks[i]), n)
                if pause == n:
                    break
                start = pause if held[pause] else pause + 1
                while start - 11 >= k and intact(start - 11):
                    start -= 11
                k = start
                synchronous = True
                continue
            first = k + 1 if request else k
            last = first + 10
            stopped = next((i for i in range(first, min(last, n)) if breaks[i]), None)
            if stopped is None and last >= n:
                break  # the record ends inside the frame
            if stopped is not None:
                if synchronous:
                    count = stopped - first + (not held[stopped])
                    text = "Host stopped the transfer" if held[stopped] else f"Frame ends after {count} bits"
                    t0, t1 = f[k], f[stopped] if held[stopped] else r[stopped]
                    out.append(Annotation(t0, t1, "error", text, f"{count} bit", None, "warning", True))
                synchronous = True
                k = stopped if held[stopped] else stopped + 1
                continue
            if not request and at_low[k]:
                out.append(Annotation(f[k], r[k], "error", "No start bit", "Start", None, "warning", True))
                synchronous = False
                k += 1
                continue
            bits = [*at_rise[first:last], at_low[last]] if request else at_low[first : last + 1]
            byte = self._byte(f, r, bits, first, request, period, out)
            if request:
                out.append(Annotation(f[k], f[first], "request", "Request to send", "RTS", None, "bits"))
                if bits[10]:
                    text = "Device did not acknowledge"
                    out.append(Annotation(f[last], r[last], "error", text, "NAK", None, "warning", True))
            received.append(byte)
            synchronous = True
            k = last + 1
        return received

    @staticmethod
    def _byte(
        f: list[float],
        r: list[float],
        bits: list[int],
        first: int,
        from_host: bool,
        period: float,
        out: list[Annotation],
    ) -> _Byte:
        """Annotate the eleven clock pulses from ``first`` on and return the byte."""
        names = ["D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "Parity", "Stop"]
        names = [*names, "ACK"] if from_host else ["Start", *names]
        offset = 0 if from_host else 1
        end = min(f[first + 10] + period, r[first + 10] + period / 2)
        end = min(end, f[first + 11]) if first + 11 < len(f) else end
        limits = [*f[first : first + 11], end]
        for i, (name, bit) in enumerate(zip(names, bits, strict=True)):
            kind = "bit" if name.startswith("D") else name.lower()
            out.append(Annotation(limits[i], limits[i + 1], kind, f"{name}: {bit}", str(bit), bit, "bits"))
        value = sum(bits[offset + i] << i for i in range(8))
        t0, t1 = limits[offset], limits[offset + 8]
        good = (value.bit_count() + bits[offset + 8]) % 2 == 1
        kind, who = ("command", "Host") if from_host else ("data", "Device")
        out.append(Annotation(t0, t1, kind, f"{who}: 0x{value:02X}", f"{value:02X}", value, "data", not good))
        if not good:
            a, b = limits[offset + 8], limits[offset + 9]
            out.append(Annotation(a, b, "error", "Parity error", "Par", None, "warning", True))
        if not bits[offset + 9]:
            a, b = limits[offset + 9], limits[offset + 10]
            out.append(Annotation(a, b, "error", "Stop bit is low", "Stop", None, "warning", True))
        return _Byte(limits[0], end, value, from_host)


def _command(byte: _Byte, names: dict[int, str], waiting: str) -> tuple[Annotation, str]:
    """Explain a byte from the host; ``waiting`` is the command that still needs an argument."""
    value = byte.value
    if waiting and value not in (0xFE, 0xFF):
        text = f"{waiting}: 0x{value:02X}"
        if waiting == "Set LEDs":
            leds = [name for k, name in enumerate(("Scroll", "Num", "Caps")) if value >> k & 1]
            text = f"Set LEDs: {', '.join(leds) or 'all off'}"
        elif waiting == "Sample rate":
            text = f"Sample rate: {value}/s"
        elif waiting == "Resolution" and value < 4:
            text = f"Resolution: {1 << value} counts/mm"
        waiting = ""
    else:
        name = names.get(value, f"Unknown 0x{value:02X}")
        text = f"Host command: {name}"
        waiting = name if name in _WITH_ARGUMENT else ""
    return Annotation(byte.start, byte.stop, "host", text, f"{value:02X}", value, "frame"), waiting


def _explain_keyboard(received: list[_Byte], out: list[Annotation]) -> None:
    """Join prefixes and scan codes to key names."""
    waiting = ""
    i = 0
    while i < len(received):
        byte = received[i]
        if byte.from_host:
            annotation, waiting = _command(byte, _KEYBOARD_COMMANDS, waiting)
            out.append(annotation)
            i += 1
            continue
        j = i
        codes = [b.value for b in received[i : i + 8] if not b.from_host]
        if tuple(codes) == _PAUSE:
            j = i + 7
            out.append(Annotation(byte.start, received[j].stop, "key", "Press Pause", "Pause", 0xE1, "frame"))
            i = j + 1
            continue
        extended = byte.value == 0xE0
        j += extended
        released = j < len(received) and received[j].value == 0xF0
        j += released
        if j >= len(received) or any(b.from_host for b in received[i : j + 1]):
            i += 1  # the record or the device stops after a prefix
            continue
        code, span = received[j].value, (byte.start, received[j].stop)
        i = j + 1
        if not extended and not released and code == 0xAB and i < len(received) and not received[i].from_host:
            text = f"Keyboard ID AB {received[i].value:02X}"
            out.append(Annotation(byte.start, received[i].stop, "reply", text, "ID", code, "frame"))
            i += 1
            continue
        if not extended and not released and code in _KEYBOARD_REPLIES:
            out.append(Annotation(*span, "reply", _KEYBOARD_REPLIES[code], f"{code:02X}", code, "frame"))
            continue
        name = (EXTENDED_CODES if extended else SCAN_CODES).get(code)
        if name is None:
            out.append(
                Annotation(*span, "reply", f"Unknown scan code 0x{code:02X}", f"{code:02X}", code, "frame")
            )
            continue
        kind, verb = ("release", "Release") if released else ("key", "Press")
        value = 0xE000 | code if extended else code
        out.append(Annotation(*span, kind, f"{verb} {name}", name, value, "frame", detail={"key": name}))


def _explain_mouse(received: list[_Byte], out: list[Annotation]) -> None:
    """Movement packets of three bytes, replies and commands."""
    waiting = ""
    replies = 0  # bytes the device still owes to the host
    i = 0
    while i < len(received):
        byte = received[i]
        if byte.from_host:
            annotation, waiting = _command(byte, _MOUSE_COMMANDS, waiting)
            out.append(annotation)
            replies = {0xFF: 3, 0xF2: 2, 0xE9: 4, 0xEB: 1}.get(byte.value, 1)
            i += 1
            continue
        packet = received[i : i + 3]
        # Bit 3 of the first byte is always 1; bytes of a packet follow each other closely.
        joined = len(packet) == 3 and not any(b.from_host for b in packet)
        if joined:
            joined = all(b.start - a.stop < 3e-3 for a, b in itertools.pairwise(packet))
        if replies <= 0 and joined and byte.value & 8:
            flags, dx, dy = (b.value for b in packet)
            dx -= (flags & 16) << 4
            dy -= (flags & 32) << 3
            buttons = "".join(name for k, name in enumerate("LRM") if flags >> k & 1)
            text = f"Mouse dx {dx:+d}, dy {dy:+d}" + (f", buttons {buttons}" if buttons else "")
            if flags & 0xC0:
                text += ", overflow"
            detail = {"dx": dx, "dy": dy, "buttons": flags & 7}
            short = f"{dx:+d},{dy:+d}"
            value = packet[0].value << 16 | packet[1].value << 8 | packet[2].value
            out.append(
                Annotation(byte.start, packet[2].stop, "mouse", text, short, value, "frame", detail=detail)
            )
            i += 3
            continue
        text = _REPLIES.get(byte.value) if replies > 0 else None
        text = text or f"{'Reply' if replies > 0 else 'Byte'} 0x{byte.value:02X}"
        out.append(Annotation(byte.start, byte.stop, "reply", text, f"{byte.value:02X}", byte.value, "frame"))
        replies -= 1
        i += 1
