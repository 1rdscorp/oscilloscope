# SPDX-License-Identifier: GPL-3.0-or-later
"""MIDI 1.0 decoder (31250 baud serial)."""

from __future__ import annotations

from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register
from scopestudio.decoders.logic import BITS_OPTION, clean_options, invert, sort_annotations
from scopestudio.decoders.uart import bit_annotations, decode_chars, error_annotations

_BAUD = 31250
_NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
#: High nibble of the status byte -> kind, label, number of data bytes.
_CHANNEL = {
    0x8: ("note_off", "Note Off", 2),
    0x9: ("note_on", "Note On", 2),
    0xA: ("poly_pressure", "Poly Pressure", 2),
    0xB: ("control_change", "Control Change", 2),
    0xC: ("program_change", "Program Change", 1),
    0xD: ("channel_pressure", "Channel Pressure", 1),
    0xE: ("pitch_bend", "Pitch Bend", 2),
}
#: System common messages: status -> label, number of data bytes.
_COMMON = {
    0xF1: ("MTC Quarter Frame", 1),
    0xF2: ("Song Position", 2),
    0xF3: ("Song Select", 1),
    0xF6: ("Tune Request", 0),
}
_REALTIME = {
    0xF8: "Timing Clock",
    0xFA: "Start",
    0xFB: "Continue",
    0xFC: "Stop",
    0xFE: "Active Sensing",
    0xFF: "System Reset",
}
_CONTROLLERS = {
    0: "Bank Select", 1: "Modulation", 2: "Breath", 4: "Foot", 5: "Portamento Time", 6: "Data Entry",
    7: "Volume", 8: "Balance", 10: "Pan", 11: "Expression", 32: "Bank Select LSB", 38: "Data Entry LSB",
    64: "Sustain", 65: "Portamento", 66: "Sostenuto", 67: "Soft Pedal", 68: "Legato", 69: "Hold 2",
    71: "Resonance", 72: "Release", 73: "Attack", 74: "Cutoff", 84: "Portamento Control", 91: "Reverb",
    93: "Chorus", 96: "Data Increment", 97: "Data Decrement", 98: "NRPN LSB", 99: "NRPN MSB",
    100: "RPN LSB", 101: "RPN MSB", 120: "All Sound Off", 121: "Reset All Controllers",
    122: "Local Control", 123: "All Notes Off", 124: "Omni Off", 125: "Omni On", 126: "Mono On",
    127: "Poly On",
}  # fmt: skip


def note_name(note: int, middle_c: int = 4) -> str:
    """``note_name(60) -> "C4"``; some manufacturers call the same key C3."""
    return f"{_NOTES[note % 12]}{note // 12 + middle_c - 5}"


def _message_text(status: int, data: list[int], middle_c: int) -> tuple[str, str, str, int, dict]:
    """Kind, long text, short text, value and detail of a complete message."""
    if status >= 0xF0:
        label = _COMMON[status][0]
        value = data[0] if data else 0
        if status == 0xF2:
            value = data[0] | data[1] << 7
        text = f"{label}: {value}" if data else label
        return "system_common", text, label, value, {"data": data}
    kind, label, _ = _CHANNEL[status >> 4]
    channel = (status & 0xF) + 1
    detail: dict = {"channel": channel}
    first = data[0]
    if kind in ("note_on", "note_off", "poly_pressure"):
        name = note_name(first, middle_c)
        detail |= {"note": first, "velocity" if kind != "poly_pressure" else "pressure": data[1]}
        if kind == "note_on" and data[1] == 0:
            label = "Note On, velocity 0 = Off"
            text = f"{label}: {name} ch {channel}"
        else:
            text = f"{label}: {name} {data[1]} ch {channel}"
        return kind, text, name, first, detail
    if kind == "control_change":
        name = _CONTROLLERS.get(first, f"CC {first}")
        detail |= {"controller": first, "level": data[1]}
        return kind, f"{name} = {data[1]} ch {channel}", f"CC{first}", first, detail
    if kind == "pitch_bend":
        bend = (data[0] | data[1] << 7) - 8192
        return kind, f"{label}: {bend:+d} ch {channel}", "PB", bend + 8192, detail | {"bend": bend}
    short = "PC" if kind == "program_change" else "CP"
    shown = first + 1 if kind == "program_change" else first
    return kind, f"{label}: {shown} ch {channel}", f"{short}{shown}", first, detail


@register
class MidiDecoder(Decoder):
    id = "midi"
    name = "MIDI"
    description = "MIDI messages with note and controller names, running status and SysEx"
    lines = (Line("midi", "MIDI"),)
    options = (
        Option("inverted", "Inverted", False, help="Current loop measured on the LED side"),
        Option(
            "middle_c",
            "Middle C (note 60) is",
            "C4",
            ("C3", "C4", "C5"),
            help="Octave naming differs by brand",
        ),
        BITS_OPTION,
    )
    trigger_events = {
        "note_on": "Note On (value = note)",
        "note_off": "Note Off (value = note)",
        "control_change": "Control Change (value = controller)",
        "program_change": "Program Change",
        "pitch_bend": "Pitch Bend",
        "poly_pressure": "Poly Pressure",
        "channel_pressure": "Channel Pressure",
        "sysex": "System Exclusive (value = maker ID)",
        "system_common": "System Common",
        "realtime": "Real-time message",
        "status": "Status byte",
        "frame_error": "Framing error",
        "protocol_error": "Protocol error",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        signal = signals.get("midi")
        if signal is None:
            return []
        opt = clean_options(self.options, self.opt)
        if opt["inverted"]:
            signal = invert(signal)
        chars = decode_chars(signal, 1 / _BAUD)
        out = bit_annotations(chars, opt["bits"]) + error_annotations(chars)
        middle_c = int(opt["middle_c"][1])

        status = 0  # running status, 0 = none
        needed = 0
        fresh = False  # no message completed since the status byte
        synchronised = False  # a status byte was seen; before, the record starts inside a message
        data: list[int] = []
        first_time = last_time = 0.0
        sysex: list[int] | None = None

        def fail(a: float, b: float, text: str) -> None:
            out.append(Annotation(a, b, "protocol_error", text, "ERR", None, "warning", True))

        def finish_sysex(stop: float, complete: bool) -> None:
            content = sysex or []
            shown = " ".join(f"{v:02X}" for v in content[:32])
            more = " \N{HORIZONTAL ELLIPSIS}" if len(content) > 32 else ""
            text = f"SysEx [{len(content)}] {shown}{more}"
            maker = content[0] if content else None
            detail = {"data": content}
            out.append(
                Annotation(first_time, stop, "sysex", text, "SysEx", maker, "frame", not complete, detail)
            )

        usable = ~(chars.is_break | chars.frame_error)
        columns = (
            chars.start[usable],
            chars.data_start[usable],
            chars.data_stop[usable],
            chars.stop[usable],
            chars.value[usable],
        )
        for start, a, b, stop, v in zip(*(c.tolist() for c in columns), strict=True):
            if v >= 0xF8:  # may appear anywhere, even inside another message
                name = _REALTIME.get(v, "Undefined real-time")
                out.append(Annotation(a, b, "realtime", name, f"{v:02X}", v))
                continue
            if v & 0x80:
                if sysex is not None:
                    finish_sysex(stop if v == 0xF7 else last_time, v == 0xF7)
                    sysex = None
                    if v == 0xF7:
                        out.append(Annotation(a, b, "status", "End of SysEx", "F7", v))
                        status = 0
                        continue
                elif data:
                    fail(first_time, last_time, "Message is incomplete")
                data = []
                fresh = synchronised = True
                first_time, last_time = start, stop
                if v == 0xF0:
                    sysex, status = [], 0
                    out.append(Annotation(a, b, "status", "SysEx", "F0", v))
                elif v < 0xF0:
                    status, needed = v, _CHANNEL[v >> 4][2]
                    label = f"{_CHANNEL[v >> 4][1]} ch {(v & 0xF) + 1}"
                    out.append(Annotation(a, b, "status", label, f"{v:02X}", v))
                elif v in _COMMON:
                    status, needed = v, _COMMON[v][1]
                    out.append(Annotation(a, b, "status", _COMMON[v][0], f"{v:02X}", v))
                    if needed == 0:
                        kind, text, short, value, detail = _message_text(v, [], middle_c)
                        out.append(Annotation(start, stop, kind, text, short, value, "frame", detail=detail))
                        status = 0
                else:
                    status = 0
                    out.append(Annotation(a, b, "status", f"Undefined 0x{v:02X}", f"{v:02X}", v))
                continue
            out.append(Annotation(a, b, "data", str(v), str(v), v))
            if sysex is not None:
                sysex.append(v)
                last_time = stop
                continue
            if status == 0:
                if synchronised:
                    fail(a, b, "Data byte without status")
                continue
            if not data and not fresh:  # running status
                first_time = start
            fresh = False
            data.append(v)
            last_time = stop
            if len(data) == needed:
                kind, text, short, value, detail = _message_text(status, data, middle_c)
                out.append(Annotation(first_time, stop, kind, text, short, value, "frame", detail=detail))
                data = []
                if status >= 0xF0:
                    status = 0  # system common messages have no running status
        if sysex:  # cut off by the end of the record
            finish_sysex(last_time, True)
        return sort_annotations(out)
