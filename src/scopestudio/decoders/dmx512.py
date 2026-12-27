# SPDX-License-Identifier: GPL-3.0-or-later
"""DMX512-A (ANSI E1.11) lighting control decoder with RDM (ANSI E1.20) packet fields."""

from __future__ import annotations

import math

import numpy as np

from scopestudio.core.units import format_si
from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register
from scopestudio.decoders.logic import (
    BITS_OPTION,
    clean_options,
    deglitch,
    invert,
    pulses,
    sort_annotations,
)
from scopestudio.decoders.uart import Chars, UartFormat, bit_annotations, decode_chars, error_annotations

_BIT = 4e-6
_FORMAT = UartFormat(stop_bits=2.0)
_CHAR = _FORMAT.length * _BIT
#: The standard asks receivers to accept a break of 88 us.  A character of zeros is low for
#: 36 us, so everything clearly longer is a break, if maybe an illegally short one.
_MIN_BREAK = 60e-6
_LEGAL_BREAK = 88e-6
_LEGAL_MAB = 8e-6
_START_CODES = {
    0x00: "dimmer levels",
    0x17: "text",
    0x55: "test packet",
    0x90: "UTF-8 text",
    0x91: "manufacturer specific",
    0xCC: "RDM",
    0xCF: "system information",
}
_RDM_COMMANDS = {
    0x10: "DISCOVERY", 0x11: "DISCOVERY RESPONSE", 0x20: "GET", 0x21: "GET RESPONSE",
    0x30: "SET", 0x31: "SET RESPONSE",
}  # fmt: skip
_RDM_PARAMETERS = {
    0x0001: "DISC_UNIQUE_BRANCH", 0x0002: "DISC_MUTE", 0x0003: "DISC_UN_MUTE", 0x0020: "QUEUED_MESSAGE",
    0x0030: "STATUS_MESSAGES", 0x0050: "SUPPORTED_PARAMETERS", 0x0051: "PARAMETER_DESCRIPTION",
    0x0060: "DEVICE_INFO", 0x0080: "DEVICE_MODEL_DESCRIPTION", 0x0081: "MANUFACTURER_LABEL",
    0x0082: "DEVICE_LABEL", 0x00C0: "SOFTWARE_VERSION_LABEL", 0x00E0: "DMX_PERSONALITY",
    0x00E1: "DMX_PERSONALITY_DESCRIPTION", 0x00F0: "DMX_START_ADDRESS", 0x0120: "SLOT_INFO",
    0x0200: "SENSOR_DEFINITION", 0x0201: "SENSOR_VALUE", 0x0400: "DEVICE_HOURS",
    0x0405: "DEVICE_POWER_CYCLES", 0x1000: "IDENTIFY_DEVICE", 0x1001: "RESET_DEVICE",
}  # fmt: skip


@register
class Dmx512Decoder(Decoder):
    id = "dmx512"
    name = "DMX512 / RDM"
    description = "Stage lighting bus: break, mark after break, start code and up to 512 slots"
    lines = (Line("dmx", "DMX (Data+)"),)
    options = (
        Option("inverted", "Inverted", False, help="Set this if the probe is on Data\N{MINUS SIGN}"),
        Option(
            "values", "Show slots as", "dec", ("dec", "hex", "percent"), help="Dimmer level 0-255 or 0-100 %"
        ),
        BITS_OPTION,
    )
    trigger_events = {
        "break": "Break",
        "start_code": "Start code",
        "slot": "Slot value",
        "frame": "Packet (value = start code)",
        "timing_error": "Break or mark too short",
        "frame_error": "Framing error",
        "checksum_error": "RDM checksum error",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        signal = signals.get("dmx")
        if signal is None:
            return []
        opt = clean_options(self.options, self.opt)
        if opt["inverted"]:
            signal = invert(signal)
        signal = deglitch(signal, 0.25 * _BIT)
        falls, rises = pulses(signal, False)
        is_break = np.minimum(rises, signal.t_stop) - falls >= _MIN_BREAK
        breaks, ends = falls[is_break], rises[is_break]
        if breaks.size == 0:
            return []
        # After a break the framer continues at the next falling edge, which is the start code,
        # so the whole record can be framed at once.
        chars = decode_chars(signal, _BIT, _FORMAT, align=False)
        chars = chars.select(~chars.is_break & (chars.start >= breaks[0]))
        out = bit_annotations(chars, opt["bits"]) + error_annotations(chars)
        first = np.searchsorted(chars.start, breaks).tolist()
        last = [*first[1:], len(chars)]
        limits = [*breaks[1:].tolist(), math.inf]
        for start, end, until, a, b in zip(breaks.tolist(), ends.tolist(), limits, first, last, strict=True):
            cut_off = end > signal.t_stop
            end = min(end, signal.t_stop)
            width = format_si(end - start, "s", 3)
            detail = {"duration": end - start}
            out.append(Annotation(start, end, "break", f"Break {width}", "BRK", detail=detail))
            if end - start < _LEGAL_BREAK - signal.dt and not cut_off:
                self._short(out, start, end, f"Break is only {width}, at least 88 \N{MICRO SIGN}s required")
            if b > a:
                self._packet(out, chars.select(slice(a, b)), start, end, signal, until, opt)
        return sort_annotations(out)

    @staticmethod
    def _short(out: list[Annotation], a: float, b: float, text: str) -> None:
        out.append(Annotation(a, b, "timing_error", text, "SHORT", None, "warning", True))

    def _packet(
        self,
        out: list[Annotation],
        chars: Chars,
        begin: float,
        start: float,
        signal: LogicSignal,
        until: float,
        opt: dict,
    ) -> None:
        """Annotate the characters of one packet whose break lasts from ``begin`` to ``start``."""
        value = chars.value.tolist()
        t0, t1 = chars.data_start.tolist(), chars.data_stop.tolist()
        bad = chars.frame_error.tolist()
        mark = float(chars.start[0]) - start
        width = format_si(mark, "s", 3)
        out.append(
            Annotation(
                start, start + mark, "mab", f"Mark after break {width}", "MAB", detail={"duration": mark}
            )
        )
        if mark < _LEGAL_MAB - signal.dt:
            text = f"Mark after break is only {width}, at least 8 \N{MICRO SIGN}s required"
            self._short(out, start, start + mark, text)
        code = value[0]
        name = _START_CODES.get(code, "alternate start code")
        out.append(Annotation(t0[0], t1[0], "start_code", f"Start code 0x{code:02X}: {name}", "SC", code))
        slots = value[1:]
        detail: dict = {"start_code": code, "slots": slots}
        error = any(bad)
        if code == 0xCC and len(slots) >= 2:
            text, problem = self._rdm(slots, detail)
            for i, v in enumerate(slots, 1):
                out.append(Annotation(t0[i], t1[i], "slot", f"0x{v:02X}", f"{v:02X}", v, "data", bad[i]))
            if problem and not error and (until < math.inf or signal.t_stop - t1[-1] > 4 * _CHAR):
                out.append(Annotation(t0[1], t1[-1], "checksum_error", problem, "CS", None, "warning", True))
                error = True
        else:
            for i, v in enumerate(slots, 1):
                level = {"dec": str(v), "hex": f"0x{v:02X}", "percent": f"{v / 2.55:.0f} %"}[opt["values"]]
                out.append(
                    Annotation(t0[i], t1[i], "slot", f"{i}: {level}", level, v, "data", bad[i], {"slot": i})
                )
            text = f"DMX {name}: {len(slots)} slots"
            if len(slots) > 512:
                text += " (more than 512)"
                error = True
        stop = float(chars.stop[-1])
        out.append(
            Annotation(begin, stop, "frame", text, f"{len(slots)} slots", code, "frame", error, detail)
        )

    @staticmethod
    def _rdm(slots: list[int], detail: dict) -> tuple[str, str]:
        """Text for an RDM message (the slots after 0xCC) and a problem description."""
        length = slots[1]  # counts from the start code to the last byte before the checksum
        if length < 24 or len(slots) < length + 1:
            return "RDM: incomplete message", "RDM message is shorter than its length field"
        received = slots[length - 1] << 8 | slots[length]
        expected = (0xCC + sum(slots[: length - 1])) & 0xFFFF

        def uid(i: int) -> str:
            raw = bytes(slots[i : i + 6]).hex().upper()
            return f"{raw[:4]}:{raw[4:]}"

        target, source = uid(2), uid(8)
        command, parameter = slots[19], slots[20] << 8 | slots[21]
        verb = _RDM_COMMANDS.get(command, f"command 0x{command:02X}")
        what = _RDM_PARAMETERS.get(parameter, f"PID 0x{parameter:04X}")
        data = slots[23 : length - 1]
        detail |= {
            "destination": target, "source": source, "command": command, "parameter": parameter, "data": data,
        }  # fmt: skip
        body = " " + " ".join(f"{v:02X}" for v in data) if data else ""
        problem = "" if received == expected else f"RDM checksum 0x{received:04X}, expected 0x{expected:04X}"
        return f"RDM {verb} {what} {source} \N{RIGHTWARDS ARROW} {target}{body}", problem
