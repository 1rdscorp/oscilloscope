# SPDX-License-Identifier: GPL-3.0-or-later
"""LIN 1.x / 2.x decoder (ISO 17987): break, sync, protected identifier, data and checksum."""

from __future__ import annotations

import math

import numpy as np

from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register
from scopestudio.decoders.logic import (
    BITS_OPTION,
    FORMATS,
    clean_options,
    crop,
    deglitch,
    format_sequence,
    format_value,
    pulses,
    sort_annotations,
)
from scopestudio.decoders.uart import Chars, bit_annotations, decode_chars, error_annotations

#: A dominant phase this long is a break.  The master sends at least 13 bits; a slave whose
#: clock is up to 14 % off accepts 11.
_BREAK_BITS = 10.5
#: Interference that a transceiver would filter; a bit lasts at least 50 us at the legal rates.
_SPIKE = 1e-6
_FRAME_NAMES = {0x3C: "master request", 0x3D: "slave response", 0x3E: "reserved", 0x3F: "reserved"}


def protected_id(identifier: int) -> int:
    """The identifier with its two parity bits, as sent on the bus."""
    b = [identifier >> i & 1 for i in range(6)]
    p0 = b[0] ^ b[1] ^ b[2] ^ b[4]
    p1 = 1 ^ b[1] ^ b[3] ^ b[4] ^ b[5]
    return identifier | p0 << 6 | p1 << 7


def checksum(data: list[int], pid: int | None = None) -> int:
    """Inverted sum with carry; classic without, enhanced with the protected identifier."""
    total = sum(data) + (pid or 0)
    while total > 0xFF:
        total = (total & 0xFF) + (total >> 8)
    return 0xFF - total


def _headers(falls: np.ndarray, rises: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Break pulses that are followed by a sync field, and the bit time measured there.

    The sync byte 0x55 has five falling edges exactly two bits apart, which is unmistakable
    after a pulse of more than ten bits, so no baud rate has to be known.
    """
    if falls.size < 6:
        return np.empty(0, dtype=np.int64), np.empty(0)
    sync = np.lib.stride_tricks.sliding_window_view(falls, 6)
    spacing = np.diff(sync[:, 1:], axis=1)
    bit = (sync[:, 5] - sync[:, 1]) / 8
    regular = (np.abs(spacing - 2 * bit[:, None]) < 0.3 * bit[:, None]).all(axis=1)
    count = sync.shape[0]
    long_enough = rises[:count] - falls[:count] >= _BREAK_BITS * bit
    delimiter = falls[1 : count + 1] - rises[:count] >= 0.5 * bit
    found = np.flatnonzero(regular & long_enough & delimiter)
    return found, bit[found]


@register
class LinDecoder(Decoder):
    id = "lin"
    name = "LIN"
    description = "LIN 1.x and 2.x with the baud rate measured in every sync field"
    lines = (Line("lin", "LIN"),)
    options = (
        Option(
            "baud",
            "Baud rate",
            0.0,
            minimum=0.0,
            maximum=250e3,
            unit="Bd",
            help="0 = automatic; only needed if sync fields are damaged",
        ),
        Option("checksum", "Checksum", "auto", ("auto", "classic", "enhanced")),
        Option(
            "length",
            "Data bytes",
            0,
            minimum=0,
            maximum=8,
            help="0 = automatic: everything up to the next break, the last byte is the checksum",
        ),
        Option("format", "Show data as", "hex", FORMATS),
        BITS_OPTION,
    )
    trigger_events = {
        "break": "Break",
        "id": "Identifier",
        "data": "Data byte",
        "frame": "Frame (value = identifier)",
        "sync_error": "Sync error",
        "parity_error": "Identifier parity error",
        "checksum_error": "Checksum error",
        "no_response": "No response",
        "frame_error": "Framing error",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        signal = signals.get("lin")
        if signal is None or signal.edges.size < 2:
            return []
        opt = clean_options(self.options, self.opt)
        signal = deglitch(signal, _SPIKE)
        falls, rises = pulses(signal, False)
        index, bit = _headers(falls, rises)
        if opt["baud"] > 0:
            nominal = 1 / opt["baud"]
            fits = np.abs(bit / nominal - 1) < 0.15
            index, bit = index[fits], bit[fits]
        elif bit.size:
            nominal = float(np.median(bit))
        else:
            return []
        bit_of = dict(zip(index.tolist(), bit.tolist(), strict=True))
        is_break = np.minimum(rises, signal.t_stop) - falls >= _BREAK_BITS * nominal
        is_break[index] = True
        breaks = np.flatnonzero(is_break).tolist()
        result: list[Annotation] = []
        for number, i in enumerate(breaks):
            until = float(falls[breaks[number + 1]]) if number + 1 < len(breaks) else math.inf
            start, stop = float(falls[i]), min(float(rises[i]), signal.t_stop)
            t = bit_of.get(i, nominal)
            text = f"Break ({(stop - start) / t:.1f} bits)"
            result.append(Annotation(start, stop, "break", text, "BRK", None))
            chars = decode_chars(crop(signal, stop, until), t, align=False)
            result += self._frame(chars, start, stop, until, signal.t_stop, opt)
        return sort_annotations(result)

    def _frame(
        self, chars: Chars, begin: float, break_stop: float, until: float, t_stop: float, opt: dict
    ) -> list[Annotation]:
        t = chars.bit_time
        out = bit_annotations(chars, opt["bits"])
        out += error_annotations(chars)
        value, t0, t1 = chars.value.tolist(), chars.data_start.tolist(), chars.data_stop.tolist()
        bad = chars.frame_error.tolist()

        def fail(a: float, b: float, kind: str, text: str, short: str) -> None:
            out.append(Annotation(a, max(a, b), kind, text, short, None, "warning", True))

        if not value or value[0] != 0x55:
            if value:
                fail(t0[0], t1[0], "sync_error", f"Sync field is 0x{value[0]:02X} instead of 0x55", "SYN")
            elif min(until, t_stop) - break_stop > 14 * t:
                fail(break_stop, break_stop + 14 * t, "sync_error", "No sync field after the break", "SYN")
            return out
        out.append(Annotation(t0[0], t1[0], "sync", f"Sync: {1 / t:.0f} Bd", "SYN", 0x55))
        if len(value) < 2:
            return out
        pid = value[1]
        identifier = pid & 0x3F
        name = _FRAME_NAMES.get(identifier)
        text = f"ID: 0x{identifier:02X}" + (f" ({name})" if name else "")
        parity_ok = protected_id(identifier) == pid
        out.append(
            Annotation(
                t0[1], t1[1], "id", text, f"{identifier:02X}", identifier, "data", not parity_ok, {"pid": pid}
            )
        )
        if not parity_ok:
            text = f"ID parity error: 0x{pid:02X}, expected 0x{protected_id(identifier):02X}"
            fail(t0[1], t1[1], "parity_error", text, "PAR")

        length = opt["length"]
        response = value[2:]
        has_checksum = len(response) > (length or 1)
        n_data = (length or len(response) - 1) if has_checksum else len(response)
        end = t1[-1] + t
        silent = min(until, t_stop) - end  # observed idle time after the last byte
        if not response:
            if silent > 20 * t:
                fail(end, min(end + 20 * t, until, t_stop), "no_response", "No slave response", "---")
            return out
        # If the record ends right after the last byte, more may have followed: not an error.
        cut_off = until > t_stop and silent < 12 * t
        if cut_off and not has_checksum:
            return out
        data = response[:n_data]
        for i, v in enumerate(data, 2):
            long, short = format_value(v, 8, opt["format"])
            out.append(Annotation(t0[i], t1[i], "data", long, short, v, "data", bad[i]))
        ok, kind = False, ""
        if has_checksum:
            k = 2 + n_data
            received = response[n_data]
            kind, ok = self._verify(data, pid, received, opt["checksum"])
            if cut_off and not ok and not length:
                return out
            text = f"Checksum: 0x{received:02X}" + (f" {kind}" if ok else "")
            out.append(Annotation(t0[k], t1[k], "checksum", text, "CS", received, "data", not ok))
            if not ok:
                expected = checksum(data, pid if kind == "enhanced" else None)
                text = f"Checksum error: 0x{expected:02X} expected ({kind})"
                fail(t0[k], t1[k], "checksum_error", text, "CS")
            if len(value) > k + 1:
                extra = len(value) - k - 1
                fail(t0[k + 1], t1[-1], "length_error", f"{extra} bytes more than expected", "LEN")
        elif length and silent > 12 * t:
            text = f"Response has {len(response)} of {length + 1} bytes"
            fail(end, min(end + 12 * t, until, t_stop), "length_error", text, "LEN")
        elif not length and silent > 12 * t:
            fail(end, min(end + 12 * t, until, t_stop), "length_error", "Response has only one byte", "LEN")
        if n_data > 8:
            fail(t0[10], t1[1 + n_data], "length_error", f"{n_data} data bytes, at most 8 allowed", "LEN")
        body = format_sequence(data, 8, opt["format"])
        out.append(
            Annotation(
                begin,
                end,
                "frame",
                f"ID 0x{identifier:02X} [{len(data)}] {body}".rstrip(),
                f"{identifier:02X}",
                identifier,
                "frame",
                not (ok and parity_ok),
                {
                    "id": identifier,
                    "pid": pid,
                    "data": data,
                    "checksum": kind,
                    "checksum_ok": ok,
                    "baud": 1 / t,
                },
            )
        )
        return out

    @staticmethod
    def _verify(data: list[int], pid: int, received: int, model: str) -> tuple[str, bool]:
        """Checksum model that applies and whether it matches."""
        if pid & 0x3F in (0x3C, 0x3D):
            model = "classic"  # diagnostic frames, in every LIN version
        if model != "classic" and checksum(data, pid) == received:
            return "enhanced", True
        if model != "enhanced" and checksum(data) == received:
            return "classic", True
        return ("enhanced" if model == "auto" else model), False
