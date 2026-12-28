# SPDX-License-Identifier: GPL-3.0-or-later
"""CAN 2.0A/B and CAN FD decoder.

Bits are recovered the way a controller does it: every recessive to dominant edge
resynchronises the bit clock, so neither slow recessive edges nor an off-centre threshold add
up.  Classic frames are recovered for the whole record at once.  FD frames with bit-rate
switching are sampled again one by one, because their data phase has another bit time.

Frame layout, stuffing and CRCs follow ISO 11898-1:2015; the CRC-17/21 of the original Bosch
CAN FD ("non-ISO") is recognised too.
"""

from __future__ import annotations

import functools
import math
import statistics
from dataclasses import dataclass, field, replace

import numpy as np

from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register
from scopestudio.decoders.logic import (
    BITS_OPTION,
    clean_options,
    crop,
    deglitch,
    invert,
    pulses,
    show_bits,
    snap_rate,
    sort_annotations,
    unit_interval,
)

_NOMINAL_RATES = (
    5e3, 10e3, 20e3, 1e5 / 3, 47619.05, 50e3, 62.5e3, 250e3 / 3, 95238.1, 100e3, 125e3, 250e3, 500e3,
    800e3, 1e6,
)  # fmt: skip
_DATA_RATES = (250e3, 500e3, 1e6, 2e6, 2.5e6, 4e6, 5e6, 8e6, 10e6)
_FD_LENGTHS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64)
_CRC15 = (15, 0x4599)
_CRC17 = (17, 0x1685B)
_CRC21 = (21, 0x102899)

#: Where in the bit the level is decided.  Late, because recessive edges are the slow ones.
_DECIDE = 0.7
#: No frame contains this many recessive bits in a row before its end-of-frame field.
_IDLE_BITS = 7
_LONGEST_RECESSIVE = 12  # longer idle times are stored as this many bits
_LONGEST_DOMINANT = 64


@functools.cache
def _crc_table(width: int, polynomial: int) -> tuple[int, ...]:
    top, mask = 1 << (width - 1), (1 << width) - 1
    table = []
    for byte in range(256):
        value = byte << (width - 8)
        for _ in range(8):
            value = ((value << 1) ^ polynomial if value & top else value << 1) & mask
        table.append(value)
    return tuple(table)


def crc_bits(bits: str, width: int, polynomial: int, initial: int = 0) -> int:
    """CRC over a string of ``"0"``/``"1"``, most significant bit first, no final XOR."""
    table = _crc_table(width, polynomial)
    mask, shift, top = (1 << width) - 1, width - 8, 1 << (width - 1)
    value = initial
    head = len(bits) % 8
    for bit in bits[:head]:
        feedback = bool(value & top) != (bit == "1")
        value = ((value << 1) & mask) ^ (polynomial if feedback else 0)
    if len(bits) > head:
        for byte in int(bits[head:], 2).to_bytes((len(bits) - head) // 8, "big"):
            value = ((value << 8) & mask) ^ table[(value >> shift) ^ byte]
    return value


class _Stream:
    """The whole record as a sequence of nominal bits, 0 = dominant."""

    def __init__(self, signal: LogicSignal, bit_time: float, shortest_bit: float) -> None:
        self.bit_time = t = bit_time
        self.signal = signal = deglitch(signal, 0.25 * shortest_bit)
        self.falls, self.rises = falls, rises = pulses(signal, False)
        n = falls.size
        if n == 0:
            self.level = np.empty(0, np.uint8)
            return
        span = np.append(np.diff(falls), 0.0)
        total = np.maximum(np.rint(span / t), 2)
        total[-1] = max(math.floor((signal.t_stop - falls[-1]) / t - _DECIDE) + 1, 0)
        low = np.minimum(rises, signal.t_stop) - falls
        dominant = np.maximum(np.ceil(low / t - _DECIDE), 1)
        dominant = np.minimum(dominant, np.append(total[:-1] - 1, total[-1]))
        recessive = total - dominant
        step = np.full(n, t)
        short = (total <= 12) & (span > 0)
        step[short] = span[short] / total[short]

        self.run_length = np.empty(2 * n, dtype=np.int64)
        self.run_length[0::2] = np.minimum(dominant, _LONGEST_DOMINANT)
        self.run_length[1::2] = np.minimum(recessive, _LONGEST_RECESSIVE)
        self.run_start = np.cumsum(self.run_length) - self.run_length
        run_time = np.empty(2 * n)
        run_time[0::2] = falls
        run_time[1::2] = falls + dominant * step
        run_step = np.repeat(step, 2)
        count = int(self.run_length.sum())
        run_of_bit = np.repeat(np.arange(2 * n), self.run_length)
        self.level = (run_of_bit % 2).astype(np.uint8)
        offset = np.arange(count) - self.run_start[run_of_bit]
        self.start = run_time[run_of_bit] + offset * run_step[run_of_bit]
        self.stop = self.start + run_step[run_of_bit]
        # After five equal bits the next bit, which starts the next run, is a stuff bit.
        self.is_stuff = np.zeros(count + 1, dtype=bool)
        self.is_stuff[self.run_start[1:][self.run_length[:-1] == 5]] = True
        self.is_stuff = self.is_stuff[:count]
        self.violation = self.run_start[self.run_length >= 6] + 5  # the sixth equal bit
        # A frame can start after enough recessive bits.  The record may begin with dominant ones.
        recessive_from = signal.t_start if signal.initial else signal.edges[0]
        idle_before = np.append(
            falls[0] - recessive_from >= (_IDLE_BITS - 0.5) * t, recessive[:-1] >= _IDLE_BITS
        )
        self.sof_pulse = np.flatnonzero(idle_before)

    def pulse_at(self, time: float) -> int:
        """Index of the first dominant pulse that starts at or after ``time``."""
        return int(np.searchsorted(self.falls, time))


@dataclass
class _Frame:
    """One decoded frame and its annotations."""

    start: float
    stop: float = 0.0
    out: list[Annotation] = field(default_factory=list)
    identifier: int = -1
    extended: bool = False
    remote: bool = False
    fd: bool = False
    brs: bool = False
    dlc: int = 0
    data: list[int] = field(default_factory=list)
    crc_ok: bool = False
    ack: bool = False
    done: bool = False  # the CRC was reached
    error: bool = False
    iso: bool = True

    def add(self, a: float, b: float, kind: str, text: str, short: str, value: int | None = None) -> None:
        self.out.append(Annotation(a, b, kind, text, short, value))

    def fail(self, a: float, b: float, kind: str, text: str, short: str) -> None:
        self.error = True
        self.out.append(Annotation(a, b, kind, text, short, None, "warning", True))

    @property
    def id_text(self) -> str:
        return f"0x{self.identifier:08X}" if self.extended else f"0x{self.identifier:03X}"

    def summary(self) -> Annotation:
        flags = (" FD" + (" BRS" if self.brs else "")) if self.fd else ""
        if self.remote:
            text = f"{self.id_text} RTR [{self.dlc}]"
        else:
            body = " ".join(f"{v:02X}" for v in self.data)
            text = f"{self.id_text}{flags} [{len(self.data)}] {body}".rstrip()
        detail = {
            "id": self.identifier, "extended": self.extended, "remote": self.remote, "dlc": self.dlc,
            "data": self.data, "fd": self.fd, "brs": self.brs, "crc_ok": self.crc_ok, "ack": self.ack,
        }  # fmt: skip
        if self.fd:
            detail["iso"] = self.iso
        kind = "remote" if self.remote else "frame"
        return Annotation(
            self.start, self.stop, kind, text, self.id_text, self.identifier, "frame", self.error, detail
        )


class _Parser:
    """Turns a :class:`_Stream` into annotations.

    With ``data_time`` None only classic frames are decoded, and decoding stops at the first FD
    frame with ``fd_seen`` set.
    """

    def __init__(
        self, stream: _Stream, data_time: float | None, sample_point: float, data_sample_point: float
    ) -> None:
        self.s = stream
        self.t = stream.bit_time
        self.data_time = data_time
        #: Length of a BRS bit that switches to the fast rate; corrected with every good frame.
        self.brs_length = sample_point * self.t + (1 - data_sample_point) * (data_time or 0.0)
        self.good = 0  # frames with a correct CRC
        self.fd_seen = False
        self.out: list[Annotation] = []
        self.bit_out: list[Annotation] = []

    # -- frame level ----------------------------------------------------------------

    def run(self, bits: bool) -> None:
        s = self.s
        if s.level.size == 0 or s.sof_pulse.size == 0:
            return
        keep = np.flatnonzero(~s.is_stuff)
        self.text = (s.level[keep] + ord("0")).tobytes().decode("ascii")
        self.raw_of = keep.tolist()
        self.t0, self.t1 = s.start.tolist(), s.stop.tolist()
        self.level, self.stuffed = s.level.tolist(), s.is_stuff.tolist()
        raw = s.run_start[2 * s.sof_pulse]
        limit = np.append(s.violation, s.level.size)[np.searchsorted(s.violation, raw)]
        first = np.searchsorted(keep, raw)
        available = np.searchsorted(keep, limit) - first
        length = s.run_length[2 * s.sof_pulse]
        next_start = np.append(s.falls[s.sof_pulse[1:]], np.inf)
        eof = -math.inf  # end of the last frame without error
        columns = (raw, limit, first, available, length, next_start)
        for r, lim, q, n, dominant, until in zip(*(c.tolist() for c in columns), strict=True):
            if dominant >= 6:
                overload = self.t0[r] - eof < 2.5 * self.t
                a, b = self._flag_span(r, until)
                if overload:
                    text, short, eof = "Overload frame", "OVL", b
                    self.out.append(Annotation(a, b, "overload", text, short, None, "warning"))
                else:
                    self.out.append(
                        Annotation(a, b, "error_frame", "Error flag", "ERR", None, "warning", True)
                    )
                    eof = -math.inf
                continue
            if n < 1:
                continue
            frame, end_raw = self._frame(r, lim, q, n, until, bits)
            if self.fd_seen and self.data_time is None:
                return
            if frame.done:
                self.out.append(frame.summary())
                self.good += frame.crc_ok
            eof = -math.inf if frame.error else frame.stop
            self.out += frame.out
            if bits:
                for i in range(r, min(end_raw, len(self.level))):
                    self.add_bit(self.t0[i], self.t1[i], self.level[i], self.stuffed[i])

    def add_bit(self, a: float, b: float, value: int, stuffed: bool) -> None:
        if stuffed:
            text = f"{value} (stuff bit)"
            self.bit_out.append(Annotation(a, b, "stuff_bit", text, "s", value, "bits"))
        else:
            self.bit_out.append(Annotation(a, b, "bit", str(value), str(value), value, "bits"))

    def _flag_span(self, raw: int, until: float) -> tuple[float, float]:
        """Time from ``raw`` to the end of the error or overload delimiter."""
        end = raw
        while end < len(self.level) and self.level[end] == 0:
            end += 1
        a = self.t0[raw]
        b = min(self.t1[end - 1] + 8 * self.t, until, self.s.signal.t_stop)
        return a, max(a, b)

    def _frame(
        self, r: int, limit: int, q: int, available: int, until: float, bits: bool
    ) -> tuple[_Frame, int]:
        """Decode the frame that starts at raw bit ``r``.  ``q`` is the same position without
        stuff bits and ``available`` the number of such bits before ``limit``, where stuffing is
        violated.  Also returns the raw index up to which bits are on the nominal clock."""
        text = self.text[q : q + min(available, 150)]
        raw_of, t0, t1 = self.raw_of, self.t0, self.t1
        f = _Frame(t0[r])

        def span(a: int, b: int) -> tuple[float, float]:
            return t0[raw_of[q + a]], t1[raw_of[q + b - 1]]

        def bit(a: int, kind: str, long: str, short: str) -> str:
            f.add(*span(a, a + 1), kind, long, short, int(text[a]))
            return text[a]

        def cut() -> tuple[_Frame, int]:
            """The frame ended early: at the end of the record or by a stuffing violation."""
            if limit < len(self.level):
                self._violation(f, limit, until)
            f.stop = t1[min(limit, len(t1) - 1)]
            return f, limit

        n = len(text)
        f.add(*span(0, 1), "sof", "Start of frame", "SOF")
        if n < 14:
            return cut()
        base = int(text[1:12], 2)
        f.extended = text[13] == "1"
        if f.extended:
            f.add(*span(1, 12), "id_base", f"ID 28..18: 0x{base:03X}", f"{base:03X}", base)
            bit(12, "srr", "SRR", "SRR")
            bit(13, "ide", "IDE: extended", "IDE")
            if n < 34:
                return cut()
            f.identifier = base << 18 | int(text[14:32], 2)
            f.add(*span(14, 32), "id", f"ID: {f.id_text}", f"{f.identifier:08X}", f.identifier)
            rtr, fdf = 32, 33
        else:
            f.identifier = base
            f.add(*span(1, 12), "id", f"ID: {f.id_text}", f"{base:03X}", base)
            bit(13, "ide", "IDE: standard", "IDE")
            if n < 15:
                return cut()
            rtr, fdf = 12, 14
        if text[fdf] == "1" and n > fdf + 1:
            bit(rtr, "rrs", "RRS", "RRS")
            bit(fdf, "fdf", "FDF: CAN FD", "FDF")
            f.fd = True
            self.fd_seen = True
            reserved = raw_of[q + fdf + 1]
            if self.data_time is None:
                return f, reserved
            return self._fd(f, r, reserved, text[fdf + 1], until, bits), reserved
        f.remote = (
            bit(rtr, "rtr", "RTR: remote frame" if text[rtr] == "1" else "RTR: data frame", "RTR") == "1"
        )
        if text[fdf] == "1":
            return cut()
        bit(fdf, "reserved", "r1" if f.extended else "r0", "r")
        dlc = fdf + (2 if f.extended else 1)
        if n < dlc + 4:
            return cut()
        if f.extended:
            bit(dlc - 1, "reserved", "r0", "r")
        f.dlc = int(text[dlc : dlc + 4], 2)
        f.add(*span(dlc, dlc + 4), "dlc", f"DLC: {f.dlc}", str(f.dlc), f.dlc)
        pos = dlc + 4
        for _ in range(0 if f.remote else min(f.dlc, 8)):
            if n < pos + 8:
                return cut()
            value = int(text[pos : pos + 8], 2)
            f.data.append(value)
            f.add(*span(pos, pos + 8), "data", f"Data: 0x{value:02X}", f"{value:02X}", value)
            pos += 8
        if n < pos + 15:
            return cut()
        received = int(text[pos : pos + 15], 2)
        expected = crc_bits(text[:pos], *_CRC15)
        self._crc(f, *span(pos, pos + 15), received, expected, "CRC-15", 4)
        after = raw_of[q + pos + 14] + 1
        if after < len(self.stuffed) and self.stuffed[after]:
            after += 1
        self._trailer(f, after, until)
        return f, after + 10

    @staticmethod
    def _crc(f: _Frame, a: float, b: float, received: int, expected: int, name: str, digits: int) -> None:
        f.done = True
        f.crc_ok = received == expected
        text = f"{name}: 0x{received:0{digits}X}"
        f.add(a, b, "crc", text + (" OK" if f.crc_ok else ""), "CRC", received)
        f.stop = b
        if not f.crc_ok:
            f.fail(a, b, "crc_error", f"CRC error: 0x{expected:0{digits}X} expected", "CRC")

    def _violation(self, f: _Frame, raw: int, until: float) -> None:
        """Six equal bits where stuffing should have prevented them."""
        if self.level[raw] == 0:
            a, b = self._flag_span(raw - 5, until)
            f.fail(a, b, "error_frame", "Error flag: frame aborted", "ERR")
        else:
            f.fail(self.t0[raw - 5], self.t1[raw], "stuff_error", "Stuff error: six recessive bits", "STF")

    def _trailer(self, f: _Frame, raw: int, until: float) -> None:
        """CRC delimiter, ACK slot, ACK delimiter and end of frame."""
        level, t0, t1 = self.level[raw : raw + 10], self.t0, self.t1
        if len(level) < 2:
            return
        f.stop = t1[raw + 1]
        f.ack = level[1] == 0
        f.add(
            t0[raw + 1], t1[raw + 1], "ack", "ACK" if f.ack else "No ACK", "ACK" if f.ack else "-", level[1]
        )
        if not f.ack:
            f.fail(t0[raw + 1], t1[raw + 1], "no_ack", "Not acknowledged", "NAK")
        wrong = next((i for i, v in enumerate(level) if v == 0 and i != 1), None)
        if wrong is None:
            if len(level) == 10:
                f.add(t0[raw + 3], t1[raw + 9], "eof", "End of frame", "EOF")
                f.stop = t1[raw + 9]
            return
        f.stop = t0[raw + wrong]
        self._bad_trailer(f, raw + wrong, wrong, until)

    def _bad_trailer(self, f: _Frame, raw: int, position: int, until: float) -> None:
        run = raw
        while run < len(self.level) and self.level[run] == 0:
            run += 1
        a, b = self._flag_span(raw, until)
        if run - raw < 6:
            where = {0: "CRC delimiter", 2: "ACK delimiter"}.get(position, "end of frame")
            f.fail(a, self.t1[run - 1], "form_error", f"Form error: {where} is dominant", "FRM")
        elif position == 9:  # receivers answer a dominant last EOF bit with an overload frame
            f.stop = self.t0[raw]
            f.out.append(Annotation(a, b, "overload", "Overload frame", "OVL", None, "warning"))
        else:
            f.fail(a, b, "error_frame", "Error flag", "ERR")

    # -- CAN FD ---------------------------------------------------------------------

    def _data_phase_starts(self, brs_time: float, td: float) -> list[float]:
        """Possible ends of a recessive BRS bit, the most likely first.

        The bit rate changes at the sample point of BRS, which is a setting of the network.  The next
        falling edge is a whole number of fast bits later, none if ESI is dominant as usual.  So there
        is one candidate for every number that puts the sample point between 50 and 95 %.
        """
        s, t = self.s, self.t
        expected = brs_time + self.brs_length
        k = s.pulse_at(brs_time + 0.3 * t)
        if k == s.falls.size:
            return [expected]
        edge = float(s.falls[k])
        first = max(math.ceil((edge - brs_time - 0.95 * t) / td - 1), 0)
        last = math.floor((edge - brs_time - 0.5 * t) / td)
        starts = [edge - n * td for n in range(first, last + 1)] or [expected]
        return sorted(starts, key=lambda start: abs(start - expected))

    def _fd(self, f: _Frame, r: int, raw_res: int, res: str, until: float, bits: bool) -> _Frame:
        """Everything after the FDF bit, sampled on the data-phase clock."""
        s, t = self.s, self.t
        a = self.t0[raw_res]
        if res == "1":
            b = self.t1[raw_res]
            f.add(a, b, "reserved", "res", "r", 1)
            f.stop = b
            f.fail(a, b, "form_error", "Reserved bit is recessive (CAN XL?)", "XL")
            return f
        # The interval that starts here may contain fast bits, so its average bit time is wrong.
        # Count nominal bit times from the last falling edge instead.
        fall = float(s.falls[max(s.pulse_at(a + 0.3 * t) - 1, 0)])
        a = fall + round((a - fall) / t) * t
        f.add(a, a + t, "reserved", "res", "r", 0)
        f.stop = a + t
        brs_time = a + t
        if brs_time + 0.6 * t > s.signal.t_stop:
            return f
        f.brs = bool(s.signal.level_at(brs_time + 0.5 * t))
        if f.brs and not self.data_time > 0:
            f.fail(brs_time, brs_time + t, "form_error", "Data bit rate unknown", "BRS")
            return f
        # Raw bits up to and including BRS, for the CRC and the running stuff state.
        head = "".join(map(str, self.level[r : raw_res + 1])) + str(int(f.brs))
        head_stuff = sum(self.stuffed[r : raw_res + 1])
        td = self.data_time if f.brs else t
        starts = self._data_phase_starts(brs_time, td) if f.brs else [brs_time + t]
        trials: list[_FdTail] = []
        for start in starts:
            trials.append(_FdTail(self, f, head, head_stuff, brs_time, start, td, until))
            if trials[-1].frame.crc_ok:
                break
        best = trials[-1] if trials[-1].frame.crc_ok else trials[0]
        if f.brs and best.frame.crc_ok:
            self.brs_length = best.brs_length
        if bits:
            self.add_bit(a, brs_time, 0, bool(self.stuffed[raw_res]))
            self.add_bit(brs_time, best.start, int(f.brs), False)
            for i in range(best.used):
                self.add_bit(best.t0[i], best.t1[i], int(best.raw[i]), i in best.stuffed)
        return best.frame


class _FdTail:
    """The part of an FD frame from BRS on."""

    def __init__(
        self,
        parser: _Parser,
        parent: _Frame,
        head: str,
        head_stuff: int,
        brs_time: float,
        start: float,
        data_time: float,
        until: float,
    ) -> None:
        self.p = parser
        self.td = data_time
        self.until = until
        self.start = start
        self.brs_length = start - brs_time
        self.used = 0  # raw bits that belong to the frame, up to the end of the CRC
        self.stuffed: set[int] = set()
        self.frame = f = replace(parent, stop=start, out=list(parent.out), data=[])
        text = "BRS: fast data" if f.brs else "BRS: off"
        f.add(brs_time, start, "brs", text, "BRS", int(f.brs))
        self._sample(start)
        run = len(head) - len(head.rstrip(head[-1]))
        self._decode(head, head_stuff, run)

    def _sample(self, start: float) -> None:
        """Data-phase bits from ``start`` on, resynchronised at every falling edge."""
        signal, td = self.p.s.signal, self.td
        end = min(start + 850 * td, signal.t_stop, self.until)
        falls = self.p.s.falls
        i0, i1 = np.searchsorted(falls, (start + 0.5 * td, end))
        sync = np.concatenate(([start], falls[i0:i1]))
        span = np.append(np.diff(sync), 0.0)
        count = np.rint(span / td)
        count[-1] = max(math.floor((end - sync[-1]) / td - _DECIDE) + 1, 0)
        step = np.where((count > 0) & (span > 0), span / np.maximum(count, 1), td)
        step[span > 12 * td] = td
        count = np.minimum(count, _LONGEST_RECESSIVE + 8).astype(np.int64)
        index = np.repeat(np.arange(sync.size), count)
        offset = np.arange(index.size) - (np.cumsum(count) - count)[index]
        self.t0_array = sync[index] + offset * step[index]
        self.t0 = self.t0_array.tolist()
        self.t1 = (self.t0_array + step[index]).tolist()
        levels = np.asarray(signal.level_at(self.t0_array + _DECIDE * step[index]), dtype=np.uint8)
        self.raw = (levels + ord("0")).tobytes().decode("ascii")

    def _violation(self, i: int) -> None:
        """Bit ``i`` is the sixth equal one."""
        f, p = self.frame, self.p
        k = p.s.pulse_at(self.t0[i] - 5.5 * self.td)
        a, b = self.t0[max(i - 5, 0)], self.t1[i]
        f.stop = b
        falls, rises = p.s.falls, p.s.rises
        if self.raw[i] == "0" and k < falls.size and rises[k] - falls[k] >= 5.5 * p.t:
            b = min(float(rises[k]) + 8 * p.t, self.until, p.s.signal.t_stop)
            f.fail(a, max(a, b), "error_frame", "Error flag: frame aborted", "ERR")
        else:
            f.fail(a, b, "stuff_error", "Stuff error in the data phase", "STF")

    def _decode(self, head: str, stuff: int, run: int) -> None:
        f, raw = self.frame, self.raw
        last = head[-1]
        bits: list[str] = []
        where: list[int] = []
        need = 5
        size = 0
        i = 0
        while len(bits) < need:
            if i >= len(raw):
                return
            b = raw[i]
            if run == 5:
                if b == last:
                    self._violation(i)
                    return
                stuff += 1
                self.stuffed.add(i)
                run = 1
            else:
                run = run + 1 if b == last else 1
                bits.append(b)
                where.append(i)
                n = len(bits)
                if n == 1:
                    text = "ESI: error passive" if b == "1" else "ESI: error active"
                    f.add(self.t0[i], self.t1[i], "esi", text, "ESI", int(b))
                elif n == 5:
                    f.dlc = int("".join(bits[1:5]), 2)
                    size = _FD_LENGTHS[f.dlc]
                    need = 5 + 8 * size
                    text = f"DLC: {f.dlc}" + (f" ({size} bytes)" if size != f.dlc else "")
                    f.add(self.t0[where[1]], self.t1[i], "dlc", text, str(f.dlc), f.dlc)
                elif n > 5 and (n - 5) % 8 == 0:
                    value = int("".join(bits[-8:]), 2)
                    f.data.append(value)
                    f.add(
                        self.t0[where[-8]], self.t1[i], "data", f"Data: 0x{value:02X}", f"{value:02X}", value
                    )
            last = b
            i += 1
            self.used = i
        self._check(head + raw[:i], i, stuff, size)

    def _check(self, covered: str, i: int, stuff: int, size: int) -> None:
        """CRC field with fixed stuff bits, then delimiter, ACK and end of frame."""
        f, raw = self.frame, self.raw
        width, polynomial = _CRC17 if size <= 16 else _CRC21

        def crc_field(payload: int) -> tuple[str, int, bool]:
            """Payload bits, raw length and whether every fixed stuff bit is right."""
            length = payload + (payload + 3) // 4
            part = raw[i : i + length]
            fixed = range(0, len(part), 5)
            before = covered[-1] + part
            return (
                "".join(b for k, b in enumerate(part) if k % 5),
                length,
                all(before[k] != part[k] for k in fixed),
            )

        payload, length, fixed_ok = crc_field(4 + width)
        if len(raw) < i + length:
            return
        initial = 1 << (width - 1)
        received = int(payload[4:], 2)
        expected = crc_bits(covered + payload[:4], width, polynomial, initial)
        gray = (stuff % 8) ^ (stuff % 8) >> 1
        count_ok = payload[:4] == f"{gray:03b}{gray.bit_count() % 2}"
        if received != expected:
            old, old_length, _ = crc_field(width)
            value = crc_bits(covered, width, polynomial)
            if int(old, 2) == value:
                f.iso = False
                received = expected = value
                length, fixed_ok, count_ok = old_length, True, True
        end = i + length
        self.used = end
        self.stuffed.update(range(i, end, 5))
        crc_start = i + 1
        if f.iso:
            crc_start = i + 6
            text = f"Stuff count: {stuff % 8}" + ("" if count_ok else " expected")
            f.add(self.t0[i + 1], self.t1[i + 4], "stuff_count", text, "SC", int(payload[:4], 2))
        name = f"CRC-{width}" + ("" if f.iso else " (non-ISO)")
        self.p._crc(f, self.t0[crc_start], self.t1[end - 1], received, expected, name, (width + 3) // 4)
        if received == expected and not (fixed_ok and count_ok):
            text = "Fixed stuff bit is wrong" if count_ok else "Stuff count does not match"
            f.fail(self.t0[i], self.t1[end - 1], "stuff_error", text, "STF")
        self._trailer(self.t1[end - 1])

    def _trailer(self, delimiter: float) -> None:
        """The bus returns to the nominal bit time at the sample point of the CRC delimiter, the
        reverse of what happens in BRS."""
        f, p = self.frame, self.p
        t, signal, falls, rises = p.t, p.s.signal, p.s.falls, p.s.rises
        if f.brs:
            ack = delimiter + self.td + t - self.brs_length
        else:
            ack = delimiter + t
        k = p.s.pulse_at(delimiter + 0.3 * self.td)
        f.ack = bool(k < falls.size and falls[k] < ack + 0.7 * t)
        if not f.ack and ack + 0.7 * t > signal.t_stop:
            return
        if f.ack:
            ack = float(falls[k])
        f.add(ack, ack + t, "ack", "ACK" if f.ack else "No ACK", "ACK" if f.ack else "-", 0 if f.ack else 1)
        f.stop = ack + t
        if not f.ack:
            f.fail(ack, ack + t, "no_ack", "Not acknowledged", "NAK")
            released = ack
        else:
            released = max(float(rises[k]) - t, ack)
            k += 1
            if released > ack + 1.6 * t:  # up to two dominant ACK bits are legal in FD
                b = min(released + 9 * t, self.until, signal.t_stop)
                f.fail(ack + t, max(ack + t, b), "error_frame", "Error flag", "ERR")
                return
        eof = released + 2 * t
        if k < falls.size and falls[k] < eof + 6.5 * t:
            a = float(falls[k])
            b = min(float(rises[k]), signal.t_stop)
            f.stop = max(a, f.stop)
            if b - a >= 5.5 * t:
                b = max(a, min(b + 8 * t, self.until, signal.t_stop))
                f.fail(a, b, "error_frame", "Error flag", "ERR")
            else:
                f.fail(a, b, "form_error", "Form error: end of frame is dominant", "FRM")
        elif eof + 6.5 * t < signal.t_stop:
            f.add(eof, eof + 7 * t, "eof", "End of frame", "EOF")
            f.stop = eof + 7 * t


def _idles_high(signal: LogicSignal) -> bool:
    """Level of the longest interval; the bus is recessive when nobody talks."""
    limits = np.concatenate(([signal.t_start], signal.edges, [signal.t_stop]))
    return (int(np.argmax(np.diff(limits))) % 2 == 0) == signal.initial


def _data_time(signal: LogicSignal, t: float) -> float:
    """Bit time of the FD data phase, measured between the edges of possible FD frames, NaN if
    there is no faster phase.  ``t`` is the nominal bit time."""
    rates = []
    stream = _Stream(signal, t, t / 10)
    signal = stream.signal
    if stream.level.size == 0 or stream.sof_pulse.size == 0:
        return math.nan
    starts = stream.falls[stream.sof_pulse]
    limits = np.append(starts[1:], signal.t_stop)
    for a, b in zip(starts[:40].tolist(), limits[:40].tolist(), strict=True):
        data_phase = crop(signal, a + 14.5 * t, b)
        if data_phase.edges.size < 8:
            continue
        unit = unit_interval(data_phase)
        if 0 < unit < 0.8 * t:
            rates.append(snap_rate(1 / unit, _DATA_RATES, 0.05))
    return 1 / statistics.mode(rates) if rates else math.nan


@register
class CanDecoder(Decoder):
    id = "can"
    name = "CAN / CAN FD"
    description = "CAN 2.0A/B and CAN FD with bit-rate switching, from one bus wire, RX or CAN_H - CAN_L"
    lines = (Line("can", "CAN (RX, CAN_H, CAN_L or H - L)"),)
    options = (
        Option("bitrate", "Bit rate", 0.0, minimum=0.0, maximum=2e6, unit="bit/s", help="0 = automatic"),
        Option(
            "polarity",
            "Signal",
            "auto",
            ("auto", "RX/TX", "CAN_L", "CAN_H", "differential"),
            help="Dominant bits are low on RX/TX and CAN_L, high on CAN_H and on CAN_H - CAN_L",
        ),
        Option(
            "data_bitrate",
            "FD data bit rate",
            0.0,
            minimum=0.0,
            maximum=12e6,
            unit="bit/s",
            help="0 = automatic",
        ),
        Option("sample_point", "Sample point", 80.0, minimum=50.0, maximum=95.0, unit="%"),
        Option("data_sample_point", "FD data sample point", 80.0, minimum=50.0, maximum=95.0, unit="%"),
        BITS_OPTION,
    )
    trigger_events = {
        "sof": "Start of frame",
        "id": "Identifier",
        "data": "Data byte",
        "frame": "Data frame (value = identifier)",
        "remote": "Remote frame (value = identifier)",
        "ack": "ACK slot (0 = acknowledged)",
        "no_ack": "Missing ACK",
        "crc_error": "CRC error",
        "stuff_error": "Stuff error",
        "form_error": "Form error",
        "error_frame": "Error frame",
        "overload": "Overload frame",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        signal = signals.get("can")
        if signal is None or signal.edges.size < 2:
            return []
        opt = clean_options(self.options, self.opt)
        found = self._setup(signal, opt)
        if found is None:
            return []
        normal, rate = found
        parser = self._parse(normal, rate, opt, show_bits(opt["bits"], self._bit_count(normal, rate)))
        for annotation in parser.out:
            if annotation.row == "frame":
                annotation.detail["bitrate"] = rate
                if parser.data_time and parser.data_time > 0 and annotation.detail["brs"]:
                    annotation.detail["data_bitrate"] = 1 / parser.data_time
        return sort_annotations(parser.out + parser.bit_out)

    @staticmethod
    def _bit_count(signal: LogicSignal, rate: float) -> int:
        """Bits outside idle times."""
        widths = np.diff(signal.edges) * rate
        return int(np.minimum(widths, _LONGEST_RECESSIVE).sum())

    @staticmethod
    def _parse(signal: LogicSignal, rate: float, opt: dict, bits: bool = False) -> _Parser:
        t = 1 / rate
        sample_points = opt["sample_point"] / 100, opt["data_sample_point"] / 100
        parser = _Parser(_Stream(signal, t, t), None, *sample_points)
        parser.run(bits)
        if not parser.fd_seen:
            return parser
        # Only FD traffic pays for the second pass, which has to keep much shorter pulses.
        data_time = 1 / opt["data_bitrate"] if opt["data_bitrate"] > 0 else _data_time(signal, t)
        shortest = min(t, data_time) if data_time > 0 else t
        parser = _Parser(_Stream(signal, t, shortest), data_time, *sample_points)
        parser.run(bits)
        return parser

    def _setup(self, signal: LogicSignal, opt: dict) -> tuple[LogicSignal, float] | None:
        """Signal with dominant = low and the nominal bit rate, both detected if necessary."""
        if opt["polarity"] == "auto":
            likely = signal if _idles_high(signal) else invert(signal)
            variants = [likely, invert(likely)]
        else:
            variants = [signal if opt["polarity"] in ("RX/TX", "CAN_L") else invert(signal)]
        if opt["bitrate"] > 0:
            rates = [opt["bitrate"]]
        else:
            unit = unit_interval(signal)
            if not unit > 0:
                return None
            # With FD the shortest pulses belong to the faster data phase.
            rates = [snap_rate(1 / unit / k, _NOMINAL_RATES, 0.03) for k in (1, 2, 4, 5, 8, 10, 16)]
        if len(variants) == 1 and len(rates) == 1:
            return variants[0], rates[0]
        best, score = (variants[0], rates[0]), 0
        for variant in variants:
            sample = variant
            if variant.edges.size > 4000:
                sample = crop(variant, variant.t_start, float(variant.edges[4000]))
            for rate in rates:
                good = self._parse(sample, rate, opt).good
                if good > score:
                    best, score = (variant, rate), good
                    if good >= 3:
                        return best
        return best
