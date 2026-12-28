# SPDX-License-Identifier: GPL-3.0-or-later
"""I2C / SMBus decoder with 7 and 10 bit addresses."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from scopestudio.core.units import format_si
from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register
from scopestudio.decoders.logic import (
    BITS_OPTION,
    FORMATS,
    clean_options,
    deglitch,
    format_sequence,
    format_value,
    pulses,
    show_bits,
    sort_annotations,
    word_starts,
)

#: The I2C specification requires receivers to ignore spikes up to this width.
_SPIKE = 50e-9
#: Shortest legal time from START to the first falling clock edge, that of the high-speed mode.
_SHORTEST_HOLD = 160e-9
#: Two edges closer than this many samples count as simultaneous, so that data changing right
#: at the falling clock edge is not mistaken for a START or STOP.
_GUARD = 0.75

_WEIGHTS = 1 << np.arange(7, -1, -1)


def _reserved_name(first_byte: int) -> str:
    if first_byte == 0x00:
        return "general call"
    if first_byte == 0x01:
        return "START byte"
    if first_byte >> 1 == 0x01:
        return "CBUS"
    if first_byte >> 3 == 0x01:
        return "Hs-mode master code"
    return ""


@dataclass
class _Bus:
    """Everything the protocol level needs, extracted from the two lines in one go."""

    cond_time: np.ndarray  # START and STOP conditions
    cond_is_start: np.ndarray
    cond_end: np.ndarray  # SCL falling edge after a START, a nominal end after a STOP
    bit: np.ndarray  # SDA in the middle of every data clock
    cell_start: np.ndarray
    cell_stop: np.ndarray
    segment: np.ndarray  # number of the last condition before each bit, -1 = none
    stretches: list[tuple[float, float]]


def _without_spikes(sda: LogicSignal, scl: LogicSignal) -> LogicSignal:
    """``sda`` without pulses of a single sample, which would look like START and STOP conditions.

    The low pulse of a START may be as short if the first address bit is 1.  It falls while SCL is
    high and ends after SCL has gone low; both are often seen in the same sample.
    """
    sda = deglitch(sda, _SPIKE)
    edges = sda.edges
    shortest = 1.5 * sda.dt
    if shortest <= _SPIKE or edges.size < 2:
        return sda
    short = np.concatenate(([False], np.diff(edges) < shortest, [False]))  # short[i]: edge i-1 to edge i
    first = np.flatnonzero(short[1:-1] & ~short[:-2] & ~short[2:])  # single pulses, not bursts
    begin, end = edges[first], edges[first + 1]
    start = (
        (end - begin + sda.dt >= _SHORTEST_HOLD)
        & ~np.asarray(sda.level_at(begin), dtype=bool)
        & np.asarray(scl.level_at(begin), dtype=bool)
        & ~np.asarray(scl.level_at(end + 1.01 * max(sda.dt, scl.dt)), dtype=bool)
    )
    kept = np.zeros(edges.size, dtype=bool)
    kept[first[start]] = kept[first[start] + 1] = True
    rest = deglitch(replace(sda, edges=edges[~kept]), shortest)
    return replace(sda, edges=np.sort(np.concatenate((rest.edges, edges[kept]))))


def _extract(scl: LogicSignal, sda: LogicSignal) -> _Bus:
    dt = max(scl.dt, sda.dt)
    scl = deglitch(scl, _SPIKE)
    sda = _without_spikes(sda, scl)
    t_stop = min(scl.t_stop, sda.t_stop)
    high_start, high_end = pulses(scl, True)
    if scl.initial:
        first_fall = scl.edges[0] if scl.edges.size else np.inf
        high_start = np.concatenate(([-np.inf], high_start))
        high_end = np.concatenate(([first_fall], high_end))
    low_start, low_end = pulses(scl, False)
    widths = (low_end - low_start)[np.isfinite(low_end)]
    typical_low = float(np.median(widths)) if widths.size else 0.0

    period = np.searchsorted(high_start, sda.edges, side="right") - 1
    inside = period >= 0
    guard = _GUARD * dt
    inside[inside] = (sda.edges[inside] - high_start[period[inside]] > guard) & (
        high_end[period[inside]] - sda.edges[inside] > guard
    )
    cond_time = sda.edges[inside]
    falling = (np.arange(sda.edges.size) % 2 == 0) == sda.initial
    cond_is_start = falling[inside]  # SDA falls while SCL is high
    cond_period = period[inside]

    is_data = np.isfinite(high_start)
    is_data[cond_period] = False
    rise, fall = high_start[is_data], np.minimum(high_end[is_data], t_stop)
    in_record = rise < t_stop
    rise, fall = rise[in_record], fall[in_record]
    bit = np.asarray(sda.level_at((rise + fall) / 2), dtype=np.int64)
    # Every data clock is preceded by a low phase; a long one is a pause, not part of the bit.
    k = np.searchsorted(low_start, rise) - 1
    previous_fall = np.where(k >= 0, low_start[np.maximum(k, 0)] if low_start.size else 0.0, scl.t_start)
    cell_start = np.maximum(previous_fall, rise - typical_low)

    following = np.append(cond_time[1:], np.inf)
    cond_end = np.where(cond_is_start, np.inf, cond_time + max(typical_low, dt))
    cond_end = np.minimum(np.minimum(cond_end, high_end[cond_period]), np.minimum(following, t_stop))
    cond_end = np.maximum(cond_end, cond_time)

    long_low = np.flatnonzero(np.isfinite(low_end) & (low_end - low_start > 4 * typical_low))
    stretches = [(float(low_start[i]), float(low_end[i]) - typical_low) for i in long_low.tolist()]
    return _Bus(
        cond_time,
        cond_is_start,
        cond_end,
        bit,
        cell_start,
        fall,
        np.searchsorted(cond_time, rise) - 1,
        stretches,
    )


@register
class I2cDecoder(Decoder):
    id = "i2c"
    name = "I\N{SUPERSCRIPT TWO}C / SMBus"
    description = "Two-wire bus with 7 and 10 bit addresses"
    lines = (Line("scl", "SCL"), Line("sda", "SDA"))
    options = (
        Option(
            "address_format",
            "Address format",
            "7-bit",
            ("7-bit", "8-bit"),
            help="8-bit includes the R/W bit, as some data sheets print it",
        ),
        Option("format", "Show data as", "hex", FORMATS),
        Option(
            "stretch",
            "Mark clock pauses",
            False,
            help="Shows where SCL stays low for more than four times the usual time",
        ),
        BITS_OPTION,
    )
    trigger_events = {
        "start": "START",
        "restart": "Repeated START",
        "stop": "STOP",
        "address": "Address",
        "data": "Data byte",
        "ack": "ACK",
        "nack": "NACK",
        "transfer": "Transfer (value = address)",
        "bus_error": "Bus error",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        scl, sda = signals.get("scl"), signals.get("sda")
        if scl is None or sda is None:
            return []
        opt = clean_options(self.options, self.opt)
        bus = _extract(scl, sda)
        result: list[Annotation] = []
        if opt["stretch"]:
            for a, b in bus.stretches:
                text = f"SCL low {format_si(b - a, 's', 3)}"
                result.append(Annotation(a, b, "stretch", text, "wait", detail={"duration": b - a}))
        if show_bits(opt["bits"], bus.bit.size):
            result += [
                Annotation(a, b, "bit", str(v), str(v), v, "bits")
                for a, b, v in zip(
                    bus.cell_start.tolist(), bus.cell_stop.tolist(), bus.bit.tolist(), strict=True
                )
            ]
        result += self._transfers(bus, opt)
        return sort_annotations(result)

    @staticmethod
    def _transfers(bus: _Bus, opt: dict) -> list[Annotation]:
        n_cond = bus.cond_time.size
        # Bits of segment k are bounds[k] : bounds[k + 1], with k = 0 before any condition.
        bounds = np.searchsorted(bus.segment, np.arange(-1, n_cond + 1)).tolist()
        n_bits = np.diff(bounds)
        n_bytes = n_bits // 9
        # A record that starts inside a transfer is aligned from its end.
        skip = np.zeros(n_cond + 1, dtype=np.int64)
        skip[0] = n_bits[0] % 9
        if n_cond == 0:
            n_bytes[:] = 0
        first_byte = np.concatenate(([0], np.cumsum(n_bytes)))
        base = word_starts(np.asarray(bounds[:-1]) + skip, n_bytes, 9)
        words = bus.bit[base[:, None] + np.arange(9)] if base.size else np.empty((0, 9), dtype=np.int64)
        value = (words[:, :8] @ _WEIGHTS).tolist()
        nack = words[:, 8].tolist()
        t0 = bus.cell_start[base].tolist()
        t1 = bus.cell_stop[base + 7].tolist()
        t2 = bus.cell_start[base + 8].tolist()
        t3 = bus.cell_stop[base + 8].tolist()
        first_byte, n_bits = first_byte.tolist(), n_bits.tolist()
        cond_time, cond_end = bus.cond_time.tolist(), bus.cond_end.tolist()
        is_start = bus.cond_is_start.tolist()
        fmt, eight = opt["format"], opt["address_format"] == "8-bit"

        out: list[Annotation] = []

        def acknowledge(i: int, error: bool) -> None:
            if nack[i]:
                out.append(Annotation(t2[i], t3[i], "nack", "NACK", "N", 1, "data", error))
            else:
                out.append(Annotation(t2[i], t3[i], "ack", "ACK", "A", 0))

        def data_byte(i: int, detail: dict, write: bool) -> None:
            out.append(
                Annotation(
                    t0[i], t1[i], "data", *format_value(value[i], 8, fmt), value[i], "data", detail=detail
                )
            )
            acknowledge(i, write)

        if n_cond == 0:
            if n_bits[0] >= 9:
                text = "Clock and data, but no START or STOP in the record"
                a, b = float(bus.cell_start[0]), float(bus.cell_stop[-1])
                out.append(Annotation(a, b, "no_start", text, "no START", None, "warning"))
            return out
        for i in range(first_byte[1]):
            data_byte(i, {"partial": True}, False)

        active = False
        ten_bit = -1  # 10-bit address of the running transfer, for the read phase
        for k in range(n_cond):
            begin, end = first_byte[k + 1], first_byte[k + 2]
            next_time = cond_time[k + 1] if k + 1 < n_cond else None
            if not is_start[k]:
                out.append(Annotation(cond_time[k], cond_end[k], "stop", "Stop", "P"))
                active = False
                ten_bit = -1
                if n_bits[k + 1]:
                    a = float(bus.cell_start[bounds[k + 1]])
                    b = float(bus.cell_stop[bounds[k + 2] - 1])
                    text = f"Bus error: {n_bits[k + 1]} clocks without START"
                    out.append(Annotation(a, b, "bus_error", text, "ERR", n_bits[k + 1], "warning", True))
                continue
            if active:
                out.append(Annotation(cond_time[k], cond_end[k], "restart", "Repeated start", "Sr"))
            else:
                out.append(Annotation(cond_time[k], cond_end[k], "start", "Start", "S"))
            active = True
            left_over = n_bits[k + 1] % 9
            if left_over and next_time is not None:
                text = f"Bus error: transfer ends after {left_over} of 9 bits"
                a = float(bus.cell_start[bounds[k + 2] - left_over])
                out.append(Annotation(a, next_time, "bus_error", text, "ERR", left_over, "warning", True))
            if begin == end:
                continue
            first = value[begin]
            read = first & 1
            rw = "R" if read else "W"
            address, width, consumed, note = (first if eight else first >> 1), 8 if eight else 7, 1, ""
            if first & 0xF8 == 0xF0:
                high = (first >> 1) & 3
                if read:
                    if ten_bit >= 0 and ten_bit >> 8 == high:
                        address, width, note = ten_bit, 10, "10 bit"
                    else:
                        note = f"10 bit, A9..A8 = {high}"
                elif end - begin > 1:
                    text = f"10-bit address, A9..A8 = {high}, {rw}"
                    out.append(Annotation(t0[begin], t1[begin], "address_high", text, "10b", high))
                    acknowledge(begin, True)
                    address = ten_bit = high << 8 | value[begin + 1]
                    width, consumed, note = 10, 2, "10 bit"
                else:
                    note = f"10 bit, A9..A8 = {high}"
            else:
                note = _reserved_name(first)
            i = begin + consumed - 1
            digits = f"{address:0{3 if width == 10 else 2}X}"
            detail = {"address": address, "bits": width, "read": bool(read)}
            text = f"Address: 0x{digits} {rw}" + (f" ({note})" if note else "")
            out.append(Annotation(t0[i], t1[i], "address", text, digits + rw, address, detail=detail))
            acknowledge(i, True)
            for i in range(begin + consumed, end):
                data_byte(i, {"read": bool(read)}, not read)
            data = value[begin + consumed : end]
            verb = "Read" if read else "Write"
            body = format_sequence(data, 8, fmt)
            refused = bool(nack[begin + consumed - 1])
            text = f"{verb} 0x{digits}" + (f": {body}" if data else "") + (" (no answer)" if refused else "")
            out.append(
                Annotation(
                    cond_time[k],
                    max(next_time if next_time is not None else t3[end - 1], t3[end - 1]),
                    "transfer",
                    text,
                    f"{rw} {digits}",
                    address,
                    "frame",
                    refused,
                    detail | {"data": data},
                )
            )
        return out
