# SPDX-License-Identifier: GPL-3.0-or-later
"""SPI decoder for clock plus one or two data lines, with or without chip select."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scopestudio.decoders.base import Annotation, Decoder, Line, LogicSignal, Option, register
from scopestudio.decoders.logic import (
    BITS_OPTION,
    FORMATS,
    clean_options,
    format_sequence,
    format_value,
    invert,
    pulses,
    show_bits,
    sort_annotations,
    word_starts,
)

#: Clock pause that separates frames when there is no chip select, in clock periods.
_AUTO_TIMEOUT = 10.0


@dataclass
class _Clocks:
    """Sampling clock edges, grouped into frames."""

    time: np.ndarray
    cell_start: np.ndarray
    cell_stop: np.ndarray
    first: np.ndarray  # index of the first clock of each frame
    count: np.ndarray
    skip: np.ndarray  # clocks at the frame start that belong to a word cut off by the record
    complete: np.ndarray  # the end of the frame is inside the record
    frame_start: np.ndarray
    frame_stop: np.ndarray


def _frames(clk: LogicSignal, cs: LogicSignal | None, rising: bool, timeout: float, size: int) -> _Clocks:
    time = clk.rising if rising else clk.falling
    if cs is not None:
        active_start, active_end = pulses(cs, True)
        if cs.initial:
            first_end = cs.edges[0] if cs.edges.size else np.inf
            active_start = np.concatenate(([-np.inf], active_start))
            active_end = np.concatenate(([first_end], active_end))
        frame = np.searchsorted(active_start, time, side="right") - 1
        selected = frame >= 0
        selected[selected] = time[selected] <= active_end[frame[selected]]
        time, frame = time[selected], frame[selected]
    period = float(np.median(np.diff(time))) if time.size > 1 else 0.0
    if cs is None:
        gap = timeout if timeout > 0 else _AUTO_TIMEOUT * period
        frame = np.concatenate(([0], np.cumsum(np.diff(time) > gap))) if time.size else np.empty(0, int)

    half = period / 2 if period > 0 else clk.dt
    spacing = np.minimum(np.diff(time) / 2, half)
    cell_start = np.maximum(time - np.concatenate(([half], spacing))[: time.size], clk.t_start)
    cell_stop = np.minimum(time + np.append(spacing, half)[: time.size], max(clk.t_stop, clk.t_start))
    cell_stop = np.maximum(cell_stop, time)

    present, first, count = np.unique(frame, return_index=True, return_counts=True)
    last = first + count - 1
    skip = np.zeros(first.size, dtype=np.int64)
    if cs is not None:
        begins, ends = active_start[present], active_end[present]
        complete = np.isfinite(ends)
        frame_start = np.maximum(begins, clk.t_start)
        frame_stop = np.maximum(np.minimum(ends, clk.t_stop), frame_start)
        cut_off = bool(first.size) and not np.isfinite(begins[0])
    else:
        frame_start, frame_stop = cell_start[first], cell_stop[last]
        complete = np.ones(first.size, dtype=bool)
        cut_off = bool(first.size)
        if first.size:
            complete[-1] = clk.t_stop - time[-1] > max(gap, 2 * period)
    # Without idle time before the first clock the record began inside a word: align to the end.
    if cut_off and complete[0] and time[0] - clk.t_start < 1.5 * period:
        skip[0] = count[0] % size
    return _Clocks(time, cell_start, cell_stop, first, count, skip, complete, frame_start, frame_stop)


@register
class SpiDecoder(Decoder):
    id = "spi"
    name = "SPI"
    description = "Clock and data with optional chip select; frames end at CS or at a clock pause"
    lines = (
        Line("clk", "SCK"),
        Line("mosi", "MOSI", optional=True),
        Line("miso", "MISO", optional=True),
        Line("cs", "CS", optional=True),
    )
    options = (
        Option("mode", "Mode", 0, (0, 1, 2, 3), help="CPOL and CPHA: 0 = 00, 1 = 01, 2 = 10, 3 = 11"),
        Option("bit_order", "Bit order", "msb", ("msb", "lsb")),
        Option("word_size", "Word size", 8, minimum=4, maximum=32, unit="bits"),
        Option("cs_active", "CS active", "low", ("low", "high")),
        Option(
            "timeout",
            "Frame timeout",
            0.0,
            minimum=0.0,
            maximum=1e9,
            unit="\N{MICRO SIGN}s",
            help="Clock pause that ends a frame when no CS is connected; 0 = 10 clock periods",
        ),
        Option("format", "Show data as", "hex", FORMATS),
        BITS_OPTION,
    )
    trigger_events = {
        "data": "Data word",
        "frame": "Frame (value = first word)",
        "incomplete": "Incomplete word",
    }

    def decode(self, signals: dict[str, LogicSignal]) -> list[Annotation]:
        clk, cs = signals.get("clk"), signals.get("cs")
        data_lines = [(key, signals[key]) for key in ("mosi", "miso") if signals.get(key) is not None]
        if clk is None or not data_lines:
            return []
        opt = clean_options(self.options, self.opt)
        if cs is not None and opt["cs_active"] == "low":
            cs = invert(cs)
        size, fmt = opt["word_size"], opt["format"]
        clocks = _frames(clk, cs, opt["mode"] in (0, 3), opt["timeout"] * 1e-6, size)
        if clocks.time.size == 0:
            return []
        usable = clocks.count - clocks.skip
        words = usable // size
        base = word_starts(clocks.first + clocks.skip, words, size)
        t0 = clocks.cell_start[base].tolist()
        t1 = clocks.cell_stop[base + size - 1].tolist()
        weights = 1 << np.arange(size, dtype=np.int64)
        if opt["bit_order"] == "msb":
            weights = weights[::-1]
        bits_wanted = show_bits(opt["bits"], clocks.time.size * len(data_lines))
        result: list[Annotation] = []
        per_line: dict[str, list[int]] = {}
        for number, (key, signal) in enumerate(data_lines):
            suffix = f"/{key}" if number else ""
            level = np.asarray(signal.level_at(clocks.time), dtype=np.int64)
            values = (level[base[:, None] + np.arange(size)] @ weights).tolist()
            per_line[key] = values
            texts = {v: format_value(v, size, fmt) for v in set(values)}
            result += [
                Annotation(a, b, "data", *texts[v], v, "data" + suffix, detail={"line": key})
                for a, b, v in zip(t0, t1, values, strict=True)
            ]
            if bits_wanted:
                cells = zip(
                    clocks.cell_start.tolist(), clocks.cell_stop.tolist(), level.tolist(), strict=True
                )
                result += [Annotation(a, b, "bit", str(v), str(v), v, "bits" + suffix) for a, b, v in cells]
        result += self._frame_annotations(clocks, words, usable % size, per_line, size, fmt)
        return sort_annotations(result)

    @staticmethod
    def _frame_annotations(
        clocks: _Clocks,
        words: np.ndarray,
        left_over: np.ndarray,
        per_line: dict[str, list[int]],
        size: int,
        fmt: str,
    ) -> list[Annotation]:
        result = []
        end = np.cumsum(words).tolist()
        starts, stops = clocks.frame_start.tolist(), clocks.frame_stop.tolist()
        last_clock = (clocks.first + clocks.count - 1).tolist()
        for g, n in enumerate(words.tolist()):
            data = {key: values[end[g] - n : end[g]] for key, values in per_line.items()}
            rest = int(left_over[g]) if clocks.complete[g] else 0
            if n:
                parts = [format_sequence(v, size, fmt) for v in data.values()]
                if len(parts) > 1:
                    names = [key.upper() for key in data]
                    text = " | ".join(f"{a} {b}" for a, b in zip(names, parts, strict=True))
                else:
                    text = parts[0]
                first = next(iter(data.values()))[0]
                result.append(
                    Annotation(starts[g], stops[g], "frame", text, parts[0], first, "frame", bool(rest), data)
                )
            if rest:
                a = float(clocks.cell_start[last_clock[g] - rest + 1])
                b = float(clocks.cell_stop[last_clock[g]])
                text = f"Incomplete word: {rest} of {size} bits"
                result.append(Annotation(a, b, "incomplete", text, "ERR", rest, "warning", True))
        return result
