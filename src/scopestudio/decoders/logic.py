# SPDX-License-Identifier: GPL-3.0-or-later
"""Analog to logic conversion and the small helpers shared by the decoders.

The conversion is a Schmitt trigger.  The *decision* that an edge happened uses the two
hysteresis levels, the *time* of the edge is where the signal last crossed the centre
threshold, interpolated between samples.  That keeps noise out without delaying edges.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

import numpy as np

from scopestudio.core.types import Trace
from scopestudio.decoders.base import Annotation, LogicSignal, Option

_BINS = 256
_CHUNK = 1 << 16
#: Level assumed to separate "idle low" from "idle high" when a line never toggles (TTL V_IL).
_IDLE_THRESHOLD = 0.8

#: Common asynchronous rates in baud, including MIDI (31250), DMX (250k), S.BUS (100k) and K-line (10400).
STANDARD_BAUD_RATES: tuple[float, ...] = (
    50, 75, 110, 134.5, 150, 200, 300, 600, 1200, 1800, 2400, 4800, 7200, 9600, 10400, 14400, 19200,
    28800, 31250, 38400, 57600, 76800, 100000, 115200, 125000, 230400, 250000, 460800, 500000, 576000,
    921600, 1000000, 1152000, 1500000, 2000000, 2500000, 3000000, 4000000, 5000000, 6000000,
)  # fmt: skip

#: More bit annotations than this are not useful on screen and dominate the run time.
BIT_LIMIT = 20_000

BITS_OPTION = Option(
    "bits",
    "Show single bits",
    "auto",
    ("auto", "on", "off"),
    help=f"auto hides them when the record contains more than {BIT_LIMIT} bits",
)
FORMATS = ("ascii", "hex", "dec", "bin")

_CONTROL_NAMES = (
    "NUL SOH STX ETX EOT ENQ ACK BEL BS HT LF VT FF CR SO SI "
    "DLE DC1 DC2 DC3 DC4 NAK SYN ETB CAN EM SUB ESC FS GS RS US"
).split()


# --------------------------------------------------------------------------------------
# Threshold
# --------------------------------------------------------------------------------------


def _finite_range(y: np.ndarray) -> tuple[float, float]:
    """Smallest and largest finite value, NaN if there is none."""
    if y.size == 0:
        return math.nan, math.nan
    lo, hi = float(y.min()), float(y.max())
    if math.isfinite(lo) and math.isfinite(hi):
        return lo, hi
    finite = y[np.isfinite(y)]
    return (float(finite.min()), float(finite.max())) if finite.size else (math.nan, math.nan)


def _histogram(y: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Counts in ``_BINS`` equal bins.  Works in cache-sized pieces, which makes it several
    times faster than :func:`numpy.histogram` on long records."""
    counts = np.zeros(_BINS, dtype=np.int64)
    scale = (_BINS - 1) / (hi - lo)
    for i in range(0, len(y), _CHUNK):
        part = y[i : i + _CHUNK]
        scaled = (part - lo) * scale + 0.5
        if not (scaled.min() >= 0.0 and scaled.max() < _BINS):
            scaled = scaled[(scaled >= 0.0) & (scaled < _BINS)]
        counts += np.bincount(scaled.astype(np.uint8), minlength=_BINS)
    return counts


class _Split:
    """Two classes of a histogram range, divided at the middle of its occupied part."""

    def __init__(self, counts: np.ndarray, first: int, last: int) -> None:
        mid = (first + last) // 2
        self.lower = (first, mid)
        self.upper = (mid + 1, last)
        x = np.arange(first, last + 1, dtype=float)
        c = counts[first : last + 1].astype(float)
        k = mid + 1 - first
        self.n_low, self.n_high = float(c[:k].sum()), float(c[k:].sum())
        self.valid = self.n_low > 0 and self.n_high > 0
        if not self.valid:
            return
        mean_low = float(c[:k] @ x[:k]) / self.n_low
        mean_high = float(c[k:] @ x[k:]) / self.n_high
        within = float(c[:k] @ (x[:k] - mean_low) ** 2 + c[k:] @ (x[k:] - mean_high) ** 2)
        #: Spread around the two levels in bins; the last term is the spread inside one bin.
        self.sigma = math.sqrt(within / (self.n_low + self.n_high) + 1 / 12)
        self.contrast = (mean_high - mean_low) / self.sigma
        self.low = first + _weighted_median(c[:k])
        self.high = first + k + _weighted_median(c[k:])


def _weighted_median(counts: np.ndarray) -> int:
    cumulative = np.cumsum(counts)
    return int(np.searchsorted(cumulative, cumulative[-1] / 2))


def _is_white(y: np.ndarray, level: float) -> bool:
    """Is being above ``level`` as random as in white noise?

    The correlation between samples up to 16 apart is close to 0 for noise.  A signal with two or
    more samples per bit has a high one at the shortest distance, and a clock with any number of
    samples per period has one of nearly 1 or -1 at some distance.
    """
    above = y > level
    n = above.size
    share = np.count_nonzero(above) / n if n else 0.0
    by_chance = 2 * share * (1 - share)
    limit = min(max(0.3, 4 / math.sqrt(max(n, 1))), 0.5)
    for lag in range(1, min(17, n)):
        changed = np.count_nonzero(above[lag:] != above[:-lag]) / (n - lag)
        if abs(by_chance - changed) > limit * by_chance:
            return False
    return True


class _Levels(NamedTuple):
    low: float
    high: float
    sigma: float  # spread around the levels, all three in bins


def _in_rows(mask: np.ndarray) -> bool:
    """Do the marked samples come in rows, as at a level, and not one at a time, as on edges and
    spikes?"""
    return np.count_nonzero(mask[1:] & mask[:-1]) >= 0.5 * np.count_nonzero(mask)


def _released(
    y: np.ndarray, lo: float, step: float, counts: np.ndarray, limits: tuple[int, int], released_high: bool
) -> _Levels | None:
    """The two levels to tell apart if the line rests between its two driven levels, else None.

    An RS-485 pair without bias resistors does so between frames, and so does a data output that is
    switched off between transfers.  The resting level belongs to the high level if
    ``released_high``, else to the low one.  Only the bins within ``limits`` are looked at.
    """
    first, last = limits
    margin = int(0.3 * (last - first))
    a, b = first + margin, last - margin + 1  # the central part is a <= bin < b
    n_low, n_mid, n_high = (int(counts[i:j].sum()) for i, j in ((first, a), (a, b), (b, last + 1)))
    if margin < 8 or min(n_low, n_mid, n_high) < 16 or n_mid < 0.01 * (n_low + n_mid + n_high):
        return None
    low, high = first + _weighted_median(counts[first:a]), b + _weighted_median(counts[b : last + 1])
    centre = a + _weighted_median(counts[a:b])
    if not 0.25 < (centre - low) / (high - low) < 0.75:
        return None  # ringing around one of the levels
    reach = max(3, int(0.07 * (last - first)))
    i, j = max(centre - reach, a), min(centre + reach + 1, b)
    core = counts[i:j]
    if core.sum() < 0.8 * n_mid:
        return None  # slopes, which are found at every level
    lower, upper = lo + (i - 0.5) * step, lo + (j - 0.5) * step
    if not (_in_rows((y >= lower) & (y < upper)) and _in_rows(y < lower) and _in_rows(y >= upper)):
        return None
    x = np.arange(i, j)
    mean = float(core @ x) / float(core.sum())
    sigma = math.sqrt(float(core @ (x - mean) ** 2) / float(core.sum()) + 1 / 12)
    return _Levels(low, centre, sigma) if released_high else _Levels(centre, high, sigma)


def auto_threshold(y: np.ndarray, lsb: float = 0.0, *, released_high: bool = True) -> tuple[float, float]:
    """Threshold and total hysteresis for a two-level signal, both in the unit of ``y``.

    The two levels are the medians of the histogram halves, so overshoot, slow edges and a
    duty cycle near 0 or 100 % (one short pulse in a long idle record) do not move them.
    Returns ``(nan, nan)`` if ``y`` holds no two-level signal, i.e. it is constant or just
    noise.  ``lsb`` is the ADC step if known: anything below four steps counts as noise.

    A third level midway between the two is that of a line nobody drives, as on an RS-485 bus
    without bias resistors.  It counts as high, or as low if ``released_high`` is not set.
    """
    y = np.asarray(y)
    lo, hi = _finite_range(y)
    if not hi - lo > max(3.5 * lsb, 0.0) or not math.isfinite(hi - lo):
        return math.nan, math.nan
    if hi - lo < 1e-6 * max(abs(lo), abs(hi)):
        return math.nan, math.nan  # rounding noise on a constant
    counts = _histogram(y, lo, hi)
    step = (hi - lo) / (_BINS - 1)
    levels = _released(y, lo, step, counts, (0, _BINS - 1), released_high)
    split = _Split(counts, 0, _BINS - 1)
    # A few extreme spikes can push both real levels into one half.  Then that half is itself
    # clearly bimodal, and the outer class is tiny.
    for _ in range(2):
        major, n_minor = (
            (split.lower, split.n_high) if split.n_low > split.n_high else (split.upper, split.n_low)
        )
        occupied = np.flatnonzero(counts[major[0] : major[1] + 1]) + major[0]
        if occupied.size < 2:
            break
        inner = _Split(counts, int(occupied[0]), int(occupied[-1]))
        if not (
            inner.valid
            and inner.contrast > 5.0
            and inner.high - inner.low > 0.2 * _BINS
            and min(inner.n_low, inner.n_high) > 4 * n_minor
        ):
            break
        split = inner
        levels = levels or _released(y, lo, step, counts, (inner.lower[0], inner.upper[1]), released_high)
    if not split.valid:
        return math.nan, math.nan
    # Gaussian noise split in the middle has a contrast of 2.66, a sine wave 4.1.
    doubtful = levels is None and split.contrast < 4.5
    if doubtful and split.contrast < 3.1:
        return math.nan, math.nan
    if levels is None:
        levels = _Levels(split.low, split.high, split.sigma)
    amplitude = (levels.high - levels.low) * step
    if amplitude <= max(3.5 * lsb, 0.0):
        return math.nan, math.nan
    threshold = lo + 0.5 * (levels.low + levels.high) * step
    # Without the ADC step the noise of an idle input, which is only a few codes, looks like clean levels.
    if (doubtful or not lsb > 0) and _is_white(y, threshold):
        return math.nan, math.nan
    hysteresis = min(max(0.25 * amplitude, 4.0 * levels.sigma * step), 0.5 * amplitude)
    return threshold, hysteresis


def levels_missing(y: np.ndarray, lsb: float = 0.0) -> bool:
    """Does ``y`` carry a signal, clearly more than noise, in which no two logic levels can be found?"""
    y = np.asarray(y)
    stride = y.size // _CHUNK
    if stride > 1 and math.isfinite(auto_threshold(y[::stride], lsb)[0]):
        return False  # the usual case, seen at a glance
    lo, hi = _finite_range(y)
    if not hi - lo > max(8 * lsb, 1e-6 * max(abs(lo), abs(hi))) or not math.isfinite(hi - lo):
        return False
    return math.isnan(auto_threshold(y, lsb)[0]) and not _is_white(y, 0.5 * (lo + hi))


def _hysteresis_for(y: np.ndarray, threshold: float, lsb: float) -> float:
    """Hysteresis around a user threshold: a quarter of the swing, but never so much that a
    threshold close to one of the levels becomes unreachable."""
    lo, hi = _finite_range(y)
    if not lo < threshold < hi:
        return 0.0
    counts = _histogram(y, lo, hi)
    step = (hi - lo) / (_BINS - 1)
    cut = min(max(round((threshold - lo) / step), 1), _BINS - 1)
    if not counts[:cut].any() or not counts[cut:].any():
        return 0.0
    low = lo + _weighted_median(counts[:cut]) * step
    high = lo + (cut + _weighted_median(counts[cut:])) * step
    swing = high - low
    margin = min(threshold - low, high - threshold)
    return max(0.0, min(max(0.25 * swing, 2 * lsb), margin))


# --------------------------------------------------------------------------------------
# Conversion
# --------------------------------------------------------------------------------------


def _run_starts(mask: np.ndarray) -> np.ndarray:
    starts = np.flatnonzero(mask[1:] & ~mask[:-1]) + 1
    return np.concatenate(([0], starts)) if mask[0] else starts


def _schmitt(y: np.ndarray, threshold: float, hysteresis: float) -> tuple[bool, np.ndarray]:
    """Initial level and edge positions in samples (fractional)."""
    upper, lower = threshold + hysteresis / 2, threshold - hysteresis / 2
    up, down = _run_starts(y >= upper), _run_starts(y < lower)
    index = np.concatenate((up, down))
    if index.size == 0:
        return False, np.empty(0)
    level = np.zeros(index.size, dtype=bool)
    level[: up.size] = True
    order = np.argsort(index, kind="stable")
    index, level = index[order], level[order]
    changed = level[1:] != level[:-1]
    flips = index[1:][changed]
    initial = bool(level[0])
    if flips.size == 0:
        return initial, np.empty(0)
    centre = y >= threshold
    crossings = np.flatnonzero(centre[1:] != centre[:-1]) + 1
    if crossings.size == 0:
        return initial, flips - 0.5
    j = crossings[np.maximum(np.searchsorted(crossings, flips, side="right") - 1, 0)]
    before, after = y[j - 1].astype(float), y[j].astype(float)
    step = after - before
    usable = np.isfinite(step) & (step != 0)
    fraction = np.full(j.size, 0.5)
    fraction[usable] = np.clip((threshold - before[usable]) / step[usable], 0.0, 1.0)
    return initial, np.maximum.accumulate(j - 1 + fraction)


def to_logic(
    trace: Trace,
    threshold: float | None = None,
    hysteresis: float | None = None,
    *,
    released_high: bool = True,
) -> LogicSignal:
    """Digitise ``trace``.  ``threshold`` and ``hysteresis`` (total width) are in trace units.

    ``None`` means automatic, with ``released_high`` as in :func:`auto_threshold`.  A record
    without a two-level signal gives a :class:`LogicSignal` without edges whose level tells
    whether the line idles above 0.8.
    """
    y = np.asarray(trace.y)
    n = len(y)
    t_stop = trace.t0 + max(n - 1, 0) * trace.dt
    if n == 0:
        return LogicSignal(False, np.empty(0), trace.t0, t_stop, trace.dt)
    if not np.issubdtype(y.dtype, np.floating):
        y = y.astype(np.float32)
    if threshold is None or not math.isfinite(threshold):
        threshold, automatic = auto_threshold(y, trace.lsb, released_high=released_high)
        if not math.isfinite(threshold):
            part = y[:_CHUNK]
            part = part[np.isfinite(part)]
            idle = bool(part.size and np.median(part) > _IDLE_THRESHOLD)
            return LogicSignal(idle, np.empty(0), trace.t0, t_stop, trace.dt)
        if hysteresis is None:
            hysteresis = automatic
    if hysteresis is None or not math.isfinite(hysteresis) or hysteresis < 0:
        hysteresis = _hysteresis_for(y, threshold, trace.lsb)
    initial, positions = _schmitt(y, float(threshold), float(hysteresis))
    return LogicSignal(initial, trace.t0 + positions * trace.dt, trace.t0, t_stop, trace.dt)


# --------------------------------------------------------------------------------------
# Operations on logic signals
# --------------------------------------------------------------------------------------


def invert(signal: LogicSignal) -> LogicSignal:
    return LogicSignal(not signal.initial, signal.edges, signal.t_start, signal.t_stop, signal.dt)


def crop(signal: LogicSignal, start: float, stop: float) -> LogicSignal:
    """The part of ``signal`` between two times; edges exactly at ``start`` are kept."""
    i0, i1 = np.searchsorted(signal.edges, (start, stop)).tolist()
    level = signal.initial == (i0 % 2 == 0)
    t_start = max(start, signal.t_start)
    t_stop = max(t_start, min(stop, signal.t_stop))
    return LogicSignal(level, signal.edges[i0:i1], t_start, t_stop, signal.dt)


def deglitch(signal: LogicSignal, min_width: float) -> LogicSignal:
    """Remove pulses shorter than ``min_width`` seconds.

    A burst of short pulses either vanishes or, if the level differs before and after it,
    collapses to its first edge.
    """
    edges = signal.edges
    if edges.size < 2 or not min_width > 0:
        return signal
    short = np.diff(edges) < min_width
    if not short.any():
        return signal
    # Group edges that are joined by short gaps; an odd group keeps one edge.
    group_start = np.flatnonzero(np.concatenate(([True], ~short)))
    size = np.diff(np.append(group_start, edges.size))
    return LogicSignal(
        signal.initial, edges[group_start[size % 2 == 1]], signal.t_start, signal.t_stop, signal.dt
    )


def pulses(signal: LogicSignal, level: bool) -> tuple[np.ndarray, np.ndarray]:
    """Start and end times of all pulses at ``level`` that begin with an edge.

    The end of a pulse that is still running at the end of the record is ``inf``.
    """
    edges = signal.edges
    first = 0 if signal.initial != level else 1
    start = edges[first::2]
    end = edges[first + 1 :: 2]
    if end.size < start.size:
        end = np.append(end, np.inf)
    return start, end


def word_starts(first: np.ndarray, count: np.ndarray, size: int) -> np.ndarray:
    """Index of the first bit of every word if group ``g`` has ``count[g]`` words of ``size``
    bits that begin at bit ``first[g]``."""
    before = np.cumsum(count) - count
    base = np.repeat(np.asarray(first) - size * before, count)
    return base + size * np.arange(base.size)


# --------------------------------------------------------------------------------------
# Bit rate
# --------------------------------------------------------------------------------------


def _clusters(widths: np.ndarray, dt: float) -> Iterable[float]:
    """Means of the shortest width clusters that are more than stray glitches.

    Steep edges are known to one sample ``dt`` only, so pulses of one length differ by that much.
    """
    ordered = np.sort(widths)
    index = np.arange(ordered.size)
    widest = np.maximum(1.35 * ordered, np.minimum(ordered + 1.1 * dt, 1.6 * ordered))
    stop = np.searchsorted(ordered, widest, side="right")
    supported = np.flatnonzero(stop - index >= max(1, math.ceil(0.02 * ordered.size)))
    i = 0
    for _ in range(8):
        k = int(np.searchsorted(supported, i))
        if k == supported.size:
            return
        first = supported[k]
        i = int(stop[first])
        yield float(np.mean(ordered[first:i]))


def _fit(widths: np.ndarray, unit: float, dt: float) -> tuple[float, float]:
    """Refine ``unit`` so that widths are integer multiples of it, give or take one sample ``dt``;
    returns (unit, share that fits)."""
    share = 0.0
    for limit in (3.5, 9.5, 9.5):
        n = np.rint(widths / unit)
        tolerance = min(max(0.25, 1.05 * dt / unit), 0.45)
        fits = (n >= 1) & (n < limit) & (np.abs(widths / unit - n) < tolerance)
        if not fits.any():
            return unit, 0.0
        relevant = (widths > 0.5 * unit) & (widths < limit * unit)
        glitches = np.count_nonzero(widths <= 0.5 * unit)
        share = np.count_nonzero(fits) / (np.count_nonzero(relevant) + glitches)
        unit = float((widths[fits] * n[fits]).sum() / (n[fits] ** 2).sum())
    return unit, share


def unit_interval(signal: LogicSignal) -> float:
    """Length of one bit in seconds from pulse-width statistics, NaN if not measurable.

    Assumes a level-coded line whose pulses are multiples of one bit, and that at least one
    pulse is one bit long.  A constant difference between high and low pulses, caused by an
    off-centre threshold or slow edges, is measured and removed.
    """
    edges = signal.edges[:65536]
    if edges.size < 2:
        return math.nan
    widths = np.diff(edges)
    usable = widths > max(1.2 * signal.dt, 0.0)
    if not usable.any():
        return math.nan
    best, best_share = math.nan, -1.0
    skew = 0.0
    is_high = (np.arange(widths.size) % 2 == 0) != signal.initial
    high, low = widths[usable & is_high], widths[usable & ~is_high]
    shortest = [next(iter(_clusters(w, signal.dt)), math.nan) if w.size else math.nan for w in (high, low)]
    if all(map(math.isfinite, shortest)) and max(shortest) < 2.4 * min(shortest):
        skew = (shortest[0] - shortest[1]) / 2
    for correction in (0.0, skew) if skew else (0.0,):
        corrected = widths - np.where(is_high, correction, -correction)
        sample = corrected[usable & (corrected > 0)]
        for candidate in _clusters(sample, signal.dt):
            unit, share = _fit(sample, candidate, signal.dt)
            if share > best_share + 0.02:
                best, best_share = unit, share
            if share >= 0.85:
                break
        if best_share >= 0.85:
            break
    if not math.isfinite(best):
        return math.nan
    # Two consecutive pulses span like edges, which removes any remaining skew.
    n = np.rint(widths / best)
    good = usable & (n >= 1) & (n < 9.5) & (np.abs(widths / best - n) < 0.45)
    pairs = good[1:] & good[:-1]
    if np.count_nonzero(pairs) >= 3:
        count = (n[1:] + n[:-1])[pairs]
        span = (edges[2:] - edges[:-2])[pairs]
        fits = np.abs(span / best - count) < 0.3
        if np.count_nonzero(fits) >= 3:
            best = float((span[fits] * count[fits]).sum() / (count[fits] ** 2).sum())
    return best


def snap_rate(rate: float, standard: Iterable[float] = STANDARD_BAUD_RATES, tolerance: float = 0.02) -> float:
    """The nearest ``standard`` rate if it is within ``tolerance``, else ``rate`` unchanged."""
    if not (math.isfinite(rate) and rate > 0):
        return math.nan
    nearest = min(standard, key=lambda s: abs(math.log(s / rate)))
    return float(nearest) if abs(nearest / rate - 1) <= tolerance else rate


def estimate_baud(signal: LogicSignal) -> float:
    """Bit rate in baud from pulse widths, snapped to a standard rate within 2 %; NaN if unknown."""
    unit = unit_interval(signal)
    return snap_rate(1 / unit) if unit > 0 else math.nan


# --------------------------------------------------------------------------------------
# Options and text
# --------------------------------------------------------------------------------------


def clean_options(options: Iterable[Option], values: Mapping[str, Any]) -> dict[str, Any]:
    """Coerce ``values`` to what the option metadata allows.

    Options come from session files and scripts, so anything may arrive here: wrong types and
    unknown choices become the default, numbers are clamped to their limits.
    """
    result: dict[str, Any] = {}
    for option in options:
        value, default = values.get(option.key, option.default), option.default
        try:
            if isinstance(default, bool):
                value = value if isinstance(value, (bool, np.bool_)) else default
            elif isinstance(default, (int, float)):
                number = float(value)
                if not math.isfinite(number):
                    number = float(default)
                if option.minimum is not None:
                    number = max(number, option.minimum)
                if option.maximum is not None:
                    number = min(number, option.maximum)
                value = type(default)(number)
            else:
                value = str(value)
        except (TypeError, ValueError, OverflowError):
            value = default
        if option.choices:
            value = next((c for c in option.choices if c == value), default)
        result[option.key] = value
    return result


def show_bits(mode: str, count: int) -> bool:
    """Evaluate the shared ``bits`` option for a record with ``count`` bits."""
    return mode == "on" or (mode != "off" and count <= BIT_LIMIT)


def format_value(value: int, bits: int, fmt: str) -> tuple[str, str]:
    """Long and short text of a data word, e.g. ``("0x41", "41")``."""
    if fmt == "ascii":
        if value < 32:
            return _CONTROL_NAMES[value], _CONTROL_NAMES[value]
        if value < 127:
            return ("SP", "SP") if value == 32 else (chr(value), chr(value))
        fmt = "hex"
    if fmt == "dec":
        return str(value), str(value)
    if fmt == "bin":
        text = f"{value:0{bits}b}"
        return f"0b{text}", text
    text = f"{value:0{(bits + 3) // 4}X}"
    return f"0x{text}", text


def format_sequence(values: Iterable[int], bits: int, fmt: str, limit: int = 64) -> str:
    """Readable text for a run of words; ``ascii`` joins characters, the others use spaces."""
    items = list(values)
    shown = items[:limit]
    if fmt == "ascii":
        text = "".join(chr(v) if 32 <= v < 127 else f"<{format_value(v, bits, fmt)[1]}>" for v in shown)
    else:
        text = " ".join(format_value(v, bits, fmt)[1] for v in shown)
    return text + (" \N{HORIZONTAL ELLIPSIS}" if len(items) > limit else "")


def sort_annotations(annotations: list[Annotation]) -> list[Annotation]:
    """Sort by time and shorten annotations that run into the next one of their row."""
    annotations.sort(key=operator.attrgetter("t_start"))
    previous: dict[str, Annotation] = {}
    for annotation in annotations:
        last = previous.get(annotation.row)
        if last is not None and last.t_stop > annotation.t_start:
            last.t_stop = annotation.t_start
        previous[annotation.row] = annotation
    return annotations
