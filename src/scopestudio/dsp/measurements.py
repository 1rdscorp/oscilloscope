# SPDX-License-Identifier: GPL-3.0-or-later
"""Automatic waveform measurements after IEEE Std 181.

Definitions
-----------
* **Base and top** are the most frequent values of the lower and upper half of the waveform
  histogram.  A half without a clear state (sine, triangle, noise) uses the extreme value
  instead, which is what bench oscilloscopes do too.
* **Edges** are crossings of the middle level, by default 50 % between base and top, that go
  on to cross a hysteresis band of 30 % of the amplitude.  Their position is interpolated
  between samples; on slow edges a parabola is fitted through the samples of the band, which
  removes most of the 8-bit quantisation and noise.  Above 0.3 of the sample rate, where the
  samples can miss the peak of a cycle, the signal is interpolated.
* **Cycle** measurements use whole cycles only, from the first to the last like edge.
* **Period and frequency** come from a line fitted through all edges of a steady signal.  For
  bursts they are those inside the bursts (``pulse_rate`` counts events per second), for data
  signals the mean.  If noise buries the edges, or if the signal is so close to half the
  sample rate (from about 0.485) that single cycles cannot be told apart, the strongest
  spectral line is used.  In the latter case all other values based on edges are ``nan``.
* A value that cannot be measured (constant signal, less than one cycle, crossings that are
  only noise, swing below 3 ADC codes for everything based on edges) is ``nan``.  Counts of a
  constant signal are 0.

Missing (non-finite) samples are bridged by straight lines, or cut off at the ends.

Cost: everything is computed at most once per trace and only on demand.  Extremes, sums and
crossings always use every sample.  Base and top use at most 262144 samples spread evenly
without a period of their own, so that they cannot alias with the signal.  Transition times,
preshoot, settling and bit rate average over at most 65536 edges; THD uses 65536 points.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from scopestudio.core.types import MeasurementRequest, Trace
from scopestudio.core.units import format_si
from scopestudio.dsp import phase as _phase
from scopestudio.dsp.interpolation import as_float, fill_nonfinite, half_way, is_constant
from scopestudio.dsp.statistics import grid_step

log = logging.getLogger(__name__)

DEFAULT_THRESHOLDS = (0.1, 0.5, 0.9)
#: Total hysteresis of the edge detection as a fraction of the amplitude.
HYSTERESIS = 0.3
#: Tolerance of the settling time as a fraction of the amplitude.
SETTLING_BAND = 0.05
#: Edges are not used if more than this share of the half cycles could not be found.
MAX_HIDDEN = 0.001
#: Reference resistance of ``dbm`` and ``power`` in ohms.
REFERENCE_OHMS = 50.0

_NAN = math.nan
_LEVEL_SAMPLES = 1 << 18
_BLOCK = 1 << 14
_MAX_FIT_SAMPLES = 400_000
_LINE_SAMPLES = 1 << 16
_DETAILED_EDGES = 1 << 16
_GOLDEN = 0.6180339887498949
_WINDOW = 256
_FAST_CROSSINGS = 154  # in a window: a period of 3.3 samples; noise reaches 152 in one of 1000


# --------------------------------------------------------------------------------------
# Levels
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Levels:
    """State levels of a waveform; ``*_clear`` tells a real state from an extreme value."""

    base: float
    top: float
    base_clear: bool = False
    top_clear: bool = False

    @property
    def amplitude(self) -> float:
        return self.top - self.base

    def at(self, fraction: float) -> float:
        return self.base + fraction * (self.top - self.base)


def _extremes(y: np.ndarray) -> tuple[float, float]:
    return float(np.min(y)), float(np.max(y))


def _spread_sample(y: np.ndarray, count: int) -> np.ndarray:
    """At most ``count`` samples at golden-ratio positions: even coverage, no aliasing."""
    if y.size <= count:
        return y
    position = (np.arange(count) * _GOLDEN) % 1.0
    return y[(position * y.size).astype(np.int64)]


def _state(half: np.ndarray, reach: float, step: float) -> tuple[float, bool]:
    """Most frequent value among ``half`` and whether it is a clear state.

    ``half`` holds the sorted distances of one histogram half from the middle, ``reach`` the
    largest possible one, ``step`` the spacing of the ADC codes (0 = continuous data).  The
    shortest interval with half of the values is 29 % of the reach for a sine and 50 % for a
    triangle, but only a few noise widths for a flat state.
    """
    start, count = _shortest_half(half)
    length = float(half[start + count - 1] - half[start])
    robust_reach = float(half[min(half.size - 1, int(0.99 * half.size))])
    clear = length + step < 0.225 * robust_reach and half[start + count // 2] > 0.2 * reach
    core = half[start : start + count]
    start, count = _shortest_half(core)
    low, high = float(core[start]), float(core[start + count - 1])
    # Averaging the values around the mode resolves fractions of an ADC step.
    margin = max(high - low, 0.005 * reach, min(2.1 * step, max(1.1 * step, 0.05 * reach)))
    centre, width = (low + high) / 2, (high - low) / 2 + margin
    for _ in range(2):
        band = half[np.searchsorted(half, centre - width) : np.searchsorted(half, centre + width, "right")]
        centre = float(np.mean(band, dtype=np.float64)) if band.size else centre
    return centre, bool(clear)


def _shortest_half(ordered: np.ndarray) -> tuple[int, int]:
    """Start and size of the shortest interval that holds half of the ``ordered`` values."""
    count = (ordered.size + 1) // 2
    lengths = ordered[count - 1 :] - ordered[: ordered.size - count + 1]
    shortest = np.flatnonzero(lengths <= lengths.min())
    # Quantised data have many equally short ones, most of them in the fullest code.
    return int(shortest[shortest.size // 2]), count


def _find_levels(y: np.ndarray, low: float, high: float) -> Levels:
    span = high - low
    if is_constant(y, low, high):
        return Levels(low, low)
    ordered = np.sort(_spread_sample(y, _LEVEL_SAMPLES))
    middle = low + span / 2
    split = int(np.searchsorted(ordered, middle))
    lower, upper = middle - ordered[:split][::-1], ordered[split:] - middle
    if not np.any((ordered > low) & (ordered < high)):
        return Levels(low, high, True, True)  # a logic trace has two values and no noise
    step = grid_step(ordered, span / 300)
    base, top, base_clear, top_clear = low, high, False, False
    if lower.size:
        value, base_clear = _state(lower, span / 2, step)
        base = middle - value if base_clear else low
    if upper.size:
        value, top_clear = _state(upper, span / 2, step)
        top = middle + value if top_clear else high
    return Levels(max(base, low), min(top, high), base_clear, top_clear)


def levels(y: np.ndarray) -> tuple[float, float]:
    """``(base, top)`` of a waveform, ``(nan, nan)`` if it has no finite sample."""
    y = as_float(y)
    y, bad = fill_nonfinite(y)
    if y.size == 0 or (bad is not None and bad.all()):
        return _NAN, _NAN
    found = _find_levels(y, *_extremes(y))
    return found.base, found.top


# --------------------------------------------------------------------------------------
# Edges
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Edges:
    """Mid-level crossings in ascending order; rising and falling ones alternate."""

    t: np.ndarray  # seconds (float64)
    is_rising: np.ndarray  # bool, same length
    level: float = _NAN

    def __len__(self) -> int:
        return self.t.size

    @property
    def rising(self) -> np.ndarray:
        return self.t[self.is_rising]

    @property
    def falling(self) -> np.ndarray:
        return self.t[~self.is_rising]


@dataclass(frozen=True)
class _Crossings:
    """Edges in units of samples."""

    x: np.ndarray  # refined position
    cell: np.ndarray  # the crossing lies between samples cell and cell + 1
    rising: np.ndarray
    hidden: float = 0.0  # share of the half cycles that could not be found, see reveal_peaks


_NO_CROSSINGS = _Crossings(np.empty(0), np.empty(0, dtype=np.int64), np.empty(0, dtype=bool))


def mask_changes(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices ``i`` where ``mask[i + 1] != mask[i]``, and the new value there."""
    index = np.flatnonzero(mask[1:] != mask[:-1])
    return index, mask[index + 1]


def _interpolate(y: np.ndarray, cell: np.ndarray, level: float) -> np.ndarray:
    a = y[cell].astype(np.float64)
    return cell + (level - a) / (y[cell + 1] - a)


def _range_reduce(y: np.ndarray, start: np.ndarray, stop: np.ndarray, reduce: np.ufunc) -> np.ndarray:
    """``reduce`` over every ``y[start[i]:stop[i]]``; ranges ascend and do not overlap."""
    borders = np.empty(2 * start.size, dtype=np.int64)
    borders[0::2], borders[1::2] = start, stop
    # reduceat needs borders inside the array; a final border at the end is implied.
    if borders[-1] >= y.size:
        borders = borders[:-1]
    return reduce.reduceat(y, borders)[0::2]


def level_runs(
    y: np.ndarray, level: float, upper: float, lower: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split ``y`` into runs above and below ``level``; the core of all Schmitt triggers here.

    Returns ``(cell, above, reaches)``.  Run ``k + 1`` starts after sample ``cell[k]``;
    ``above[k]`` is its side and ``reaches[k]`` whether it goes beyond ``upper`` or ``lower``.
    A run is an edge if it reaches the far side of the band and the last such run was on the
    other side; its start is then the last crossing before the threshold was passed.
    """
    cell, _ = mask_changes(y > level)
    above = np.empty(cell.size + 1, dtype=bool)
    above[0::2] = y[0] > level
    above[1::2] = not above[0]
    outside = (y > upper) | (y < lower)
    if 8 * above.size < y.size:
        return cell, above, np.logical_or.reduceat(outside, np.append(0, cell + 1))
    # Runs of a few samples: nearly all are settled by looking at their first and last one.
    reaches = np.append(outside[0], outside[1:][cell]) | np.append(outside[cell], outside[-1])
    unsettled = np.flatnonzero(~reaches)
    start = np.where(unsettled > 0, cell[unsettled - 1] + 1, 0) if cell.size else np.zeros_like(unsettled)
    stop = np.append(cell + 1, y.size)[unsettled]
    longer = stop - start > 2
    if longer.any():
        reaches[unsettled[longer]] = _range_reduce(outside, start[longer], stop[longer], np.logical_or)
    return cell, above, reaches


# Above about 0.3 of the sample rate the highest sample of a half cycle can lie so low that it does
# not leave the hysteresis band.  One of the samples and the values half-way between them always
# reaches 0.7 of the peak, so these values decide where the samples do not.


def _crossing_counts(cells: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Crossings in every 256 samples of a record, and whether they mean a fast signal.

    ``cells`` are those of :func:`level_runs`, ``size`` is the length of the record.  A sine
    crosses the level twice per period, noise after every other sample.  Less than 32 samples
    cannot tell the speed.
    """
    if size < _WINDOW:
        fast = size >= 32 and _WINDOW * cells.size >= _FAST_CROSSINGS * size
        return np.array([cells.size]), np.array([fast])
    borders = np.arange(size // _WINDOW + 1) * _WINDOW
    counts = np.diff(np.searchsorted(cells, borders))
    return counts, counts >= _FAST_CROSSINGS


def is_fast(cells: np.ndarray, size: int) -> bool:
    """Whether more than 1 % of a record holds a signal above about 0.3 of the sample rate."""
    fast = _crossing_counts(cells, size)[1]
    return np.count_nonzero(fast) > 0.01 * fast.size


def reveal_peaks(
    y: np.ndarray,
    start: int,
    stop: int,
    runs: tuple[np.ndarray, np.ndarray, np.ndarray],
    upper: float,
    lower: float,
) -> float:
    """Complete ``reaches`` in the ``runs`` of a fast signal by values between the samples.

    ``runs`` is the result of :func:`level_runs` for ``y[start:stop]``; its last array is
    changed.  Returns the share of the half cycles that stay hidden even so.  Parts next to a
    slow or quiet part do not count for it, because noise crosses the level there.
    """
    cells, above, reaches = runs
    if stop - start < 2:
        return 0.0
    k = np.flatnonzero(~reaches)
    # A run of a fast signal has one or two samples and therefore at most three values around them.
    first, last = np.append(0, cells)[k], np.append(cells, stop - start - 2)[k]
    around = half_way(y, start + np.stack((first, (first + last) // 2, last)))
    reaches[k] = np.where(above[k], around.max(axis=0) > upper, around.min(axis=0) < lower)

    counts, fast = _crossing_counts(cells, stop - start)
    inside = fast.copy()
    inside[1:] &= fast[:-1]
    inside[:-1] &= fast[1:]
    # Three samples on one side of the level mean that noise turned the sign of a low peak.
    missed = cells[np.flatnonzero(~reaches[1:-1] | (np.diff(cells) > 2))] // _WINDOW
    total = int(counts[inside].sum())
    return np.count_nonzero(inside[np.minimum(missed, fast.size - 1)]) / total if total else 0.0


def _find_crossings(y: np.ndarray, level: float, half_band: float) -> _Crossings:
    """Edges through ``level`` with hysteresis thresholds ``level ± half_band``."""
    if y.size < 2 or not half_band >= 0:
        return _NO_CROSSINGS
    upper, lower = level + half_band, level - half_band
    cells, above, reaches = level_runs(y, level, upper, lower)
    fast = is_fast(cells, y.size)
    if fast:
        hidden = reveal_peaks(y, 0, y.size, (cells, above, reaches), upper, lower)
    candidates = np.flatnonzero(reaches)
    side = above[candidates]
    toggles = np.flatnonzero(side[1:] != side[:-1]) + 1
    if toggles.size == 0:
        return _NO_CROSSINGS
    cell, rising = cells[candidates[toggles] - 1], side[toggles]
    if fast:
        middle = half_way(y, cell).astype(np.float64)
        later = (middle > level) == (y[cell] > level)  # the crossing lies in the second half of the cell
        a, b = np.where(later, middle, y[cell]), np.where(later, y[cell + 1], middle)
        return _Crossings(cell + 0.5 * (later + (level - a) / (b - a)), cell, rising, hidden)
    x = _interpolate(y, cell, level)
    if y.size > 8 * cell.size:  # otherwise the edges are too fast to have samples in the band
        departed, arrived = _band_transit(y, cell, upper, lower)
        for chosen in (rising, ~rising):
            leave, arrive = departed[chosen], arrived[chosen]
            x[chosen] = _refine(y, x[chosen], (leave + arrive) / 2, level, arrive - leave)
    return _Crossings(x, cell, rising)


def fast_edges(y: np.ndarray, level: float, half_band: float) -> tuple[np.ndarray, np.ndarray]:
    """Positions in samples and directions (True = rising) of the edges of a fast signal.

    Without any if too many of them could not be found.
    """
    found = _find_crossings(y, level, half_band)
    if found.hidden > MAX_HIDDEN:
        found = _NO_CROSSINGS
    return found.x, found.rising


def _band_transit(
    y: np.ndarray, cell: np.ndarray, upper: float, lower: float
) -> tuple[np.ndarray, np.ndarray]:
    """For each edge the last sample before it and the first one after it outside the band."""
    outside = (y > upper) | (y < lower)
    index, entering = mask_changes(outside)
    left, entered = index[~entering], index[entering] + 1
    # Padding serves only the entries that the two "where" replace.
    earlier = np.append(0, left)[np.searchsorted(left, cell, "right")]
    later = np.append(entered, 0)[np.searchsorted(entered, cell + 1, "left")]
    return np.where(outside[cell], cell, earlier), np.where(outside[cell + 1], cell + 1, later)


def _refine(
    y: np.ndarray, x: np.ndarray, middle: np.ndarray, level: float, transit: np.ndarray
) -> np.ndarray:
    """Improve crossings ``x`` by a least-squares parabola through the samples around ``middle``.

    ``transit`` is the number of samples each edge takes through a band around ``level``; the
    median of it is the length of the fit.  Edges that are much faster or slower than that (a
    burst that starts from the middle level), and those at the ends of the record, stay as
    they are.
    """
    if x.size == 0:
        return x
    typical = float(np.median(transit))
    w = min(int(typical) // 2, (_MAX_FIT_SAMPLES // x.size - 1) // 2)
    if w < 2:
        return x
    centre = np.rint(middle).astype(np.int64)
    alike = (transit >= 0.5 * typical) & (transit <= 2.5 * typical)
    chosen = np.flatnonzero(alike & (centre >= w) & (centre < y.size - w))
    centre = centre[chosen]
    j = np.arange(-w, w + 1, dtype=np.float64)
    values = y[centre[:, None] + np.arange(-w, w + 1)].astype(np.float64) - level
    s0, s2, s4 = j.size, float(np.sum(j**2)), float(np.sum(j**4))
    sum0, sum1, sum2 = values.sum(axis=1), values @ j, values @ j**2
    slope = sum1 / s2
    curve = (s0 * sum2 - s2 * sum0) / (s0 * s4 - s2 * s2)
    offset = (sum0 - curve * s2) / s0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        root = -offset / slope
        for _ in range(3):
            root -= (offset + root * (slope + root * curve)) / (slope + 2 * curve * root)
        good = np.abs(root) <= w
    refined = x.copy()
    refined[chosen[good]] = centre[good] + root[good]
    return refined


def edges(
    y: np.ndarray,
    dt: float,
    t0: float = 0.0,
    *,
    level: float | None = None,
    hysteresis: float | None = None,
) -> Edges:
    """All edges of ``y`` with interpolated times ``t0 + position * dt``.

    ``level`` defaults to the middle between base and top.  ``hysteresis`` is the total width
    of the band around it in units of ``y``; the default is 30 % of the amplitude.  Unlike the
    measurements, this primitive also reports the edges of pure noise.
    """
    y, bad = fill_nonfinite(as_float(y))
    nothing = Edges(np.empty(0), np.empty(0, dtype=bool), _NAN if level is None else float(level))
    if y.size == 0 or (bad is not None and bad.all()):
        return nothing
    if level is None or hysteresis is None:
        found = _find_levels(y, *_extremes(y))
        if not found.amplitude > 0:
            return nothing
        level = found.at(0.5) if level is None else float(level)
        hysteresis = HYSTERESIS * found.amplitude if hysteresis is None else float(hysteresis)
    crossings = _find_crossings(y, level, abs(hysteresis) / 2)
    return Edges(t0 + crossings.x * dt, crossings.rising, level)


# --------------------------------------------------------------------------------------
# Analysis of one trace
# --------------------------------------------------------------------------------------


def _moments(y: np.ndarray, scale: float) -> tuple[float, float]:
    """Mean and sum of squared deviations.  ``scale`` is the largest magnitude in ``y``.

    float32 blocks are summed in float64, which is fast and exact to about 1e-7.
    """
    if not 1e-15 < scale < 1e15:
        y = y.astype(np.float64)
    mean = float(np.add.reduce(y, dtype=np.float64)) / y.size
    centre = y.dtype.type(mean)
    total = 0.0
    for start in range(0, y.size, _BLOCK):
        block = y[start : start + _BLOCK] - centre
        total += float(np.einsum("i,i->", block, block))
    return mean, max(0.0, total - y.size * (mean - float(centre)) ** 2)


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else _NAN


def _ratio(a: float, b: float) -> float:
    return a / b if b != 0 and math.isfinite(b) else _NAN


def _db(ratio: float) -> float:
    return 20.0 * math.log10(ratio) if ratio > 0 and math.isfinite(ratio) else _NAN


def _clean_thresholds(thresholds: Sequence[float]) -> tuple[float, float, float]:
    """Sorted fractions strictly between 0 and 1; the default if the values make no sense."""
    try:
        low, middle, high = sorted(float(v) for v in thresholds)
    except (TypeError, ValueError):
        return DEFAULT_THRESHOLDS
    if not (0.0 < low < middle < high < 1.0):
        return DEFAULT_THRESHOLDS
    return low, middle, high


class TraceAnalysis:
    """Lazily computed intermediate results that the measurements of one trace share.

    Positions called ``x`` are in samples of the (trimmed) record.
    """

    def __init__(self, trace: Trace, thresholds: Sequence[float] = DEFAULT_THRESHOLDS) -> None:
        self.trace = trace
        self.thresholds = _clean_thresholds(thresholds)
        y = as_float(trace.y)
        y, bad = fill_nonfinite(y)
        first = 0
        if bad is not None:
            good = np.flatnonzero(~bad)
            first, last = (int(good[0]), int(good[-1]) + 1) if good.size else (0, 0)
            y = y[first:last]
        self.y = y
        self.dt = float(trace.dt) if trace.dt and math.isfinite(trace.dt) and trace.dt > 0 else _NAN
        self.t0 = trace.t0 + first * self.dt
        #: Size of one quantisation step after averaging or oversampling, 0 if unknown.
        self.lsb = abs(trace.lsb) / 2.0 ** max(0.0, trace.enob_gain) if math.isfinite(trace.lsb) else 0.0

    # -- levels ------------------------------------------------------------------------

    @cached_property
    def _sample_extremes(self) -> tuple[float, float]:
        return _extremes(self.y) if self.y.size else (_NAN, _NAN)

    @cached_property
    def lowest(self) -> tuple[float, float]:
        """Value and time of the minimum, including peaks caught by peak-detect and envelope modes."""
        value, time = self._peak(self.trace.y_min, -1)
        return -value, time

    @cached_property
    def highest(self) -> tuple[float, float]:
        return self._peak(self.trace.y_max, 1)

    def _peak(self, envelope: np.ndarray | None, sign: int) -> tuple[float, float]:
        """Largest value of ``sign * y`` and the time of its first occurrence."""
        find = np.argmax if sign > 0 else np.argmin
        if not self.y.size:
            return _NAN, _NAN
        i = int(find(self.y))
        value, time = sign * float(self.y[i]), self.t0 + i * self.dt
        if envelope is not None and np.size(envelope):
            peaks, bad = fill_nonfinite(as_float(envelope))
            i = int(find(peaks))
            if (bad is None or not bad.all()) and sign * float(peaks[i]) > value:
                value, time = sign * float(peaks[i]), self.trace.t0 + i * self.dt
        return value, time

    @property
    def vmin(self) -> float:
        return self.lowest[0]

    @property
    def vmax(self) -> float:
        return self.highest[0]

    @cached_property
    def levels(self) -> Levels:
        return _find_levels(self.y, *self._sample_extremes) if self.y.size else Levels(_NAN, _NAN)

    @property
    def amplitude(self) -> float:
        return self.levels.amplitude

    @cached_property
    def moments(self) -> tuple[float, float]:
        """Mean and mean square deviation of the whole record."""
        if not self.y.size:
            return _NAN, _NAN
        low, high = self._sample_extremes
        mean, squares = _moments(self.y, max(abs(low), abs(high)))
        return mean, squares / self.y.size

    # -- edges -------------------------------------------------------------------------

    @cached_property
    def _raw_crossings(self) -> _Crossings:
        if not self.amplitude > 0:
            return _NO_CROSSINGS
        # One ADC step on either side keeps a code that toggles from looking like a signal.
        half_band = max(HYSTERESIS * self.amplitude / 2, self.lsb)
        return _find_crossings(self.y, self.levels.at(self.thresholds[1]), half_band)

    @property
    def crossings(self) -> _Crossings:
        return _NO_CROSSINGS if self._noise or self.unresolved else self._raw_crossings

    @property
    def unresolved(self) -> bool:
        """True for a signal so close to half the sample rate that its cycles cannot be counted."""
        return self._raw_crossings.hidden > MAX_HIDDEN and not self._noise

    @cached_property
    def _noise(self) -> bool:
        """True for a signal without clear states whose crossings follow no rhythm."""
        if self.levels.base_clear or self.levels.top_clear:
            return False
        x = self._raw_crossings.x
        if x.size == 0:
            return False
        typical = float(np.median(x[2:] - x[:-2])) if x.size > 2 else self.y.size
        if typical >= 8 and self._roughness > 1.0:
            return True
        periods = np.diff(x[self._raw_crossings.rising])
        if periods.size < 4:
            return False
        if np.median(np.abs(np.diff(periods))) <= 0.25 * np.median(periods):
            return False
        # A signal near half the sample rate looks irregular too, but has one line at the edge rate.
        return not abs(self._line * float(np.mean(periods)) - 1.0) < 0.05

    @cached_property
    def _roughness(self) -> float:
        """Mean square change from one sample to the next over the variance.

        2 for white noise and 0.6 for a sine with 8 samples per period.
        """
        total = 0.0
        for start in range(0, self.y.size - 1, _BLOCK):
            change = np.diff(self.y[start : start + _BLOCK + 1])
            total += float(np.einsum("i,i->", change, change))
        return _ratio(total / max(1, self.y.size - 1), self.moments[1])

    @cached_property
    def _line(self) -> float:
        """Strongest spectral line in cycles per sample, from the beginning of the record."""
        return _phase.estimate_frequency(self.y[:_LINE_SAMPLES], 1.0)

    @property
    def rising(self) -> np.ndarray:
        return self._every_other(True)

    @property
    def falling(self) -> np.ndarray:
        return self._every_other(False)

    def _every_other(self, rising: bool) -> np.ndarray:
        """Edges of one direction; they alternate, so no mask is needed."""
        found = self.crossings
        return found.x[int(found.rising.size > 0 and bool(found.rising[0]) != rising) :: 2]

    @cached_property
    def edge_times(self) -> Edges:
        level = self.levels.at(self.thresholds[1])
        return Edges(self.t0 + self.crossings.x * self.dt, self.crossings.rising, level)

    @cached_property
    def periods(self) -> np.ndarray:
        """Every rising-to-rising and falling-to-falling interval in seconds."""
        return np.concatenate((np.diff(self.rising), np.diff(self.falling))) * self.dt

    @cached_property
    def cycles(self) -> np.ndarray:
        """Like edges that delimit the whole cycles: rising ones unless there are more falling ones."""
        return self.rising if self.rising.size >= self.falling.size else self.falling

    @cached_property
    def _rhythm(self) -> tuple[float, bool]:
        """Period in seconds and whether the edges follow it steadily over the whole record."""
        if self.unresolved:
            return _ratio(self.dt, self._line), True
        found = [_mean_period(x) for x in (self.rising, self.falling) if x.size > 1]
        if not found:
            # Edges lost in noise: a spectral line can still tell the period.
            return _ratio(self.dt, self._line) if self._noise else _NAN, False
        weight = sum(n * (n * n - 1) for _, n, _ in found)
        period = sum(p * n * (n * n - 1) for p, n, _ in found) / weight
        return period * self.dt, all(steady for _, _, steady in found)

    @property
    def period(self) -> float:
        return self._rhythm[0]

    @property
    def frequency(self) -> float:
        return _ratio(1.0, self.period)

    def widths(self, positive: bool) -> np.ndarray:
        """Widths in seconds of all complete pulses of one polarity."""
        x, rising = self.crossings.x, self.crossings.rising
        return np.diff(x)[rising[:-1] == positive] * self.dt

    @cached_property
    def duty(self) -> float:
        """High time over total time of the whole cycles."""
        c = self.cycles
        if c.size < 2:
            return _NAN
        x, rising = self.crossings.x, self.crossings.rising
        inside = (x >= c[0]) & (x <= c[-1])
        intervals = np.diff(x[inside])
        return float(np.sum(intervals[rising[inside][:-1]]) / (c[-1] - c[0]))

    # -- integrals ---------------------------------------------------------------------

    @cached_property
    def cycle_moments(self) -> tuple[float, float]:
        """Mean and mean square deviation over whole cycles (trapezoidal rule)."""
        c = self.cycles
        if c.size < 2:
            return _NAN, _NAN
        start, stop = float(c[0]), float(c[-1])
        low, high = self._sample_extremes
        first, last = math.ceil(start), math.floor(stop)
        inner = self.y[first : last + 1]
        if inner.size == 0:
            return _NAN, _NAN
        mean, squares = _moments(inner, max(abs(low), abs(high)))
        ends = np.interp((start, stop), (first - 1, first, last, last + 1),
                         self.y[[max(first - 1, 0), first, last, min(last + 1, self.y.size - 1)]]) - mean  # fmt: skip
        inside = np.array((inner[0], inner[-1]), dtype=np.float64) - mean
        share = np.array((first - start, stop - last))
        length = stop - start
        linear = float(np.sum((ends + inside) * share - inside)) / 2
        square = squares + float(np.sum((ends**2 + inside**2) * share - inside**2)) / 2
        shift = linear / length
        return mean + shift, max(0.0, square / length - shift * shift)

    # -- transitions -------------------------------------------------------------------

    @cached_property
    def _detail(self) -> tuple[np.ndarray, _Crossings]:
        """The record up to edge 65536; plenty for averages over the shape of single edges."""
        found = self.crossings
        if found.cell.size <= _DETAILED_EDGES:
            return self.y, found
        part = slice(0, _DETAILED_EDGES)
        stop = int(found.cell[_DETAILED_EDGES]) + 1
        return self.y[:stop], _Crossings(found.x[part], found.cell[part], found.rising[part])

    @cached_property
    def _transition_cache(self) -> dict[tuple[float, float], tuple[np.ndarray, np.ndarray]]:
        return {}

    def transitions(self, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
        """Durations in seconds of all complete rising and falling edges between two levels.

        ``low`` and ``high`` are fractions of the amplitude below and above the middle
        threshold.  An edge counts only if it reaches both levels before the next edge, and in
        less than 5 times the typical time.
        """
        key = (low, high)
        if key not in self._transition_cache:
            self._transition_cache[key] = self._find_transitions(low, high)
        return self._transition_cache[key]

    def _find_transitions(self, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
        y, found = self._detail
        cell, rising = found.cell, found.rising
        if cell.size == 0:
            return np.empty(0), np.empty(0)
        level_low, level_high = self.levels.at(low), self.levels.at(high)
        index_low, up_low = mask_changes(y > level_low)
        index_high, up_high = mask_changes(y > level_high)
        # Neighbouring edges bound the search; -1 and size mean "beginning" and "end".
        previous = np.append(-1, cell[:-1])
        following = np.append(cell[1:], y.size)
        result = []
        for upward in (True, False):
            chosen = rising == upward
            before, before_level = (
                (index_low[up_low], level_low) if upward else (index_high[~up_high], level_high)
            )
            after, after_level = (
                (index_high[up_high], level_high) if upward else (index_low[~up_low], level_low)
            )
            i = np.searchsorted(before, cell[chosen], "right") - 1
            j = np.searchsorted(after, cell[chosen], "left")
            valid = (i >= 0) & (j < after.size)
            start, stop = before[i[valid]], after[j[valid]]
            complete = (start > previous[chosen][valid]) & (stop < following[chosen][valid])
            start, stop = start[complete], stop[complete]
            # An edge that rests half way (a burst that starts from its middle) is not a fast edge.
            swift = stop - start <= 5 * np.median(stop - start) if start.size else complete[complete]
            start, stop = start[swift], stop[swift]
            duration = stop - start
            band = duration * 0.1 / (high - low)  # samples between level - 5 % and level + 5 %
            x0, x1 = _interpolate(y, start, before_level), _interpolate(y, stop, after_level)
            x0 = _refine(y, x0, x0, before_level, band)
            x1 = _refine(y, x1, x1, after_level, band)
            result.append((x1 - x0) * self.dt)
        return result[0], result[1]

    # -- state regions -----------------------------------------------------------------

    def preshoot(self, before_rising: bool) -> float:
        """Mean excursion beyond the state in the half pulse before each edge, in % of the amplitude."""
        y, found = self._detail
        x, rising = found.x, found.rising
        chosen = np.flatnonzero(rising == before_rising)
        if chosen.size == 0:
            return _NAN
        # The first edge has no known predecessor; use the mean width of the like states.
        width = np.diff(x)[rising[:-1] != before_rising]
        previous = np.append(max(0.0, x[0] - (float(width.mean()) if width.size else x[0])), x[:-1])
        stop = np.floor(x[chosen]).astype(np.int64) + 1
        start = np.minimum(np.ceil((previous[chosen] + x[chosen]) / 2).astype(np.int64), stop - 1)
        extreme = _range_reduce(y, start, stop, np.minimum if before_rising else np.maximum)
        beyond = self.levels.base - extreme if before_rising else extreme - self.levels.top
        return float(np.mean(np.maximum(beyond, 0.0), dtype=np.float64)) / self.amplitude * 100.0

    def settling(self, upward: bool) -> float:
        """Median time from an edge until the signal stays in the band around its new state."""
        y, found = self._detail
        cell, x, rising = found.cell, found.x, found.rising
        clear = self.levels.top_clear if upward else self.levels.base_clear
        chosen = np.flatnonzero(rising == upward)
        if not clear or chosen.size == 0:
            return _NAN
        state = self.levels.top if upward else self.levels.base
        tolerance = max(SETTLING_BAND * self.amplitude, 1.5 * self.lsb)
        outside = (y > state + tolerance) | (y < state - tolerance)
        index, now_outside = mask_changes(outside)
        entry = index[~now_outside]
        stop = np.append(cell[1:], y.size - 1)[chosen]
        k = np.searchsorted(entry, stop, "left") - 1
        if entry.size == 0:
            return _NAN
        entered = entry[np.maximum(k, 0)]
        settled = (k >= 0) & (entered >= cell[chosen])
        # Still ringing shortly before the next edge or at the end: this state never settled.
        settled &= entered - cell[chosen] <= 0.9 * (stop - cell[chosen])
        if chosen[-1] == cell.size - 1 and outside[-1]:
            settled[-1] = False
        entered, start = entered[settled], x[chosen][settled]
        if entered.size == 0:
            return _NAN
        a, b = y[entered].astype(np.float64), y[entered + 1].astype(np.float64)
        border = np.where(a > state, state + tolerance, state - tolerance)
        return float(np.median(entered + (border - a) / (b - a) - start)) * self.dt

    # -- spectrum ----------------------------------------------------------------------

    @cached_property
    def distortion(self) -> tuple[float, float]:
        """THD (harmonics 2 ... 10) and THD+N in % of the fundamental."""
        period, steady = self._rhythm
        samples = _ratio(period, self.dt)
        if not steady or not samples > 2 or self.y.size < 3 * samples:
            return _NAN, _NAN
        return _distortion(self.y, samples)


def _mean_period(x: np.ndarray) -> tuple[float, int, bool]:
    """Period of like edges at ``x``, number of edges, and whether they are steady.

    For a steady signal the slope of a line through all edges, as in a regression counter: its
    error falls with the 1.5th power of the number of cycles.  If most periods agree but some
    do not (bursts, missing pulses), the mean of those that agree.  Otherwise the mean interval.
    """
    n = x.size
    intervals = np.diff(x)
    mean = float(x[-1] - x[0]) / (n - 1)
    k = np.arange(n) - (n - 1) / 2
    residual = x - x[0] - mean * np.arange(n)
    correction = float(np.sum(k * residual)) / (n * (n * n - 1) / 12)
    residual = residual - residual.mean() - correction * k
    if math.sqrt(float(np.mean(residual**2))) < 0.1 * mean:
        return mean + correction, n, True
    typical = float(np.median(intervals))
    agree = np.abs(intervals - typical) < 0.1 * typical
    if np.count_nonzero(agree) > 0.6 * intervals.size:
        return float(intervals[agree].mean()), n, False
    return mean, n, False


def _distortion(y: np.ndarray, period: float) -> tuple[float, float]:
    """THD and THD+N in % from Hann-weighted correlations over whole cycles.

    Harmonics above half the sample rate are measured where they are folded to.  Those that
    fall on 0 Hz, on half the sample rate, on the fundamental or on a harmonic of lower order
    are left out; without any harmonic left the THD is ``nan``.
    ``period`` is in samples.  At most 65536 points are used: long periods are averaged down,
    short ones use the middle of the record, which then still holds many cycles.
    """
    limit, order = 1 << 16, 10
    factor = 1
    if y.size > limit:
        factor = min(math.ceil(y.size / limit), max(1, int(period // 64)))
    period /= factor
    size = min(y.size // factor, limit)
    size = min(size, round(math.floor(size / period) * period))
    start = (y.size // factor - size) // 2 * factor
    blocks = y[start : start + size * factor].reshape(size, factor)
    y = blocks.mean(axis=1, dtype=np.float64)
    # Power inside the blocks: averaging removes it, but it is part of the noise.
    lost = np.mean((blocks - y[:, None].astype(blocks.dtype)) ** 2, axis=1, dtype=np.float64)
    window = np.hanning(size + 1)[:-1]
    weight = float(window.sum())
    y -= float(np.dot(window, y)) / weight
    angle = 2.0 * np.pi / period * np.arange(size)
    rotation = np.empty(size, dtype=np.complex128)
    np.cos(angle, out=rotation.real)
    np.negative(np.sin(angle), out=rotation.imag)
    carrier = window * y + 0j
    powers: list[float] = []
    apart = 1.5 / size  # lines of whole cycles do not disturb each other from 2 bins on
    taken = [0.0]
    for k in range(1, order + 1):
        carrier *= rotation
        folded = abs(k / period - round(k / period))
        if folded > 0.5 - apart / 2 or any(abs(folded - other) < apart for other in taken):
            if k == 1:
                return _NAN, _NAN
            continue
        taken.append(folded)
        # Of the block averages, which leave at least 64 points per period.
        droop = np.sinc(k / period) / np.sinc(k / period / factor) if factor > 1 else 1.0
        powers.append(2.0 * abs(complex(carrier.sum())) ** 2 / weight**2 / droop**2)
    if not powers or powers[0] <= 0:
        return _NAN, _NAN
    total = float(np.dot(window**2, y * y + lost)) / float(np.dot(window, window))
    rest = math.sqrt(max(0.0, total - powers[0]) / powers[0])
    if len(powers) < 2:
        return _NAN, 100.0 * rest
    thd = math.sqrt(sum(powers[1:]) / powers[0])
    return 100.0 * thd, 100.0 * max(thd, rest)


# --------------------------------------------------------------------------------------
# Measurement functions
# --------------------------------------------------------------------------------------

_Single = Callable[[TraceAnalysis], float]
_Double = Callable[[TraceAnalysis, TraceAnalysis], float]


@dataclass(frozen=True)
class MeasurementDef:
    """Describes one measurement.  ``unit`` is for a source in volts, see :func:`unit_for`."""

    kind: str
    label: str
    group: str
    unit: str
    two_channel: bool
    description: str
    compute: _Single | _Double = field(repr=False, compare=False, default=lambda *_: _NAN)


#: Registry order is the order for menus; groups are contiguous.
REGISTRY: dict[str, MeasurementDef] = {}
GROUPS = ("Voltage", "Time", "Area", "Count", "Two-channel", "Quality")


def _define(
    group: str, kind: str, label: str, unit: str, description: str, compute: _Single | _Double
) -> None:
    REGISTRY[kind] = MeasurementDef(kind, label, group, unit, group == "Two-channel", description, compute)


def _rms(a: TraceAnalysis) -> float:
    mean, variance = a.moments
    return math.sqrt(variance + mean * mean)


def _cycle_rms(a: TraceAnalysis) -> float:
    mean, variance = a.cycle_moments
    return math.sqrt(variance + mean * mean)


def _peak(a: TraceAnalysis) -> float:
    return max(abs(a.vmin), abs(a.vmax))


def _rectified_mean(a: TraceAnalysis) -> float:
    return _absolute_sum(a, 0.0) / a.y.size if a.y.size else _NAN


def _absolute_sum(a: TraceAnalysis, zero: float) -> float:
    total = 0.0
    for start in range(0, a.y.size, _BLOCK):
        total += float(np.sum(np.abs(a.y[start : start + _BLOCK] - a.y.dtype.type(zero)), dtype=np.float64))
    return total


def _area(a: TraceAnalysis) -> float:
    return a.moments[0] * a.y.size * a.dt


def _area_abs(a: TraceAnalysis, zero: float) -> float:
    return _absolute_sum(a, zero) * a.dt if a.y.size else _NAN


def _area_of_sign(a: TraceAnalysis, sign: int) -> float:
    """Area above (``sign`` = 1) or below (-1) zero, the latter as a negative number."""
    return (_area(a) + sign * _area_abs(a, 0.0)) / 2


def _shoot(a: TraceAnalysis, excess: float) -> float:
    return _ratio(100.0 * max(0.0, excess), a.amplitude) if a.amplitude > 0 else _NAN


def _ripple(a: TraceAnalysis, alternating: float) -> float:
    dc = abs(a.moments[0])
    return _ratio(100.0 * alternating, dc) if dc >= 0.01 * (a.vmax - a.vmin) else _NAN


def _transition(
    a: TraceAnalysis, upward: bool, low: float | None = None, high: float | None = None
) -> np.ndarray:
    low = a.thresholds[0] if low is None else low
    high = a.thresholds[2] if high is None else high
    if not low < a.thresholds[1] < high:
        return np.empty(0)
    return a.transitions(low, high)[0 if upward else 1]


def _slew(a: TraceAnalysis, upward: bool) -> float:
    step = (a.thresholds[2] - a.thresholds[0]) * a.amplitude
    return _ratio(step if upward else -step, _mean(_transition(a, upward)))


def _burst_width(a: TraceAnalysis) -> float:
    """Mean duration of the bursts, from first to last edge.

    A burst ends at a gap of more than 2.5 times the median distance of like edges.
    Bursts cut off by the ends of the record are left out if there is a complete one, and so
    are single edges between two gaps.
    """
    x = a.crossings.x
    if x.size < 2:
        return _NAN
    if x.size < 4:
        return float(x[-1] - x[0]) * a.dt
    like = x[2:] - x[:-2]
    typical = float(np.median(like))
    gaps = np.flatnonzero(np.diff(x) > 2.5 * typical)
    first, last = np.append(0, gaps + 1), np.append(gaps, x.size - 1)
    burst = last > first
    complete = burst.copy()
    complete[0] &= x[0] > 1.5 * typical
    complete[-1] &= a.y.size - 1 - x[-1] > 1.5 * typical
    if not complete.any():
        complete = burst
    if not complete.any():
        return _NAN
    return float(np.mean((x[last] - x[first])[complete])) * a.dt


def _spread(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1)) if values.size > 1 else _NAN


def _period_jitter(a: TraceAnalysis) -> float:
    return _spread(np.diff(a.cycles) * a.dt)


def _cycle_jitter(a: TraceAnalysis) -> float:
    change = np.diff(a.cycles, n=2) * a.dt
    return math.sqrt(float(np.mean(change**2))) if change.size else _NAN


def _bit_rate(a: TraceAnalysis) -> float:
    """Reciprocal of the unit interval that best explains all edge distances."""
    intervals = np.diff(a.crossings.x[:_DETAILED_EDGES])
    if intervals.size < 2:
        return _NAN
    shortest = float(np.percentile(intervals, 5))
    unit = float(np.median(intervals[intervals <= 1.4 * shortest]))
    for _ in range(4):
        bits = np.maximum(np.rint(intervals / unit), 1.0)
        # Long gaps say little about the unit because their bit count is uncertain.
        near = bits <= 12
        unit = float(np.dot(intervals[near], bits[near]) / np.dot(bits[near], bits[near]))
    error = intervals / unit - np.rint(intervals / unit)
    if math.sqrt(float(np.mean(error[near] ** 2))) > 0.1:
        return _NAN
    return _ratio(1.0, unit * a.dt)


def _count(a: TraceAnalysis, value: int) -> float:
    return float(value) if a.y.size and not a.unresolved else _NAN


def _delay(a: TraceAnalysis, b: TraceAnalysis, first: str, second: str) -> float:
    return _phase.edge_delay(getattr(a.edge_times, first), getattr(b.edge_times, second))


def _phase_edges(a: TraceAnalysis, b: TraceAnalysis) -> float:
    if not abs(a.period - b.period) <= 0.02 * a.period:
        return _NAN
    return _phase.wrap_degrees(-360.0 * _delay(a, b, "rising", "rising") / a.period)


def _phase_spectrum(a: TraceAnalysis, b: TraceAnalysis) -> float:
    return _phase.phase_by_spectrum(a.trace, b.trace, a.frequency).phase_deg


def _coherence(a: TraceAnalysis, b: TraceAnalysis) -> float:
    return _phase.coherence(a.trace, b.trace, a.frequency)


def _gain(a: TraceAnalysis, b: TraceAnalysis) -> float:
    def ac(s: TraceAnalysis) -> float:
        return math.sqrt(s.cycle_moments[1] if s.cycles.size > 1 else s.moments[1])

    return _ratio(ac(b), ac(a))


def _data_window(data: TraceAnalysis, clock: TraceAnalysis, edge: str, hold: bool) -> float:
    """Shortest time from a data edge to the clock edge after it, or from clock to data."""
    changes, ticks = data.edge_times.t, getattr(clock.edge_times, edge)
    if hold:
        i = np.searchsorted(changes, ticks, "left")
        valid = i < changes.size
        times = changes[i[valid]] - ticks[valid]
    else:
        i = np.searchsorted(changes, ticks, "right") - 1
        valid = i >= 0
        times = ticks[valid] - changes[i[valid]]
    return float(times.min()) if times.size else _NAN


def _extreme(values: np.ndarray, reduce: Callable) -> float:
    return float(reduce(values)) if values.size else _NAN


_V, _PCT, _S = "V", "%", "s"

_define("Voltage", "vpp", "Peak-peak", _V, "Maximum minus minimum.", lambda a: a.vmax - a.vmin)
_define("Voltage", "vmax", "Maximum", _V, "Highest value.", lambda a: a.vmax)
_define("Voltage", "vmin", "Minimum", _V, "Lowest value.", lambda a: a.vmin)
_define("Voltage", "vpeak", "Peak", _V, "Largest distance from zero.", _peak)
_define("Voltage", "vtop", "Top", _V, "Most frequent value of the upper half (high state); the maximum if there is none.",
        lambda a: a.levels.top)  # fmt: skip
_define("Voltage", "vbase", "Base", _V, "Most frequent value of the lower half (low state); the minimum if there is none.",
        lambda a: a.levels.base)  # fmt: skip
_define("Voltage", "vmid", "Middle", _V, "Half way between base and top.", lambda a: a.levels.at(0.5))
_define("Voltage", "vamp", "Amplitude", _V, "Top minus base.", lambda a: a.amplitude)
_define("Voltage", "vavg", "Mean", _V, "Mean of the whole record.", lambda a: a.moments[0])
_define("Voltage", "vrect", "Rectified mean", _V, "Mean of the absolute value.", _rectified_mean)
_define("Voltage", "vrms", "RMS", _V, "Root mean square of the whole record, DC included.", _rms)
_define("Voltage", "vrms_ac", "AC RMS", _V, "Root mean square after removing the mean (standard deviation).",
        lambda a: math.sqrt(a.moments[1]))  # fmt: skip
_define("Voltage", "cycle_mean", "Cycle mean", _V, "Mean over whole cycles.", lambda a: a.cycle_moments[0])
_define("Voltage", "cycle_rms", "Cycle RMS", _V, "RMS over whole cycles, DC included.", _cycle_rms)
_define("Voltage", "cycle_rms_ac", "Cycle AC RMS", _V, "RMS over whole cycles without the mean.",
        lambda a: math.sqrt(a.cycle_moments[1]))  # fmt: skip
_define("Voltage", "overshoot_pos", "Overshoot +", _PCT, "(Maximum - top) / amplitude.",
        lambda a: _shoot(a, a.vmax - a.levels.top))  # fmt: skip
_define("Voltage", "overshoot_neg", "Overshoot -", _PCT, "(Base - minimum) / amplitude.",
        lambda a: _shoot(a, a.levels.base - a.vmin))  # fmt: skip
_define("Voltage", "preshoot_pos", "Preshoot +", _PCT, "Dip below base just before rising edges / amplitude.",
        lambda a: a.preshoot(True))  # fmt: skip
_define("Voltage", "preshoot_neg", "Preshoot -", _PCT, "Peak above top just before falling edges / amplitude.",
        lambda a: a.preshoot(False))  # fmt: skip
_define("Voltage", "crest_factor", "Crest factor", "", "Peak / RMS.", lambda a: _ratio(_peak(a), _rms(a)))
_define("Voltage", "form_factor", "Form factor", "", "RMS / rectified mean.",
        lambda a: _ratio(_rms(a), _rectified_mean(a)))  # fmt: skip
_define("Voltage", "ripple", "Ripple", _PCT, "AC RMS / DC mean; needs a DC part of at least 1 % of peak-peak.",
        lambda a: _ripple(a, math.sqrt(a.moments[1])))  # fmt: skip
_define("Voltage", "ripple_pp", "Ripple p-p", _PCT, "Peak-peak / DC mean; needs a DC part of at least 1 % of peak-peak.",
        lambda a: _ripple(a, a.vmax - a.vmin))  # fmt: skip
_define("Voltage", "dbv", "Level dBV", "dBV", "RMS relative to 1 V.", lambda a: _db(_rms(a)))
_define(
    "Voltage", "dbu", "Level dBu", "dBu", "RMS relative to 0.7746 V.", lambda a: _db(_rms(a) / math.sqrt(0.6))
)
_define("Voltage", "dbm", "Level dBm", "dBm", "Power in 50 ohm relative to 1 mW.",
        lambda a: _db(_rms(a) / math.sqrt(1e-3 * REFERENCE_OHMS)))  # fmt: skip
_define(
    "Voltage",
    "power",
    "Power in 50 ohm",
    "W",
    "RMS squared / 50 ohm.",
    lambda a: _rms(a) ** 2 / REFERENCE_OHMS,
)

_define(
    "Time",
    "period",
    "Period",
    _S,
    "Mean period of all whole cycles; gaps between bursts are left out.",
    lambda a: a.period,
)
_define("Time", "freq", "Frequency", "Hz", "Reciprocal of the mean period.", lambda a: a.frequency)
_define("Time", "rise_time", "Rise time", _S, "Mean time of rising edges between the lower and upper threshold (10 % and 90 %).",
        lambda a: _mean(_transition(a, True)))  # fmt: skip
_define("Time", "fall_time", "Fall time", _S, "Mean time of falling edges between the upper and lower threshold (90 % and 10 %).",
        lambda a: _mean(_transition(a, False)))  # fmt: skip
_define("Time", "rise_time_20_80", "Rise time 20-80 %", _S, "Mean time of rising edges from 20 % to 80 %.",
        lambda a: _mean(_transition(a, True, 0.2, 0.8)))  # fmt: skip
_define("Time", "fall_time_20_80", "Fall time 80-20 %", _S, "Mean time of falling edges from 80 % to 20 %.",
        lambda a: _mean(_transition(a, False, 0.2, 0.8)))  # fmt: skip
_define(
    "Time",
    "width_pos",
    "Width +",
    _S,
    "Mean width of complete positive pulses.",
    lambda a: _mean(a.widths(True)),
)
_define(
    "Time",
    "width_neg",
    "Width -",
    _S,
    "Mean width of complete negative pulses.",
    lambda a: _mean(a.widths(False)),
)
_define("Time", "duty_pos", "Duty +", _PCT, "High time / period over whole cycles.", lambda a: 100.0 * a.duty)
_define(
    "Time",
    "duty_neg",
    "Duty -",
    _PCT,
    "Low time / period over whole cycles.",
    lambda a: 100.0 - 100.0 * a.duty,
)
_define("Time", "burst_width", "Burst width", _S, "First to last edge of a burst; bursts are separated by gaps of at least 2.5 periods.",
        _burst_width)  # fmt: skip
_define("Time", "slew_rise", "Slew rate +", "V/s", "Mean slope of rising edges between the thresholds.",
        lambda a: _slew(a, True))  # fmt: skip
_define("Time", "slew_fall", "Slew rate -", "V/s", "Mean slope of falling edges between the thresholds (negative).",
        lambda a: _slew(a, False))  # fmt: skip
_define("Time", "time_max", "Time of maximum", _S, "Time of the first maximum relative to the trigger.",
        lambda a: a.highest[1])  # fmt: skip
_define("Time", "time_min", "Time of minimum", _S, "Time of the first minimum relative to the trigger.",
        lambda a: a.lowest[1])  # fmt: skip
_define("Time", "time_edge", "Time of first edge", _S, "Time of the first 50 % crossing relative to the trigger.",
        lambda a: float(a.edge_times.t[0]) if len(a.edge_times) else _NAN)  # fmt: skip
_define(
    "Time",
    "period_min",
    "Shortest period",
    _S,
    "Shortest single period.",
    lambda a: _extreme(a.periods, np.min),
)
_define(
    "Time",
    "period_max",
    "Longest period",
    _S,
    "Longest single period.",
    lambda a: _extreme(a.periods, np.max),
)
_define("Time", "pulse_rate", "Pulse rate", "Hz", "Rising edges per second of record; also for irregular pulses.",
        lambda a: _ratio(_count(a, a.rising.size), a.y.size * a.dt))  # fmt: skip
_define("Time", "settling_time", "Settling time +", _S, "From a rising edge until the signal stays within 5 % of the amplitude around top.",
        lambda a: a.settling(True))  # fmt: skip
_define("Time", "settling_time_fall", "Settling time -", _S, "From a falling edge until the signal stays within 5 % of the amplitude around base.",
        lambda a: a.settling(False))  # fmt: skip

_define("Area", "area", "Area", "Vs", "Integral over the record; parts below zero count negative.", _area)
_define("Area", "area_ac", "AC area", "Vs", "Area between the waveform and its mean, always positive.",
        lambda a: _area_abs(a, a.moments[0]))  # fmt: skip
_define(
    "Area",
    "area_pos",
    "Area above zero",
    "Vs",
    "Integral of the parts above zero.",
    lambda a: _area_of_sign(a, 1),
)
_define("Area", "area_neg", "Area below zero", "Vs", "Integral of the parts below zero (negative).",
        lambda a: _area_of_sign(a, -1))  # fmt: skip
_define("Area", "cycle_area", "Cycle area", "Vs", "Mean integral over one cycle.",
        lambda a: a.cycle_moments[0] * _mean(np.diff(a.cycles)) * a.dt)  # fmt: skip

_define(
    "Count", "edges_rising", "Rising edges", "", "Number of rising edges.", lambda a: _count(a, a.rising.size)
)
_define(
    "Count",
    "edges_falling",
    "Falling edges",
    "",
    "Number of falling edges.",
    lambda a: _count(a, a.falling.size),
)
_define(
    "Count",
    "edges_total",
    "Edges",
    "",
    "Number of edges of both directions.",
    lambda a: _count(a, a.crossings.x.size),
)
_define(
    "Count",
    "pulses_pos",
    "Pulses +",
    "",
    "Number of complete positive pulses.",
    lambda a: _count(a, a.widths(True).size),
)
_define(
    "Count",
    "pulses_neg",
    "Pulses -",
    "",
    "Number of complete negative pulses.",
    lambda a: _count(a, a.widths(False).size),
)
_define("Count", "cycles", "Whole cycles", "", "Number of whole cycles used by the cycle measurements.",
        lambda a: _count(a, max(0, a.cycles.size - 1)))  # fmt: skip

for _kind, _name, _first, _second in (
    ("delay_rr", "rise to rise", "rising", "rising"), ("delay_ff", "fall to fall", "falling", "falling"),
    ("delay_rf", "rise to fall", "rising", "falling"), ("delay_fr", "fall to rise", "falling", "rising"),
):  # fmt: skip
    _define("Two-channel", _kind, f"Delay {_name}", _S,
            f"Mean delay from {_first} edges of source 1 to the nearest {_second} edges of source 2; positive if source 2 is later.",
            lambda a, b, first=_first, second=_second: _delay(a, b, first, second))  # fmt: skip
_define("Two-channel", "delay_corr", "Delay (correlation)", _S, "Shift that makes the two waveforms most alike; positive if source 2 is later.",
        lambda a, b: _phase.delay_by_correlation(a.trace, b.trace))  # fmt: skip
_define("Two-channel", "phase_rr", "Phase (edges)", "\N{DEGREE SIGN}", "Phase of source 2 against source 1 from rising edges; negative if source 2 lags.",
        _phase_edges)  # fmt: skip
_define("Two-channel", "phase_fft", "Phase (fundamental)", "\N{DEGREE SIGN}", "Phase of source 2 against source 1 at the fundamental of source 1; negative if source 2 lags.",
        _phase_spectrum)  # fmt: skip
_define(
    "Two-channel",
    "ratio",
    "Gain",
    "dB",
    "AC RMS of source 2 / AC RMS of source 1 in dB.",
    lambda a, b: _db(_gain(a, b)),
)
_define("Two-channel", "ratio_linear", "Gain factor", "", "AC RMS of source 2 / AC RMS of source 1.", _gain)
_define("Two-channel", "coherence", "Coherence", "", "0 ... 1: how much of source 2 follows source 1 at the fundamental.",
        _coherence)  # fmt: skip
for _suffix, _edge in (("", "rising"), ("_fall", "falling")):
    _define("Two-channel", f"setup_time{_suffix}", f"Setup time ({_edge} clock)", _S,
            f"Shortest time from an edge of the data (source 1) to the next {_edge} clock edge (source 2).",
            lambda a, b, edge=_edge: _data_window(a, b, edge, hold=False))  # fmt: skip
    _define("Two-channel", f"hold_time{_suffix}", f"Hold time ({_edge} clock)", _S,
            f"Shortest time from a {_edge} clock edge (source 2) to the next edge of the data (source 1).",
            lambda a, b, edge=_edge: _data_window(a, b, edge, hold=True))  # fmt: skip

_define(
    "Quality",
    "period_jitter",
    "Period jitter",
    _S,
    "Standard deviation of the single periods.",
    _period_jitter,
)
_define(
    "Quality",
    "cycle_jitter",
    "Cycle-cycle jitter",
    _S,
    "RMS change from one period to the next.",
    _cycle_jitter,
)
_define("Quality", "width_jitter", "Width jitter", _S, "Standard deviation of the positive pulse widths.",
        lambda a: _spread(a.widths(True)))  # fmt: skip
_define("Quality", "bit_rate", "Bit rate", "bit/s", "Reciprocal of the unit interval of a data signal; a clock shows twice its frequency.",
        _bit_rate)  # fmt: skip
_define(
    "Quality",
    "thd",
    "THD",
    _PCT,
    "RMS of harmonics 2 to 10 / RMS of the fundamental.",
    lambda a: a.distortion[0],
)
_define("Quality", "thdn", "THD+N", _PCT, "RMS of everything except the fundamental / RMS of the fundamental.",
        lambda a: a.distortion[1])  # fmt: skip


# --------------------------------------------------------------------------------------
# Interface
# --------------------------------------------------------------------------------------

_PER_CYCLE: dict[str, Callable[[TraceAnalysis], np.ndarray]] = {
    "period": lambda a: np.diff(a.cycles) * a.dt,
    "freq": lambda a: 1.0 / (np.diff(a.cycles) * a.dt),
    "width_pos": lambda a: a.widths(True),
    "width_neg": lambda a: a.widths(False),
    "rise_time": lambda a: _transition(a, True),
    "fall_time": lambda a: _transition(a, False),
    "rise_time_20_80": lambda a: _transition(a, True, 0.2, 0.8),
    "fall_time_20_80": lambda a: _transition(a, False, 0.2, 0.8),
}
#: Kinds for which :func:`cycle_values` can return every single occurrence.
PER_CYCLE_KINDS = tuple(_PER_CYCLE)

_COUNT_KINDS = frozenset(k for k, d in REGISTRY.items() if d.group == "Count")


def _evaluate(definition: MeasurementDef, sources: Iterable[TraceAnalysis]) -> float:
    with np.errstate(all="ignore"):
        try:
            value = float(definition.compute(*sources))
        except (OverflowError, ZeroDivisionError, ValueError):  # math on absurd input
            return _NAN
        except Exception:  # one kind must never take the others with it
            log.debug("measurement %s failed", definition.kind, exc_info=True)
            return _NAN
    return value if math.isfinite(value) else _NAN


def measure(
    kind: str, trace: Trace, trace2: Trace | None = None, *, thresholds: Sequence[float] = DEFAULT_THRESHOLDS
) -> float:
    """One measurement of ``trace`` (source 1) and, for two-channel kinds, ``trace2``.

    ``thresholds`` are the lower, middle and upper reference levels as fractions of the
    amplitude.  Raises ``KeyError`` for an unknown kind and ``ValueError`` if a two-channel
    kind gets no second trace.
    """
    definition = REGISTRY[kind]
    sources = [TraceAnalysis(trace, thresholds)]
    if definition.two_channel:
        if trace2 is None:
            raise ValueError(f"measurement {kind!r} needs a second trace")
        sources.append(TraceAnalysis(trace2, thresholds))
    return _evaluate(definition, sources)


def measure_many(
    requests: Iterable[MeasurementRequest],
    traces: Mapping[str, Trace],
    *,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> list[float]:
    """Values of all ``requests`` in their order; intermediate results are shared.

    Made for the live path, so nothing raises: disabled requests, unknown kinds and missing
    sources give ``nan``.  An empty ``source2`` means the other channel of the pair CH1/CH2.
    """
    analyses: dict[str, TraceAnalysis] = {}

    def analysis(key: str) -> TraceAnalysis | None:
        if key not in analyses and key in traces:
            analyses[key] = TraceAnalysis(traces[key], thresholds)
        return analyses.get(key)

    results = []
    for request in requests:
        definition = REGISTRY.get(request.kind)
        value = _NAN
        if definition is not None and request.enabled:
            keys = [request.source]
            if definition.two_channel:
                keys.append(request.source2 or ("CH1" if request.source == "CH2" else "CH2"))
            sources = [analysis(key) for key in keys]
            if all(s is not None for s in sources):
                value = _evaluate(definition, sources)
        results.append(value)
    return results


def cycle_values(kind: str, trace: Trace, *, thresholds: Sequence[float] = DEFAULT_THRESHOLDS) -> np.ndarray:
    """Every single value of one of :data:`PER_CYCLE_KINDS`, for histograms and statistics."""
    with np.errstate(all="ignore"):
        values = _PER_CYCLE[kind](TraceAnalysis(trace, thresholds))
    return values[np.isfinite(values)]


def unit_for(kind: str, source_unit: str = "V") -> str:
    """Unit of a measurement on a source that is not in volts, e.g. ``A/s`` for a slew rate."""
    unit = REGISTRY[kind].unit
    return source_unit + unit[1:] if unit in ("V", "Vs", "V/s") else unit


def format_value(kind: str, value: float, source_unit: str = "V", digits: int = 4) -> str:
    """Text for display: counts without decimals, pure ratios without SI prefix."""
    unit = unit_for(kind, source_unit)
    if value is None or not math.isfinite(value):
        return "---"
    if kind in _COUNT_KINDS:
        return f"{round(value)}"
    if not unit:
        return f"{value:.{digits}g}"
    return format_si(value, unit, digits)
