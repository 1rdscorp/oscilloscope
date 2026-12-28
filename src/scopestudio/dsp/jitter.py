# SPDX-License-Identifier: GPL-3.0-or-later
"""Edge timing, jitter and eye diagrams.

All figures start from the interpolated instants at which the signal crosses its middle
level.  The timing uncertainty of an edge is about ``noise / slew rate``; jitter below
that is the oscilloscope's own.

The definitions follow common usage: period jitter and cycle-to-cycle jitter as in JEDEC
JESD65, the time interval error (TIE) against a least-squares constant-frequency clock or
a clock tracked by a first-order PLL, total jitter by the dual-Dirac model.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.signal
import scipy.special

from ..core.types import SpectrumSettings, Trace
from .interpolation import is_constant
from .mask import points_in_polygon
from .measurements import fast_edges, is_fast
from .spectrum import Spectrum, compute_spectrum, fill_gaps

_LEVEL_BINS = 256
_MAX_CLOCKS = 1 << 24


# --------------------------------------------------------------------------------------
# Edges
# --------------------------------------------------------------------------------------


def two_levels(y: np.ndarray) -> tuple[float, float]:
    """(low, high) state of a signal.

    The most frequent level of each half of the range is used if it really is a flat
    state, i.e. four times as frequent as the levels next to it towards the centre;
    otherwise (sine, triangle, noise) the extremes.  (nan, nan) without finite samples.
    """
    y = np.asarray(y).ravel()
    finite = np.isfinite(y)
    if not finite.all():
        y = y[finite]
    if y.size == 0:
        return math.nan, math.nan
    low, high = float(y.min()), float(y.max())
    if is_constant(y, low, high):
        return low, low
    # In double precision, because the bins can be narrower than a step of float32.
    counts, edges = np.histogram(y.astype(np.float64, copy=False), bins=_LEVEL_BINS, range=(low, high))
    half, reach = _LEVEL_BINS // 2, 7

    def flat_state(hits: np.ndarray) -> tuple[int, int] | None:
        """Range of bins around the mode; ``hits`` runs from an extreme to the centre."""
        mode = int(np.argmax(hits[:half]))
        first, last = max(mode - reach, 0), mode + reach
        inward = hits[last + 1 : last + 2 + 2 * reach].sum()
        return (first, last) if hits[first : last + 1].sum() >= 4 * inward else None

    bottom, top = flat_state(counts), flat_state(counts[::-1])
    if bottom:
        low = float(np.mean(y[(y >= edges[bottom[0]]) & (y <= edges[bottom[1] + 1])]))
    if top:
        high = float(np.mean(y[(y >= edges[-2 - top[1]]) & (y <= edges[_LEVEL_BINS - top[0]])]))
    return low, high


def find_edges(
    y: np.ndarray, threshold: float | None = None, hysteresis: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Positions (in samples, interpolated) and directions (True = rising) of all edges.

    An edge counts when the signal moves from ``threshold - hysteresis / 2`` to
    ``threshold + hysteresis / 2`` or back.  Its position is where it crosses the
    threshold; if noise makes it cross several times, the middle of the first and last
    crossing.  By default the threshold is halfway between the two states of the signal
    and the hysteresis 30 % of their distance.  Rising and falling edges alternate.
    A signal so close to half the sample rate that cycles would be missing has no edges.
    """
    y = np.asarray(y).ravel()
    none = np.empty(0), np.empty(0, dtype=bool)
    if len(y) < 2:
        return none
    if not np.isfinite(y).all():
        y = fill_gaps(y)
    if threshold is None or hysteresis is None:
        low, high = two_levels(y)
        threshold = 0.5 * (low + high) if threshold is None else threshold
        hysteresis = 0.3 * (high - low) if hysteresis is None else hysteresis
    half = max(0.5 * hysteresis, 0.0)
    if not math.isfinite(threshold + half):
        return none
    above, below = y >= threshold + half, y <= threshold - half
    if half == 0:
        below &= ~above
    above_first, below_first = _run_starts(above), _run_starts(below)
    detected = np.concatenate([above_first, below_first])
    rising = np.zeros(len(detected), dtype=bool)
    rising[: len(above_first)] = True
    order = np.argsort(detected, kind="stable")
    detected, rising = detected[order], rising[order]
    change = np.flatnonzero(rising[1:] != rising[:-1]) + 1
    detected, rising = detected[change], rising[change]
    if len(detected) == 0:
        return none
    # Last sample that still was in the previous state.
    left = np.empty(len(detected), dtype=np.int64)
    for direction, previous in ((True, below), (False, above)):
        ends = np.flatnonzero(previous[:-1] & ~previous[1:])
        chosen = rising == direction
        left[chosen] = ends[np.searchsorted(ends, detected[chosen]) - 1]
    high_side = y >= threshold
    cross = np.flatnonzero(high_side[1:] != high_side[:-1])
    before = y[cross].astype(np.float64)
    position = cross + (threshold - before) / (y[cross + 1].astype(np.float64) - before)
    if len(detected) < len(cross) and is_fast(cross, len(y)):
        return fast_edges(y, threshold, half)
    first = np.searchsorted(cross, left)
    last = np.searchsorted(cross, detected - 1, side="right") - 1
    return 0.5 * (position[first] + position[last]), rising


def _run_starts(flag: np.ndarray) -> np.ndarray:
    starts = np.flatnonzero(flag[1:] & ~flag[:-1]) + 1
    return np.concatenate([[0], starts]) if len(flag) and flag[0] else starts


def edge_times(
    trace: Trace, slope: str = "rising", threshold: float | None = None, hysteresis: float | None = None
) -> np.ndarray:
    """Times in seconds of the ``rising``, ``falling`` or ``both`` edges of a trace."""
    position, rising = find_edges(trace.y, threshold, hysteresis)
    if slope == "rising":
        position = position[rising]
    elif slope == "falling":
        position = position[~rising]
    elif slope != "both":
        raise ValueError(f"slope must be rising, falling or both, not {slope!r}")
    return trace.t0 + position * trace.dt


# --------------------------------------------------------------------------------------
# Jitter
# --------------------------------------------------------------------------------------


@dataclass
class JitterResult:
    """A series of time values in seconds and its statistics (``nan`` = too few edges)."""

    kind: str  # period | cycle_to_cycle | half_period | tie
    times: np.ndarray  # when each value was measured, for the trend plot
    values: np.ndarray
    period: float = math.nan  # of the ideal clock (TIE) or the mean period
    index: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))  # TIE: clock number

    @property
    def count(self) -> int:
        return len(self.values)

    @property
    def mean(self) -> float:
        return float(np.mean(self.values)) if self.count else math.nan

    @property
    def rms(self) -> float:
        """Standard deviation, the usual meaning of RMS jitter."""
        return float(np.std(self.values, ddof=1)) if self.count > 1 else math.nan

    @property
    def minimum(self) -> float:
        return float(np.min(self.values)) if self.count else math.nan

    @property
    def maximum(self) -> float:
        return float(np.max(self.values)) if self.count else math.nan

    @property
    def pk_pk(self) -> float:
        return self.maximum - self.minimum

    @property
    def frequency(self) -> float:
        return 1 / self.period if self.period > 0 else math.nan

    def histogram(self, bins: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """(counts, bin edges in seconds)."""
        if self.count == 0:
            return np.zeros(bins, dtype=np.int64), np.linspace(0.0, 1.0, bins + 1)
        # Values that differ only by rounding cannot be divided into bins.
        middle = 0.5 * (self.minimum + self.maximum)
        reach = max(0.5 * self.pk_pk, 1e-12 * abs(middle))
        return np.histogram(self.values, bins=bins, range=(middle - reach, middle + reach))


def _times(
    source: Trace | np.ndarray, slope: str, threshold: float | None, hysteresis: float | None
) -> np.ndarray:
    if isinstance(source, Trace):
        return edge_times(source, slope, threshold, hysteresis)
    return np.asarray(source, dtype=np.float64)


def period_jitter(
    source: Trace | np.ndarray,
    *,
    slope: str = "rising",
    cycles: int = 1,
    threshold: float | None = None,
    hysteresis: float | None = None,
) -> JitterResult:
    """Duration of every period, or of every ``cycles`` consecutive periods.

    ``source`` is a trace or an array of edge times of one slope.
    """
    t = _times(source, slope, threshold, hysteresis)
    cycles = max(1, int(cycles))
    values = t[cycles:] - t[:-cycles]
    mean = (t[-1] - t[0]) / (len(t) - 1) if len(t) > 1 else math.nan
    return JitterResult("period", t[cycles:], values, mean)


def cycle_to_cycle(
    source: Trace | np.ndarray,
    *,
    slope: str = "rising",
    threshold: float | None = None,
    hysteresis: float | None = None,
) -> JitterResult:
    """Difference between each period and the one before."""
    period = period_jitter(source, slope=slope, threshold=threshold, hysteresis=hysteresis)
    return JitterResult("cycle_to_cycle", period.times[1:], np.diff(period.values), period.period)


def half_period(
    source: Trace | np.ndarray, *, threshold: float | None = None, hysteresis: float | None = None
) -> JitterResult:
    """Time between every edge and the next one of the other slope.

    A duty cycle other than 50 % shows up as two groups in the histogram.
    """
    t = _times(source, "both", threshold, hysteresis)
    mean = 2 * (t[-1] - t[0]) / (len(t) - 1) if len(t) > 1 else math.nan
    return JitterResult("half_period", t[1:], np.diff(t), mean)


def recover_clock(edges: np.ndarray, period: float | None = None) -> tuple[float, float, np.ndarray]:
    """Constant-frequency clock through the edges of a clock or NRZ data signal.

    Returns ``(period, offset, n)`` with ``edges = offset + n * period + jitter``, ``n``
    integer with gaps where data stayed constant.  A given ``period`` is kept, only the
    offset is fitted.  Without it the shortest intervals give the first guess, so the data
    must contain single bits; when all intervals are multiples of a shorter time that
    never occurs alone (2 and 3 bits), that is found as well.  ``(nan, nan, [])`` when
    there are not enough edges.
    """
    t = np.asarray(edges, dtype=np.float64)
    gaps = np.diff(t)
    gaps = gaps[gaps > 0]
    if period is not None and not period > 0:
        raise ValueError("the period must be above 0")
    if len(t) < 2 or len(gaps) != len(t) - 1:
        return math.nan, math.nan, np.empty(0, dtype=np.int64)
    guess = _guess_interval(gaps) if period is None else period
    n = np.concatenate([[0], np.cumsum(np.round(gaps / guess))])
    if n[-1] < 1:
        return math.nan, math.nan, np.empty(0, dtype=np.int64)
    if period is None:
        centred, origin = n - n.mean(), t.mean()
        period = float(centred @ (t - origin) / (centred @ centred))
    offset = float(np.mean(t - n * period))
    return period, offset, n.astype(np.int64)


def _guess_interval(gaps: np.ndarray) -> float:
    """Shortest time of which all ``gaps`` are multiples."""
    shortest = float(np.percentile(gaps, 5))
    base = float(np.median(gaps[gaps <= 1.5 * shortest]))
    for divisor in (1, 2, 3, 4):
        ratio = gaps / (base / divisor)
        # Tolerate jitter in proportion to the assumed interval.
        if np.sqrt(np.mean((ratio - np.round(ratio)) ** 2)) < 0.12:
            base /= divisor
            break
    # Refine on short runs first, where counting intervals cannot go wrong.
    for longest in (3, 8, math.inf):
        short = gaps[gaps < (longest + 0.5) * base]
        count = np.round(short / base).sum()
        if count > 0:
            base = float(short.sum() / count)
    return base


def tie(
    source: Trace | np.ndarray,
    period: float | None = None,
    *,
    slope: str = "rising",
    pll_hz: float = 0.0,
    threshold: float | None = None,
    hysteresis: float | None = None,
) -> JitterResult:
    """Time interval error: each edge minus the nearest edge of an ideal clock.

    ``period`` fixes the clock period (nominal frequency); None fits it to the data.
    Use ``slope="both"`` for NRZ data.  ``pll_hz`` > 0 lets the ideal clock follow slow
    changes like a receiver with that loop bandwidth; what remains is the fast jitter.
    """
    t = _times(source, slope, threshold, hysteresis)
    clock, offset, n = recover_clock(t, period)
    if len(n) == 0:
        return JitterResult("tie", np.empty(0), np.empty(0))
    error = t - (offset + n * clock)
    if pll_hz > 0:
        error = _track(error, n, pll_hz * clock)
    return JitterResult("tie", t, error, clock, n)


def _track(error: np.ndarray, n: np.ndarray, corner: float) -> np.ndarray:
    """Remove what a first-order loop with ``corner`` (cycles per clock) follows.

    The loop runs on every clock; between data edges the error is interpolated.
    """
    if not 0 < corner < 0.5 or n[-1] > _MAX_CLOCKS:
        return error
    grid = np.interp(np.arange(n[-1] + 1), n, error)
    keep = math.exp(-2 * math.pi * corner)
    followed, _ = scipy.signal.lfilter([1 - keep], [1, -keep], grid, zi=[keep * grid[0]])
    previous = np.concatenate([[grid[0]], followed[:-1]])
    return (grid - previous)[n]


def jitter_spectrum(result: JitterResult, window: str = "hann") -> Spectrum:
    """Spectrum of a TIE (or period) series; periodic jitter shows as a line.

    ``rms`` is in seconds.  Missing edges of data signals are interpolated.
    """
    y = result.values
    if len(result.index) == len(y) and len(y) > 1 and result.index[-1] < _MAX_CLOCKS:
        y = np.interp(np.arange(result.index[-1] + 1), result.index, y)
    dt = result.period if result.period > 0 else 0.0
    trace = Trace(name=f"{result.kind} jitter", y=y, dt=dt, unit="s")
    return compute_spectrum(trace, SpectrumSettings(window=window, units="Vrms"))


@dataclass(frozen=True)
class DualDirac:
    """Total jitter ``tj = dj + 2 * Q(ber) * rj``, seconds."""

    rj_rms: float  # random part, sigma
    dj_pp: float  # deterministic part (dual-Dirac equivalent)
    tj_pp: float
    ber: float


def dual_dirac(values: np.ndarray, ber: float = 1e-12) -> DualDirac:
    """Split jitter into random and deterministic parts from the tails of its histogram.

    A Gaussian of weight 1/2 is fitted to the outer 1 % on each side.  Fewer than 1000
    values give ``nan``.  The total at a low error ratio is an extrapolation, not a
    measurement; purely random jitter reads a small ``dj_pp`` of about 0.8 sigma, which
    is a property of the model.
    """
    x = np.sort(np.asarray(values, dtype=np.float64)[np.isfinite(values)])
    if len(x) < 1000 or not 0 < ber < 0.5:
        return DualDirac(math.nan, math.nan, math.nan, ber)
    tail = len(x) // 100
    skip = 2 if tail > 20 else 0  # the very first points scatter most
    rank = np.arange(skip, tail) + 0.5
    normal = scipy.special.ndtri(2 * rank / len(x))
    sigma_left, mean_left = np.polyfit(normal, x[skip:tail], 1)
    sigma_right, mean_right = np.polyfit(-normal, x[::-1][skip:tail], 1)
    rj = max(0.5 * (sigma_left + sigma_right), 0.0)
    dj = max(mean_right - mean_left, 0.0)
    q = -float(scipy.special.ndtri(ber))
    return DualDirac(float(rj), float(dj), float(dj + 2 * q * rj), ber)


# --------------------------------------------------------------------------------------
# Eye diagram
# --------------------------------------------------------------------------------------

_MAX_EYE_POINTS = 1 << 24
_EYE_CHUNK = 1 << 18  # points folded at a time
_GOLDEN = 0.6180339887498949


@dataclass
class EyeResult:
    """Eye diagram over two unit intervals; the crossings are at 0.5 and 1.5 UI."""

    density: np.ndarray  # float32 (height, width), hits, row 0 = top
    y_min: float  # value at the lower edge of the map, channel units
    y_max: float
    ui: float = math.nan  # unit interval in seconds
    bits: int = 0  # unit intervals covered by the record
    edges: int = 0
    level_one: float = math.nan  # mean in the middle 20 % of the eye
    level_zero: float = math.nan
    sigma_one: float = math.nan
    sigma_zero: float = math.nan
    height: float = math.nan  # between the 3 sigma limits of both levels
    opening: float = math.nan  # between the innermost samples
    width: float = math.nan  # seconds, UI minus 6 sigma of the crossing
    crossing_percent: float = math.nan
    q_factor: float = math.nan
    ber: float = math.nan  # estimated from q_factor
    jitter_rms: float = math.nan  # seconds, all crossings against the recovered clock
    jitter_pp: float = math.nan
    duty_cycle_distortion: float = math.nan  # seconds between mean rising and falling crossing
    rise_time: float = math.nan  # 20 % to 80 %, median, seconds
    fall_time: float = math.nan
    unit: str = "V"
    message: str = ""  # why nothing was measured

    @property
    def bit_rate(self) -> float:
        return 1 / self.ui if self.ui > 0 else math.nan

    @property
    def amplitude(self) -> float:
        return self.level_one - self.level_zero

    def mask_hits(self, polygon: Sequence[tuple[float, float]]) -> int:
        """Hits of the density map inside a polygon with vertices (UI, channel units)."""
        rows, cols = self.density.shape
        x = (np.arange(cols) + 0.5) * 2 / cols
        y = self.y_max - (np.arange(rows) + 0.5) * (self.y_max - self.y_min) / rows
        gx, gy = np.meshgrid(x, y)
        inside = points_in_polygon(gx.ravel(), gy.ravel(), np.asarray(polygon, dtype=np.float64))
        return int(self.density.ravel()[inside].sum())


def eye_diagram(
    trace: Trace,
    ui: float | None = None,
    *,
    width: int = 400,
    height: int = 256,
    threshold: float | None = None,
) -> EyeResult:
    """Fold an NRZ data signal onto its bit clock and measure the eye.

    The clock has a constant frequency: ``ui`` seconds, or fitted to the edges when None.
    ``width`` pixels cover two unit intervals.  Without a usable clock the result holds an
    empty map and ``message``.
    """
    width = max(8, width // 4 * 4)
    height = max(8, height)
    y = fill_gaps(np.ravel(trace.y))
    low, high = (float(y.min()), float(y.max())) if len(y) else (0.0, 1.0)
    margin = 0.1 * (high - low) or 0.5
    result = EyeResult(np.zeros((height, width), np.float32), low - margin, high + margin, unit=trace.unit)
    base, top = two_levels(y)
    if threshold is None:
        threshold = 0.5 * (base + top)
    position, rising = find_edges(y, threshold, 0.3 * (top - base) if top > base else 0.0)
    if len(position) < 4:
        result.message = "The signal has too few edges."
        return result
    period, offset, n = recover_clock(position * trace.dt, ui)
    if len(n) == 0:
        result.message = "No bit clock could be found."
        return result
    samples_per_ui = period / trace.dt
    if samples_per_ui < 2:
        result.message = "The sample rate is too low for this bit rate."
        return result
    result.ui, result.edges = period, len(n)
    result.bits = int(len(y) / samples_per_ui)
    offset_samples = offset / trace.dt
    result.density = _fold(y, offset_samples, samples_per_ui, width, height, result.y_min, result.y_max)
    _measure_eye(result, y, threshold, offset_samples, samples_per_ui, position, rising, n, trace.dt)
    return result


def _fold(
    y: np.ndarray, offset: float, samples_per_ui: float, width: int, height: int, low: float, high: float
) -> np.ndarray:
    """Density over two unit intervals, samples connected by straight lines.

    Every sample counts.  Long records get fewer points per line; they start elsewhere in every
    chunk, so that they fill all columns even if the sampling is locked to the bit clock.
    """
    columns = width // 2
    # At least two points per column, also when the sampling is locked to the bit clock.
    wanted = max(1, math.ceil(2 * columns / samples_per_ui))
    # Four per sample still come close to every peak.
    factor = min(wanted, max(4, _MAX_EYE_POINTS // len(y)))
    hits = np.zeros(height * columns, dtype=np.int64)
    step = max(1, _EYE_CHUNK // factor)
    for chunk, start in enumerate(range(0, len(y) - 1, step)):
        part = y[start : start + step + 1]  # with the first sample of the next one
        shift = (chunk * _GOLDEN) % 1.0 if factor < wanted else 0.0
        at = (np.arange(factor * (len(part) - 1)) + shift) / factor
        fine = np.interp(at, np.arange(len(part)), part) if factor > 1 else part[:-1]
        phase = (at + (start - offset)) / samples_per_ui
        column = ((phase - np.floor(phase)) * columns).astype(np.int64)
        np.minimum(column, columns - 1, out=column)
        row = ((high - fine) * (height / (high - low))).astype(np.int64)
        np.clip(row, 0, height - 1, out=row)
        hits += np.bincount(row * columns + column, minlength=len(hits))
    one = hits.reshape(height, columns)
    return np.tile(np.roll(one, columns // 2, axis=1), 2).astype(np.float32)


def _measure_eye(
    r: EyeResult,
    y: np.ndarray,
    threshold: float,
    offset: float,
    samples_per_ui: float,
    position: np.ndarray,
    rising: np.ndarray,
    n: np.ndarray,
    dt: float,
) -> None:
    phase = (np.arange(len(y)) - offset) / samples_per_ui
    phase -= np.floor(phase)
    centre = y[np.abs(phase - 0.5) <= 0.1]
    ones, zeros = centre[centre >= threshold], centre[centre < threshold]
    error = (position - offset - n * samples_per_ui) * dt
    r.jitter_rms, r.jitter_pp = float(np.std(error)), float(np.ptp(error))
    r.width = max(r.ui - 6 * r.jitter_rms, 0.0)
    if len(ones) == 0 or len(zeros) == 0:
        r.message = "No samples in the middle of the eye."
        return
    r.level_one, r.level_zero = float(ones.mean()), float(zeros.mean())
    r.sigma_one, r.sigma_zero = float(ones.std()), float(zeros.std())
    r.height = max(r.amplitude - 3 * (r.sigma_one + r.sigma_zero), 0.0)
    r.opening = float(ones.min() - zeros.max())
    noise = r.sigma_one + r.sigma_zero
    r.q_factor = r.amplitude / noise if noise > 0 else math.inf
    r.ber = float(0.5 * scipy.special.erfc(r.q_factor / math.sqrt(2)))

    levels = (r.level_zero + 0.2 * r.amplitude, r.level_zero + 0.8 * r.amplitude)
    r.rise_time = _transition(y, levels, position[rising], samples_per_ui) * dt
    r.fall_time = _transition(-y, (-levels[1], -levels[0]), position[~rising], samples_per_ui) * dt
    if rising.any() and not rising.all():
        up, down = float(error[rising].mean()), float(error[~rising].mean())
        r.duty_cycle_distortion = abs(up - down)
        # The mean rising and the mean falling edge, taken as straight lines, meet at the
        # crossing level.
        slope_up, slope_down = 0.6 * r.amplitude / r.rise_time, -0.6 * r.amplitude / r.fall_time
        if math.isfinite(slope_up) and math.isfinite(slope_down):
            meet = (slope_up * up - slope_down * down) / (slope_up - slope_down)
            level = threshold + slope_up * (meet - up)
            r.crossing_percent = 100 * (level - r.level_zero) / r.amplitude


def _transition(y: np.ndarray, levels: tuple[float, float], position: np.ndarray, limit: float) -> float:
    """Median time in samples that rising edges take from ``levels[0]`` to ``levels[1]``."""
    lower, upper = (_up_crossings(y, level) for level in levels)
    if len(lower) == 0 or len(upper) == 0 or len(position) == 0:
        return math.nan
    i = np.searchsorted(lower, position, side="right") - 1
    j = np.searchsorted(upper, position, side="left")
    ok = (i >= 0) & (j < len(upper))
    duration = upper[j[ok]] - lower[i[ok]]
    duration = duration[duration < limit]
    return float(np.median(duration)) if len(duration) else math.nan


def _up_crossings(y: np.ndarray, level: float) -> np.ndarray:
    above = y >= level
    k = np.flatnonzero(above[1:] & ~above[:-1])
    return k + (level - y[k]) / (y[k + 1] - y[k])
