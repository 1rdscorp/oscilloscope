# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase, delay, gain and coherence between two signals.

Sign conventions, the same everywhere in the program:

* **delay** is positive if the second signal is later.
* **phase** is that of the second signal minus that of the first, so a second signal that
  lags (the output of an RC low pass) has a *negative* phase, as in a Bode plot.

Phases are returned in (-179, 181] degrees instead of (-180, 180]: the common case of an
inverted signal then reads a steady 180 instead of jumping between the two ends.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.fft

from scopestudio.core.types import Trace
from scopestudio.dsp.interpolation import as_float, fill_nonfinite, linear_resample

_NAN = math.nan
_MAX_SAMPLES = 1 << 16
_WRAP_LOW = -179.0


@dataclass(frozen=True)
class PhaseResult:
    """Relation of the second to the first signal at ``frequency`` (Hz)."""

    frequency: float = _NAN
    phase_deg: float = _NAN
    delay_s: float = _NAN  # the phase as a time, therefore only known modulo one period
    ratio: float = _NAN  # amplitude of the second / amplitude of the first

    @property
    def gain_db(self) -> float:
        return 20.0 * math.log10(self.ratio) if self.ratio > 0 else _NAN


def wrap_degrees(angle: float) -> float:
    """Equivalent angle in (-179, 181]."""
    if not math.isfinite(angle):
        return _NAN
    return angle - 360.0 * math.ceil((angle - _WRAP_LOW - 360.0) / 360.0)


def _wrap_delay(delay: float, period: float) -> float:
    return wrap_degrees(delay / period * 360.0) / 360.0 * period


# --------------------------------------------------------------------------------------
# At one frequency
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Part:
    """Samples prepared for a correlation at one frequency; the mean is removed."""

    y: np.ndarray
    dt: float
    t0: float
    droop: float  # amplitude loss at that frequency caused by averaging blocks


def _overlap(a: Trace, b: Trace) -> tuple[float, float]:
    start = max(a.t0, b.t0)
    return start, min(a.t0 + (len(a.y) - 1) * a.dt, b.t0 + (len(b.y) - 1) * b.dt)


def _prepare(traces: tuple[Trace, ...], start: float, stop: float, frequency: float) -> list[_Part]:
    """Cut to a common time window and to at most 65536 samples.

    Slow signals are averaged in blocks that leave at least 8 points per cycle; fast ones use
    the middle of the window, which then still holds thousands of cycles.
    """
    finest = min(t.dt for t in traces)
    count = (stop - start) / finest
    factors = [1] * len(traces)
    if count > _MAX_SAMPLES:
        wanted = math.ceil(count / _MAX_SAMPLES)
        factors = [max(1, min(wanted, int(1.0 / (8.0 * frequency * t.dt)))) for t in traces]
        finest = min(t.dt * f for t, f in zip(traces, factors, strict=True))
        excess = (stop - start) - _MAX_SAMPLES * finest
        if excess > 0:
            start, stop = start + excess / 2, stop - excess / 2
    parts = []
    for trace, factor in zip(traces, factors, strict=True):
        cut = trace.slice(start, stop)
        y, _ = fill_nonfinite(as_float(cut.y))
        dt, t0, droop = cut.dt, cut.t0, 1.0
        if factor > 1:
            blocks = y.size // factor
            y = y[: blocks * factor].reshape(blocks, factor).mean(axis=1, dtype=np.float64)
            droop = float(np.sinc(frequency * dt * factor) / np.sinc(frequency * dt))
            t0 += (factor - 1) / 2 * dt
            dt *= factor
        y = y.astype(np.float64)
        parts.append(_Part(y - y.mean() if y.size else y, dt, t0, droop))
    return parts


def _phasor(part: _Part, frequency: float) -> complex:
    """``p`` in ``Re(p * exp(2j pi f t))`` that fits best, as a Hann-weighted least-squares fit.

    Fitting offset, sine and cosine together makes the result exact for a sine even if the
    window holds a broken number of cycles; the weights suppress harmonics.
    """
    n = part.y.size
    if n < 4:
        return complex(_NAN, _NAN)
    angle = 2.0 * np.pi * frequency * (part.t0 + np.arange(n) * part.dt)
    basis = np.stack((np.ones(n), np.cos(angle), np.sin(angle)))
    weighted = basis * np.hanning(n + 2)[1:-1]
    solution = np.linalg.lstsq(weighted @ basis.T, weighted @ part.y, rcond=1e-12)[0]
    return complex(solution[1], -solution[2]) / part.droop


def _usable(a: Trace, b: Trace, frequency: float, cycles: float) -> bool:
    if len(a.y) < 4 or len(b.y) < 4 or not (a.dt > 0 and b.dt > 0 and frequency > 0):
        return False
    start, stop = _overlap(a, b)
    return (stop - start) * frequency >= cycles and frequency * max(a.dt, b.dt) < 0.5


def phase_by_spectrum(a: Trace, b: Trace, frequency: float | None = None) -> PhaseResult:
    """Phase, delay and amplitude ratio of ``b`` against ``a`` at one frequency.

    ``frequency`` defaults to the strongest component of ``a``.  An error in it cancels
    because both traces are evaluated over the same time window.  At least one cycle must lie
    in the part that the traces have in common.
    """
    if frequency is None:
        frequency = estimate_frequency(a.y, a.dt)
    if not math.isfinite(frequency) or not _usable(a, b, frequency, 1.0 - 1e-6):
        return PhaseResult()
    part_a, part_b = _prepare((a, b), *_overlap(a, b), frequency)
    first, second = _phasor(part_a, frequency), _phasor(part_b, frequency)
    if not abs(first) > 1e-12 * _magnitude(a):
        return PhaseResult(frequency)
    if not abs(second) > 1e-12 * _magnitude(b):
        return PhaseResult(frequency, ratio=0.0)
    relation = second / first
    phase = wrap_degrees(math.degrees(math.atan2(relation.imag, relation.real)))
    delay = _wrap_delay(-phase / 360.0 / frequency, 1.0 / frequency)
    return PhaseResult(frequency, phase, delay, abs(relation))


def _magnitude(trace: Trace) -> float:
    y, _ = fill_nonfinite(as_float(trace.y))
    return float(max(abs(np.min(y)), abs(np.max(y))))


def coherence(a: Trace, b: Trace, frequency: float | None = None, segments: int = 16) -> float:
    """Magnitude-squared coherence at one frequency, 0 (unrelated) ... 1 (linear relation).

    Averaged over up to ``segments`` parts of the common time window with at least 3 cycles
    each; ``nan`` if the traces are too short for two of them.  Unrelated signals read about
    1 / number of segments.
    """
    if frequency is None:
        frequency = estimate_frequency(a.y, a.dt)
    if not math.isfinite(frequency) or not _usable(a, b, frequency, 6.0):
        return _NAN
    parts = _prepare((a, b), *_overlap(a, b), frequency)
    duration = min(p.y.size * p.dt for p in parts)
    count = min(max(2, int(segments)), int(duration * frequency / 3.0))
    if count < 2:
        return _NAN
    lines = []
    for part in parts:
        length = int(duration / count / part.dt)
        starts = np.round(np.arange(count) * duration / count / part.dt).astype(np.int64)
        starts = np.minimum(starts, part.y.size - length)
        t = part.t0 + (starts[:, None] + np.arange(length)) * part.dt
        blocks = part.y[starts[:, None] + np.arange(length)]
        window = np.hanning(length + 2)[1:-1]
        blocks = blocks - (blocks @ window / window.sum())[:, None]
        lines.append(np.sum(window * blocks * np.exp(-2j * np.pi * frequency * t), axis=1))
    power = float(np.sum(np.abs(lines[0]) ** 2) * np.sum(np.abs(lines[1]) ** 2))
    if not power > 0:
        return _NAN
    return min(1.0, float(abs(np.vdot(lines[0], lines[1])) ** 2) / power)


def estimate_frequency(y: np.ndarray, dt: float) -> float:
    """Frequency in Hz of the strongest spectral line of ``y``; ``nan`` if nothing stands out.

    The peak of a Hann-windowed spectrum, refined by the phase advance between the two halves
    of the record.  Uses up to 4 M samples.
    """
    y, _ = fill_nonfinite(as_float(y)[: 1 << 22])
    n = y.size
    if n < 16 or not dt > 0:
        return _NAN
    y = y - y.mean(dtype=np.float64).astype(y.dtype)
    size = scipy.fft.next_fast_len(n, real=True)
    spectrum = np.abs(scipy.fft.rfft(y * np.hanning(n).astype(y.dtype), size))
    first = 2  # the window spreads any rest of DC over the lowest bins
    peak = first + int(np.argmax(spectrum[first:]))
    if not spectrum[peak] > 6.0 * float(np.median(spectrum[first:])) or peak >= spectrum.size - 1:
        return _NAN
    with np.errstate(divide="ignore"):
        left, centre, right = np.log(spectrum[peak - 1 : peak + 2].astype(np.float64))
    curvature = left - 2 * centre + right
    shift = 0.5 * (left - right) / curvature if curvature < 0 and math.isfinite(curvature) else 0.0
    frequency = (peak + min(0.5, max(-0.5, shift))) / (size * dt)
    half = n // 2
    if half * dt * frequency < 4:
        return frequency
    probe = Trace("", y, dt)
    parts = [
        _prepare((probe,), start, start + (half - 1) * dt, frequency)[0] for start in (0.0, (n - half) * dt)
    ]
    advance = _phasor(parts[1], frequency) * _phasor(parts[0], frequency).conjugate()
    centre_distance = parts[1].t0 - parts[0].t0
    return frequency + math.atan2(advance.imag, advance.real) / (2 * math.pi * centre_distance)


# --------------------------------------------------------------------------------------
# By edges
# --------------------------------------------------------------------------------------


def _rhythm(times: np.ndarray) -> float:
    """Period of edges that come at regular intervals, else ``nan``."""
    intervals = np.diff(times)
    if intervals.size == 0:
        return _NAN
    typical = float(np.median(intervals))
    return typical if float(np.median(np.abs(intervals - typical))) < 0.05 * typical else _NAN


def edge_delay(first: np.ndarray, second: np.ndarray) -> float:
    """Mean delay in seconds from edges at ``first`` to the nearest edges at ``second``.

    For periodic edges the result is the circular mean and lies within half a period; if the
    two trains have unrelated frequencies it is ``nan``.  For irregular edges it is the mean
    without outliers, which come from edges that have a partner outside the record.
    """
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if first.size == 0 or second.size == 0:
        return _NAN
    # Start from the slower train, so that a clock and its divided version pair up.
    swap = first.size > second.size
    few, many = (second, first) if swap else (first, second)
    after = np.searchsorted(many, few)
    left, right = many[np.maximum(after - 1, 0)], many[np.minimum(after, many.size - 1)]
    nearest = np.where(np.abs(right - few) < np.abs(left - few), right, left) - few
    if swap:
        nearest = -nearest
    period = _rhythm(many)
    if math.isfinite(period):
        turns = np.exp(2j * np.pi * nearest / period)
        resultant = complex(turns.mean())
        if few.size >= 4 and abs(resultant) < 0.5:
            return _NAN
        centre = math.atan2(resultant.imag, resultant.real) / (2 * math.pi) * period
        # Linear mean around the circular one: free of its bias for a skewed spread.
        rest = nearest - centre
        centre += float(np.mean(rest - period * np.rint(rest / period)))
        return _wrap_delay(centre, period)
    centre = float(np.median(nearest))
    deviation = np.abs(nearest - centre)
    return float(np.mean(nearest[deviation <= 5.0 * np.median(deviation)]))


def phase_by_edges(a: Trace, b: Trace) -> PhaseResult:
    """Phase, delay and AC amplitude ratio from the rising edges of two signals of equal frequency."""
    from scopestudio.dsp.measurements import measure

    frequency = measure("freq", a)
    return PhaseResult(
        frequency, measure("phase_rr", a, b), measure("delay_rr", a, b), measure("ratio_linear", a, b)
    )


# --------------------------------------------------------------------------------------
# By correlation
# --------------------------------------------------------------------------------------


def delay_by_correlation(a: Trace, b: Trace) -> float:
    """Shift in seconds at which ``b`` resembles ``a`` most; positive if ``b`` is later.

    Works for any waveform, also without edges or period.  For periodic signals the smallest
    of the equivalent shifts is preferred.  ``nan`` if the correlation
    coefficient stays below 0.1 or if less than a quarter of the records would overlap.
    Records above 65536 samples are first compared at reduced resolution, then again at full
    resolution around the part with the most energy.
    """
    if len(a.y) < 4 or len(b.y) < 4 or not (a.dt > 0 and b.dt > 0):
        return _NAN
    start, stop = _overlap(a, b)
    if not stop > start:
        return _NAN
    cut_a, cut_b = a.slice(start, stop), b.slice(start, stop)
    ya, _ = fill_nonfinite(as_float(cut_a.y))
    yb, _ = fill_nonfinite(as_float(cut_b.y))
    skew = cut_b.t0 - cut_a.t0
    if not math.isclose(a.dt, b.dt, rel_tol=1e-9):
        yb = linear_resample(yb, cut_b.t0, b.dt, cut_a.t0 + np.arange(ya.size) * a.dt)
        skew = 0.0
    n = min(ya.size, yb.size)
    if n < 4:
        return _NAN
    ya, yb = ya[:n], yb[:n]
    factor = math.ceil(n / _MAX_SAMPLES)
    blocks = n // factor
    coarse_a, coarse_b = (
        y[: blocks * factor].reshape(blocks, factor).mean(axis=1, dtype=np.float64) for y in (ya, yb)
    )
    lag = _best_lag(coarse_a - coarse_a.mean(), coarse_b - coarse_b.mean())
    if factor > 1 and math.isfinite(lag):
        energy = np.cumsum((coarse_a - coarse_a.mean()) ** 2)
        width = _MAX_SAMPLES // factor
        at = int(np.argmax(energy[width:] - energy[:-width])) * factor if blocks > width else 0
        shift = round(lag * factor)
        at = min(max(at, -shift, 0), n - _MAX_SAMPLES - max(shift, 0))
        if at >= max(0, -shift):
            fine_a = ya[at : at + _MAX_SAMPLES].astype(np.float64)
            fine_b = yb[at + shift : at + shift + _MAX_SAMPLES].astype(np.float64)
            fine = _best_lag(fine_a - fine_a.mean(), fine_b - fine_b.mean(), 2 * factor)
            return (shift + fine) * a.dt + skew
    return lag * factor * a.dt + skew


def _best_lag(a: np.ndarray, b: np.ndarray, limit: int | None = None) -> float:
    """Lag in samples with the highest correlation coefficient, interpolated.

    The coefficient is formed anew for the overlapping part at every lag.  It is therefore
    exactly 1 at the true lag, where a plain correlation is pulled towards zero lag.
    At least a quarter of the samples must overlap.
    """
    n = a.size
    size = scipy.fft.next_fast_len(2 * n, real=True)
    circular = scipy.fft.irfft(np.conj(scipy.fft.rfft(a, size)) * scipy.fft.rfft(b, size), size)
    reach = min(n - max(4, n // 4), n - 1 if limit is None else limit)
    if reach < 1:
        return _NAN
    lags = np.arange(-reach, reach + 1)
    overlap = n - np.abs(lags)
    start_a, start_b = np.maximum(-lags, 0), np.maximum(lags, 0)

    def total(values: np.ndarray, start: np.ndarray) -> np.ndarray:
        running = np.append(0.0, np.cumsum(values))
        return running[start + overlap] - running[start]

    sum_a, sum_b = total(a, start_a), total(b, start_b)
    power_a = total(a * a, start_a) - sum_a**2 / overlap
    power_b = total(b * b, start_b) - sum_b**2 / overlap
    # A part without signal has rounding errors only; its coefficient would be arbitrary.
    floor = 1e-9 * math.sqrt(float(np.max(power_a)) * float(np.max(power_b)))
    norm = np.sqrt(np.maximum(power_a, 0.0) * np.maximum(power_b, 0.0))
    values = (circular[lags % size] - sum_a * sum_b / overlap) / np.maximum(norm, floor or 1.0)
    best = int(np.argmax(values * (1.0 - 0.5 * np.abs(lags) / n)))
    if not values[best] > max(0.1, 6.0 / math.sqrt(overlap[best])):
        return _NAN
    return float(lags[0]) + _peak_position(values, best)


def _peak_position(values: np.ndarray, best: int) -> float:
    """Vertex of a parabola through the top 5 % of the peak at index ``best``.

    For slow signals the peak is so flat that the largest value alone is a matter of noise.
    """
    position = float(best)
    for _ in range(2):
        at = round(position)
        below = values < 0.95 * values[at]
        reach = min(at, values.size - 1 - at, 1000)
        near = np.flatnonzero(below[at - reach : at + reach + 1]) - reach
        w = max(1, int(np.min(np.abs(near))) - 1) if near.size else reach
        if reach < 1:
            return position
        j = np.arange(-w, w + 1, dtype=np.float64)
        part = values[at - w : at + w + 1]
        s0, s2, s4 = j.size, float(np.sum(j**2)), float(np.sum(j**4))
        curve = (s0 * float(np.sum(j**2 * part)) - s2 * float(np.sum(part))) / (s0 * s4 - s2 * s2)
        if not curve < 0:
            return position
        shift = -float(np.sum(j * part)) / s2 / (2 * curve)
        position = at + min(float(w), max(-float(w), shift))
    return position


# --------------------------------------------------------------------------------------
# XY display
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LissajousResult:
    """Ellipse seen in the XY display.  ``phase_deg`` is that of y against x, see the module notes."""

    phase_deg: float = _NAN
    ratio: float = _NAN  # height / width of the figure
    correlation: float = _NAN  # -1 ... 1, the cosine of the phase for clean sines
    roundness: float = _NAN  # 1 for an undistorted ellipse, lower with noise or harmonics


def lissajous(x: np.ndarray, y: np.ndarray) -> LissajousResult:
    """Phase between two sines of equal frequency from their XY figure alone.

    Reading the zero crossings of the ellipse, as one does on a tube screen, gives neither the
    sign nor a usable value near 0 and 180 degrees.  This fits ``y`` to ``x`` (cosine) and to the
    change of ``x`` across about a quarter cycle (sine).  About one cycle should be visible.
    """
    x, _ = fill_nonfinite(as_float(x))
    y, _ = fill_nonfinite(as_float(y))
    n = min(x.size, y.size)
    if n < 8:
        return LissajousResult()
    count, step = n, math.ceil(n / _MAX_SAMPLES)
    if step > 1:
        # As in _prepare: blocks for slow signals, which keep 8 points per cycle, else the middle.
        start = (n - _MAX_SAMPLES) // 2
        middle = slice(start, start + _MAX_SAMPLES)
        if estimate_frequency(x[middle], 1.0) * step > 1.0 / 8.0:
            count = _MAX_SAMPLES
            x, y = x[middle], y[middle]
        else:
            count = n // step
            x, y = (v[: count * step].reshape(count, step).mean(axis=1, dtype=np.float64) for v in (x, y))
    x, y = x[:count].astype(np.float64), y[:count].astype(np.float64)
    x, y = x - x.mean(), y - y.mean()
    size_x, size_y = float(x.std()), float(y.std())
    if not (size_x > 0 and size_y > 0):
        return LissajousResult()
    lag = 1
    # Above a quarter of the sample rate a span of two samples exceeds half a cycle already.
    fast = float(np.mean((x[1:] - x[:-1]) ** 2)) > 2.0 * size_x**2
    while not fast and 4 * lag < count // 2:
        spread = float(np.mean((x[2 * lag :] - x[: -2 * lag]) ** 2))
        if spread >= 2.0 * size_x**2:  # the ends of the span are uncorrelated: a quarter cycle
            break
        lag *= 2
    inner_x, inner_y = x[lag:-lag], y[lag:-lag]
    total = float(inner_y.var())
    if not (total > 0 and inner_x.std() > 0):
        return LissajousResult()
    # For x = cos(wt), x(t+lag) + x(t-lag) = 2 cos(w lag) x and x(t+lag) - x(t-lag) = -2 sin(w lag) sin(wt).
    # Fitting y to x and to that difference is exact for any number of cycles, whole or not.
    ones = np.ones_like(inner_x)
    after, before = x[2 * lag :], x[: -2 * lag]
    (double_cosine, _), *_ = np.linalg.lstsq(np.column_stack((inner_x, ones)), after + before)
    half_span = math.acos(max(-1.0, min(1.0, float(double_cosine) / 2)))
    (along, across, _), *_ = np.linalg.lstsq(np.column_stack((inner_x, after - before, ones)), inner_y)
    residue = inner_y - along * inner_x - across * (after - before)
    explained = max(0.0, 1.0 - float(residue.var()) / total)
    phase = math.atan2(2.0 * float(across) * math.sin(half_span), float(along))
    return LissajousResult(
        wrap_degrees(math.degrees(phase)),
        size_y / size_x,
        float(np.corrcoef(inner_x, inner_y)[0, 1]),
        math.sqrt(explained),
    )
