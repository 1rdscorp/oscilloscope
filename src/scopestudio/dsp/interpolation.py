# SPDX-License-Identifier: GPL-3.0-or-later
"""Resampling between samples and reduction of long records for display.

Interpolators touch only the samples around the requested instants, so their cost depends on
the number of output points and not on the record length.  Times are seconds; sample ``i`` of
``y`` is at ``t0 + i * dt``.
"""

from __future__ import annotations

import math

import numpy as np

#: One-sided kernel length in samples.  With this window the pass band reaches 0.44 of the
#: sample rate and images are suppressed by about 60 dB.
SINC_HALF_WIDTH = 16
_KAISER_BETA = 6.0
_PHASES = 512


def _kernel_table() -> np.ndarray:
    """Kernel weights for ``_PHASES + 1`` positions between two samples, each summing to 1.

    Linear interpolation between neighbouring rows is exact to 2e-6 of the signal.
    """
    phase = np.arange(_PHASES + 1)[:, None] / _PHASES
    distance = phase - np.arange(1 - SINC_HALF_WIDTH, SINC_HALF_WIDTH + 1)
    inside = np.clip(1.0 - (distance / SINC_HALF_WIDTH) ** 2, 0.0, None)
    kernel = np.sinc(distance) * np.i0(_KAISER_BETA * np.sqrt(inside))
    return kernel / kernel.sum(axis=1, keepdims=True)


_KERNEL = _kernel_table()
_HALF_WAY = _KERNEL[_PHASES // 2]
_CHUNK = 1 << 15


def as_float(y: np.ndarray) -> np.ndarray:
    """One-dimensional float view of ``y``; float32 and float64 are not copied."""
    y = np.asarray(y)
    if y.dtype not in (np.float32, np.float64):
        y = y.astype(np.float64)
    return y.reshape(-1)


def fill_nonfinite(y: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Bridge NaN and infinite samples linearly so that recursive algorithms survive them.

    Returns ``(filled, bad)``.  ``bad`` is ``None``, and ``filled`` is ``y`` itself, if every
    sample is finite.  Gaps at the ends take the nearest good value; without any good sample
    the result is all zero.
    """
    with np.errstate(invalid="ignore", over="ignore"):
        if y.size == 0 or np.isfinite(np.add.reduce(y)):
            return y, None
    bad = ~np.isfinite(y)
    if not bad.any():
        return y, None
    good = np.flatnonzero(~bad)
    filled = y.copy()
    gaps = np.flatnonzero(bad)
    filled[gaps] = np.interp(gaps, good, y[good]) if good.size else 0.0
    return filled, bad


def is_constant(y: np.ndarray, low: float, high: float) -> bool:
    """Whether the extremes ``low`` and ``high`` of ``y`` differ by rounding errors at most."""
    relative = 1e-6 if y.dtype == np.float32 else 1e-12
    return not high - low > relative * max(abs(low), abs(high))


def _positions(n: int, t0: float, dt: float, t_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fractional sample positions clipped to the record, and the mask of points outside it.

    Positions that are a sample instant but for the rounding of ``t0 + i * dt`` become integers.
    """
    if not (math.isfinite(dt) and dt > 0):
        raise ValueError("dt must be positive")
    pos = (np.asarray(t_new, dtype=np.float64).reshape(-1) - t0) / dt
    pos = np.nan_to_num(pos, nan=-math.inf)
    outside = (pos < 0) | (pos > n - 1)
    clipped = np.clip(pos, 0.0, n - 1)
    nearest = np.rint(clipped)
    tolerance = 1e-7 + 1e-15 * max(abs(t0), abs(t0 + n * dt)) / dt
    outside &= np.abs(pos - nearest) > tolerance
    return np.where(np.abs(clipped - nearest) <= tolerance, nearest, clipped), outside


def _finish(out: np.ndarray, outside: np.ndarray, fill: float | None, dtype: np.dtype) -> np.ndarray:
    out = out.astype(dtype, copy=False)
    if fill is not None and outside.any():
        out[outside] = fill
    return out


def linear_resample(
    y: np.ndarray, t0: float, dt: float, t_new: np.ndarray, *, fill: float | None = None
) -> np.ndarray:
    """Values at ``t_new`` on straight lines between samples.

    Points outside the record take the end sample, or ``fill`` if given.  The result has the
    dtype of ``y`` (float32 or float64).
    """
    y = as_float(y)
    if y.size == 0:
        return np.full(np.size(t_new), math.nan if fill is None else fill, dtype=y.dtype)
    pos, outside = _positions(y.size, t0, dt, t_new)
    i = np.minimum(pos.astype(np.int64), max(y.size - 2, 0))
    j = np.minimum(i + 1, y.size - 1)
    frac = pos - i
    a, b = y[i].astype(np.float64), y[j].astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        out = np.where(frac == 0.0, a, np.where(frac == 1.0, b, a + (b - a) * frac))
    return _finish(out, outside, fill, y.dtype)


def sinc_resample(
    y: np.ndarray, t0: float, dt: float, t_new: np.ndarray, *, fill: float | None = None
) -> np.ndarray:
    """Band-limited (sin x / x) interpolation of ``y`` at the instants ``t_new``.

    A Kaiser-windowed sinc over 32 samples, normalised so that DC is reproduced exactly; at
    sample instants the sample itself is returned.  Beyond the ends the record is continued by
    point reflection, which keeps value and slope continuous.  Points outside the record take
    the end sample, or ``fill`` if given.  This interpolates only: when ``t_new`` is coarser
    than ``dt`` use :func:`decimate_minmax` instead.
    """
    y = as_float(y)
    n = y.size
    if n < 2:
        return linear_resample(y, t0, dt, t_new, fill=fill)
    pos, outside = _positions(n, t0, dt, t_new)
    out = np.empty(pos.size)
    for start in range(0, pos.size, _CHUNK):
        out[start : start + _CHUNK] = _sinc_chunk(y, pos[start : start + _CHUNK])
    return _finish(out, outside, fill, y.dtype)


def _sinc_chunk(y: np.ndarray, pos: np.ndarray) -> np.ndarray:
    n, half = y.size, SINC_HALF_WIDTH
    base = np.minimum(pos.astype(np.int64), n - 2)
    index = base[:, None] + np.arange(1 - half, half + 1)
    if base.min() < half - 1 or base.max() > n - half - 1:
        values = _reflected(y, index)
    else:
        values = y[index]
    phase = (pos - base) * _PHASES
    row = np.minimum(phase.astype(np.int64), _PHASES - 1)
    weights = _KERNEL[row]
    weights += (_KERNEL[row + 1] - weights) * (phase - row)[:, None]
    with np.errstate(invalid="ignore", over="ignore"):
        out = np.einsum("ij,ij->i", weights, values)
    on_sample = pos == np.rint(pos)  # also keeps NaN neighbours out
    out[on_sample] = y[pos[on_sample].astype(np.int64)]
    return out


def _reflected(y: np.ndarray, index: np.ndarray) -> np.ndarray:
    """``y[index]`` with the record continued by point reflection about its end samples."""
    n = y.size
    below, above = index < 0, index > n - 1
    inner = np.where(below, -index, np.where(above, 2 * (n - 1) - index, index))
    values = y[np.clip(inner, 0, n - 1)].astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        values = np.where(below, 2.0 * float(y[0]) - values, values)
        return np.where(above, 2.0 * float(y[-1]) - values, values)


def half_way(y: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Band-limited values of ``y`` half-way between the samples ``index`` and ``index + 1``.

    The interpolation of :func:`sinc_resample`, but several times faster for many values.  Above
    0.46 of the sample rate the values come out too small, at 0.485 by half.
    """
    n, half = y.size, SINC_HALF_WIDTH
    if 32 * index.size < n:
        near = index[..., None] + np.arange(1 - half, half + 1)
        inside = index.size == 0 or (index.min() >= half - 1 and index.max() < n - half)
        return (y[near] if inside else _reflected(y, near)) @ _HALF_WAY
    kind = np.result_type(y, np.float32)
    ends = _reflected(y, np.arange(1 - half, 0)), _reflected(y, np.arange(n, n + half - 1))
    longer = np.concatenate((ends[0], y, ends[1])).astype(kind)
    return np.convolve(longer, _HALF_WAY.astype(kind), "valid")[index]


def _minmax_at(y: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(invalid="ignore"):
        lo = np.minimum.reduceat(y, starts)
        hi = np.maximum.reduceat(y, starts)
        if np.isnan(lo).any():  # ignore missing samples unless a whole bucket is missing
            lo, hi = np.fmin.reduceat(y, starts), np.fmax.reduceat(y, starts)
    return lo, hi


def decimate_minmax(y: np.ndarray, buckets: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact minimum and maximum of ``buckets`` nearly equal, gapless parts of ``y``.

    Returns ``(index, lo, hi)``: bucket ``k`` covers the samples from ``index[k]`` up to the
    next index (or the end).  With no more samples than buckets every sample is its own
    bucket.  NaN samples are ignored; a bucket of nothing but NaN is NaN.
    """
    y = np.asarray(y).reshape(-1)
    if y.size <= max(1, int(buckets)):
        return np.arange(y.size), y.copy(), y.copy()
    count = max(1, int(buckets))
    index = np.arange(count, dtype=np.int64) * y.size // count
    return (index, *_minmax_at(y, index))


def decimate_window(
    y: np.ndarray, t0: float, dt: float, t_start: float, t_stop: float, columns: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Min/max per pixel column of the time window ``[t_start, t_stop)``.

    Returns ``(t, lo, hi)`` with the centre time of every column that holds a sample.  Column
    borders are fixed in time, so a trace does not shimmer while it is panned by whole pixels.
    If the window has fewer samples than columns, the samples themselves are returned together
    with one neighbour on each side, so that lines run on to the window border.
    """
    y = np.asarray(y).reshape(-1)
    columns = max(1, int(columns))
    empty = np.empty(0)
    if y.size == 0 or not t_stop > t_start or not dt > 0:
        return empty, y[:0].copy(), y[:0].copy()
    first = math.ceil((t_start - t0) / dt - 1e-9)
    last = math.ceil((t_stop - t0) / dt - 1e-9)
    if last - first <= columns:
        i0, i1 = min(max(first - 1, 0), y.size), min(max(last + 1, 0), y.size)
        part = y[i0:i1]
        return t0 + np.arange(i0, i0 + part.size) * dt, part.copy(), part.copy()
    width = (t_stop - t_start) / columns
    borders = np.ceil((t_start - t0 + np.arange(columns + 1) * width) / dt - 1e-9)
    borders = np.clip(borders, 0, y.size).astype(np.int64)
    used = np.flatnonzero(borders[1:] > borders[:-1])
    if used.size == 0:
        return empty, y[:0].copy(), y[:0].copy()
    lo, hi = _minmax_at(y[: borders[-1]], borders[used])
    return t_start + (used + 0.5) * width, lo, hi


def interleave_minmax(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One poly-line through a min/max decimated trace: up in even buckets, down in odd ones."""
    lo, hi = np.asarray(lo), np.asarray(hi)
    points = np.empty(2 * lo.size, dtype=np.result_type(lo, hi))
    points[0::4], points[1::4] = lo[0::2], hi[0::2]
    points[2::4], points[3::4] = hi[1::2], lo[1::2]
    return np.repeat(np.asarray(x), 2), points


def step_points(y: np.ndarray, t0: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Corner points ``(t, y)`` that draw every sample as a level held for one interval."""
    y = np.asarray(y).reshape(-1)
    borders = t0 + np.arange(y.size + 1) * dt
    return np.repeat(borders, 2)[1:-1], np.repeat(y, 2)
