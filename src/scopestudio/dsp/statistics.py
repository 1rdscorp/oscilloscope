# SPDX-License-Identifier: GPL-3.0-or-later
"""Statistics of repeated measurements: running and windowed moments, histogram, trend."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

_NAN = math.nan


class RunningStats:
    """Count, mean, σ, minimum, maximum and last value of a stream of numbers.

    Uses Welford's update (and its pairwise form for blocks), which stays accurate when the
    spread is tiny compared with the mean, as for a crystal frequency.  σ is the sample
    standard deviation (n - 1) and is NaN below two values.  Values that are not finite mean
    "not measurable"; they only increase :attr:`skipped`.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.skipped = 0
        self.last = _NAN
        self._mean = 0.0
        self._m2 = 0.0
        self._min = math.inf
        self._max = -math.inf

    def add(self, value: float) -> None:
        value = float(value)
        if not math.isfinite(value):
            self.skipped += 1
            return
        self.count += 1
        delta = value - self._mean
        self._mean += delta / self.count
        self._m2 += delta * (value - self._mean)
        self._min = min(self._min, value)
        self._max = max(self._max, value)
        self.last = value

    def add_many(self, values: np.ndarray) -> None:
        """Add a block, e.g. the periods of all cycles in one record."""
        block = np.asarray(values, dtype=np.float64).reshape(-1)
        good = block[np.isfinite(block)]
        self.skipped += block.size - good.size
        if good.size == 0:
            return
        mean = float(good.mean())
        self._combine(
            good.size, mean, float(np.sum((good - mean) ** 2)), float(good.min()), float(good.max())
        )
        self.last = float(good[-1])

    def merge(self, other: RunningStats) -> None:
        """Include everything ``other`` has seen, as if it had been added after our values."""
        self.skipped += other.skipped
        if other.count:
            self._combine(other.count, other._mean, other._m2, other._min, other._max)
            self.last = other.last

    def _combine(self, count: int, mean: float, m2: float, low: float, high: float) -> None:
        total = self.count + count
        delta = mean - self._mean
        self._m2 += m2 + delta * delta * self.count * count / total
        self._mean += delta * count / total
        self.count = total
        self._min = min(self._min, low)
        self._max = max(self._max, high)

    @property
    def mean(self) -> float:
        return self._mean if self.count else _NAN

    @property
    def variance(self) -> float:
        return self._m2 / (self.count - 1) if self.count > 1 else _NAN

    @property
    def std(self) -> float:
        return math.sqrt(self.variance) if self.count > 1 else _NAN

    @property
    def min(self) -> float:
        return self._min if self.count else _NAN

    @property
    def max(self) -> float:
        return self._max if self.count else _NAN

    @property
    def span(self) -> float:
        """Maximum minus minimum."""
        return self._max - self._min if self.count else _NAN


class WindowedStats:
    """The figures of :class:`RunningStats` over the latest ``window`` values only.

    They are computed from the stored values, so nothing drifts however long it runs.
    """

    def __init__(self, window: int = 100) -> None:
        self.window = max(1, int(window))
        self._data = np.empty(self.window)
        self.reset()

    def reset(self) -> None:
        self._total = 0
        self.skipped = 0
        self._cache: RunningStats | None = None

    def add(self, value: float) -> None:
        value = float(value)
        if not math.isfinite(value):
            self.skipped += 1
            return
        self._data[self._total % self.window] = value
        self._total += 1
        self._cache = None

    def add_many(self, values: np.ndarray) -> None:
        block = np.asarray(values, dtype=np.float64).reshape(-1)
        good = block[np.isfinite(block)]
        self.skipped += block.size - good.size
        kept = good[-self.window :]
        start = self._total + good.size - kept.size
        self._data[(start + np.arange(kept.size)) % self.window] = kept
        self._total += good.size
        self._cache = None

    @property
    def values(self) -> np.ndarray:
        """The stored values, oldest first (copy)."""
        if self._total <= self.window:
            return self._data[: self._total].copy()
        return np.roll(self._data, -(self._total % self.window))

    def _stats(self) -> RunningStats:
        if self._cache is None:
            self._cache = RunningStats()
            self._cache.add_many(self.values)
        return self._cache

    @property
    def count(self) -> int:
        return min(self._total, self.window)

    @property
    def last(self) -> float:
        return float(self._data[(self._total - 1) % self.window]) if self._total else _NAN

    @property
    def mean(self) -> float:
        return self._stats().mean

    @property
    def variance(self) -> float:
        return self._stats().variance

    @property
    def std(self) -> float:
        return self._stats().std

    @property
    def min(self) -> float:
        return self._stats().min

    @property
    def max(self) -> float:
        return self._stats().max

    @property
    def span(self) -> float:
        return self._stats().span


class Histogram(NamedTuple):
    """``counts[i]`` values lie between ``edges[i]`` and ``edges[i + 1]``."""

    counts: np.ndarray
    edges: np.ndarray

    @property
    def centers(self) -> np.ndarray:
        return (self.edges[:-1] + self.edges[1:]) / 2 if self.edges.size else self.edges

    @property
    def mode(self) -> float:
        """Centre of the fullest bin."""
        return float(self.centers[int(np.argmax(self.counts))]) if self.counts.size else _NAN


_MIN_BINS, _MAX_BINS = 10, 200


def histogram(values: np.ndarray, bins: int = 0, limits: tuple[float, float] | None = None) -> Histogram:
    """Histogram of the finite ``values``.

    ``bins = 0`` picks the bin width with the Freedman-Diaconis rule, limited to 10 ... 200
    bins.  If the values lie on a coarse grid (ADC codes, sample-spaced times) the automatic
    width is a whole multiple of the grid step with the grid in the bin centres, because any
    other width shows a comb that is not in the data.  ``limits`` restricts the range.
    """
    data = np.asarray(values, dtype=np.float64).reshape(-1)
    data = data[np.isfinite(data)]
    if limits is not None and limits[1] > limits[0]:
        low, high = float(limits[0]), float(limits[1])
        data = data[(data >= low) & (data <= high)]
    else:
        limits = None
        low, high = (float(data.min()), float(data.max())) if data.size else (0.0, 0.0)
    if data.size == 0:
        return Histogram(np.zeros(0, dtype=np.int64), np.zeros(0))
    # Below this span the bin borders would no longer be distinct numbers.
    resolution = max(abs(low), abs(high)) * 1e-13 + 1e-300
    if high - low <= resolution * _MAX_BINS:
        half = max(abs(low) * 1e-6, resolution * _MAX_BINS, 1e-30)
        return Histogram(np.array([data.size]), np.array([low - half, high + half]))
    if bins > 0:
        edges = np.linspace(low, high, int(bins) + 1)
    else:
        edges = _automatic_edges(data, low, high, aligned=limits is None)
    counts, edges = np.histogram(data, edges)
    return Histogram(counts, edges)


def _automatic_edges(data: np.ndarray, low: float, high: float, aligned: bool) -> np.ndarray:
    span = high - low
    q25, q75 = np.percentile(data, (25, 75))
    width = 2.0 * (q75 - q25) / data.size ** (1 / 3)
    width = min(max(width, span / _MAX_BINS), span / _MIN_BINS)
    step = grid_step(np.unique(data), span / _MAX_BINS) if aligned else 0.0
    if step > 0:
        width = step * max(1, round(width / step))
        low -= step / 2
        return low + width * np.arange(math.ceil((high - low) / width + 1e-6) + 1)
    return np.linspace(low, high, math.ceil(span / width - 1e-9) + 1)


def grid_step(ordered: np.ndarray, coarsest: float) -> float:
    """Spacing of the uniform grid that all ``ordered`` (ascending) values lie on.

    0 if there is no such grid, or if it is finer than ``coarsest``.  Finds the ADC step of
    quantised data.
    """
    if ordered.size < 2:
        return 0.0
    gaps = np.diff(ordered)
    gaps = gaps[gaps > 1e-3 * coarsest]  # equal but for rounding
    step = float(gaps.min()) if gaps.size else 0.0
    if step < coarsest:
        return 0.0
    multiples = gaps / step
    return step if np.all(np.abs(multiples - np.rint(multiples)) < 0.01) else 0.0


class TrendBuffer:
    """The latest ``capacity`` pairs of (time in seconds, value) for a trend graph.

    NaN values are stored: they show as gaps, which is what a lost signal looks like.
    """

    def __init__(self, capacity: int = 10_000) -> None:
        self.capacity = max(1, int(capacity))
        # Twice the room makes the copy at the wrap-around rare: O(1) per value on average.
        self._data = np.empty((2, 2 * self.capacity))
        self._stop = 0

    def __len__(self) -> int:
        return min(self._stop, self.capacity)

    def clear(self) -> None:
        self._stop = 0

    def add(self, time_s: float, value: float) -> None:
        if self._stop == self._data.shape[1]:
            self._data[:, : self.capacity] = self._data[:, self.capacity :]
            self._stop = self.capacity
        self._data[:, self._stop] = time_s, value
        self._stop += 1

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Copies ``(times, values)``, oldest first."""
        t, v = self._data[:, self._stop - len(self) : self._stop].copy()
        return t, v
