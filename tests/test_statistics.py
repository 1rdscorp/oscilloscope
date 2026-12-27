# SPDX-License-Identifier: GPL-3.0-or-later
import math
import statistics as reference

import numpy as np
import pytest

from scopestudio.dsp.statistics import (
    Histogram,
    RunningStats,
    TrendBuffer,
    WindowedStats,
    grid_step,
    histogram,
)

pytestmark = pytest.mark.filterwarnings("error")

FIGURES = ("mean", "std", "variance", "min", "max", "last", "span")


def figures(stats) -> list[float]:
    return [getattr(stats, name) for name in FIGURES]


def test_running_stats_match_the_textbook():
    values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
    s = RunningStats()
    for v in values:
        s.add(v)
    assert (s.count, s.mean, s.min, s.max, s.last, s.span) == (8, 5.0, 2.0, 9.0, 9.0, 7.0)
    assert s.variance == pytest.approx(32 / 7)
    assert s.std == pytest.approx(math.sqrt(32 / 7))


def test_no_and_one_value():
    for s in (RunningStats(), WindowedStats(5)):
        assert s.count == 0 and all(math.isnan(v) for v in figures(s))
        s.add(3.0)
        assert (s.count, s.mean, s.min, s.max, s.last) == (1, 3.0, 3.0, 3.0, 3.0)
        assert math.isnan(s.std)


def test_running_stats_are_stable_for_a_tiny_spread_on_a_large_mean():
    # 10 MHz with 1 mHz spread: summing squares would lose every digit of the spread.
    rng = np.random.default_rng(1)
    offsets = np.round(rng.normal(0, 1e-3, 5000), 6)
    s = RunningStats()
    for v in 1e7 + offsets:
        s.add(v)
    exact = reference.stdev((1e7 + offsets).tolist())
    assert s.std == pytest.approx(exact, rel=1e-6)
    assert s.mean == pytest.approx(1e7 + offsets.mean(), abs=1e-7)


def test_unmeasurable_values_are_only_counted():
    s, w = RunningStats(), WindowedStats(10)
    for stats in (s, w):
        for v in (1.0, math.nan, 3.0, math.inf):
            stats.add(v)
        stats.add_many(np.array([math.nan, 5.0]))
        stats.add_many(np.array([math.nan]))
        assert stats.count == 3 and stats.skipped == 4 and stats.mean == 3.0 and stats.last == 5.0


def test_blocks_and_merging_equal_single_values():
    rng = np.random.default_rng(2)
    data = rng.normal(5, 2, 1000)
    single, blocks, left, right = (RunningStats() for _ in range(4))
    for v in data:
        single.add(v)
    for part in np.split(data, [1, 7, 7, 400]):
        blocks.add_many(part)
    left.add_many(data[:300])
    right.add_many(data[300:])
    left.merge(right)
    left.merge(RunningStats())
    for other in (blocks, left):
        assert other.count == 1000
        np.testing.assert_allclose(figures(other), figures(single), rtol=1e-12)


def test_reset():
    for s in (RunningStats(), WindowedStats(3)):
        s.add_many(np.array([1.0, math.nan]))
        s.reset()
        assert s.count == 0 and s.skipped == 0 and math.isnan(s.mean) and math.isnan(s.last)


@pytest.mark.parametrize("chunks", [[1] * 57, [3, 50, 4], [57], [10, 0, 47]])
def test_window_forgets_old_values(chunks):
    data = np.random.default_rng(3).normal(size=57)
    s = WindowedStats(10)
    for part in np.split(data, np.cumsum(chunks)[:-1]):
        s.add_many(part) if part.size != 1 else s.add(part[0])
    tail = data[-10:]
    np.testing.assert_array_equal(s.values, tail)
    assert s.count == 10 and s.last == tail[-1] and s.min == tail.min() and s.max == tail.max()
    assert s.mean == pytest.approx(tail.mean()) and s.std == pytest.approx(tail.std(ddof=1))


def test_window_result_follows_new_values():
    s = WindowedStats(2)
    s.add(1.0)
    assert s.mean == 1.0
    s.add(3.0)
    assert s.mean == 2.0
    s.add(5.0)
    assert s.mean == 4.0 and s.span == 2.0


# -- histogram -------------------------------------------------------------------------


def test_histogram_of_a_normal_distribution():
    data = np.random.default_rng(4).normal(10, 0.5, 20_000)
    counts, edges = histogram(data)
    assert counts.sum() == data.size and edges.size == counts.size + 1
    assert 10 <= counts.size <= 210
    assert histogram(data).mode == pytest.approx(10, abs=0.1)
    share = counts[(edges[:-1] > 9.5) & (edges[1:] < 10.5)].sum() / data.size
    assert share == pytest.approx(0.68, abs=0.05)


def test_histogram_of_adc_codes_has_no_comb():
    step = 0.0404
    codes = np.random.default_rng(5).integers(0, 23, 50_000)
    h = histogram(codes * step + 1.0)
    # Uniform codes: all bins but the last hold the same number of codes.
    assert h.counts[:-1].min() > 0.9 * h.counts[:-1].max()
    np.testing.assert_allclose((h.edges[0] - 1.0) / step, -0.5, atol=1e-6)
    assert h.counts.sum() == codes.size


@pytest.mark.parametrize("bins", [1, 7, 500])
def test_histogram_with_given_bins(bins):
    data = np.random.default_rng(6).uniform(-1, 1, 1000)
    h = histogram(data, bins)
    assert h.counts.size == bins and h.counts.sum() == 1000
    assert h.edges[0] == data.min() and h.edges[-1] == data.max()


def test_histogram_limits():
    h = histogram(np.arange(100.0), 10, limits=(0, 50))
    assert h.counts.sum() == 51 and h.edges[0] == 0 and h.edges[-1] == 50
    assert histogram(np.arange(100.0), 10, limits=(5, 5)).counts.sum() == 100  # empty range is ignored


@pytest.mark.parametrize("value", [0.0, 3.3, -1e9, 1e-20])
def test_histogram_of_a_constant(value):
    h = histogram(np.full(50, value))
    assert h.counts.tolist() == [50]
    assert h.edges[0] < value < h.edges[1]
    assert h.mode == pytest.approx(value, abs=1e-25)


@pytest.mark.parametrize("data", [[], [math.nan, math.inf]])
def test_histogram_of_nothing(data):
    h = histogram(np.array(data))
    assert isinstance(h, Histogram) and h.counts.size == 0 and math.isnan(h.mode) and h.centers.size == 0


def test_histogram_ignores_missing_values_and_survives_outliers():
    data = np.r_[np.random.default_rng(7).normal(0, 1e-3, 10_000), 1e3, math.nan]
    h = histogram(data)
    assert h.counts.sum() == 10_001 and h.counts.size <= 210


def test_grid_step():
    assert grid_step(np.array([0, 0, 0.5, 2.0, 3.5]), 0.1) == 0.5
    assert grid_step(np.array([0, 0.5, 1.2]), 0.1) == 0.0  # no common grid
    assert grid_step(np.array([0, 0.5]), 1.0) == 0.0  # finer than asked for
    assert grid_step(np.array([1.0]), 0.1) == 0.0


# -- trend -----------------------------------------------------------------------------


def test_trend_keeps_the_latest_values_in_order():
    trend = TrendBuffer(100)
    for i in range(1234):
        trend.add(i * 0.5, -float(i))
        assert len(trend) == min(i + 1, 100)
    t, v = trend.arrays()
    np.testing.assert_array_equal(t, np.arange(1134, 1234) * 0.5)
    np.testing.assert_array_equal(v, -np.arange(1134.0, 1234.0))


def test_trend_arrays_are_copies_and_gaps_are_kept():
    trend = TrendBuffer(3)
    trend.add(0.0, 1.0)
    trend.add(1.0, math.nan)
    t, v = trend.arrays()
    t[:] = 99
    assert math.isnan(v[1]) and trend.arrays()[0].tolist() == [0.0, 1.0]
    trend.clear()
    assert len(trend) == 0 and trend.arrays()[0].size == 0
