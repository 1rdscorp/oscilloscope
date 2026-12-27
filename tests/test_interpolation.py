# SPDX-License-Identifier: GPL-3.0-or-later
import math
import os
import time

import numpy as np
import pytest

from scopestudio.dsp.interpolation import (
    as_float,
    decimate_minmax,
    decimate_window,
    fill_nonfinite,
    interleave_minmax,
    linear_resample,
    sinc_resample,
    step_points,
)

pytestmark = pytest.mark.filterwarnings("error")
PATIENCE = 5 if os.environ.get("CI") else 1  # shared CI machines are slow and busy


def best_of(runs: int, function) -> float:
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times)


# -- resampling --------------------------------------------------------------------------


@pytest.mark.parametrize("f, tolerance", [(0.01, 5e-4), (0.1, 1e-3), (0.25, 1e-3), (0.4, 1e-3)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sinc_reconstructs_band_limited_signals(f, tolerance, dtype):
    n, t0, dt = 2000, -3e-6, 41.7e-9

    def signal(t):
        return 0.3 + np.sin(2 * np.pi * f * (t - t0) / dt + 0.7)

    y = signal(t0 + np.arange(n) * dt).astype(dtype)
    t_new = t0 + np.random.default_rng(1).uniform(50, n - 50, 3000) * dt
    out = sinc_resample(y, t0, dt, t_new)
    assert out.dtype == dtype
    np.testing.assert_allclose(out, signal(t_new), atol=tolerance)


@pytest.mark.parametrize("resample", [sinc_resample, linear_resample])
@pytest.mark.parametrize("n", [1, 2, 3, 20, 500])
def test_samples_are_reproduced_exactly(resample, n):
    y = np.random.default_rng(2).normal(size=n).astype(np.float32)
    for t0, dt in ((0.0, 1.0), (-1.234e-3, 1 / 24e6), (1e3, 1e-7)):
        np.testing.assert_array_equal(resample(y, t0, dt, t0 + np.arange(n) * dt), y)


def test_sinc_keeps_constants_exactly_and_ramps_nearly():
    t = np.linspace(0, 99, 997)
    np.testing.assert_allclose(sinc_resample(np.full(100, 4.2), 0, 1.0, t), 4.2, rtol=1e-12)
    np.testing.assert_allclose(sinc_resample(np.arange(100.0), 0, 1.0, t), t, atol=2e-3)  # ends included


def test_sinc_has_no_jump_at_the_ends_of_the_record():
    y = np.cos(2 * np.pi * np.arange(400) / 40 + 0.5) + 2
    t = np.linspace(0, 30, 3001)
    np.testing.assert_allclose(sinc_resample(y, 0, 1.0, t), np.cos(2 * np.pi * t / 40 + 0.5) + 2, atol=0.01)
    np.testing.assert_allclose(
        sinc_resample(y, 0, 1.0, 399 - t), np.cos(2 * np.pi * (399 - t) / 40 + 0.5) + 2, atol=0.01
    )


def test_linear_matches_numpy():
    rng = np.random.default_rng(3)
    y = rng.normal(size=300)
    t_new = rng.uniform(-20, 320, 5000)
    np.testing.assert_allclose(
        linear_resample(y, 0.0, 1.0, t_new), np.interp(t_new, np.arange(300), y), atol=1e-12
    )


@pytest.mark.parametrize("resample", [sinc_resample, linear_resample])
def test_points_outside_the_record(resample):
    y = np.array([1.0, 2.0, 4.0, 8.0])
    t = np.array([-5.0, 0.0, 3.0, 3.5, 1e9, math.inf, -math.inf])
    np.testing.assert_array_equal(resample(y, 0, 1.0, t), [1, 1, 8, 8, 8, 8, 1])
    filled = resample(y, 0, 1.0, t, fill=math.nan)
    np.testing.assert_array_equal(np.isnan(filled), [True, False, False, True, True, True, True])


@pytest.mark.parametrize("resample", [sinc_resample, linear_resample])
def test_resample_of_nothing(resample):
    assert np.isnan(resample(np.zeros(0), 0, 1.0, np.array([0.0, 1.0]))).all()
    assert resample(np.zeros(0), 0, 1.0, np.array([0.0]), fill=0.5).tolist() == [0.5]
    assert resample(np.ones(9), 0, 1.0, np.zeros(0)).size == 0
    assert math.isnan(resample(np.ones(9), 0, 1.0, np.array([math.nan]), fill=math.nan)[0])
    with pytest.raises(ValueError):
        resample(np.ones(9), 0, 0.0, np.zeros(1))


@pytest.mark.parametrize("resample, reach", [(sinc_resample, 16), (linear_resample, 1)])
def test_a_missing_sample_spoils_only_its_neighbourhood(resample, reach):
    y = np.ones(200)
    y[100], y[150] = math.nan, math.inf
    t = np.arange(0, 199, 0.5)
    bad = ~np.isfinite(resample(y, 0, 1.0, t))
    assert bad[200] and not bad[t < 100 - reach].any() and not bad[t > 150 + reach].any()
    assert not bad[t == 101]  # exact sample instants do not see the neighbour


def test_sinc_accepts_integers_and_many_points():
    y = np.random.default_rng(4).integers(0, 255, 5000).astype(np.uint8)
    t = np.linspace(0, 4999, 100_001)
    out = sinc_resample(y, 0, 1.0, t)
    np.testing.assert_allclose(out[::20][:5000], np.interp(t[::20], np.arange(5000), y)[:5000], atol=150)
    np.testing.assert_array_equal(sinc_resample(y, 0, 1.0, np.arange(5000.0)), y)


def test_sinc_speed():
    y = np.random.default_rng(5).normal(size=100_000).astype(np.float32)
    t = np.linspace(0.0500, 0.0501, 2000)
    assert best_of(60, lambda: sinc_resample(y, 0, 1e-6, t)) < 3e-3 * PATIENCE


# -- decimation ----------------------------------------------------------------------------


@pytest.mark.parametrize("n, buckets", [(1000, 100), (1001, 100), (1999, 1000), (77, 5), (10_007, 1)])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_minmax_covers_every_sample(n, buckets, dtype):
    y = np.random.default_rng(n).integers(0, 255, n).astype(dtype)
    index, lo, hi = decimate_minmax(y, buckets)
    assert index.size == buckets and index[0] == 0 and lo.dtype == dtype
    stops = np.append(index[1:], n)
    assert (stops - index).min() >= n // buckets and (stops - index).max() <= -(-n // buckets)
    for k in range(buckets):
        part = y[index[k] : stops[k]]
        assert lo[k] == part.min() and hi[k] == part.max()


def test_minmax_never_loses_a_glitch():
    for position in (0, 1, 499_999, 777_777, 999_999):
        y = np.zeros(1_000_000, np.float32)
        y[position] = 1
        assert decimate_minmax(y, 1920)[2].max() == 1


def test_minmax_of_short_and_empty_records():
    y = np.array([3.0, 1.0])
    index, lo, hi = decimate_minmax(y, 100)
    assert index.tolist() == [0, 1] and lo.tolist() == hi.tolist() == [3, 1]
    lo[0] = 9
    assert y[0] == 3
    assert decimate_minmax(np.zeros(0), 10)[0].size == 0
    assert decimate_minmax(y, 0)[1].tolist() == [1]


def test_minmax_ignores_missing_samples():
    y = np.arange(100.0)
    y[5] = math.nan
    y[20:30] = math.nan
    _, lo, hi = decimate_minmax(y, 10)
    assert lo[0] == 0 and hi[0] == 9
    assert math.isnan(lo[2]) and math.isnan(hi[2]) and lo[3] == 30


def test_minmax_speed():
    y = np.random.default_rng(6).normal(size=5_000_000).astype(np.float32)
    assert best_of(8, lambda: decimate_minmax(y, 2000)) < 25e-3 * PATIENCE


def test_window_columns_follow_time_not_samples():
    y = np.random.default_rng(7).normal(size=100_000)
    dt = 1e-6
    t, lo, hi = decimate_window(y, -0.05, dt, -0.01, 0.01, 500)
    assert t.size == 500 and t[0] == pytest.approx(-0.01 + 0.5 * 40e-6)
    np.testing.assert_array_equal(hi, y[40_000:60_000].reshape(500, 40).max(axis=1))
    # Panning by 7 pixels shifts the picture by exactly 7 columns.
    _, lo2, hi2 = decimate_window(y, -0.05, dt, -0.01 + 7 * 40e-6, 0.01 + 7 * 40e-6, 500)
    np.testing.assert_array_equal(lo2[:-7], lo[7:])
    np.testing.assert_array_equal(hi2[:-7], hi[7:])


def test_window_beyond_the_record_and_with_few_samples():
    y = np.arange(1000.0)
    t, lo, hi = decimate_window(y, 0.0, 1.0, -1000.0, 3000.0, 100)
    assert t.min() > 0 and t.max() < 1000 and lo.min() == 0 and hi.max() == 999
    t, lo, _ = decimate_window(y, 0.0, 1.0, 10.5, 14.5, 100)
    assert t.tolist() == [10, 11, 12, 13, 14, 15] and lo.tolist() == t.tolist()
    for window in ((5000.0, 6000.0), (-900.0, -100.0), (5.0, 5.0), (6.0, 5.0), (2000, 2001)):
        assert all(v.size <= 1 for v in decimate_window(y, 0.0, 1.0, *window, 10))
    assert decimate_window(np.zeros(0), 0, 1.0, 0, 1, 10)[0].size == 0


def test_interleaved_line_visits_all_extremes():
    x, y = interleave_minmax(np.array([0, 10, 20]), np.array([1.0, 2, 3]), np.array([4.0, 5, 6]))
    assert x.tolist() == [0, 0, 10, 10, 20, 20]
    assert y.tolist() == [1, 4, 5, 2, 3, 6]


def test_step_points():
    t, y = step_points(np.array([5.0, 7.0]), 1.0, 0.5)
    assert t.tolist() == [1.0, 1.5, 1.5, 2.0] and y.tolist() == [5, 5, 7, 7]
    assert step_points(np.zeros(0), 0.0, 1.0)[0].size == 0


# -- helpers --------------------------------------------------------------------------------


def test_fill_nonfinite():
    y = np.array([math.nan, 1.0, math.nan, math.inf, 4.0, -math.inf])
    filled, bad = fill_nonfinite(y)
    assert filled.tolist() == [1, 1, 2, 3, 4, 4]
    assert bad.tolist() == [True, False, True, True, False, True] and math.isnan(y[0])
    clean = np.ones(4)
    assert fill_nonfinite(clean)[0] is clean and fill_nonfinite(clean)[1] is None
    assert fill_nonfinite(np.full(3, math.nan))[0].tolist() == [0, 0, 0]
    huge = np.full(10, 1e38, np.float32)  # the sum overflows, the samples are fine
    assert fill_nonfinite(huge)[1] is None


def test_as_float_does_not_copy_floats():
    y = np.zeros(4, np.float32)
    assert np.shares_memory(as_float(y), y)
    assert as_float(np.array([1, 2], np.int16)).dtype == np.float64
