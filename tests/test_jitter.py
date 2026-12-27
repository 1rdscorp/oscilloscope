# SPDX-License-Identifier: GPL-3.0-or-later
"""Edge finding, jitter statistics, clock recovery and the eye diagram."""

from __future__ import annotations

import math

import numpy as np
import pytest

from scopestudio.core.types import Trace
from scopestudio.dsp import jitter as jt

FS = 24e6


def edges_to_wave(times, n, fs=FS, rise=4e-7, low=0.0, high=3.3, first_level=0):
    """Trapezoidal signal whose 50 % crossings are exactly at ``times`` (level toggles)."""
    t = np.arange(n) / fs
    k = np.searchsorted(times, t)  # edges before t
    padded = np.concatenate([[-np.inf], times, [np.inf]])
    sign_before = np.where((k + first_level) % 2 == 1, 1.0, -1.0)  # +1 high after edge k
    from_previous = (t - padded[k]) / rise  # 0 at the crossing, 0.5 at the end of the ramp
    from_next = (padded[k + 1] - t) / rise
    level = 0.5 + sign_before * np.minimum(np.minimum(from_previous, from_next), 0.5)
    return low + (high - low) * level


def nrz(bits, ui, fs=FS, rise=4e-8, jitter=None, delay=1e-6, noise=0.0, seed=0, low=0.0, high=3.3):
    """(trace, crossing times) of an NRZ signal; bit ``k`` starts at ``delay + k * ui``."""
    change = np.flatnonzero(np.diff(bits)) + 1
    times = delay + change * ui
    if jitter is not None:
        times = times + jitter[: len(times)]
    n = int((delay + len(bits) * ui) * fs)
    y = edges_to_wave(times, n, fs, rise, low, high, int(bits[0]))
    y += np.random.default_rng(seed).normal(0, noise, n) if noise else 0.0
    return Trace("CH1", y, 1 / fs), times


# ------------------------------------------------------------------ levels and edges


def test_two_levels_of_a_square_wave_ignore_overshoot_and_noise():
    rng = np.random.default_rng(1)
    y = np.tile(np.r_[np.full(45, 3.0), np.full(45, 1.0)], 100) + rng.normal(0, 0.02, 9000)
    y[::90] = 4.0
    low, high = jt.two_levels(y)
    assert low == pytest.approx(1.0, abs=0.02) and high == pytest.approx(3.0, abs=0.02)


def test_two_levels_of_a_sine_are_its_extremes():
    y = 2 * np.sin(np.linspace(0, 40, 10_000))
    assert jt.two_levels(y) == pytest.approx((-2, 2), abs=1e-3)


def test_two_levels_of_degenerate_data():
    assert np.isnan(jt.two_levels(np.empty(0))).all()
    assert np.isnan(jt.two_levels(np.full(5, np.nan))).all()
    assert jt.two_levels(np.full(5, 7.0)) == (7.0, 7.0)
    assert jt.two_levels(np.array([np.nan, 1.0, 2.0])) == pytest.approx((1, 2))


def test_edges_are_interpolated_and_alternate():
    y = np.array([0.0, 0.0, 1.0, 1.0, 0.25, 0.0, 0.0, 0.8, 1.0])
    position, rising = jt.find_edges(y, 0.5, 0.2)
    np.testing.assert_allclose(position, [1.5, 3 + 0.5 / 0.75, 6 + 0.5 / 0.8])
    assert rising.tolist() == [True, False, True]


def test_hysteresis_rejects_noise_and_runts():
    #       below .4  mid   above   dips but not below .4       real fall
    y = np.array([0.0, 0.45, 0.55, 0.45, 1.0, 0.45, 0.9, 1.0, 0.0])
    position, rising = jt.find_edges(y, 0.5, 0.2)
    assert rising.tolist() == [True, False]
    assert position[0] == pytest.approx(0.5 * (1.5 + (3 + 0.05 / 0.55)))  # middle of the chatter
    assert position[1] == pytest.approx(7.5)


def test_no_edges_in_flat_short_or_foreign_data():
    for y in (np.empty(0), np.ones(1), np.ones(100), np.full(100, np.nan)):
        assert len(jt.find_edges(y)[0]) == 0
    assert len(jt.find_edges(np.sin(np.arange(100.0)), threshold=5.0)[0]) == 0


def test_edges_agree_with_a_plain_state_machine():
    rng = np.random.default_rng(3)
    y = np.cumsum(rng.normal(size=5000))
    y -= y.mean()
    state, expected = None, []
    for v in y:
        new = True if v >= 1 else False if v <= -1 else state
        if state is not None and new != state:
            expected.append(new)
        state = new
    position, rising = jt.find_edges(y, 0.0, 2.0)
    assert rising.tolist() == expected
    k = np.floor(position).astype(int)
    assert np.all(np.diff(position) > 0) and np.all(np.abs(y[k]) < 5)


def test_edge_times_use_the_time_axis():
    t = -1e-3 + np.arange(2000) * 1e-6
    trace = Trace("CH1", np.sin(2 * np.pi * 5000 * t), 1e-6, t[0])
    np.testing.assert_allclose(jt.edge_times(trace), np.arange(-4, 5) * 2e-4, atol=1e-9)
    np.testing.assert_allclose(jt.edge_times(trace, "falling"), np.arange(-5, 5) * 2e-4 + 1e-4, atol=1e-9)
    assert len(jt.edge_times(trace, "both")) == 19
    with pytest.raises(ValueError, match="slope"):
        jt.edge_times(trace, "up")


# ------------------------------------------------------------------ jitter


def clock_edges(n=20_000, period=1e-5, sigma=5e-9, seed=0):
    return np.arange(n) * period + np.random.default_rng(seed).normal(0, sigma, n)


def test_statistics_of_independent_edge_noise():
    """White edge noise s gives s in TIE, sqrt(2) s in the period, sqrt(6) s cycle to cycle."""
    t = clock_edges()
    assert jt.tie(t).rms == pytest.approx(5e-9, rel=0.02)
    assert jt.period_jitter(t).rms == pytest.approx(math.sqrt(2) * 5e-9, rel=0.02)
    assert jt.cycle_to_cycle(t).rms == pytest.approx(math.sqrt(6) * 5e-9, rel=0.02)
    assert jt.period_jitter(t, cycles=10).rms == pytest.approx(math.sqrt(2) * 5e-9, rel=0.02)
    assert jt.period_jitter(t, cycles=10).mean == pytest.approx(1e-4, rel=1e-6)


def test_exact_values():
    r = jt.period_jitter(np.array([0.0, 1.0, 2.5, 3.0]))
    np.testing.assert_allclose(r.values, [1.0, 1.5, 0.5])
    np.testing.assert_allclose(r.times, [1.0, 2.5, 3.0])
    assert (r.mean, r.period, r.minimum, r.maximum, r.pk_pk, r.count) == (1.0, 1.0, 0.5, 1.5, 1.0, 3)
    assert r.rms == pytest.approx(0.5) and r.frequency == 1.0
    np.testing.assert_allclose(jt.cycle_to_cycle(np.array([0.0, 1.0, 2.5, 3.0])).values, [0.5, -1.0])
    counts, bins = r.histogram(10)
    assert counts.sum() == 3 and bins[0] == 0.5


def test_jitter_of_a_sampled_waveform():
    sigma = 8e-9
    times = 2e-6 + clock_edges(4000, 5e-6, sigma, seed=2)  # 100 kHz, both edges
    trace = Trace("CH1", edges_to_wave(times, int(0.02 * FS)), 1 / FS)
    result = jt.tie(trace)
    assert result.count == 2000
    assert result.frequency == pytest.approx(1e5, rel=1e-6)
    assert result.rms == pytest.approx(sigma, rel=0.05)
    np.testing.assert_allclose(result.times, times[::2], atol=1e-12)


def test_half_period_shows_duty_cycle_error():
    trace = Trace("CH1", np.tile(np.r_[np.ones(30), np.zeros(70)], 50), 1e-6)
    r = jt.half_period(trace)
    assert sorted(set(np.round(r.values * 1e6))) == [30, 70]
    assert r.period == pytest.approx(1e-4)


def test_tie_against_a_nominal_frequency_shows_the_drift():
    t = np.arange(1000) * 1.0001e-3
    drift = jt.tie(t, period=1e-3)
    assert drift.pk_pk == pytest.approx(999 * 1e-7, rel=1e-6)
    assert drift.mean == pytest.approx(0, abs=1e-15)
    assert jt.tie(t).pk_pk < 1e-12
    with pytest.raises(ValueError, match="above 0"):
        jt.tie(t, period=-1.0)


def test_pll_follows_slow_and_keeps_fast_jitter():
    n = np.arange(50_000)
    period = 1e-6
    slow, fast = (1e-8 * np.sin(2 * np.pi * f * n * period) for f in (100.0, 100e3))
    for wander, expected in ((slow, 100 / 10e3), (fast, 1.0)):
        t = n * period + wander
        kept = jt.tie(t, pll_hz=10e3).values[10_000:]
        # High pass of first order: |H| = f / sqrt(f**2 + fc**2), sampled once per clock.
        assert np.std(kept) == pytest.approx(expected * 1e-8 / math.sqrt(2), rel=0.05)


def test_jitter_spectrum_finds_periodic_jitter():
    n = np.arange(8192)
    t = n * 1e-6 + 3e-9 * np.sin(2 * np.pi * 12_345.0 * n * 1e-6)
    s = jt.jitter_spectrum(jt.tie(t))
    k = int(np.argmax(s.rms))
    assert s.unit == "s"
    assert s.freq[k] == pytest.approx(12_345, abs=s.df)
    assert s.carrier_rms == pytest.approx(3e-9 / math.sqrt(2), rel=1e-3)


def test_too_few_edges_give_nan():
    for t in (np.empty(0), np.array([1.0])):
        for r in (jt.period_jitter(t), jt.cycle_to_cycle(t), jt.half_period(t), jt.tie(t)):
            assert r.count == 0
            assert math.isnan(r.mean) and math.isnan(r.rms) and math.isnan(r.pk_pk)
            assert r.histogram()[0].sum() == 0
            assert len(jt.jitter_spectrum(r)) == 0


# ------------------------------------------------------------------ clock recovery


@pytest.mark.parametrize("jitter", [0.0, 0.05])
def test_clock_recovery_from_random_data(jitter):
    rng = np.random.default_rng(4)
    ui = 1 / 9600 * 1.013
    n = np.flatnonzero(rng.integers(0, 2, 5000))
    t = 0.5 + n * ui + rng.normal(0, jitter * ui, len(n))
    period, offset, index = jt.recover_clock(t)
    assert period == pytest.approx(ui, rel=1e-4)
    np.testing.assert_array_equal(index, n - n[0])
    assert offset == pytest.approx(0.5 + n[0] * ui, abs=0.01 * ui)


def test_clock_recovery_without_single_bits():
    gaps = np.random.default_rng(0).choice([2, 3], 500)
    t = np.concatenate([[0], np.cumsum(gaps)]) * 1e-6
    assert jt.recover_clock(t)[0] == pytest.approx(1e-6, rel=1e-9)


def test_clock_recovery_refuses_nonsense():
    assert math.isnan(jt.recover_clock(np.array([1.0]))[0])
    assert math.isnan(jt.recover_clock(np.array([1.0, 1.0, 1.0]))[0])
    assert math.isnan(jt.recover_clock(np.array([0.0, 1e-6]), period=1.0)[0])


# ------------------------------------------------------------------ dual Dirac


def test_dual_dirac_separates_random_and_deterministic():
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1e-9, 200_000) + np.where(rng.random(200_000) < 0.5, -8e-9, 8e-9)
    r = jt.dual_dirac(x, 1e-12)
    assert r.rj_rms == pytest.approx(1e-9, rel=0.05)
    assert r.dj_pp == pytest.approx(16e-9, rel=0.02)
    assert r.tj_pp == pytest.approx(16e-9 + 14.069e-9, rel=0.03)  # Q(1e-12) = 7.034


def test_dual_dirac_needs_data():
    assert math.isnan(jt.dual_dirac(np.zeros(999)).tj_pp)
    r = jt.dual_dirac(np.zeros(2000))
    assert r.tj_pp == 0


# ------------------------------------------------------------------ eye diagram

UI = 1 / 1e6


def prbs(n=3000, seed=1):
    return np.random.default_rng(seed).integers(0, 2, n)


def test_eye_of_a_clean_signal():
    trace, _ = nrz(prbs(), UI, rise=2e-7)
    eye = jt.eye_diagram(trace)
    assert eye.message == ""
    assert eye.bit_rate == pytest.approx(1e6, rel=1e-6)
    assert eye.level_one == pytest.approx(3.3, abs=1e-3) and eye.level_zero == pytest.approx(0, abs=1e-3)
    assert eye.height == pytest.approx(3.3, abs=0.01) and eye.opening == pytest.approx(3.3, abs=0.01)
    assert eye.width == pytest.approx(UI, rel=0.005)
    assert eye.crossing_percent == pytest.approx(50, abs=0.5)
    # A straight edge of 200 ns takes 120 ns from 20 % to 80 %.
    assert eye.rise_time == pytest.approx(1.2e-7, rel=0.01) and eye.fall_time == pytest.approx(
        1.2e-7, rel=0.01
    )
    assert eye.bits == 3001 and eye.edges > 1000
    assert eye.ber == 0


def test_eye_with_noise_and_jitter():
    sigma_t = 1.5e-8
    jitter = np.random.default_rng(8).normal(0, sigma_t, 5000)
    trace, _ = nrz(prbs(5000), UI, jitter=jitter, noise=0.1, rise=8e-8)
    eye = jt.eye_diagram(trace, UI)
    assert eye.sigma_one == pytest.approx(0.1, rel=0.05) and eye.sigma_zero == pytest.approx(0.1, rel=0.05)
    assert eye.height == pytest.approx(3.3 - 0.6, abs=0.05)
    assert eye.q_factor == pytest.approx(3.3 / 0.2, rel=0.05)
    assert eye.jitter_rms == pytest.approx(sigma_t, rel=0.1)
    assert eye.width == pytest.approx(UI - 6 * sigma_t, rel=0.02)
    assert eye.opening < eye.level_one - eye.level_zero


def test_ber_follows_q():
    trace, _ = nrz(prbs(4000), UI, noise=0.55, seed=3)  # Q = 3.3 / 1.1 = 3
    eye = jt.eye_diagram(trace, UI)
    assert eye.q_factor == pytest.approx(3, rel=0.05)
    assert 5e-4 < eye.ber < 3e-3  # 0.5 erfc(3 / sqrt 2) = 1.35e-3


def test_duty_cycle_distortion_moves_the_crossing():
    bits = prbs()
    change = np.flatnonzero(np.diff(bits)) + 1
    rising = bits[change] == 1
    late = np.where(rising, -2e-8, 2e-8)  # ones are 40 ns longer: the crossing moves up
    trace, _ = nrz(bits, UI, jitter=late, rise=2e-7)
    eye = jt.eye_diagram(trace)
    assert eye.duty_cycle_distortion == pytest.approx(4e-8, rel=0.02)
    # Lines with 3.3 V per 200 ns that miss each other by 40 ns meet 20 ns off the middle.
    assert eye.crossing_percent == pytest.approx(50 + 100 * 20 / 200, abs=1)


def test_eye_map_layout():
    trace, _ = nrz(prbs(), UI, rise=1e-7)
    eye = jt.eye_diagram(trace, width=400, height=200)
    assert eye.density.shape == (200, 400) and eye.density.dtype == np.float32
    np.testing.assert_array_equal(eye.density[:, :200], eye.density[:, 200:])
    row_high = int((eye.y_max - 3.3) / (eye.y_max - eye.y_min) * 200)
    row_low = int((eye.y_max - 0.0) / (eye.y_max - eye.y_min) * 200)
    assert row_high < row_low  # row 0 is at the top
    middle = eye.density[:, 200]
    assert middle[row_high - 1 : row_high + 2].sum() + middle[row_low - 1 : row_low + 2].sum() == middle.sum()
    assert np.all(eye.density.sum(axis=0) > 0)  # no empty columns
    half = slice((row_high + row_low) // 2 - 3, (row_high + row_low) // 2 + 4)
    crossing = np.flatnonzero(eye.density[half].sum(axis=0))
    assert set(crossing // 10) == {9, 10, 29, 30}  # 0.5 UI and 1.5 UI


def test_eye_with_sampling_locked_to_the_clock_has_no_gaps():
    trace, _ = nrz(prbs(500), 8 / FS, rise=1.5 / FS)
    assert np.all(jt.eye_diagram(trace).density.sum(axis=0) > 0)


def test_eye_mask_hits():
    trace, _ = nrz(prbs(), UI, rise=1e-7)
    eye = jt.eye_diagram(trace)
    assert eye.mask_hits([(0.8, 1.0), (1.2, 1.0), (1.2, 2.0), (0.8, 2.0)]) == 0
    assert eye.mask_hits([(0.8, 3.0), (1.2, 3.0), (1.2, 3.6), (0.8, 3.6)]) > 1000


@pytest.mark.parametrize(
    "y", [np.empty(0), np.ones(1), np.ones(1000), np.full(100, np.nan), np.r_[np.zeros(50), np.ones(50)]]
)
def test_eye_without_data(y):
    eye = jt.eye_diagram(Trace("CH1", y, 1e-6))
    assert eye.message and eye.density.sum() == 0
    assert math.isnan(eye.height) and math.isnan(eye.bit_rate)


def test_eye_with_too_few_samples_per_bit():
    trace, _ = nrz(prbs(500), UI)
    assert "sample rate" in jt.eye_diagram(trace, ui=1.5 / FS).message
