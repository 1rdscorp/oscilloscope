# SPDX-License-Identifier: GPL-3.0-or-later
import math

import numpy as np
import pytest
from scipy import signal

from scopestudio.core.types import FilterKind, FilterSettings
from scopestudio.dsp.filters import (
    DESIGNS,
    apply_filter,
    boxcar_decimate,
    cic_filter,
    moving_average,
    response,
)

pytestmark = pytest.mark.filterwarnings("error")
DT = 1e-6
HALF_POWER = math.sqrt(0.5)


def gain_at(settings: FilterSettings, f: float, n: int = 100_000) -> complex:
    """Complex gain measured with a sine through the middle of a record."""
    t = np.arange(n) * DT
    y = np.cos(2 * np.pi * f * t + 0.4)
    out = apply_filter(y, DT, settings)
    middle = slice(n // 4, 3 * n // 4)
    probe = np.exp(-2j * np.pi * f * t[middle]) * np.hanning(n // 2)
    return complex(np.sum(out[middle] * probe) / np.sum(y[middle] * probe))


def decibels(value) -> float:
    return 20 * math.log10(abs(value))


# -- frequency response ----------------------------------------------------------------------


@pytest.mark.parametrize("design", DESIGNS)
@pytest.mark.parametrize("zero_phase", [True, False])
@pytest.mark.parametrize("order", [1, 4, 7])
def test_corners_are_the_half_power_points(design, zero_phase, order):
    for kind, corners in (
        ("lowpass", [40e3]),
        ("highpass", [5e3]),
        ("bandpass", [5e3, 40e3]),
        ("bandstop", [5e3, 40e3]),
    ):
        s = FilterSettings(FilterKind(kind), 5e3, 40e3, order, design, zero_phase)
        for f in corners:
            assert abs(gain_at(s, f)) == pytest.approx(HALF_POWER, rel=5e-3), (kind, f)


@pytest.mark.parametrize("zero_phase", [True, False])
def test_roll_off_follows_the_order_in_both_modes(zero_phase):
    s = FilterSettings(FilterKind.LOWPASS, high_hz=1e3, order=4, zero_phase=zero_phase)
    measured = decibels(gain_at(s, 5e3)), decibels(gain_at(s, 1e4))
    assert measured[1] - measured[0] == pytest.approx(-24, abs=0.3)  # 6 dB per octave and order
    np.testing.assert_allclose(measured, [decibels(v) for v in response(s, DT, [5e3, 1e4])], atol=0.05)


def test_causal_butterworth_is_the_scipy_filter():
    y = np.random.default_rng(1).normal(size=2000)
    y[:300] = 0  # both start at rest
    s = FilterSettings(FilterKind.BANDPASS, 1e4, 1e5, 4, zero_phase=False)
    expected = signal.sosfilt(signal.butter(4, (1e4, 1e5), "bandpass", fs=1 / DT, output="sos"), y)
    np.testing.assert_allclose(apply_filter(y, DT, s), expected, atol=1e-9)
    f = np.array([3e3, 3e4, 2e5])
    np.testing.assert_allclose(
        response(s, DT, f),
        signal.sosfreqz(signal.butter(4, (1e4, 1e5), "bandpass", fs=1 / DT, output="sos"), f, fs=1 / DT)[1],
        atol=1e-9,
    )


@pytest.mark.parametrize("design", DESIGNS)
@pytest.mark.parametrize("zero_phase", [True, False])
@pytest.mark.parametrize("kind", [k for k in FilterKind if k is not FilterKind.NONE])
def test_response_describes_what_the_filter_does(design, zero_phase, kind):
    s = FilterSettings(kind, 8e3, 30e3, 5, design, zero_phase)
    f = [3e3, 8e3, 1.5e4, 3e4, 1e5]
    np.testing.assert_allclose([gain_at(s, x) for x in f], response(s, DT, f), atol=1e-3)


@pytest.mark.parametrize("kind", [k for k in FilterKind if k is not FilterKind.NONE])
def test_very_low_corners_on_the_decimating_path(kind):
    s = FilterSettings(kind, 30.0, 90.0, 4)  # 3e-5 and 9e-5 of the sample rate
    for f in (30.0, 52.0, 90.0, 5e3):
        assert abs(gain_at(s, f, 500_000) - response(s, DT, [f])[0]) < 2e-3


@pytest.mark.parametrize("kind", [FilterKind.BANDPASS, FilterKind.BANDSTOP])
def test_band_edges_far_apart(kind):
    s = FilterSettings(kind, 50.0, 2e5, 4)
    for f in (50.0, 3e3, 2e5):
        assert abs(gain_at(s, f, 300_000) - response(s, DT, [f])[0]) < 2e-3
    corners = np.abs(response(s, DT, [50.0, 2e5]))
    np.testing.assert_allclose(corners, HALF_POWER, rtol=1e-3)


def test_response_is_complex_and_undefined_above_nyquist():
    s = FilterSettings(FilterKind.LOWPASS, high_hz=1e5)
    r = response(s, DT, np.array([0, 5e5, 6e5]))
    assert r.dtype == complex and r[0] == pytest.approx(1) and abs(r[1]) < 1e-6 and np.isnan(r[2])
    assert response(FilterSettings(), DT, [1.0, 2.0]).tolist() == [1, 1]


# -- time domain --------------------------------------------------------------------------------


def test_zero_phase_does_not_shift_and_causal_does():
    y = np.exp(-(((np.arange(4000) - 2000) / 60) ** 2))
    s = FilterSettings(FilterKind.LOWPASS, high_hz=5e3)
    assert np.argmax(apply_filter(y, DT, s)) == 2000
    s.zero_phase = False
    assert np.argmax(apply_filter(y, DT, s)) > 2050


@pytest.mark.parametrize("zero_phase", [True, False])
@pytest.mark.parametrize("corner", [0.5, 20.0, 5e3])
def test_dc_passes_or_is_removed_without_start_up_transient(zero_phase, corner):
    y = np.full(200_000, 3.3, np.float32)
    low = apply_filter(y, DT, FilterSettings(FilterKind.LOWPASS, high_hz=corner, zero_phase=zero_phase))
    high = apply_filter(y, DT, FilterSettings(FilterKind.HIGHPASS, low_hz=corner, zero_phase=zero_phase))
    np.testing.assert_allclose(low, 3.3, rtol=1e-6)
    np.testing.assert_allclose(high, 0, atol=1e-5)


@pytest.mark.parametrize("phase", [0.0, 1.0, 2.5])
def test_software_ac_coupling_far_below_the_record_length(phase):
    """A corner of 0.01 Hz on a 10 ms record leaves the AC part alone and takes the mean out."""
    ac = np.sin(2 * np.pi * 1e3 * np.arange(10_000) * DT + phase)
    s = FilterSettings(FilterKind.HIGHPASS, low_hz=0.01)
    np.testing.assert_allclose(apply_filter(2.5 + ac, DT, s), ac, atol=1e-9)
    s = FilterSettings(FilterKind.LOWPASS, high_hz=0.01)
    np.testing.assert_allclose(apply_filter(2.5 + ac, DT, s), 2.5, atol=1e-9)


def test_low_pass_of_a_sine_is_zero_up_to_the_ends():
    y = np.cos(2 * np.pi * 20e3 * np.arange(50_000) * DT)
    out = apply_filter(y, DT, FilterSettings(FilterKind.LOWPASS, high_hz=1e3))
    assert np.abs(out).max() < 0.02


def test_step_through_a_bessel_filter_hardly_overshoots():
    y = (np.arange(20_000) > 10_000).astype(float)
    overshoot = {
        design: apply_filter(
            y, DT, FilterSettings(FilterKind.LOWPASS, high_hz=1e4, design=design, zero_phase=False)
        ).max()
        - 1
        for design in ("bessel", "chebyshev1")
    }
    assert overshoot["bessel"] < 0.01 < 0.1 < overshoot["chebyshev1"]


def test_notch_given_by_its_centre():
    n = 400_000
    t = np.arange(n) * DT
    signal_part = np.sin(2 * np.pi * 440 * t)
    y = signal_part + np.sin(2 * np.pi * 50 * t)
    out = apply_filter(y, DT, FilterSettings(FilterKind.BANDSTOP, 45, 55, 2))
    middle = slice(n // 4, 3 * n // 4)
    assert np.std(out[middle] - signal_part[middle]) < 0.08
    narrow = FilterSettings(FilterKind.BANDSTOP, 2e4, 2e4, 2)
    assert abs(response(narrow, DT, [2e4])[0]) < 1e-3 < 0.95 < abs(response(narrow, DT, [2.2e4])[0])


# -- user errors and odd data ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind, low, high, expected",
    [
        ("lowpass", 0, 9e5, "same"),  # 20 MHz limit on a slow record
        ("lowpass", 0, math.inf, "same"),
        ("highpass", 0, 0, "same"),
        ("highpass", -5, 0, "same"),
        ("bandpass", 0, 9e5, "same"),
        ("highpass", 9e5, 0, "nothing"),
        ("lowpass", 0, 0, "mean"),
        ("lowpass", 0, math.nan, "mean"),
        ("bandstop", 0, 9e5, "nothing"),
    ],
)
def test_corners_out_of_range(kind, low, high, expected):
    y = 1.5 + np.sin(2 * np.pi * 0.01 * np.arange(3000))
    out = apply_filter(y, DT, FilterSettings(FilterKind(kind), low, high))
    target = {"same": y, "nothing": 0.0, "mean": y.mean()}[expected]
    np.testing.assert_allclose(out, np.broadcast_to(target, y.shape), atol=1e-3)


def test_band_corners_can_be_swapped_and_dropped():
    f = np.geomspace(1e2, 4e5, 50)
    band = response(FilterSettings(FilterKind.BANDPASS, 1e3, 1e5), DT, f)
    np.testing.assert_array_equal(response(FilterSettings(FilterKind.BANDPASS, 1e5, 1e3), DT, f), band)
    np.testing.assert_array_equal(
        response(FilterSettings(FilterKind.BANDPASS, 1e3, 8e5), DT, f),
        response(FilterSettings(FilterKind.HIGHPASS, 1e3), DT, f),
    )
    np.testing.assert_array_equal(
        response(FilterSettings(FilterKind.BANDSTOP, 1e3, 8e5), DT, f),
        response(FilterSettings(FilterKind.LOWPASS, high_hz=1e3), DT, f),
    )


@pytest.mark.parametrize("design", [*DESIGNS, "unknown"])
@pytest.mark.parametrize("order", [-3, 0, 1, 12, 99])
@pytest.mark.parametrize("corner", [1e-9, 1e-3, 1.0, 99.0, 101.0, 3e4, 4.8e5])
def test_every_setting_is_stable(design, order, corner):
    y = np.sign(np.sin(2 * np.pi * np.arange(8_000) / 700)).astype(np.float32)
    for kind in (k for k in FilterKind if k is not FilterKind.NONE):
        for zero_phase in (True, False):
            s = FilterSettings(kind, corner, corner * 3, order, design, zero_phase)
            out = apply_filter(y, DT, s)
            assert out.dtype == np.float32 and np.abs(out).max() < 6, (kind, zero_phase)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 17])
@pytest.mark.parametrize("kind", list(FilterKind))
def test_short_records(n, kind):
    y = np.linspace(1, 2, n)
    before = y.copy()
    for corner in (1.0, 1e5):
        for zero_phase in (True, False):
            out = apply_filter(y, DT, FilterSettings(kind, corner, 2 * corner, zero_phase=zero_phase))
            assert out.shape == y.shape and np.isfinite(out).all() and not np.shares_memory(out, y)
    np.testing.assert_array_equal(y, before)


def test_missing_samples_stay_missing_and_do_not_spread():
    y = np.sin(2 * np.pi * np.arange(5000) / 500)
    holes = y.copy()
    holes[[0, 1000, 1001]] = math.nan
    s = FilterSettings(FilterKind.LOWPASS, high_hz=5e4)
    out = apply_filter(holes, DT, s)
    assert np.flatnonzero(np.isnan(out)).tolist() == [0, 1000, 1001]
    good = np.isfinite(out)
    np.testing.assert_allclose(out[good], apply_filter(y, DT, s)[good], atol=0.02)
    assert np.isnan(apply_filter(np.full(10, math.nan), DT, s)).all()


@pytest.mark.parametrize("dt", [0.0, -1.0, math.nan])
def test_invalid_sample_interval(dt):
    with pytest.raises(ValueError):
        apply_filter(np.ones(10), dt, FilterSettings(FilterKind.LOWPASS))


# -- averages ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, width", [(50, 1), (50, 5), (50, 8), (50, 49), (50, 50), (50, 51), (50, 1000), (1, 3), (2, 2)]
)
def test_moving_average_equals_its_definition(n, width):
    y = np.random.default_rng(width).normal(7, 1, n)
    before, after = (width - 1) // 2, width // 2
    expected = [y[max(0, i - before) : i + after + 1].mean() for i in range(n)]
    np.testing.assert_allclose(moving_average(y, width), expected, rtol=1e-12)
    assert moving_average(y.astype(np.float32), width).dtype == np.float32


def test_moving_average_keeps_its_precision_on_long_records():
    y = np.full(2_000_000, 0.1, np.float32)
    y[1_000_000:] += 1000
    np.testing.assert_allclose(moving_average(y, 100)[:999_000], 0.1, rtol=1e-6)


def test_moving_average_with_gaps():
    y = np.array([1.0, math.nan, 3.0, 5.0])
    out = moving_average(y, 3)
    assert math.isnan(out[1]) and out[2] == pytest.approx((2 + 3 + 5) / 3)
    assert moving_average(np.zeros(0), 5).size == 0


def test_cic_impulse_response_is_the_repeated_boxcar():
    y = np.zeros(101)
    y[50] = 1
    box = np.ones(5) / 5
    expected = np.convolve(np.convolve(np.convolve(y, box, "same"), box, "same"), box, "same")
    np.testing.assert_allclose(cic_filter(y, 5), expected, atol=1e-12)
    np.testing.assert_array_equal(cic_filter(y, 5, 0), y)


def test_boxcar_decimation():
    y = np.arange(23, dtype=np.float32)
    assert boxcar_decimate(y, 5).tolist() == [2, 7, 12, 17]
    assert boxcar_decimate(y, 1).tolist() == y.tolist() and boxcar_decimate(y, 100).size == 0
    noise = np.random.default_rng(2).normal(size=64_000).astype(np.float32)
    assert boxcar_decimate(noise, 64).std() == pytest.approx(1 / 8, rel=0.1)
