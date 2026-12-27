# SPDX-License-Identifier: GPL-3.0-or-later
import dataclasses
import math
import os
import time
from itertools import pairwise

import numpy as np
import pytest

from scopestudio.core.types import MeasurementRequest, Trace
from scopestudio.dsp import measurements as M

pytestmark = pytest.mark.filterwarnings("error")
LSB = 1 / 24.75  # volts per ADC code in the +-5 V range
PATIENCE = 5 if os.environ.get("CI") else 1  # shared CI machines are slow and busy


def adc(v: np.ndarray) -> np.ndarray:
    """What the 8-bit front end makes of ``v``."""
    return (np.clip(np.rint(v / LSB), -128, 127) * LSB).astype(np.float32)


def trace(y, dt=1e-6, t0=0.0, **kw) -> Trace:
    return Trace("CH1", np.asarray(y), dt, t0, **kw)


def sine(n: int, period: float, amplitude=1.0, phase=0.0, offset=0.0) -> np.ndarray:
    return offset + amplitude * np.sin(2 * np.pi * np.arange(n) / period + phase)


def polyline(n: int, *points: tuple[float, float]) -> np.ndarray:
    """Straight lines through (sample position, value)."""
    x, y = zip(*points, strict=True)
    return np.interp(np.arange(n), x, y)


def pulses(n: int, edges, low=0.0, high=1.0, ramp=4.0, first_rising=True) -> np.ndarray:
    """Trapezoidal pulses whose 50 % crossings are exactly at ``edges`` (fractional samples)."""
    x, y = [-1e9], [low if first_rising else high]
    for edge in edges:
        x += [edge - ramp / 2, edge + ramp / 2]
        y += [y[-1], high if y[-1] == low else low]
    return np.interp(np.arange(n), x, y)


# -- registry --------------------------------------------------------------------------

REQUIRED = """vpp vmax vmin vtop vbase vmid vamp vavg vrms vrms_ac cycle_mean cycle_rms cycle_rms_ac overshoot_pos
overshoot_neg preshoot_pos preshoot_neg crest_factor form_factor ripple dbv dbu dbm period freq rise_time fall_time
rise_time_20_80 fall_time_20_80 width_pos width_neg duty_pos duty_neg burst_width slew_rise slew_fall time_max time_min
time_edge area area_ac cycle_area edges_rising edges_falling pulses_pos pulses_neg period_jitter period_min period_max
pulse_rate delay_rr delay_ff delay_rf delay_fr phase_rr phase_fft ratio setup_time hold_time bit_rate settling_time""".split()


def test_registry_is_complete_and_described():
    assert set(REQUIRED) <= set(M.REGISTRY)
    assert len(M.REGISTRY) >= 50
    assert len({d.label for d in M.REGISTRY.values()}) == len(M.REGISTRY)
    groups = [d.group for d in M.REGISTRY.values()]
    changes = [a for a, b in pairwise([*groups, ""]) if a != b]
    assert tuple(changes) == M.GROUPS  # contiguous and in menu order
    for key, d in M.REGISTRY.items():
        assert d.kind == key and d.description.endswith(".")
        assert d.two_channel == (d.group == "Two-channel")


# -- levels ----------------------------------------------------------------------------


def test_levels_of_a_square_wave_ignore_overshoot():
    y = np.tile(np.r_[np.zeros(400), 1.3, 1.1, np.ones(398)], 20)
    base, top = M.levels(y + np.random.default_rng(1).normal(0, 0.01, y.size))
    assert base == pytest.approx(0, abs=0.002)
    assert top == pytest.approx(1, abs=0.002)


@pytest.mark.parametrize("shape", ["sine", "triangle", "saw", "noise"])
def test_levels_fall_back_to_the_extremes_without_clear_states(shape):
    n = 50_000
    phase = np.arange(n) / 777.7 % 1
    y = {
        "sine": np.sin(2 * np.pi * phase),
        "triangle": 2 * np.abs(2 * phase - 1) - 1,
        "saw": 2 * phase - 1,
        "noise": np.random.default_rng(2).normal(size=n),
    }[shape]
    assert M.levels(y) == (y.min(), y.max())


def test_levels_of_a_rare_pulse_and_of_mixed_shapes():
    y = np.zeros(1_000_000, np.float32)
    y[500_000:500_300] = 3.0
    assert M.levels(y) == (0.0, 3.0)
    half_wave = np.clip(sine(20_000, 500), 0, None)
    base, top = M.levels(half_wave)
    assert base == pytest.approx(0, abs=1e-3)  # clear state
    assert top == half_wave.max()  # none


def test_levels_do_not_alias_with_the_signal_on_long_records():
    y = np.tile(np.r_[np.zeros(16, np.float32), np.ones(16, np.float32)], 50_000)
    y[np.arange(y.size) % 16 < 2] = 0.5
    assert M.levels(y) == pytest.approx((0, 1), abs=1e-6)


def test_levels_of_degenerate_input():
    assert all(math.isnan(v) for v in M.levels(np.zeros(0)))
    assert all(math.isnan(v) for v in M.levels(np.full(5, np.nan)))
    assert M.levels(np.full(100, 1.5)) == (1.5, 1.5)
    assert M.levels(np.array([1, 3], np.uint8)) == (1, 3)


def test_noisy_levels_are_finer_than_one_adc_step():
    rng = np.random.default_rng(3)
    y = adc(np.tile(np.r_[np.full(50, 0.412), np.full(50, 2.777)], 400) + rng.normal(0, 0.03, 40_000))
    base, top = M.levels(y)
    assert base == pytest.approx(0.412, abs=0.1 * LSB)
    assert top == pytest.approx(2.777, abs=0.1 * LSB)


# -- edges -----------------------------------------------------------------------------


def test_edges_are_interpolated_and_carry_time():
    positions = [100.25, 180.75, 300.5]
    found = M.edges(pulses(400, positions, ramp=1.0), dt=0.5, t0=10.0)
    np.testing.assert_allclose(found.t, 10 + 0.5 * np.array(positions), atol=0.25)
    np.testing.assert_allclose(M.edges(pulses(400, positions, ramp=6.0), 1.0).t, positions, atol=2e-3)
    assert found.is_rising.tolist() == [True, False, True]
    assert len(found.rising) == 2 and len(found.falling) == 1 and found.level == 0.5


def test_edges_use_hysteresis_against_noise_on_slow_edges():
    y = polyline(20_000, (0, 0), (5000, 0), (15000, 1), (20000, 1))
    y += np.random.default_rng(4).normal(0, 0.03, y.size)
    found = M.edges(y, 1.0)
    assert len(found) == 1
    # 1500 samples in the band average the noise; the last raw crossing would be off by 100s.
    assert found.t[0] == pytest.approx(10_000, abs=30)


def test_edges_with_explicit_level_and_hysteresis():
    y = polyline(101, (0, 0), (50, 10), (100, 0))
    np.testing.assert_allclose(M.edges(y, 1.0, level=3.0, hysteresis=0.0).t, [15, 85])
    assert len(M.edges(y, 1.0, level=9.0, hysteresis=4.0)) == 0  # never reaches 11
    assert len(M.edges(y, 1.0, level=20.0)) == 0


def test_a_sample_exactly_on_the_level_counts_once():
    y = np.array([0, 0, 1, 2, 2, 1, 0, 0], dtype=float)
    np.testing.assert_allclose(M.edges(y, 1.0).t, [2, 5])


@pytest.mark.parametrize("y", [np.zeros(0), np.ones(1), np.ones(50), np.full(9, np.nan)])
def test_no_edges(y):
    assert len(M.edges(y, 1.0)) == 0


def test_edges_match_a_plain_state_machine_on_random_walks():
    rng = np.random.default_rng(5)
    for scale in (0.05, 0.4, 3.0):  # from slow to several crossings per sample
        y = np.cumsum(rng.normal(0, scale, 3000))
        y -= np.linspace(0, y[-1], y.size)
        state, crossing, expected = None, None, []
        for i, v in enumerate(y):
            if i and (y[i - 1] > 0.1) != (v > 0.1):
                crossing = i - 1
            new = True if v > 0.6 else False if v < -0.4 else state
            if state is not None and new != state:
                expected.append((crossing, new))
            state = new
        found = M._find_crossings(y, 0.1, 0.5)
        assert list(zip(found.cell.tolist(), found.rising.tolist(), strict=True)) == expected


# -- frequency, RMS ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, cycles", [(2000, 10.3), (10_000, 10.6), (100_000, 11.2), (100_000, 987.6), (5000, 333.3)]
)
def test_frequency_of_an_8_bit_sine_is_within_50_ppm(n, cycles):
    rng = np.random.default_rng(n)
    for _ in range(12):
        f = cycles / n * (1 + 0.02 * rng.random()) * 1e6
        y = adc(
            4.0 * np.sin(2 * np.pi * f * np.arange(n) * 1e-6 + rng.uniform(0, 6.28)) + rng.uniform(-0.5, 0.5)
        )
        t = trace(y, lsb=LSB)
        assert M.measure("freq", t) == pytest.approx(f, rel=50e-6)
        assert M.measure("period", t) == pytest.approx(1 / f, rel=50e-6)


def test_rms_of_an_8_bit_sine_is_within_0_2_percent():
    rng = np.random.default_rng(7)
    for _ in range(12):
        period = rng.uniform(80, 900)
        offset = rng.uniform(-0.8, 0.8)
        y = adc(sine(10_000, period, 4.0, rng.uniform(0, 6.28), offset))
        assert M.measure("cycle_rms_ac", trace(y)) == pytest.approx(4 / math.sqrt(2), rel=2e-3)
        assert M.measure("cycle_rms", trace(y)) == pytest.approx(math.sqrt(8 + offset**2), rel=2e-3)
        assert M.measure("cycle_mean", trace(y)) == pytest.approx(offset, abs=8e-3)
    whole = adc(sine(10_000, 500, 4.0))
    assert M.measure("vrms", trace(whole)) == pytest.approx(4 / math.sqrt(2), rel=2e-3)


def test_cycle_values_ignore_the_broken_cycle_that_spoils_the_record_values():
    y = sine(1300, 1000 / 2.0, offset=2.0)  # 2.6 cycles
    assert abs(M.measure("vavg", trace(y)) - 2.0) > 0.05
    assert M.measure("cycle_mean", trace(y)) == pytest.approx(2.0, abs=1e-3)
    assert M.measure("cycles", trace(y)) == 2


@pytest.mark.parametrize("samples", [2.3, 2.9, 3.7, 7.1])
def test_frequency_close_to_half_the_sample_rate(samples):
    y = adc(sine(20_000, samples, 2.0))
    assert M.measure("freq", trace(y, lsb=LSB)) == pytest.approx(1e6 / samples, rel=1e-4)


def test_frequency_of_a_sine_buried_in_noise_comes_from_the_spectrum():
    y = adc(sine(20_000, 777.0, 2.0) + np.random.default_rng(8).normal(0, 0.7, 20_000))
    assert M.measure("freq", trace(y, lsb=LSB)) == pytest.approx(1e6 / 777, rel=1e-3)
    assert math.isnan(M.measure("rise_time", trace(y, lsb=LSB)))


def test_frequency_of_bursts_is_that_inside_the_bursts():
    index = np.arange(20_000)
    y = np.where(index % 5000 < 1000, np.where(index % 50 < 25, 1.0, -1.0), 0.0)
    assert M.measure("freq", trace(y)) == pytest.approx(1e6 / 50, rel=1e-3)
    assert M.measure("rise_time", trace(y)) < 2e-6  # not the idle time before the burst


def test_sine_bursts_that_start_from_the_middle_level():
    # 8 cycles of 400 samples in every 10000; the idle level is exactly the 50 % level.
    index = np.arange(40_000)
    y = np.where(index % 10_000 < 3200, np.sin(2 * np.pi * (index % 10_000) / 400), 0.0)
    t = trace(y)
    assert M.measure("period", t) == pytest.approx(400e-6, rel=1e-3)
    falling = np.array([k * 10_000 + 200 + m * 400 for k in range(4) for m in range(8)])
    np.testing.assert_allclose(M.TraceAnalysis(t).falling, falling, atol=0.01)
    rising = M.TraceAnalysis(t).rising
    assert np.abs((rising + 200) % 400 - 200).max() < 1.0  # none in the idle part


# -- transitions ---------------------------------------------------------------------------


def test_rise_and_fall_time_of_8_bit_ramps_are_within_1_percent():
    # Full swing takes 500 samples up and 200 down: 10-90 % is 400 and 160 samples.
    high = 50 * LSB
    cycle = polyline(2000, (0, -high), (300, -high), (800, high), (1500, high), (1700, -high), (2000, -high))
    y = adc(np.tile(cycle, 8))
    values = {
        k: M.measure(k, trace(y, lsb=LSB))
        for k in ("rise_time", "fall_time", "rise_time_20_80", "fall_time_20_80")
    }
    assert values["rise_time"] == pytest.approx(400e-6, rel=0.01)
    assert values["fall_time"] == pytest.approx(160e-6, rel=0.01)
    assert values["rise_time_20_80"] == pytest.approx(300e-6, rel=0.01)
    assert values["fall_time_20_80"] == pytest.approx(120e-6, rel=0.01)
    assert M.measure("slew_rise", trace(y)) == pytest.approx(2 * high / 500e-6, rel=0.01)
    assert M.measure("slew_fall", trace(y)) == pytest.approx(-2 * high / 200e-6, rel=0.01)
    assert M.measure("rise_time", trace(y), thresholds=(0.3, 0.5, 0.7)) == pytest.approx(200e-6, rel=0.015)


def test_rise_time_survives_noise():
    cycle = polyline(2000, (0, -2), (300, -2), (800, 2), (1500, 2), (1700, -2), (2000, -2))
    y = adc(np.tile(cycle, 10) + np.random.default_rng(9).normal(0, 0.04, 20_000))
    assert M.measure("rise_time", trace(y, lsb=LSB)) == pytest.approx(400e-6, rel=0.03)


def test_rise_time_of_an_rc_step():
    tau = 100.0
    x = np.arange(20_000) % 4000
    y = np.where(x < 2000, 1 - np.exp(-x / tau), np.exp(-(x - 2000.0) / tau))
    assert M.measure("rise_time", trace(y)) == pytest.approx(tau * math.log(9) * 1e-6, rel=0.01)
    assert M.measure("fall_time", trace(y)) == pytest.approx(tau * math.log(9) * 1e-6, rel=0.01)


def test_incomplete_edges_have_no_rise_time():
    t = trace(polyline(100, (0, 0.3), (20, 1), (50, 1), (70, 0), (99, 0)))  # begins on the edge
    assert M.measure("edges_rising", t) == 1
    assert math.isnan(M.measure("rise_time", t))
    assert M.measure("fall_time", t) == pytest.approx(16e-6, rel=1e-3)


@pytest.mark.parametrize(
    "bad", [(0.9, 0.5, 0.5), (0, 0.5, 1), (10, 50, 90), None, (math.nan, 0.5, 0.9), ("a",)]
)
def test_senseless_thresholds_mean_the_default(bad):
    t = trace(polyline(300, (0, 0), (100, 0), (200, 1), (299, 1)))
    assert M.measure("rise_time", t, thresholds=bad) == pytest.approx(80e-6, rel=1e-3)


# -- pulses --------------------------------------------------------------------------------


def test_widths_and_duty():
    edges = [100.5 + k * 250.25 + s for k in range(20) for s in (0, 75.075)]
    t = trace(pulses(5000, edges))
    assert M.measure("width_pos", t) == pytest.approx(75.075e-6, rel=1e-6)
    assert M.measure("width_neg", t) == pytest.approx(175.175e-6, rel=1e-6)
    assert M.measure("duty_pos", t) == pytest.approx(30, abs=1e-4)
    assert M.measure("duty_neg", t) == pytest.approx(70, abs=1e-4)
    assert M.measure("time_edge", t) == pytest.approx(100.5e-6, rel=1e-9)


def test_duty_uses_whole_cycles_only():
    # High at the start and at the end: the record as a whole is high 60 % of the time.
    t = trace(pulses(1000, [100, 400, 500, 800], first_rising=False))
    assert M.measure("duty_pos", t) == pytest.approx(25, abs=1e-6)


def test_counts():
    t = trace(pulses(1000, [100, 200, 300, 400, 500]))
    got = {k: M.measure(k, t) for k, d in M.REGISTRY.items() if d.group == "Count"}
    assert got == {
        "edges_rising": 3,
        "edges_falling": 2,
        "edges_total": 5,
        "pulses_pos": 2,
        "pulses_neg": 2,
        "cycles": 2,
    }
    assert M.measure("pulse_rate", t) == pytest.approx(3 / 1000e-6)


def test_burst_width_averages_complete_bursts():
    # 5 pulses of 10 samples every 20, repeated every 1000; first and last burst are cut off.
    index = np.arange(4070)
    y = ((index + 950) % 1000 < 100) & ((index + 950) % 20 < 10)
    assert M.measure("burst_width", trace(y)) == pytest.approx(90e-6, rel=0.01)
    assert M.measure("burst_width", trace(pulses(1000, [300, 340]))) == pytest.approx(40e-6)


def test_jitter_of_known_edges():
    # Periods alternate between 98 and 102 samples.
    starts = np.cumsum(np.r_[50, np.tile([98, 102], 50)])
    widths = np.resize([39.0, 41.0, 40.0], starts.size)
    edges = np.stack((starts, starts + widths), axis=1).reshape(-1)
    t = trace(pulses(10_200, edges))
    assert M.measure("period", t) == pytest.approx(100e-6, rel=1e-4)
    assert M.measure("period_min", t) <= 98e-6 * (1 + 1e-9)
    assert M.measure("period_max", t) >= 102e-6 * (1 - 1e-9)
    assert M.measure("period_jitter", t) == pytest.approx(
        np.std(np.tile([98, 102], 50), ddof=1) * 1e-6, rel=1e-6
    )
    assert M.measure("cycle_jitter", t) == pytest.approx(4e-6, rel=1e-6)
    assert M.measure("width_jitter", t) == pytest.approx(np.std(widths, ddof=1) * 1e-6, rel=1e-6)
    np.testing.assert_allclose(M.cycle_values("period", t), np.tile([98e-6, 102e-6], 50), rtol=1e-9)
    np.testing.assert_allclose(M.cycle_values("width_pos", t), widths * 1e-6, rtol=1e-9)


def test_bit_rate_of_random_data():
    rng = np.random.default_rng(10)
    unit = 104.1667  # 9600 baud at 1 MS/s
    y = adc(
        3.3 * rng.integers(0, 2, 400)[(np.arange(40_000) / unit).astype(int)] + rng.normal(0, 0.03, 40_000)
    )
    assert M.measure("bit_rate", trace(y, lsb=LSB)) == pytest.approx(9600, rel=1e-3)
    assert math.isnan(
        M.measure("bit_rate", trace(pulses(5000, [100 + 230 * k + s for k in range(18) for s in (0, 90)])))
    )


# -- aberrations -----------------------------------------------------------------------------


def test_overshoot_and_preshoot():
    low, high = np.zeros(200), np.full(200, 2.0)
    low[2], low[-5] = -0.2, -0.1  # undershoot after the fall, dip before the rise
    high[2], high[-5] = 2.5, 2.3
    t = trace(np.tile(np.r_[low, high], 10))
    assert M.measure("overshoot_pos", t) == pytest.approx(25, abs=0.2)
    assert M.measure("overshoot_neg", t) == pytest.approx(10, abs=0.2)
    assert M.measure("preshoot_pos", t) == pytest.approx(5, abs=0.2)
    assert M.measure("preshoot_neg", t) == pytest.approx(15, abs=0.2)


def test_settling_time_of_a_decaying_overshoot():
    # 20 % overshoot decays with tau: within 5 % after tau * ln 4.
    tau = 50.0
    x = np.arange(20_000) % 2000
    y = np.where(x < 1000, 1 + 0.2 * np.exp(-x / tau), 0.0)
    assert M.measure("settling_time", trace(y)) == pytest.approx(tau * math.log(4) * 1e-6, abs=1.5e-6)
    assert M.measure("settling_time_fall", trace(y)) < 1e-6
    ringing = np.where(x < 1000, 1 + 0.2 * np.sin(x / 5), 0.0)  # never settles
    ringing[x > 500] += (x[x > 500] < 1000) * 0.0
    assert math.isnan(M.measure("settling_time", trace(ringing)))
    assert math.isnan(M.measure("settling_time", trace(sine(5000, 500))))


# -- voltage, area -----------------------------------------------------------------------------


def test_simple_voltages():
    y = np.array([-1.0, 0, 3, 2, 0, -2, 1, 1])
    t = trace(y, t0=-2e-6)
    expected = {
        "vpp": 5, "vmax": 3, "vmin": -2, "vpeak": 3, "vavg": 0.5, "vrect": 10 / 8, "vrms": math.sqrt(20 / 8),
        "vrms_ac": math.sqrt(20 / 8 - 0.25), "crest_factor": 3 / math.sqrt(2.5), "form_factor": math.sqrt(2.5) / 1.25,
        "time_max": 0.0, "time_min": 3e-6, "power": 2.5 / 50, "ripple": 100 * math.sqrt(2.25) / 0.5,
        "ripple_pp": 1000, "area": 4e-6, "area_pos": 7e-6, "area_neg": -3e-6,
        "area_ac": np.abs(y - 0.5).sum() * 1e-6,
    }  # fmt: skip
    for kind, value in expected.items():
        assert M.measure(kind, t) == pytest.approx(value, abs=1e-12), kind


def test_levels_in_decibels():
    y = sine(100_000, 1000, math.sqrt(2))  # 1 V RMS
    assert M.measure("dbv", trace(y)) == pytest.approx(0, abs=1e-4)
    assert M.measure("dbu", trace(y)) == pytest.approx(2.2185, abs=1e-3)
    assert M.measure("dbm", trace(y)) == pytest.approx(13.0103, abs=1e-3)
    assert M.measure("crest_factor", trace(y)) == pytest.approx(math.sqrt(2), rel=1e-4)
    assert M.measure("form_factor", trace(y)) == pytest.approx(math.pi / 2 / math.sqrt(2), rel=1e-4)


def test_top_base_measurements_of_a_square_wave():
    t = trace(np.tile(np.r_[np.full(50, -1.0), np.full(50, 3.0)], 20))
    for kind, value in {"vtop": 3, "vbase": -1, "vmid": 1, "vamp": 4}.items():
        assert M.measure(kind, t) == pytest.approx(value, abs=1e-9)
    assert M.measure("cycle_area", t) == pytest.approx(1.0 * 100e-6, rel=1e-6)


def test_rms_of_a_small_signal_on_a_large_offset_in_float32():
    y = (1000 + sine(1_000_000, 1000, 0.01)).astype(np.float32)
    assert M.measure("vrms_ac", trace(y)) == pytest.approx(0.01 / math.sqrt(2), rel=0.01)


def test_ripple_needs_a_dc_part():
    assert math.isnan(M.measure("ripple", trace(sine(5000, 500, 1.0))))


def test_thd_of_known_harmonics():
    t = np.arange(50_000) * 2 * np.pi / 987.6
    y = np.sin(t) + 0.03 * np.sin(2 * t + 1) + 0.04 * np.sin(3 * t)
    assert M.measure("thd", trace(y)) == pytest.approx(5.0, rel=1e-3)
    assert M.measure("thdn", trace(y)) == pytest.approx(5.0, rel=1e-3)


@pytest.mark.parametrize("n, period", [(50_000, 987.6), (1_000_000, 9876.5), (400_000, 43.21)])
def test_thdn_includes_noise_at_any_record_length(n, period):
    y = sine(n, period, math.sqrt(2)) + np.random.default_rng(11).normal(0, 0.05, n)
    assert M.measure("thdn", trace(y)) == pytest.approx(5.0, rel=0.03)
    assert M.measure("thd", trace(y)) < 0.4


# -- two channels ------------------------------------------------------------------------------


def shifted_pair(shift: float, period=400.0, width=100.0, n=10_000) -> tuple[Trace, Trace]:
    first = np.array([[k * period + 50, k * period + 50 + width] for k in range(-1, int(n / period) + 1)])
    return trace(pulses(n, first.ravel())), trace(pulses(n, (first + shift).ravel(), high=0.5))


@pytest.mark.parametrize("shift", [0.0, 3.3, -7.7, 120.0, -120.0, 200.0])
def test_delay_between_like_edges(shift):
    a, b = shifted_pair(shift)
    for kind in ("delay_rr", "delay_ff"):
        assert M.measure(kind, a, b) == pytest.approx(shift * 1e-6, abs=1e-11)
    assert M.measure("phase_rr", a, b) == pytest.approx(180.0 if shift == 200 else -shift * 0.9, abs=1e-4)
    correlated = M.measure("delay_corr", a, b)
    assert (abs(correlated) if shift == 200 else correlated) == pytest.approx(shift * 1e-6, abs=0.2e-6)
    assert M.measure("ratio", a, b) == pytest.approx(-6.0206, abs=0.01)
    assert M.measure("ratio_linear", a, b) == pytest.approx(0.5, abs=1e-3)


def test_delay_between_unlike_edges():
    a, b = shifted_pair(20.0)
    assert M.measure("delay_rf", a, b) == pytest.approx(120e-6, abs=1e-10)  # 100 wide + 20 later
    assert M.measure("delay_fr", a, b) == pytest.approx(-80e-6, abs=1e-10)


def test_delay_of_single_pulses_with_different_time_origin():
    a = trace(pulses(1000, [300, 400]), t0=0.0)
    b = trace(pulses(1000, [300, 400]), t0=250e-6)
    assert M.measure("delay_rr", a, b) == pytest.approx(250e-6)
    assert M.measure("delay_corr", a, b) == pytest.approx(250e-6, abs=1e-6)


def test_delay_of_unrelated_clocks_is_not_a_number():
    a, _ = shifted_pair(0, period=400)
    b, _ = shifted_pair(0, period=283.7)
    assert math.isnan(M.measure("delay_rr", a, b))
    assert math.isnan(M.measure("phase_rr", a, b))


def test_delay_of_a_clock_and_its_half():
    a, _ = shifted_pair(0, period=400)
    b, _ = shifted_pair(0, period=800)
    late = dataclasses.replace(b, t0=13e-6)
    assert M.measure("delay_rr", a, late) == pytest.approx(13e-6, abs=1e-10)


def test_phase_sign_of_an_rc_low_pass():
    """Source 2 lags by 45 degrees at the corner: -45, as in a Bode plot."""
    a, b = trace(sine(20_000, 400)), trace(sine(20_000, 400, math.sqrt(0.5), -math.pi / 4))
    assert M.measure("phase_fft", a, b) == pytest.approx(-45, abs=1e-6)
    assert M.measure("phase_rr", a, b) == pytest.approx(-45, abs=0.05)
    assert M.measure("ratio", a, b) == pytest.approx(-3.0103, abs=0.01)
    assert M.measure("coherence", a, b) == pytest.approx(1, abs=1e-4)


def test_setup_and_hold_time():
    clock = np.array([[k * 100 + 60, k * 100 + 110] for k in range(20)]).ravel()
    data = np.array([k * 100 + 25 + (3 if k == 7 else 0) for k in range(0, 20)])
    d, c = trace(pulses(2100, data)), trace(pulses(2100, clock))
    assert M.measure("setup_time", d, c) == pytest.approx(32e-6, abs=1e-10)  # 60 - 28
    assert M.measure("hold_time", d, c) == pytest.approx(65e-6, abs=1e-10)  # 125 - 60
    assert M.measure("setup_time_fall", d, c) == pytest.approx(82e-6, abs=1e-10)  # 110 - 28
    assert M.measure("hold_time_fall", d, c) == pytest.approx(15e-6, abs=1e-10)  # 125 - 110


# -- what cannot be measured ---------------------------------------------------------------------

EDGE_KINDS = [
    k
    for k, d in M.REGISTRY.items()
    if d.group in ("Time", "Quality") and k not in ("time_max", "time_min", "pulse_rate")
]


@pytest.mark.parametrize(
    "y",
    [
        np.full(5000, 1.0),
        adc(np.full(5000, 1.02) + np.random.default_rng(12).normal(0, 0.01, 5000)),  # one code toggles
        adc(np.random.default_rng(13).normal(0, 0.1, 5000)),
    ],
    ids=["constant", "toggling code", "noise"],
)
def test_dc_has_no_timing_but_zero_edges(y):
    t = trace(y, lsb=LSB)
    for kind in EDGE_KINDS:
        assert math.isnan(M.measure(kind, t)), kind
    assert M.measure("edges_total", t) == 0
    assert M.measure("pulse_rate", t) == 0


def test_less_than_one_cycle():
    t = trace(sine(1000, 1300, phase=-0.5, offset=0.2))
    for kind in ("period", "freq", "duty_pos", "cycle_rms", "period_jitter", "thd"):
        assert math.isnan(M.measure(kind, t)), kind
    assert M.measure("width_pos", t) > 0


@pytest.mark.parametrize("y", [np.zeros(0), np.full(100, np.nan), np.full(3, np.inf)])
def test_empty_records_give_nan_everywhere(y):
    t = trace(y)
    for kind, d in M.REGISTRY.items():
        assert math.isnan(M.measure(kind, t, t if d.two_channel else None)), kind


@pytest.mark.parametrize(
    "y",
    [
        np.ones(1), np.array([0.0, 1.0]), np.array([0.0, 1.0, 0.0]), np.arange(256, dtype=np.uint8),
        np.array([True, False] * 40), 1e35 * sine(3000, 300).astype(np.float32), 1e-35 * sine(3000, 300),
        np.where(np.arange(3000) % 7 == 0, np.nan, sine(3000, 300)), 1e300 * sine(300, 30), sine(4000, 2.0001),
    ],
    ids=["one", "two", "three", "uint8", "bool", "huge", "tiny", "holes", "overflow", "nyquist"],
)  # fmt: skip
def test_odd_input_neither_raises_nor_warns(y):
    before = y.copy()
    t = trace(y)
    traces = {"CH1": t, "CH2": trace(y[::-1])}
    requests = [MeasurementRequest(kind, "CH1") for kind in M.REGISTRY]
    values = M.measure_many(requests, traces)
    assert all(isinstance(v, float) and not math.isinf(v) for v in values)
    for kind in M.PER_CYCLE_KINDS:
        assert np.isfinite(M.cycle_values(kind, t)).all()
    np.testing.assert_array_equal(y, before)


@pytest.mark.parametrize("dt", [0.0, -1.0, math.nan])
def test_invalid_sample_interval_spoils_only_times(dt):
    t = trace(np.tile(np.r_[np.zeros(50), np.ones(50)], 10), dt=dt)
    assert (
        math.isnan(M.measure("period", t)) and M.measure("vpp", t) == 1 and M.measure("edges_rising", t) == 10
    )


def test_missing_samples_are_bridged():
    y = sine(10_000, 500.0, 2.0)
    y[::97] = np.nan
    y[:300] = np.nan
    t = trace(y)
    assert M.measure("freq", t) == pytest.approx(2000, rel=1e-4)
    assert M.measure("vmax", t) == pytest.approx(2, abs=1e-3)
    assert M.measure("time_edge", t) == pytest.approx(500e-6, abs=1e-7)  # not shifted by the trim


def test_peak_detect_envelope_counts_for_the_extremes():
    y = sine(1000, 100.0)
    y_max, y_min = y.copy(), y.copy()
    y_max[333], y_min[444] = 4.0, -3.0
    t = trace(y, y_min=y_min, y_max=y_max)
    assert M.measure("vmax", t) == 4 and M.measure("vmin", t) == -3 and M.measure("vpp", t) == 7
    assert M.measure("time_max", t) == pytest.approx(333e-6) and M.measure("time_min", t) == pytest.approx(
        444e-6
    )


# -- interface ---------------------------------------------------------------------------------------


def test_measure_reports_misuse():
    t = trace(sine(100, 10))
    with pytest.raises(KeyError):
        M.measure("nonsense", t)
    with pytest.raises(ValueError):
        M.measure("delay_rr", t)


def test_measure_many_agrees_with_measure_and_never_raises():
    a, b = shifted_pair(30.0)
    traces = {"CH1": a, "CH2": b, "MATH1": trace(sine(1000, 100))}
    requests = [MeasurementRequest(k, "CH1", "CH2") for k in M.REGISTRY]
    expected = [M.measure(k, a, b if d.two_channel else None) for k, d in M.REGISTRY.items()]
    np.testing.assert_array_equal(M.measure_many(requests, traces), expected)
    odd = [
        MeasurementRequest("nonsense"),
        MeasurementRequest("vpp", "REF1"),
        MeasurementRequest("vpp", enabled=False),
        MeasurementRequest("delay_rr", "CH1", "MATH2"),
        MeasurementRequest("delay_rr", "CH2"),  # against CH1
        MeasurementRequest("vpp", "MATH1"),
    ]
    values = M.measure_many(odd, traces)
    assert [math.isnan(v) for v in values] == [True] * 4 + [False] * 2
    assert values[4] == pytest.approx(-30e-6)
    assert M.measure_many([], traces) == []


def test_units_and_texts():
    assert M.unit_for("vrms", "A") == "A" and M.unit_for("slew_rise", "A") == "A/s"
    assert (
        M.unit_for("area", "A") == "As"
        and M.unit_for("dbv", "A") == "dBV"
        and M.unit_for("freq", "A") == "Hz"
    )
    assert M.format_value("edges_rising", 12.0) == "12"
    assert M.format_value("crest_factor", 0.5) == "0.5"
    assert M.format_value("vrms", 0.0123, "A") == "12.30 mA"
    assert M.format_value("freq", math.nan) == "---"


def best_of(runs: int, function) -> float:
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times)


@pytest.mark.parametrize("n, limit", [(100_000, 0.030), (5_000_000, 0.400)])
def test_twenty_measurements_are_fast_enough(n, limit):
    kinds = """vpp vmax vmin vtop vbase vamp vavg vrms cycle_rms overshoot_pos period freq rise_time fall_time
    width_pos width_neg duty_pos period_jitter edges_rising area""".split()
    y = adc(sine(n, 1234.5, 3.0) + np.random.default_rng(14).normal(0, 0.03, n))
    traces = {"CH1": trace(y, lsb=LSB)}
    requests = [MeasurementRequest(k) for k in kinds]
    assert best_of(4, lambda: M.measure_many(requests, traces)) < limit * PATIENCE
