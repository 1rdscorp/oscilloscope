# SPDX-License-Identifier: GPL-3.0-or-later
import math
import os
import time

import numpy as np
import pytest

from scopestudio.core.types import Trace
from scopestudio.dsp.counter import EdgeStream, FrequencyCounter
from scopestudio.dsp.phase import (
    coherence,
    delay_by_correlation,
    edge_delay,
    estimate_frequency,
    lissajous,
    phase_by_edges,
    phase_by_spectrum,
    wrap_degrees,
)

pytestmark = pytest.mark.filterwarnings("error")
PATIENCE = 5 if os.environ.get("CI") else 1  # shared CI machines are slow and busy


def tone(n, f, dt=1e-6, phase_deg=0.0, amplitude=1.0, t0=0.0, noise=0.0, seed=0) -> Trace:
    t = t0 + np.arange(n) * dt
    y = amplitude * np.sin(2 * np.pi * f * t + math.radians(phase_deg))
    return Trace("CH1", y + noise * np.random.default_rng(seed).normal(size=n), dt, t0)


# -- phase ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "angle, wrapped", [(0, 0), (180, 180), (-180, 180), (181, 181), (182, -178), (-179, 181), (725, 5)]
)
def test_wrap_degrees(angle, wrapped):
    assert wrap_degrees(angle) == pytest.approx(wrapped)
    assert math.isnan(wrap_degrees(math.nan))


@pytest.mark.parametrize("phase", [0, 1, 45, 90, 135, 179, 180, -178, -90, -45])
def test_all_methods_agree_on_the_phase(phase):
    f = 1234.5
    a = tone(20_000, f, noise=0.01, seed=1)
    b = tone(20_000, f, phase_deg=phase, amplitude=0.5, noise=0.005, seed=2)
    spectral = phase_by_spectrum(a, b)
    assert spectral.phase_deg == pytest.approx(phase, abs=0.05)
    assert spectral.frequency == pytest.approx(f, rel=1e-4)
    assert spectral.ratio == pytest.approx(0.5, rel=1e-3)
    assert spectral.gain_db == pytest.approx(-6.02, abs=0.01)
    assert spectral.delay_s == pytest.approx(-phase / 360 / f if phase != 180 else 0.5 / f, abs=2e-7)
    assert phase_by_edges(a, b).phase_deg == pytest.approx(phase, abs=0.6)
    ellipse = lissajous(a.y, b.y)
    assert ellipse.phase_deg == pytest.approx(phase, abs=0.7)
    assert ellipse.ratio == pytest.approx(0.5, rel=0.01)
    assert ellipse.roundness > 0.98


def test_phase_of_traces_with_different_rate_and_origin():
    a = tone(5000, 1000.0, dt=1e-6, t0=-1e-3)
    b = tone(1000, 1000.0, dt=4.1e-6, t0=-0.7e-3, phase_deg=-30)
    assert phase_by_spectrum(a, b, 1000.0).phase_deg == pytest.approx(-30, abs=0.01)


@pytest.mark.parametrize("n, f", [(1_500_000, 27.3), (1_500_000, 211_111.0), (1100, 1000.0)])
def test_phase_on_huge_and_single_cycle_records(n, f):
    a, b = tone(n, f), tone(n, f, phase_deg=60, amplitude=2.0)
    result = phase_by_spectrum(a, b, f)
    assert result.phase_deg == pytest.approx(60, abs=0.01)
    assert result.ratio == pytest.approx(2.0, rel=1e-3)


def test_phase_at_the_fundamental_ignores_harmonics():
    t = np.arange(20_000) * 1e-6
    a = Trace("a", np.sign(np.sin(2 * np.pi * 1000 * t + 0.01)), 1e-6)
    b = tone(20_000, 1000.0, phase_deg=-72)
    assert phase_by_spectrum(a, b, 1000.0).phase_deg == pytest.approx(-72 - math.degrees(0.01), abs=0.3)


def test_phase_that_cannot_be_measured():
    a = tone(1000, 5000.0)
    flat = Trace("b", np.full(1000, 2.0), 1e-6)
    assert math.isnan(phase_by_spectrum(a, flat).phase_deg) and phase_by_spectrum(a, flat).ratio == 0
    assert math.isnan(phase_by_spectrum(flat, a).phase_deg)
    assert math.isnan(phase_by_spectrum(a, tone(1000, 5000.0, t0=1.0)).phase_deg)  # no overlap
    assert math.isnan(phase_by_spectrum(a, a, 100.0).phase_deg)  # a tenth of a cycle
    assert math.isnan(phase_by_spectrum(a, a, 600e3).phase_deg)  # above Nyquist
    empty = Trace("e", np.zeros(0), 1e-6)
    assert math.isnan(phase_by_spectrum(empty, empty).phase_deg)
    assert math.isnan(delay_by_correlation(empty, a)) and math.isnan(coherence(empty, a))
    assert math.isnan(lissajous(flat.y, a.y).phase_deg) and math.isnan(lissajous(a.y[:4], a.y).phase_deg)


def test_coherence():
    f = 5000.0
    a = tone(50_000, f, noise=0.1, seed=1)
    assert coherence(a, tone(50_000, f, phase_deg=70, noise=0.1, seed=2)) > 0.99
    noise = Trace("n", np.random.default_rng(3).normal(size=50_000), 1e-6)
    assert coherence(a, noise, f) < 0.4
    assert math.isnan(coherence(a.slice(0, 1e-3), noise, f))  # 5 cycles are too few


@pytest.mark.parametrize("f", [30.0, 1234.567, 99_999.0, 432_100.0])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_estimate_frequency(f, dtype):
    y = 5 + tone(200_000, f, noise=0.3, amplitude=0.7, phase_deg=20).y
    assert estimate_frequency(y.astype(dtype), 1e-6) == pytest.approx(f, rel=2e-3 if f < 100 else 2e-5)


def test_estimate_frequency_of_noise_and_constants():
    for seed in range(20):
        assert math.isnan(estimate_frequency(np.random.default_rng(seed).normal(size=5000), 1.0))
    assert math.isnan(estimate_frequency(np.ones(5000), 1.0))
    assert math.isnan(estimate_frequency(np.ones(3), 1.0))


# -- delay --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, lag", [(3000, 0), (3000, 137), (3000, -412), (400_000, 1234), (400_000, -150_000)]
)
def test_correlation_finds_the_delay_of_noise_like_signals(n, lag):
    data = np.random.default_rng(4).normal(size=2 * n + 10)
    data = np.convolve(data, np.ones(4) / 4, "same")
    start = n // 2
    a = Trace("a", data[start : start + n], 1e-6)
    b = Trace("b", 3 - 0.2 * 0 + 0.5 * data[start - lag : start - lag + n], 1e-6)
    assert delay_by_correlation(a, b) == pytest.approx(lag * 1e-6, abs=0.05e-6)


def test_correlation_of_unrelated_signals():
    rng = np.random.default_rng(5)
    a, b = (Trace("x", rng.normal(size=20_000), 1.0) for _ in range(2))
    assert math.isnan(delay_by_correlation(a, b))
    assert math.isnan(delay_by_correlation(a, Trace("c", np.ones(20_000), 1.0)))


def test_edge_delay_pairs_irregular_edges_without_outliers():
    first = np.cumsum(np.random.default_rng(6).uniform(50, 500, 200))
    second = np.delete(first + 7.0, [0, 50])  # two partners are missing
    assert edge_delay(first, second) == pytest.approx(7.0)
    assert edge_delay(second, first) == pytest.approx(-7.0)
    assert math.isnan(edge_delay(first, np.zeros(0)))


def test_edge_delay_around_half_a_period_does_not_average_to_zero():
    rng = np.random.default_rng(7)
    first = np.arange(100) * 10.0
    assert edge_delay(first, first + 5 + rng.normal(0, 0.05, 100)) == pytest.approx(5, abs=0.03)


# -- edge stream -----------------------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 2, 7, 100, 5000])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_edges_do_not_depend_on_the_chunk_size(chunk, dtype):
    rng = np.random.default_rng(8)
    y = 128 + 60 * np.sin(np.arange(5000) / 40) + rng.normal(0, 8, 5000)
    y = np.rint(y).astype(dtype)
    whole = EdgeStream(127.5, 60).feed(y)
    stream = EdgeStream(127.5, 60)
    parts = ([], [])
    for start in range(0, y.size, chunk):
        for part, positions in zip(parts, stream.feed(y[start : start + chunk]), strict=True):
            part.extend(positions + start)
    for part, expected in zip(parts, whole, strict=True):
        np.testing.assert_allclose(part, expected, atol=1e-9)
    # sin(x / 40) rises through zero at multiples of 80 pi, the first of them only half seen.
    # The noise of 8 is 5 samples on the slope of 1.5, and the last of several crossings counts.
    np.testing.assert_allclose(whole[0], 80 * np.pi * np.arange(1, whole[0].size + 1), atol=15)


def test_edge_stream_hysteresis_and_reset():
    stream = EdgeStream(10, 4)
    assert stream.feed(np.array([0, 11, 9, 11, 12.0]))[0].size == 0  # 12 is not beyond the band
    rising, falling = stream.feed(np.array([13.0, 8.5, 7.0]))
    assert rising.tolist() == [-2.5] and falling.tolist() == [pytest.approx(3 / 4.5)]
    stream.reset()
    assert all(v.size == 0 for v in stream.feed(np.array([20.0, 20.0])))
    assert all(v.size == 0 for v in stream.feed(np.zeros(0)))


# -- counter -----------------------------------------------------------------------------------------


def adc_sine(n, f, rate, amplitude=100.0, noise=0.5, seed=0, duty=None) -> np.ndarray:
    phase = (np.arange(n) * (f / rate) + 0.3) % 1.0
    y = np.sin(2 * np.pi * phase) if duty is None else np.where(phase < duty, 1.0, -1.0)
    y = 128.2 + amplitude * y + noise * np.random.default_rng(seed).normal(size=n)
    return np.clip(np.rint(y), 0, 255).astype(np.uint8)


def run(counter: FrequencyCounter, y: np.ndarray, chunk: int) -> list:
    readings = []
    for start in range(0, y.size, chunk):
        readings += counter.feed(y[start : start + chunk], start)
    return readings


@pytest.mark.parametrize(
    "f, rate, gate, chunk, tolerance",
    [
        (1_234_567.89, 24e6, 0.04, 1 << 16, 1e-7),
        (7_765_432.1, 24e6, 0.03, 1 << 18, 1e-7),
        (1000.123, 1e6, 1.0, 20_000, 5e-7),
        (32_768.0, 1e6, 0.5, 9_999, 5e-7),
        (50.0023, 1e5, 2.0, 1_000, 2e-5),
    ],
)
def test_counter_resolution(f, rate, gate, chunk, tolerance):
    n = int(2.2 * gate * rate)
    counter = FrequencyCounter(rate, gate)
    readings = run(counter, adc_sine(n, f, rate), chunk)
    assert len(readings) == 2
    for r in readings:
        assert r.frequency == pytest.approx(f, rel=tolerance)
        assert gate <= r.gate_s < gate + 1.01 / f
        assert r.cycles == pytest.approx(f * r.gate_s, abs=0.05)
        assert abs(r.frequency / f - 1) < 5 * r.uncertainty
        assert r.duty == pytest.approx(0.5, abs=0.01)
    assert readings[1].start_index == readings[0].stop_index  # no dead time
    assert counter.frequency == readings[-1].frequency and counter.reading is readings[-1]


def test_long_gate_gives_more_than_six_digits_without_noise():
    reading = run(FrequencyCounter(1e6, 2.0), adc_sine(2_100_000, 9_999.87, 1e6, noise=0.0), 50_000)[0]
    assert reading.frequency == pytest.approx(9_999.87, rel=1e-7)
    assert reading.digits >= 7
    assert reading.period == pytest.approx(1 / 9_999.87, rel=1e-7)


@pytest.mark.parametrize("slope", ["rising", "falling", "either"])
def test_duty_and_totals(slope):
    counter = FrequencyCounter(1e6, 0.1, level=128, hysteresis=40, slope=slope)
    y = adc_sine(500_000, 1000.0, 1e6, duty=0.2)  # begins at phase 0.3: low
    readings = run(counter, y, 7_777)
    assert len(readings) == 4 and readings[0].duty == pytest.approx(0.2, abs=1e-3)
    assert counter.rising_total == 500 and counter.falling_total in (499, 500)
    expected = {"rising": 500, "falling": counter.falling_total, "either": 500 + counter.falling_total}
    assert counter.total == expected[slope]
    counter.reset_total()
    assert counter.total == 0


def test_duty_of_a_slow_signal_in_tiny_chunks():
    readings = run(
        FrequencyCounter(1e4, 0.1, level=128, hysteresis=60), adc_sine(30_000, 7.3, 1e4, duty=0.35), 13
    )
    assert len(readings) > 15
    assert all(r.duty == pytest.approx(0.35, abs=2e-3) for r in readings)


def test_short_gates_within_one_chunk():
    readings = run(
        FrequencyCounter(1e6, 0.001, level=128, hysteresis=60), adc_sine(100_000, 50e3, 1e6), 100_000
    )
    assert 95 <= len(readings) <= 99
    assert all(r.frequency == pytest.approx(50e3, rel=1e-4) for r in readings)


def test_slow_signal_extends_the_gate():
    # 0.8 Hz at a gate of 0.1 s: every period is one gate.
    readings = run(FrequencyCounter(1e4, 0.1), adc_sine(100_000, 0.8, 1e4, noise=0.0), 500)
    assert len(readings) >= 5
    for r in readings:
        assert r.cycles == 1 and r.frequency == pytest.approx(0.8, rel=2e-3)
        assert r.digits <= 5


def test_a_gap_discards_the_gate_but_not_the_total():
    counter = FrequencyCounter(1e6, 0.01, level=128, hysteresis=60)
    y = adc_sine(100_000, 10_000.0, 1e6)
    assert counter.feed(y[:9_000], 0) == []
    readings = counter.feed(y[20_050:29_000], 20_050) + counter.feed(y[29_000:50_000], 29_000)
    assert counter.gaps == 1
    assert readings and all(r.start_index >= 20_050 for r in readings)
    assert all(r.frequency == pytest.approx(10_000, rel=1e-5) for r in readings)
    assert counter.total == pytest.approx(90 + 299, abs=3)
    counter.feed(y[:100], discontinuity=True)
    assert counter.gaps == 2


def test_signal_loss_and_return():
    counter = FrequencyCounter(1e5, 0.05, timeout_s=0.2)
    y = adc_sine(50_000, 1000.0, 1e5)
    run(counter, y, 5_000)
    assert counter.frequency == pytest.approx(1000, rel=1e-4) and math.isfinite(counter.level)
    flat = np.full(5_000, 128, np.uint8)
    for _ in range(12):
        counter.feed(flat)
    assert math.isnan(counter.frequency) and counter.reading is None and counter.partial is None
    assert math.isnan(counter.level)
    small = adc_sine(50_000, 3000.0, 1e5, amplitude=8.0, noise=0.3)
    for start in range(0, small.size, 5_000):
        counter.feed(small[start : start + 5_000])
    assert counter.frequency == pytest.approx(3000, rel=1e-3)


def test_dc_with_noise_is_no_signal():
    counter = FrequencyCounter(1e6, 0.01)
    y = np.rint(128.5 + np.random.default_rng(9).normal(0, 0.4, 100_000)).astype(np.uint8)
    assert run(counter, y, 10_000) == [] and counter.total == 0


def test_level_follows_an_offset_change():
    counter = FrequencyCounter(1e5, 0.02, timeout_s=0.05)
    low = np.rint(40 + 20 * np.sin(2 * np.pi * np.arange(20_000) / 100)).astype(np.uint8)
    run(counter, low, 1_000)
    assert counter.level == pytest.approx(40, abs=1)
    for start in range(0, 20_000, 1_000):
        counter.feed(low[start : start + 1_000] + 150)
    assert counter.level == pytest.approx(190, abs=1)
    assert counter.frequency == pytest.approx(1000, rel=1e-4)


def test_irregular_events_give_their_mean_rate():
    rng = np.random.default_rng(10)
    y = np.zeros(1_000_000, np.uint8)
    starts = np.cumsum(rng.integers(20, 180, 9_000))
    for k in range(5):
        y[starts + k] = 200
    readings = run(FrequencyCounter(1e6, 0.5, level=100, hysteresis=50), y, 33_333)
    assert readings[0].frequency == pytest.approx(1e6 / np.diff(starts).mean(), rel=0.03)
    assert readings[0].uncertainty > 1e-3


def test_partial_result_during_a_long_gate():
    counter = FrequencyCounter(1e6, 10.0)
    assert counter.partial is None
    assert run(counter, adc_sine(200_000, 5000.0, 1e6), 10_000) == []
    assert counter.partial.frequency == pytest.approx(5000, rel=1e-5) and math.isnan(counter.frequency)


def test_float_samples_work_like_codes():
    codes = adc_sine(200_000, 4321.0, 1e6)
    volts = (codes.astype(np.float32) - 128) / 24.75
    a = run(FrequencyCounter(1e6, 0.05), codes, 9_000)
    b = run(FrequencyCounter(1e6, 0.05), volts, 9_000)
    np.testing.assert_allclose([r.frequency for r in b], 4321.0, rtol=5e-6)
    assert len(a) == len(b)
    volts[5_000:5_010] = math.nan
    assert run(FrequencyCounter(1e6, 0.05), volts, 9_000)[-1].frequency == pytest.approx(4321.0, rel=1e-5)
    volts[9_000:27_000] = math.nan  # two chunks without any sample
    readings = run(FrequencyCounter(1e6, 0.05), volts, 9_000)
    assert len(readings) == 3 and readings[0].start_index >= 27_000
    assert all(r.frequency == pytest.approx(4321.0, rel=1e-5) for r in readings)


def test_counter_rejects_nonsense():
    with pytest.raises(ValueError):
        FrequencyCounter(0.0)
    with pytest.raises(ValueError):
        FrequencyCounter(1e6, slope="sideways")
    assert FrequencyCounter(1e6).feed(np.zeros(0, np.uint8)) == []


@pytest.mark.parametrize("f", [1e6, 9.7e6])
def test_counter_keeps_up_with_24_million_samples_per_second(f):
    y = np.tile(adc_sine(1 << 20, f, 24e6), 4)
    times = []
    counter = FrequencyCounter(24e6, 0.1)
    for start in range(0, y.size, 1 << 16):
        begin = time.perf_counter()
        counter.feed(y[start : start + (1 << 16)], start)
        times.append(time.perf_counter() - begin)
    # The quickest tenth: the rest of the machine may be busy with something else.
    assert np.percentile(times, 10) < (1 << 16) / 24e6 * PATIENCE
