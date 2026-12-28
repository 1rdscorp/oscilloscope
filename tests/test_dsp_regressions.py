# SPDX-License-Identifier: GPL-3.0-or-later
"""Signals that once gave wrong results in the signal processing, one section per cause."""

import math
import tracemalloc

import numpy as np
import pytest

from scopestudio.core.types import FilterKind, FilterSettings, MathSettings, MeasurementRequest, Trace
from scopestudio.dsp import jitter
from scopestudio.dsp import math_channels as mc
from scopestudio.dsp import measurements as M
from scopestudio.dsp.counter import FrequencyCounter
from scopestudio.dsp.filters import DESIGNS, apply_filter, response
from scopestudio.dsp.interpolation import half_way, sinc_resample
from scopestudio.dsp.persistence import PersistenceMap
from scopestudio.dsp.phase import lissajous

pytestmark = pytest.mark.filterwarnings("error")
LSB = 0.04


def codes(n: int, cycles_per_sample: float, amplitude=80.0, phase=0.1, noise=0.7, seed=1) -> np.ndarray:
    """A sine in ADC codes around 0 with ordinary converter noise."""
    angle = 2 * np.pi * np.mod(cycles_per_sample * np.arange(n) + phase, 1.0)
    return np.rint(amplitude * np.sin(angle) + np.random.default_rng(seed).normal(0, noise, n))


def volts(code: np.ndarray, rate=1.0, name="CH1") -> Trace:
    return Trace(name, (code * LSB).astype(np.float32), 1 / rate, lsb=LSB)


def count(counter: FrequencyCounter, y: np.ndarray, chunk: int) -> list:
    readings = []
    for start in range(0, y.size, chunk):
        readings += counter.feed(y[start : start + chunk], start)
    return readings


def raw(code: np.ndarray) -> np.ndarray:
    return np.clip(code + 128, 0, 255).astype(np.uint8)


# -- math channels: corners far below the sample rate, constant signals ------------------------------


@pytest.fixture
def three_milliseconds() -> dict[str, Trace]:
    """Three periods of 1 kHz around 2.36 V."""
    t = np.arange(90_000) / 30e6
    return {"CH1": Trace("CH1", (2.36 + np.sin(2 * np.pi * 1000 * t + 0.3)).astype(np.float32), 1 / 30e6)}


@pytest.mark.parametrize(
    "expression, mean_share, rest_share",
    [
        ("lowpass(CH1, 1m)", 1, 0),
        ("lowpass(CH1, 1)", 1, 0),
        ("lowpass(CH1, 1e-300)", 1, 0),
        ("highpass(CH1, 1m)", 0, 1),
        ("highpass(CH1, 1)", 0, 1),
        ("notch(CH1, 1m)", 1, 1),
        ("bandstop(CH1, 1m, 2m)", 1, 1),
        ("bandpass(CH1, 1m, 2m)", 0, 0),
        ("bandpass(CH1, 1m, 1M)", 0, 1),
        ("bandstop(CH1, 1m, 10M)", 1, 0),
    ],
)
def test_corner_with_a_period_beyond_the_record(three_milliseconds, expression, mean_share, rest_share):
    """``1m`` is easily typed for ``1M``: 10 orders of magnitude below the sample rate."""
    y = three_milliseconds["CH1"].y.astype(np.float64)
    expected = mean_share * y.mean() + rest_share * (y - y.mean())
    np.testing.assert_allclose(mc.evaluate(expression, three_milliseconds).y, expected, atol=0.01)


def test_notch_wider_than_the_spectrum_is_stable(three_milliseconds):
    y = mc.evaluate("notch(CH1, 1k, 0.001)", three_milliseconds).y
    assert np.ptp(y) < 0.05 and y.mean() == pytest.approx(2.36, abs=0.01)


def test_notch_removes_exactly_its_frequency_near_half_the_sample_rate():
    t = np.arange(20_000) / 1e6
    trace = Trace("CH1", np.sin(2 * np.pi * 400e3 * t) + np.sin(2 * np.pi * 300e3 * t), 1e-6)
    y = mc.evaluate("notch(CH1, 400k, 100)", {"CH1": trace}).y[2000:-2000]
    line = np.abs(np.fft.rfft(y * np.hanning(y.size))) * 4 / y.size
    frequency = np.fft.rfftfreq(y.size, 1e-6)
    assert line[np.argmin(np.abs(frequency - 400e3))] < 1e-4
    assert line[np.argmin(np.abs(frequency - 300e3))] == pytest.approx(1, abs=0.01)


@pytest.mark.parametrize("kind", [np.float32, np.float64])
def test_rounding_errors_are_no_signal(kind):
    y = (3.3 * (1 + np.random.default_rng(2).integers(0, 3, 5000) * np.finfo(kind).eps)).astype(kind)
    assert np.ptp(y) > 0
    low, high = jitter.two_levels(y)
    assert low == high == pytest.approx(3.3)
    assert jitter.find_edges(y)[0].size == 0
    trace = Trace("MATH1", y, 1e-6)
    assert math.isnan(M.measure("freq", trace)) and M.measure("edges_total", trace) == 0


def test_trend_of_a_filtered_steady_level_is_empty():
    steady = {"CH1": Trace("CH1", np.full(5000, 1.25, np.float32), 1e-6)}
    assert np.isnan(mc.evaluate("cycle_freq(lowpass(CH1, 10k))", steady).y).all()


@pytest.mark.parametrize("error", [ValueError, ZeroDivisionError, MemoryError, np.linalg.LinAlgError])
def test_errors_of_libraries_become_messages(monkeypatch, three_milliseconds, error):
    def fail(grid, x):
        raise error("no way")

    function = mc.FUNCTIONS["detrend"]
    monkeypatch.setitem(mc.FUNCTIONS, "detrend", mc.MathFunction(**{**vars(function), "impl": fail}))
    with pytest.raises(mc.MathError, match=r"detrend: no way \(column 5\)"):
        mc.evaluate("1 + detrend(CH1)", three_milliseconds)


def test_nothing_that_goes_wrong_in_one_channel_reaches_the_others(monkeypatch, three_milliseconds):
    def fail(grid, x):
        raise RuntimeError("no way")

    function = mc.FUNCTIONS["detrend"]
    monkeypatch.setitem(mc.FUNCTIONS, "detrend", mc.MathFunction(**{**vars(function), "impl": fail}))
    settings = [MathSettings(True, e) for e in ("detrend(CH1)", "CH1 * 2", "MATH1 + 1")]
    result = mc.evaluate_all(settings, three_milliseconds)
    assert set(result.traces) == {"MATH2"}
    assert "no way" in result.errors["MATH1"] and "MATH1" in result.errors["MATH3"]


# -- signals above 0.3 of the sample rate ------------------------------------------------------------


@pytest.mark.parametrize(
    "index", [np.arange(499), np.array([0, 3, 250, 498]), np.array([[20, 30], [40, 50]])]
)
def test_half_way_values_are_those_of_the_sinc_interpolation(index):
    y = np.random.default_rng(3).normal(size=500)
    expected = sinc_resample(y, 0.0, 1.0, index.ravel() + 0.5).reshape(index.shape)
    np.testing.assert_allclose(half_way(y, index), expected, atol=1e-9)
    np.testing.assert_allclose(half_way(y.astype(np.float32), index), expected, atol=1e-5)


FAST = [
    (30e6, 9.5e6), (30e6, 11e6), (30e6, 12e6), (30e6, 12.288e6), (30e6, 14e6), (30e6, 14.31818e6),
    (24e6, 9.6e6), (12e6, 5e6), (8e6, 3.2768e6), (48e6, 20e6),
]  # fmt: skip


@pytest.mark.parametrize("rate, f", FAST)
@pytest.mark.parametrize("n", [300, 5000, 100_000])
def test_measurements_of_fast_sines(rate, f, n):
    for seed in range(8 if n < 100_000 else 1):
        a = M.TraceAnalysis(volts(codes(n, f / rate, phase=seed / 8, seed=seed), rate))
        assert a.frequency == pytest.approx(f, rel=1e-3 if n < 1000 else 2e-5)

        def value(kind: str, a=a) -> float:
            return M._evaluate(M.REGISTRY[kind], [a])

        whole = 2 * f / rate * (n - 1)
        assert abs(value("edges_total") - whole) <= 2.01
        assert abs(value("cycles") - whole / 2) <= 2.01
        assert value("pulse_rate") == pytest.approx(f, abs=2.01 * rate / n)
        assert value("period_max") < 1.4 / f and value("period_jitter") < 0.1 / rate
        # Where the same five points of the wave come again and again, they show no true middle level.
        wide = f / rate == 0.4
        assert value("width_pos") == pytest.approx(0.5 / f, rel=0.25 if wide else 0.07)
        assert value("duty_pos") == pytest.approx(50, abs=12 if wide else 3.5)


@pytest.mark.parametrize("amplitude, ratio", [(20, 0.38), (20, 0.45), (8, 0.36), (8, 0.41), (5, 0.33)])
def test_frequency_of_small_fast_signals(amplitude, ratio):
    for seed in range(10):
        trace = volts(codes(3000, ratio, amplitude, seed / 10, seed=seed))
        assert M.measure("freq", trace) == pytest.approx(ratio, rel=2e-3)
        found = M.measure("edges_total", trace)
        assert math.isnan(found) or found == pytest.approx(2 * ratio * 2999, abs=8)


def test_cycles_that_cannot_be_told_apart_are_not_counted():
    trace = volts(codes(20_000, 0.4934))
    assert M.measure("freq", trace) == pytest.approx(0.4934, rel=1e-5)
    for kind in ("edges_total", "pulses_pos", "cycles", "pulse_rate", "duty_pos", "period_jitter"):
        assert math.isnan(M.measure(kind, trace)), kind
    assert jitter.find_edges(trace.y)[0].size == 0


def test_fast_bursts_keep_their_edges():
    y = codes(100_000, 0.43, amplitude=0.0)
    carrier = codes(100_000, 0.43, noise=0.0)
    for start in range(5_000, 100_000, 20_000):
        y[start : start + 2_000] += carrier[start : start + 2_000]
    trace = volts(y)
    assert M.measure("edges_total", trace) == pytest.approx(5 * 0.86 * 2_000, abs=12)
    assert M.measure("freq", trace) == pytest.approx(0.43, rel=1e-3)


def test_delay_and_jitter_of_fast_sines():
    a, b = volts(codes(5000, 0.4096)), volts(codes(5000, 0.4096, phase=0.1 - 0.2, seed=2))
    assert M.measure("phase_rr", a, b) == pytest.approx(-72, abs=1)
    result = jitter.period_jitter(a)
    assert result.count == pytest.approx(0.4096 * 5000, abs=2)
    assert result.mean == pytest.approx(1 / 0.4096, rel=1e-3) and result.maximum < 1.1 / 0.4096
    trend = mc.evaluate("cycle_freq(CH1)", {"CH1": a}).y
    assert np.nanmedian(trend) == pytest.approx(0.4096, rel=0.02) and np.nanmin(trend) > 0.36


COUNTED = [(30e6, 9.5e6), (30e6, 12.288e6), (30e6, 13.56e6), (30e6, 14.31818e6), (8e6, 3.579545e6)]


@pytest.mark.parametrize("rate, f", COUNTED)
@pytest.mark.parametrize("chunk", [1 << 16, 997, 50])
def test_counter_of_fast_signals(rate, f, chunk):
    n = 1_000_000 if chunk > 1000 else 60_000
    gate = 0.4 * n / rate
    counter = FrequencyCounter(rate, max(gate, 1e-3))
    readings = count(counter, raw(codes(n, f / rate)), chunk)
    assert readings
    for r in readings:
        assert r.frequency == pytest.approx(f, rel=2e-7 if n > 100_000 else 2e-5)
        assert r.uncertainty < 2e-5 and r.duty == pytest.approx(0.5, abs=0.02)
    # The interpolation holds back 15 samples, and the level may settle in the first chunks.
    assert counter.total == pytest.approx(f / rate * n, abs=10)


@pytest.mark.parametrize("amplitude, ratio", [(20, 0.36), (20, 0.45), (8, 0.36), (8, 0.41)])
def test_counter_of_small_fast_signals(amplitude, ratio):
    readings = count(FrequencyCounter(1e6, 0.1), raw(codes(300_000, ratio, amplitude)), 1 << 16)
    assert len(readings) == 2
    assert all(r.frequency == pytest.approx(ratio * 1e6, rel=2e-5) for r in readings)


def test_counter_gives_no_reading_instead_of_a_wrong_one():
    counter = FrequencyCounter(1e6, 0.05)
    assert count(counter, raw(codes(200_000, 0.495)), 10_000) == []
    assert math.isnan(counter.frequency) and counter.partial is None
    assert counter.too_fast and math.isfinite(counter.level)
    readings = counter.feed(raw(codes(200_000, 0.4)))
    assert readings[-1].frequency == pytest.approx(0.4e6, rel=1e-6) and not counter.too_fast


def test_counter_follows_a_signal_that_becomes_fast_and_slow_again():
    ratio = np.repeat([0.05, 0.43, 0.02, 0.37, 0.01], 30_000)
    phase = np.cumsum(ratio)
    y = raw(np.rint(80 * np.sin(2 * np.pi * phase) + np.random.default_rng(4).normal(0, 0.7, phase.size)))
    for chunk in (150_000, 7_001, 100):
        counter = FrequencyCounter(1e6, 0.1, level=128, hysteresis=48)
        count(counter, y, chunk)
        # Chunks of 100 samples tell only a little later that the signal has become fast.
        assert counter.total == pytest.approx(phase[-1], abs=2 if chunk > 256 else 6), chunk


# -- transitions that never pass both levels ---------------------------------------------------------


def test_edge_that_sags_does_not_remove_the_other_measurements():
    """A supply that starts, sags once and then reaches its voltage."""
    t = [0, 500, 520, 800, 820, 1000, 1020, 1500, 1520, 5000]
    v = [0, 0, 2.2, 2.2, 1.0, 1.0, 2.2, 2.2, 3.3, 3.3]
    y = np.interp(np.arange(5000), t, v) + np.random.default_rng(5).normal(0, 0.02, 5000)
    requests = [MeasurementRequest(k) for k in ("vpp", "vtop", "rise_time", "slew_rise", "rise_time_20_80")]
    values = M.measure_many(requests, {"CH1": Trace("CH1", y.astype(np.float32), 1e-6)})
    assert values[:2] == pytest.approx([3.4, 3.3], abs=0.05)
    assert all(math.isnan(v) for v in values[2:4])


def test_every_kind_copes_with_short_and_noisy_records():
    rng = np.random.default_rng(6)
    requests = [MeasurementRequest(kind, "CH1", "CH2") for kind in M.REGISTRY]
    for n in (1, 2, 3, 5, 20, 40, 60, 200):
        for _ in range(12):
            traces = {
                name: volts(np.rint(rng.normal(0, 1.5, n) + np.linspace(0, rng.uniform(0, 8), n)), name=name)
                for name in ("CH1", "CH2")
            }
            for request in requests:
                sources = [traces["CH1"], traces["CH2"]][: 1 + M.REGISTRY[request.kind].two_channel]
                with np.errstate(all="ignore"):
                    float(M.REGISTRY[request.kind].compute(*map(M.TraceAnalysis, sources)))
            assert len(M.measure_many(requests, traces)) == len(requests)


def test_one_failing_kind_leaves_the_others(monkeypatch):
    def fail(a):
        raise IndexError("no way")

    broken = M.MeasurementDef("vmax", "", "Voltage", "V", False, "", fail)
    monkeypatch.setitem(M.REGISTRY, "vmax", broken)
    requests = [MeasurementRequest("vmax"), MeasurementRequest("vmin")]
    values = M.measure_many(requests, {"CH1": volts(codes(100, 0.1, noise=0))})
    assert math.isnan(values[0]) and values[1] == pytest.approx(-80 * LSB, rel=0.1)


# -- XY persistence ----------------------------------------------------------------------------------


def draw_xy(n: int) -> tuple[PersistenceMap, float]:
    """A map with ``n`` samples of two fast sines and the peak of the memory needed in MB."""
    t = np.arange(n)
    x, y = np.sin(2 * np.pi * 0.2331 * t), np.cos(2 * np.pi * 0.2331 * t)
    pixels = PersistenceMap(900, 700)
    pixels.set_view((-1.1, 1.1), (-1.1, 1.1))
    tracemalloc.start()
    try:
        pixels.add(x, y)
        return pixels, tracemalloc.get_traced_memory()[1] / 1e6
    finally:
        tracemalloc.stop()


def test_xy_with_few_samples_per_period_needs_little_memory():
    small, _ = draw_xy(2_000)
    large, memory = draw_xy(60_000)
    assert memory < 500
    # The same light per line, whether or not the number of points was cut.
    assert large.density.sum() / 60_000 == pytest.approx(small.density.sum() / 2_000, rel=0.01)


def test_repeated_xy_figure_has_no_gaps():
    """Three samples per period: the same three lines again and again."""
    pictures = []
    for n in (300, 150_000):
        angle = 2 * np.pi / 3 * np.arange(n) + 0.2
        pixels = PersistenceMap(900, 700)
        pixels.set_view((-1.1, 1.1), (-1.1, 1.1))
        pixels.add(np.sin(angle), np.cos(angle))
        pictures.append(pixels.density / n)
    lit = pictures[0] > 0
    assert np.count_nonzero(lit) > 1000
    assert np.mean(pictures[1][lit] > 0.2 * np.median(pictures[0][lit])) > 0.95


# -- eye diagram of long records ---------------------------------------------------------------------


@pytest.mark.parametrize("runt", [None, 50_000, 150_000, 299_990])
def test_eye_covers_the_whole_record(runt):
    n = 300_000
    bits = np.random.default_rng(7).integers(0, 2, n // 10)
    if runt is not None:
        bits[runt // 10 - 1 : runt // 10 + 1] = 0, 1
    y = np.repeat(bits, 10).astype(np.float32)
    if runt is not None:
        y[runt : runt + 10] = 0.5
    result = jitter.eye_diagram(Trace("CH1", y, 1e-6), 10e-6, width=480)
    hits = result.mask_hits([(0.9, 0.4), (1.1, 0.4), (1.1, 0.6), (0.9, 0.6)])
    assert (hits > 0) == (runt is not None)
    points = result.density.sum() / 2  # the map shows every unit interval twice
    assert points == pytest.approx(48 * n, rel=1e-3)


def test_eye_of_a_very_long_record_uses_every_sample_and_column(monkeypatch):
    monkeypatch.setattr(jitter, "_MAX_EYE_POINTS", 500_000)
    monkeypatch.setattr(jitter, "_EYE_CHUNK", 1 << 12)
    y = np.repeat(np.random.default_rng(8).integers(0, 2, 10_000), 10).astype(np.float32)
    density = jitter.eye_diagram(Trace("CH1", y, 1e-6), 10e-6).density
    assert density.sum() / 2 == 5 * (y.size - 1)
    # The sampling is locked to the bits: 10 samples and 200 columns per bit.
    columns = density.sum(axis=0)
    assert columns.min() > 0.8 * columns.mean() and columns.max() < 1.2 * columns.mean()


# -- counter without a signal ------------------------------------------------------------------------


@pytest.mark.parametrize("noise", [0.35, 0.5, 0.7, 1.0])
@pytest.mark.parametrize("chunk", [1 << 16, 1000, 50])
def test_counter_ignores_converter_noise(noise, chunk):
    n = 3_000_000 if chunk > 1000 else 100_000
    y = raw(np.rint(np.random.default_rng(9).normal(0.2, noise, n)))
    counter = FrequencyCounter(1e6, 0.02)
    assert count(counter, y, chunk) == []
    assert counter.total == 0 and math.isnan(counter.level)


def test_totaliser_counts_nothing_between_rare_pulses():
    rate, n = 1e4, 400_000
    t = np.arange(n) / rate
    y = np.random.default_rng(10).normal(0, 0.7, n) + 100 * ((t >= 1) & (np.mod(t, 10) < 0.01))
    counter = FrequencyCounter(rate, 1.0)
    count(counter, raw(np.rint(y)), 4_096)
    assert counter.total == 3


@pytest.mark.parametrize("height", [6, 10, 14])
def test_small_rare_pulses_are_a_signal(height):
    """They have the span of noise, but their quiet level does not lie in the middle of it."""
    n = 1_000_000
    y = np.random.default_rng(11).normal(0, 0.6, n) + height * (np.mod(np.arange(n), 5_000) < 5)
    readings = count(FrequencyCounter(1e6, 0.4), raw(np.rint(y)), 20_000)
    assert len(readings) == 2
    assert all(r.frequency == pytest.approx(200, rel=1e-4) for r in readings)


# -- distortion --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rate, f, thd",
    [(30e6, 1e6, 14.14), (30e6, 9e6, 14.14), (5e6, 1.5e6, 14.14), (30e6, 10e6, None), (3e6, 1e6, None),
     (12e6, 4e6, None), (4e6, 1e6, None)],
)  # fmt: skip
def test_thd_of_fast_signals(rate, f, thd):
    """10 % each of the second and third harmonic; both can lie above half the sample rate."""
    angle = 2 * np.pi * f / rate * np.arange(20_000)
    y = np.sin(angle + 0.2) + 0.1 * np.sin(2 * angle + 0.5) + 0.1 * np.sin(3 * angle + 1)
    trace = Trace("CH1", y, 1 / rate)
    measured = M.measure("thd", trace)
    if thd is None:
        assert math.isnan(measured) and math.isfinite(M.measure("thdn", trace))
    else:
        assert measured == pytest.approx(thd, abs=0.05)
        assert M.measure("thdn", trace) == pytest.approx(thd, abs=0.05)


# -- Lissajous figure --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, ratio",
    [(20_000, r) for r in (0.01, 0.2, 0.3, 0.38, 0.4, 0.45, 0.48)]
    + [(300_000, 1 / 6), (300_000, 0.11), (1_000_000, 0.04), (1_000_000, 0.0625), (1_000_000, 1e-5)],
)
@pytest.mark.parametrize("phase", [90.0, -45.0])
def test_lissajous_phase_has_the_right_sign(n, ratio, phase):
    result = lissajous(codes(n, ratio, phase=0), codes(n, ratio, phase=phase / 360, seed=2))
    assert result.phase_deg == pytest.approx(phase, abs=1)
    assert result.roundness > 0.98


def test_lissajous_averages_the_noise_of_long_slow_records():
    result = lissajous(codes(1_000_000, 3e-6, noise=60), codes(1_000_000, 3e-6, noise=60, phase=0.35, seed=2))
    assert result.phase_deg == pytest.approx(90, abs=3) and result.roundness > 0.9


# -- wide band stop ----------------------------------------------------------------------------------


@pytest.mark.parametrize("design", DESIGNS)
@pytest.mark.parametrize("zero_phase", [False, True])
def test_wide_band_stop_does_what_its_response_says(design, zero_phase):
    n, rate = 60_000, 1e6
    t = np.arange(n) / rate
    for order in (6, 7, 8, 9, 10, 12):
        for low, high in ((100, 3_100), (100, 10_000), (100, 90_000), (1_000, 100_000), (10_000, 200_000)):
            s = FilterSettings(FilterKind.BANDSTOP, low, high, order, design, zero_phase)
            tone = 2 * high
            y = apply_filter(np.sin(2 * np.pi * tone * t), 1 / rate, s)
            gain = math.sqrt(2) * float(y[n // 2 : n // 2 + 20_000].std())
            expected = abs(response(s, 1 / rate, [tone])[0])
            assert gain == pytest.approx(expected, abs=0.01), (order, low, high)
            assert np.abs(y).max() < 3
            stopped = abs(response(s, 1 / rate, [math.sqrt(low * high)])[0])
            assert stopped < (2e-3 if design == "elliptic" else 0.01)


def test_band_stop_without_corners_does_nothing():
    y = np.random.default_rng(12).normal(size=500)
    s = FilterSettings(FilterKind.BANDSTOP, 0.0, 0.0)
    np.testing.assert_array_equal(apply_filter(y, 1e-6, s), y)
    assert response(s, 1e-6, [1e3])[0] == 1


# -- noise in short records --------------------------------------------------------------------------


@pytest.mark.parametrize("noise", [0.4, 0.5, 0.7])
@pytest.mark.parametrize("n", [100, 250, 1000, 5000])
def test_noise_has_no_frequency(noise, n):
    rng = np.random.default_rng(13)
    shown = 0
    for _ in range(100):
        trace = volts(np.rint(rng.uniform(-0.5, 0.5) + rng.normal(0, noise, n)))
        shown += any(math.isfinite(M.measure(kind, trace)) for kind in ("freq", "duty_pos", "width_pos"))
    assert shown <= 4


@pytest.mark.parametrize("amplitude", [2, 3])
def test_few_cycles_of_a_small_signal_are_not_noise(amplitude):
    for seed in range(20):
        trace = volts(codes(1000, 0.0025, amplitude, seed / 20, noise=0.5, seed=seed))
        assert math.isfinite(M.measure("freq", trace))
