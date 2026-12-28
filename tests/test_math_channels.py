# SPDX-License-Identifier: GPL-3.0-or-later
"""Expression language of the math channels: safety, results, units, dependencies."""

from __future__ import annotations

import math
import time
import warnings

import numpy as np
import pytest

from scopestudio.core.types import MathSettings, Trace
from scopestudio.dsp import math_channels as mc

FS = 1e6
N = 10_000
T = (np.arange(N) - N // 2) / FS


@pytest.fixture(autouse=True)
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def tr(name, y, dt=1 / FS, t0=T[0], unit="V", **more):
    return Trace(name, np.asarray(y), dt, t0, unit, **more)


@pytest.fixture
def traces():
    return {
        "CH1": tr("CH1", np.sin(2 * np.pi * 1000 * T)),
        "CH2": tr("CH2", 0.5 + 2 * np.cos(2 * np.pi * 1000 * T), unit="A"),
    }


def value(expression, traces):
    return mc.evaluate(expression, traces).y


# ------------------------------------------------------------------ results


@pytest.mark.parametrize(
    ("expression", "reference"),
    [
        ("CH1 + CH2", lambda a, b, t: a + b),
        ("CH1 - CH2 * 2", lambda a, b, t: a - 2 * b),
        ("CH1 / CH2", lambda a, b, t: a / b),
        ("-CH1", lambda a, b, t: -a),
        ("CH1 ** 2", lambda a, b, t: a**2),
        ("CH2 // 1 + CH2 % 1", lambda a, b, t: b),
        ("ch1 + c2 + CH1", lambda a, b, t: 2 * a + b),
        ("sin(2*pi*1k*t)", lambda a, b, t: a),
        ("exp(ln(abs(CH1) + 1))", lambda a, b, t: np.abs(a) + 1),
        ("log10(1000) + log2(8) + sqrt(16) + sq(3)", lambda a, b, t: np.full(N, 19.0)),
        ("asin(CH1) + acos(CH1)", lambda a, b, t: np.full(N, math.pi / 2)),
        ("cosh(CH1)**2 - sinh(CH1)**2", lambda a, b, t: np.ones(N)),
        ("tan(atan(CH1)) + tanh(0)", lambda a, b, t: a),
        ("atan2(CH1, CH2)", lambda a, b, t: np.arctan2(a, b)),
        ("sign(CH1) * abs(CH1)", lambda a, b, t: a),
        ("floor(CH2) <= CH2 and CH2 <= ceil(CH2)", lambda a, b, t: np.ones(N)),
        ("round(CH1, 1)", lambda a, b, t: np.round(a, 1)),
        ("clip(CH1, -0.5, 0.5)", lambda a, b, t: np.clip(a, -0.5, 0.5)),
        ("min(CH1, CH2, 0)", lambda a, b, t: np.minimum(np.minimum(a, b), 0)),
        ("max(CH1, CH2)", lambda a, b, t: np.maximum(a, b)),
        ("max(CH2) - min(CH2)", lambda a, b, t: np.full(N, 4.0)),
        ("mean(CH2)", lambda a, b, t: np.full(N, 0.5)),
        ("rms(CH2)", lambda a, b, t: np.full(N, math.sqrt(0.25 + 2))),
        ("std(CH2)", lambda a, b, t: np.full(N, math.sqrt(2))),
        ("vpp(CH2) + median(3)", lambda a, b, t: np.full(N, 7.0)),
        ("where(CH1 > 0, CH1, 0)", lambda a, b, t: np.maximum(a, 0)),
        ("CH1 if CH1 > 0 else 0", lambda a, b, t: np.maximum(a, 0)),
        ("(CH1 > 0) & (CH2 > 0)", lambda a, b, t: ((a > 0) & (b > 0)) * 1.0),
        ("CH1 > 0 and CH2 > 0", lambda a, b, t: ((a > 0) & (b > 0)) * 1.0),
        ("(CH1 > 0) | (CH2 > 0)", lambda a, b, t: ((a > 0) | (b > 0)) * 1.0),
        ("(CH1 > 0) ^ (CH2 > 0)", lambda a, b, t: ((a > 0) ^ (b > 0)) * 1.0),
        ("not CH1 > 0", lambda a, b, t: (a <= 0) * 1.0),
        ("-0.5 < CH1 < 0.5", lambda a, b, t: (np.abs(a) < 0.5) * 1.0),
        ("CH1 == CH1", lambda a, b, t: np.ones(N)),
        ("CH1 != CH1 or False", lambda a, b, t: np.zeros(N)),
        ("deadband(CH1, 0.5)", lambda a, b, t: np.where(np.abs(a) > 0.5, a, 0)),
        ("ac(CH2)", lambda a, b, t: b - 0.5),
        ("cumsum(CH1 * 0 + 1)", lambda a, b, t: np.arange(1, N + 1.0)),
        ("fs * dt + e", lambda a, b, t: np.full(N, 1 + math.e)),
        ("db(10) - dbv(100)", lambda a, b, t: np.full(N, -20.0)),
        ("normalise(CH2)", lambda a, b, t: (b + 1.5) / 4),
        ("t", lambda a, b, t: t),
    ],
)
def test_expression(expression, reference, traces):
    expected = reference(traces["CH1"].y, traces["CH2"].y, T)
    np.testing.assert_allclose(value(expression, traces), expected, atol=1e-6)


def test_si_suffixes(traces):
    for text, number in {
        "10k": 1e4,
        "2.5M": 2.5e6,
        "3u": 3e-6,
        "3\u00b5": 3e-6,
        ".5m": 5e-4,
        "7n": 7e-9,
        "1e3": 1e3,
    }.items():
        assert value(f"{text} * 1", traces)[0] == pytest.approx(number)


def test_derivative_and_integral(traces):
    w = 2 * np.pi * 1000
    np.testing.assert_allclose(value("diff(CH1)", traces), w * np.cos(w * T), atol=0.002 * w)
    expected = (np.cos(w * T[0]) - np.cos(w * T)) / w
    np.testing.assert_allclose(value("integ(CH1)", traces), expected, atol=1e-8)


def test_derivative_of_a_ramp_is_exact_up_to_the_ends():
    ramp = {"CH1": tr("CH1", 3.0 + 250.0 * T)}
    for n in (3, 5, 101, 100_000):
        np.testing.assert_allclose(value(f"diff(CH1, {n})", ramp), 250.0, rtol=1e-6)


def test_derivative_smoothing_reduces_noise():
    noisy = {"CH1": tr("CH1", np.random.default_rng(0).normal(0, 1, N))}
    # Variance of a least-squares slope: 12 / (n (n**2 - 1)).
    for n in (5, 25):
        expected = math.sqrt(12 / (n * (n * n - 1))) * FS
        assert np.std(value(f"diff(CH1, {n})", noisy)) == pytest.approx(expected, rel=0.05)


def test_integral_of_an_offset_and_its_removal(traces):
    area = value("integ(CH2)", traces)
    assert area[0] == 0
    assert area[-1] == pytest.approx(0.5 * (N - 1) / FS, rel=0.01)
    assert abs(value("integ(CH2, 1)", traces)[-1]) < 1e-5


@pytest.mark.parametrize(
    ("expression", "gain_1k", "gain_50k"),
    [
        ("lowpass(CH1, 7k)", 1.0, 0.0),
        ("highpass(CH1, 7k)", 0.0, 1.0),
        ("bandpass(CH1, 20k, 100k)", 0.0, 1.0),
        ("bandstop(CH1, 20k, 100k, 3)", 1.0, 0.0),
        ("notch(CH1, 50k)", 1.0, 0.0),
        ("notch(CH1, 1k, 1)", 0.0, 1.0),
        ("avg(CH1, 21)", 1.0, 0.0),  # 20 samples = one period of 50 kHz
    ],
)
def test_filters_separate_two_tones(expression, gain_1k, gain_50k):
    low, high = np.sin(2 * np.pi * 1e3 * T), np.sin(2 * np.pi * 5e4 * T)
    y = value(expression, {"CH1": tr("CH1", low + high)})[1000:-1000]
    low, high = low[1000:-1000], high[1000:-1000]
    assert 2 * np.mean(y * low) == pytest.approx(gain_1k, abs=0.05)
    assert 2 * np.mean(y * high) == pytest.approx(gain_50k, abs=0.05)


def test_filter_is_6_db_down_at_the_corner():
    y = np.sin(2 * np.pi * 1e4 * T)
    out = value("lowpass(CH1, 10k, 3)", {"CH1": tr("CH1", y)})[2000:-2000]
    assert np.ptp(out) / 2 == pytest.approx(0.5, abs=0.01)


def test_low_pass_of_a_pwm_signal_has_no_transient_at_the_ends():
    pwm = np.where(np.arange(N) % 20 < 6, 10.0, 0.0)  # mean 3 V
    y = value("lowpass(CH1, 1k)", {"CH1": tr("CH1", pwm)})
    np.testing.assert_allclose(y, 3.0, atol=0.1)


def test_filter_corners_beyond_nyquist(traces):
    np.testing.assert_allclose(value("lowpass(CH1, 1M)", traces), traces["CH1"].y)
    np.testing.assert_allclose(value("highpass(CH1, 1M)", traces), 0)
    np.testing.assert_allclose(value("notch(CH1, 1M)", traces), traces["CH1"].y)
    # The upper edge of the band pass is gone, the lower one still works.
    assert np.abs(value("bandpass(CH1, 100k, 2M)", traces)[1000:-1000]).max() < 1e-3


def test_moving_average_of_squares_never_gets_negative():
    y = np.zeros(N)
    y[:50] = 1e6
    out = value("sqrt(avg(sq(CH1), 200))", {"CH1": tr("CH1", y)})
    assert np.isfinite(out).all()


def test_median_filter_removes_a_spike(traces):
    y = traces["CH1"].y.copy()
    y[777] = 50.0
    np.testing.assert_allclose(value("medfilt(CH1, 5)", {"CH1": tr("CH1", y)}), traces["CH1"].y, atol=0.02)


def test_delay(traces):
    y = value("delay(CH1, 100u)", traces)
    assert np.isnan(y[:100]).all() and np.isfinite(y[100:]).all()
    np.testing.assert_allclose(y[100:], traces["CH1"].y[:-100], atol=1e-9)
    earlier = value("delay(CH1, -2.5u)", traces)
    np.testing.assert_allclose(earlier[:-3], np.sin(2 * np.pi * 1000 * (T[:-3] + 2.5e-6)), atol=1e-4)


def test_resample_keeps_only_some_samples(traces):
    x = traces["CH1"].y  # 1 kHz sine, 1 MS/s
    kept = np.arange(0, len(x), 50)  # 20 kS/s
    for mode in (0, 1, 2):
        y = value(f"resample(CH1, 20k, {mode})", traces)
        assert len(y) == len(x)
        np.testing.assert_allclose(y[kept], x[kept], atol=1e-6)
    held = value("resample(CH1, 20k, 0)", traces)
    np.testing.assert_allclose(held, np.repeat(x[kept], 50)[: len(x)], atol=1e-6)
    lines = value("resample(CH1, 20k)", traces)
    np.testing.assert_allclose(lines[25 : kept[-1] : 50], (x[kept[:-1]] + x[kept[1:]]) / 2, atol=1e-6)
    assert np.isnan(lines[kept[-1] + 1 :]).all()  # nothing is known after the last new sample
    smooth = value("resample(CH1, 20k, 2)", traces)
    np.testing.assert_allclose(smooth[1000:-1000], x[1000:-1000], atol=2e-3)


def test_resample_shows_aliasing_and_starts_at_the_trigger():
    t = -333.4e-6 + np.arange(20_000) * 1e-6
    x = Trace("CH1", np.sin(2 * np.pi * 11e3 * t), 1e-6, -333.4e-6)
    y = mc.evaluate("resample(CH1, 10k, 2)", {"CH1": x}).y
    inside = slice(2500, -2500)
    np.testing.assert_allclose(y[inside], np.sin(2 * np.pi * 1e3 * t)[inside], atol=0.02)
    held = mc.evaluate("resample(CH1, 10k, 0)", {"CH1": x}).y
    steps = t[1:][np.abs(np.diff(held)) > 1e-3]
    offset = steps * 10e3 - np.rint(steps * 10e3)
    assert len(steps) > 150 and np.abs(offset).max() < 0.0101  # at multiples of 100 us


def test_resample_with_missing_samples_and_enough_rate(traces):
    y = traces["CH1"].y.copy()
    y[700:720] = np.nan
    gap = value("resample(CH1, 100k)", {"CH1": tr("CH1", y)})
    assert np.isnan(gap[700:720]).all() and np.isfinite(gap[:700]).all() and np.isfinite(gap[720:-20]).all()
    np.testing.assert_array_equal(value("resample(CH1, fs)", traces), traces["CH1"].y)
    late = Trace("CH1", np.ones(100), 1e-6, 1e-6)
    assert np.isnan(mc.evaluate("resample(CH1, 1k)", {"CH1": late}).y).all()  # no new sample in the record
    assert mc.evaluate("resample(CH1, 20k)", traces).unit == mc.evaluate("CH1", traces).unit


def test_am_and_fm_demodulation():
    am = 1 + 0.5 * np.sin(2 * np.pi * 500 * T)
    y = value("envelope(CH1)", {"CH1": tr("CH1", 3.0 + am * np.sin(2 * np.pi * 50e3 * T))})
    np.testing.assert_allclose(y[500:-500], am[500:-500], atol=0.01)
    phase = 2 * np.pi * 50e3 * T - 5e3 / 500 * np.cos(2 * np.pi * 500 * T)
    f = value("freq(CH1)", {"CH1": tr("CH1", np.sin(phase))})
    np.testing.assert_allclose(f[500:-500], (50e3 + 5e3 * np.sin(2 * np.pi * 500 * T))[500:-500], rtol=0.005)


def test_hilbert_phase_advances_360_degrees_per_period(traces):
    y = value("hilbert_phase(CH1)", traces)
    assert (y[-1000] - y[1000]) == pytest.approx(360 * (N - 2000) / 1000, abs=1)


def test_trends_per_cycle():
    k = np.arange(N) % 100
    cycle = np.arange(N) // 100
    width = np.where(cycle % 2, 30, 60)  # alternating duty cycle, 100 us period
    pwm = {"CH1": tr("CH1", np.where(k < width, 5.0, 0.0))}
    duty = value("cycle_duty(CH1)", pwm)
    assert np.isnan(duty[:50]).all() and np.isnan(duty[-50:]).all()
    assert duty[150] == pytest.approx(0.3, abs=0.001) and duty[250] == pytest.approx(0.6, abs=0.001)
    assert value("cycle_width(CH1)", pwm)[150] == pytest.approx(30e-6, abs=1e-7)
    assert value("cycle_freq(CH1)", pwm)[150] == pytest.approx(10e3, rel=1e-6)
    assert value("cycle_period(CH1)", pwm)[150] == pytest.approx(100e-6, rel=1e-6)
    assert value("cycle_mean(CH1)", pwm)[150] == pytest.approx(1.5, abs=0.01)
    assert value("cycle_rms(CH1)", pwm)[150] == pytest.approx(5 * math.sqrt(0.3), rel=0.01)
    assert np.isnan(value("cycle_freq(CH1 * 0)", pwm)).all()


def test_schmitt_ignores_noise_between_the_thresholds():
    y = np.array([0.5, 1.5, 0.5, 2.5, 1.5, 0.5, 1.5, 0.1, 1.5, 3.0])
    out = value("schmitt(CH1, 0.2, 2)", {"CH1": tr("CH1", y)})
    np.testing.assert_array_equal(out, [0, 0, 0, 1, 1, 1, 1, 0, 0, 1])


def test_correlation_peak_is_at_the_delay():
    rng = np.random.default_rng(0)
    y = rng.normal(size=N)
    result = mc.evaluate("xcorr(CH1, CH2)", {"CH1": tr("CH1", y), "CH2": tr("CH2", np.roll(y, 37))})
    peak = int(np.argmax(result.y))
    assert result.t0 + peak * result.dt == pytest.approx(37e-6, abs=1e-9)
    assert result.y[peak] == pytest.approx(1.0, abs=0.01)


# ------------------------------------------------------------------ bad numbers


@pytest.mark.parametrize(
    "expression", ["1/0", "CH1/0", "ln(-1)", "sqrt(-1)", "9**9**9", "(-8)**(1/3)", "ln(CH1*0)", "acos(2)"]
)
def test_undefined_results_become_nan_without_warnings(expression, traces):
    assert np.isnan(value(expression, traces)).all()


def test_isolated_poles_become_nan(traces):
    y = value("1/t", traces)
    assert np.isnan(y[N // 2]) and np.isfinite(np.delete(y, N // 2)).all()


@pytest.mark.parametrize(
    "name", ["lowpass(CH1, 10k)", "avg(CH1, 9)", "diff(CH1)", "envelope(CH1)", "detrend(CH1)"]
)
def test_nan_in_the_input_stays_local(name, traces):
    y = traces["CH1"].y.copy()
    clean = value(name, traces)
    y[5000] = np.nan
    out = value(name, {"CH1": tr("CH1", y)})
    assert np.flatnonzero(np.isnan(out)).tolist() == [5000]
    good = np.arange(N) != 5000
    np.testing.assert_allclose(out[good], clean[good], rtol=0.01, atol=0.01 * np.ptp(clean))


@pytest.mark.parametrize("name", sorted(mc.FUNCTIONS))
@pytest.mark.parametrize(
    "y", [np.zeros(1), np.ones(2), np.full(50, np.nan), np.full(50, 3.0), np.array([1.0, np.inf, 2.0])]
)
def test_every_function_survives_degenerate_records(name, y):
    f = mc.FUNCTIONS[name]
    args = ["CH1" if i not in f.number_args else str(2 + i) for i in range(f.min_args)]
    if name == "schmitt":
        args = ["CH1", "0", "1"]
    result = mc.evaluate(f"{name}({', '.join(args)})", {"CH1": tr("CH1", y)})
    assert len(result.y) == len(y)
    assert not np.isinf(result.y).any()


def test_input_is_never_modified_or_returned(traces):
    before = traces["CH1"].y.copy()
    for expression in ("CH1", "+CH1", "integ(CH1, 1)", "xcorr(CH1, CH1)", "clip(CH1, -9, 9)"):
        result = mc.evaluate(expression, traces)
        result.y[:] = 0
        np.testing.assert_array_equal(traces["CH1"].y, before)


# ------------------------------------------------------------------ time grids


def test_different_sampling_is_resampled_to_the_finest_common_grid():
    slow_t = -0.004 + np.arange(400) * 2e-5
    a = tr("CH1", np.sin(2 * np.pi * 100 * T))
    b = Trace("REF1", np.sin(2 * np.pi * 100 * slow_t).astype(np.float32), 2e-5, slow_t[0])
    result = mc.evaluate("CH1 - REF1", {"CH1": a, "REF1": b})
    assert result.dt == a.dt
    assert result.t0 == pytest.approx(-0.004) and result.t[-1] == pytest.approx(slow_t[-1])
    assert np.abs(result.y).max() < 1e-4


def test_shifted_trace_with_equal_rate_needs_no_interpolation():
    a, b = tr("CH1", np.arange(N) * 1.0), tr("CH2", np.arange(N) * 1.0, t0=T[0] + 100 / FS)
    result = mc.evaluate("CH1 - CH2", {"CH1": a, "CH2": b})
    assert len(result.y) == N - 100
    np.testing.assert_array_equal(result.y, 100.0)


def test_explicit_sample_interval(traces):
    result = mc.evaluate("CH1", traces, dt=5e-6)
    assert result.dt == 5e-6 and len(result.y) == N // 5
    np.testing.assert_allclose(result.y, traces["CH1"].y[::5], atol=1e-12)


def test_time_grid_errors(traces):
    late = tr("REF1", np.zeros(10), t0=100.0)
    with pytest.raises(mc.MathError, match="overlap"):
        mc.evaluate("CH1 + REF1", {**traces, "REF1": late})
    with pytest.raises(mc.MathError, match="million samples"):
        mc.evaluate("CH1", traces, dt=1e-12)
    with pytest.raises(mc.MathError, match="empty"):
        mc.evaluate("CH1", {"CH1": tr("CH1", [])})
    with pytest.raises(mc.MathError, match="no trace"):
        mc.evaluate("1 + 1", {})
    with pytest.raises(mc.MathError, match="CH2 is not available"):
        mc.evaluate("CH1 + CH2", {"CH1": traces["CH1"]})


# ------------------------------------------------------------------ units


@pytest.mark.parametrize(
    ("expression", "unit"),
    [
        ("CH1 * CH2", "W"),
        ("CH1 / CH2", "\u03a9"),
        ("CH2 / CH1", "S"),
        ("CH1 * CH1", "V\u00b2"),
        ("sqrt(CH1 * CH1)", "V"),
        ("CH1 ** 3", "V\u00b3"),
        ("CH1 / CH1", ""),
        ("CH1 + CH1 / 2", "V"),
        ("CH1 + 1", "V"),
        ("CH1 + CH2", ""),
        ("diff(CH1)", "V/s"),
        ("integ(CH1)", "V\u00b7s"),
        ("integ(CH2)", "C"),
        ("integ(CH1 * CH2)", "J"),
        ("CH1 * CH2 / CH1", "A"),
        ("1 / t", "Hz"),
        ("sin(CH1)", ""),
        ("CH1 > 0", ""),
        ("freq(CH1)", "Hz"),
        ("cycle_period(CH1)", "s"),
        ("dbv(CH1)", "dBV"),
        ("lowpass(abs(-CH2), 1k)", "A"),
        ("mean(CH2)", "A"),
        ("where(CH1 > 0, CH1, 0)", "V"),
        ("1 / CH1", "1/V"),
    ],
)
def test_unit_inference(expression, unit, traces):
    assert mc.evaluate(expression, traces).unit == unit


def test_explicit_unit_label_and_clipping(traces):
    traces["CH2"].clipped_high = True
    result = mc.evaluate("CH1 * CH2", traces, name="MATH3", unit="kg", label="mass")
    assert (result.name, result.unit, result.label) == ("MATH3", "kg", "mass")
    assert result.clipped_high and not result.clipped_low
    assert not mc.evaluate("CH1", traces).clipped_high


# ------------------------------------------------------------------ errors


@pytest.mark.parametrize(
    ("expression", "column", "text"),
    [
        ("CH1 + CH3", 7, "CH3"),
        ("CH1 + foo", 7, "foo"),
        ("2 * lowpas(CH1, 1)", 5, "lowpass"),
        ("lowpass(CH1, CH2)", 14, "number"),
        ("lowpass(CH1)", 1, "arguments"),
        ("CH1 +", 6, "incomplete"),
        ("CH1 + ) 2", 7, "yntax"),
        ("10k + bogus", 7, "bogus"),
        ("\u00b5 + 1", 1, "Unknown"),
        ("  bogus", 3, "bogus"),
        ("CH1.real", 1, "dot"),
        ("CH1[0]", 1, "index"),
        ("CH1 + 'x'", 7, "number"),
        ("CH1^2", 5, r"\*\*"),
        ("CH1 > 1 & CH2 > 2", 7, "parentheses"),
        ("log(CH1)", 1, "log10"),
        ("sin", 1, "function"),
        ("avg(CH1, n=5)", 1, "names"),
        ("1j * CH1", 1, "number"),
    ],
)
def test_validation_names_the_column(expression, column, text):
    message = mc.validate(expression)
    assert message is not None
    assert f"(column {column})" in message
    with pytest.raises(mc.MathError, match=text):
        mc.evaluate(expression, {"CH1": tr("CH1", [1.0])})


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('x')",
        "().__class__",
        "(lambda: 1)()",
        "[x for x in CH1]",
        "{1: 2}",
        "CH1 if",
        "f'{CH1}'",
        "a := 3",
        "CH1; CH2",
        "import os",
        "sin(*CH1)",
        "CH1 @ CH2",
        "1 << 100",
        "CH1 is CH2",
        "CH1 in CH2",
        "...",
        "None",
        "b'x'",
        "",
        "   ",
        "\0",
        "#",
        "(" * 249,
        "1" + "+1" * 300,
        "-" * 300 + "1",
        "sin(" * 90 + "1" + ")" * 90,
        "9" * 499,
        "max(" + "1," * 50 + "1)",
    ],
)
def test_everything_else_is_refused(expression):
    assert mc.validate(expression)


def test_validation_accepts_what_it_should():
    for preset in mc.PRESETS:
        assert mc.validate(preset.expression) is None, preset
    assert mc.validate("((CH1 > 1) & (CH2 < 2)) | (t > 0)") is None
    assert mc.validate("lowpass(CH1, fs/10)") is None
    assert mc.validate("lowpass(CH1, 10 * mean(CH2))") is None
    assert mc.validate("CH1\n + CH2") is None


@pytest.mark.parametrize(
    "expression",
    ["lowpass(CH1, -1)", "lowpass(CH1, 1k, 99)", "bandpass(CH1, 2k, 1k)", "avg(CH1, 0)", "schmitt(CH1, 2, 1)", "notch(CH1, 0)", "round(CH1, 99)", "delay(CH1, 0/0)", "resample(CH1, 0)", "resample(CH1, 1k, 3)"],
)  # fmt: skip
def test_impossible_arguments(expression, traces):
    with pytest.raises(mc.MathError, match=r"column 1"):
        mc.evaluate(expression, traces)


def test_help_table_is_complete():
    for name, f in mc.FUNCTIONS.items():
        assert f.signature.startswith(name + "(") and f.help and f.group
        assert f.min_args <= f.max_args
    assert mc.FUNCTIONS["lowpass"].min_args == 2 and mc.FUNCTIONS["lowpass"].max_args == 3
    names = "abs sqrt sq exp ln log10 log2 sin cos tan asin acos atan atan2 sinh cosh tanh sign floor ceil round clip"
    names += " min max mean rms std median diff integ lowpass highpass bandpass notch avg delay envelope hilbert_phase"
    names += " freq db dbv cumsum detrend normalise deadband schmitt where resample"
    assert set(names.split()) <= set(mc.FUNCTIONS)


def test_presets_evaluate(traces):
    for preset in mc.PRESETS:
        result = mc.evaluate(preset.expression, traces, unit=preset.unit)
        assert np.isfinite(result.y).any(), preset
    by_label = {p.label: p for p in mc.PRESETS}
    power = next(p for label, p in by_label.items() if label.startswith("Power"))
    assert mc.evaluate(power.expression, traces).unit == power.unit == "W"


# ------------------------------------------------------------------ several channels


def test_dependencies_are_resolved_in_any_order(traces):
    settings = [
        MathSettings(True, "MATH2 * 2"),
        MathSettings(False, "MATH3 + 1"),  # hidden, but needed
        MathSettings(True, "CH1", unit="", label="copy"),
        MathSettings(True, "bogus"),
    ]
    result = mc.evaluate_all(settings, traces)
    assert set(result.traces) == {"MATH1", "MATH3"}
    np.testing.assert_allclose(result.traces["MATH1"].y, 2 * (traces["CH1"].y + 1))
    assert result.traces["MATH3"].label == "copy" and result.traces["MATH3"].unit == "V"
    assert list(result.errors) == ["MATH4"] and "bogus" in result.errors["MATH4"]


def test_circles_are_reported_and_do_not_disturb_others(traces):
    settings = [MathSettings(True, e) for e in ("MATH2", "MATH3 + 1", "MATH1", "CH1")]
    result = mc.evaluate_all(settings, traces)
    assert set(result.traces) == {"MATH4"}
    assert all("circle" in result.errors[k] for k in ("MATH1", "MATH2", "MATH3"))
    alone = mc.evaluate_all([MathSettings(True, "MATH1 + 1")], traces)
    assert "circle" in alone.errors["MATH1"]


def test_stale_results_are_not_used(traces):
    """A MATH trace of an earlier frame in the input must not break a circle silently."""
    stale = {**traces, "MATH1": tr("MATH1", np.full(N, 99.0))}
    result = mc.evaluate_all([MathSettings(True, "CH1"), MathSettings(True, "MATH1")], stale)
    np.testing.assert_array_equal(result.traces["MATH2"].y, traces["CH1"].y)


def test_missing_trace_and_missing_channel(traces):
    result = mc.evaluate_all([MathSettings(True, "REF2"), MathSettings(True, "MATH4")], traces)
    assert "REF2" in result.errors["MATH1"] and "MATH4" in result.errors["MATH2"]


def test_simple_expressions_are_fast():
    big = {
        c: tr(c, np.random.default_rng(0).normal(size=1_000_000).astype(np.float32)) for c in ("CH1", "CH2")
    }
    durations = []
    for _ in range(3):
        start = time.thread_time()
        mc.evaluate("CH1 * CH2 + 1", big)
        durations.append(time.thread_time() - start)
    assert min(durations) < 0.2  # processor time, about 10 ms on a free core
