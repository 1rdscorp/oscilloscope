# SPDX-License-Identifier: GPL-3.0-or-later
"""Frequency response measurement on systems with a known transfer function."""

from __future__ import annotations

import math

import numpy as np
import pytest

from scopestudio.core.types import Trace
from scopestudio.dsp import bode as bd


def record(
    gain: complex,
    f,
    cycles=10.3,
    per_cycle=50.0,
    offset=0.0,
    noise=0.0,
    amplitude=1.0,
    t0=-0.01,
    seed=0,
    dt=None,
):
    """What a channel shows when a unit cosine passes a system with complex ``gain``."""
    dt = dt or 1 / (f * per_cycle)
    n = int(cycles / (f * dt))
    t = t0 + np.arange(n) * dt
    y = offset + amplitude * np.real(gain * np.exp(2j * np.pi * f * t))
    if noise:
        y = y + np.random.default_rng(seed).normal(0, noise, n)
    return Trace("CH", y, dt, t0)


def low_pass(f, corner=1000.0):
    return 1 / (1 + 1j * np.asarray(f) / corner)


def sweep(response, start=10.0, stop=1e5, points=81):
    f = np.geomspace(start, stop, points)
    return bd.BodeResult([bd.BodePoint(x, complex(response(x))) for x in f])


# ------------------------------------------------------------------ plan


def test_logarithmic_plan():
    plan = bd.plan_sweep(20, 20_000, 4, settle_s=0.1, settle_cycles=5, cycles=10, min_capture_s=0.02)
    np.testing.assert_allclose([p.frequency for p in plan], [20, 200, 2000, 20_000])
    np.testing.assert_allclose([p.settle_s for p in plan], [0.25, 0.1, 0.1, 0.1])
    np.testing.assert_allclose([p.capture_s for p in plan], [0.55, 0.055, 0.02, 0.02])
    assert [p.index for p in plan] == [0, 1, 2, 3]
    assert bd.sweep_duration(plan) == pytest.approx(0.55 + 0.645)


def test_linear_plan_and_single_point():
    np.testing.assert_allclose(bd.sweep_frequencies(0, 1000, 5, logarithmic=False), [250, 500, 750, 1000])
    np.testing.assert_allclose(bd.sweep_frequencies(1000, 100, 3), [1000, math.sqrt(1e5), 100])  # downwards
    assert bd.sweep_frequencies(50, 50, 10).tolist() == [50]


def test_sample_rate_suggestion():
    rates = (20e3, 100e3, 1e6, 12e6)
    plan = bd.plan_sweep(100, 1e6, 3, sample_rates=rates)
    assert [p.sample_rate for p in plan] == [20e3, 1e6, 12e6]
    assert bd.suggest_sample_rate(100, ()) == 0


@pytest.mark.parametrize("arguments", [(0, 100), (-1, 100), (10, math.inf), (10, 0)])
def test_impossible_sweeps(arguments):
    with pytest.raises(ValueError):
        bd.sweep_frequencies(*arguments, 10)
    with pytest.raises(ValueError):
        bd.plan_sweep(10, 100, cycles=0)


# ------------------------------------------------------------------ one tone


@pytest.mark.parametrize("cycles", [1.0, 1.4, 2.7, 10.3, 100.9])
def test_tone_amplitude_and_phase_are_exact(cycles):
    trace = record(0.7 * np.exp(1j * 0.9), 1234.5, cycles=cycles, offset=2.0)
    tone = bd.measure_tone(trace, 1234.5)
    assert tone.phasor == pytest.approx(0.7 * np.exp(1j * 0.9), abs=1e-9)
    assert tone.offset == pytest.approx(2.0)
    assert tone.cycles == math.floor(cycles)
    assert tone.snr_db > 100


def test_tone_rejects_other_components():
    trace = record(1.0, 1000.0, cycles=30, per_cycle=100)
    t = trace.t
    trace.y = trace.y + 0.5 * np.sin(2 * np.pi * 3000 * t) + 0.5 * np.sin(2 * np.pi * 1730 * t)
    tone = bd.measure_tone(trace, 1000.0)
    assert tone.phasor == pytest.approx(1.0, abs=1e-3)
    assert tone.residual_rms == pytest.approx(0.5, rel=0.02)


def test_long_records_are_processed_in_pieces(monkeypatch):
    trace = record(0.5j, 1000.0, cycles=40.2, per_cycle=100)
    whole = bd.measure_tone(trace, 1000.0).phasor
    monkeypatch.setattr(bd, "_CHUNK", 777)
    assert bd.measure_tone(trace, 1000.0).phasor == pytest.approx(whole, abs=1e-12)


def test_tone_not_measurable():
    trace = record(1.0, 1000.0)
    assert bd.measure_tone(trace, 10.0) is None  # less than one period
    assert bd.measure_tone(trace, 1e6) is None  # above Nyquist
    assert bd.measure_tone(trace, 0.0) is None
    assert bd.measure_tone(Trace("CH", np.zeros(3), 1e-3), 100.0) is None
    silent = bd.measure_tone(Trace("CH", np.zeros(1000), 1e-5), 1000.0)
    assert silent.amplitude == 0 and math.isnan(silent.snr_db)


def test_frequency_refinement():
    """The generator is 100 ppm off and the record long: 0.1 periods of phase error."""
    trace = record(1.0, 1000.1, cycles=1000.0, per_cycle=30, noise=0.05)
    assert bd.refine_frequency(trace, 1000.0) == pytest.approx(1000.1, abs=1.5e-3)
    noise = Trace("CH", np.random.default_rng(0).normal(size=10_000), 1e-5)
    assert bd.refine_frequency(noise, 1000.0) == 1000.0
    assert bd.refine_frequency(Trace("CH", np.zeros(5), 1e-5), 1000.0) == 1000.0


# ------------------------------------------------------------------ one point


@pytest.mark.parametrize("f", [20.0, 1000.0, 15_000.0])
def test_rc_low_pass(f):
    point = bd.measure_point(record(1.0, f, offset=0.3), record(low_pass(f), f, offset=-1.0), f)
    assert point.gain == pytest.approx(complex(low_pass(f)), abs=1e-7)
    assert point.message == ""


def test_corner_of_an_rc_low_pass_with_noise():
    x, y = (
        record(1.0, 1000.0, cycles=50, noise=0.02),
        record(low_pass(1000.0), 1000.0, cycles=50, noise=0.02, seed=1),
    )
    point = bd.measure_point(x, y, 1000.0)
    assert point.magnitude_db == pytest.approx(-3.0103, abs=0.05)
    assert point.phase_deg == pytest.approx(-45, abs=0.3)
    assert point.input_amplitude == pytest.approx(1.0, abs=0.005)
    assert point.input_snr_db == pytest.approx(20 * math.log10(math.sqrt(0.5) / 0.02), abs=0.5)


def test_traces_with_different_sampling():
    x = record(1.0, 1000.0, t0=-0.01)
    y = record(low_pass(1000.0), 1000.0, per_cycle=37, t0=0.0023)
    assert bd.measure_point(x, y, 1000.0).gain == pytest.approx(complex(low_pass(1000.0)), abs=1e-6)


def test_clock_offset_between_generator_and_scope():
    f = 5000.5
    x, y = record(1.0, f, cycles=2000), record(low_pass(f), f, cycles=2000)
    assert bd.measure_point(x, y, 5000.0).gain == pytest.approx(complex(low_pass(f)), abs=1e-6)
    assert bd.measure_point(x, y, 5000.0).frequency == pytest.approx(f, abs=1e-6)


def test_problems_are_reported():
    good, dead = record(1.0, 1000.0), Trace("CH", np.zeros(515), 2e-5, -0.01)
    missing = bd.measure_point(dead, good, 1000.0)
    assert (
        "no test signal" in missing.message
        and math.isnan(missing.magnitude_db)
        and math.isnan(missing.phase_deg)
    )
    assert "period" in bd.measure_point(good, good, 1.0).message
    silent = bd.measure_point(good, dead, 1000.0)
    assert math.isnan(silent.magnitude_db)
    noise = Trace("CH", np.random.default_rng(0).normal(size=515), 2e-5, -0.01)
    assert "noise" in bd.measure_point(good, noise, 1000.0).message
    good.clipped_high = True
    assert "clipped" in bd.measure_point(good, good, 1000.0).message


# ------------------------------------------------------------------ response


def test_corner_frequency():
    (corner,) = sweep(low_pass).corner_frequencies()
    assert corner.falling and corner.frequency == pytest.approx(1000, rel=0.01)


def test_band_pass_has_two_corners():
    """Second-order band pass: f_upper - f_lower = f0 / Q and f_upper * f_lower = f0**2."""
    q, f0 = 2.0, 1000.0
    result = sweep(lambda f: 1 / (1 + 1j * q * (f / f0 - f0 / f)), points=401)
    lower, upper = result.corner_frequencies()
    assert not lower.falling and upper.falling
    assert upper.frequency - lower.frequency == pytest.approx(f0 / q, rel=0.01)
    assert upper.frequency * lower.frequency == pytest.approx(f0**2, rel=0.01)
    assert result.corner_frequencies(reference_db=100.0) == []


def test_phase_is_unwrapped_and_group_delay_follows():
    delay = 50e-6
    result = sweep(lambda f: np.exp(-2j * np.pi * f * delay), 1000, 50_000, 201)
    np.testing.assert_allclose(result.phase_deg, -360 * result.frequency * delay, atol=1e-6)
    np.testing.assert_allclose(result.group_delay, delay, rtol=1e-6)


def loop(f):
    """Integrator with two real poles: L = K / (s (1 + s/w1)(1 + s/w2))."""
    s = 2j * np.pi * np.asarray(f)
    return 2 * np.pi * 1000 / (s * (1 + s / (2 * np.pi * 2000)) * (1 + s / (2 * np.pi * 10_000)))


def test_stability_margins():
    result = sweep(loop, points=401)
    # -180 degrees where w1 w2 = w**2: f = sqrt(2000 * 10000) = 4472 Hz; |L| = K / (w1 + w2) = 1000 / 12000.
    margin, f = result.gain_margin()
    assert f == pytest.approx(math.sqrt(2e7), rel=1e-3)
    assert margin == pytest.approx(20 * math.log10(12), abs=0.01)
    margin, f = result.phase_margin()
    assert abs(loop(f)) == pytest.approx(1, rel=1e-3)
    expected = 90 - math.degrees(math.atan(f / 2000)) - math.degrees(math.atan(f / 10_000))
    assert margin == pytest.approx(expected, abs=0.05)
    inverted = bd.BodeResult([bd.BodePoint(p.frequency, -p.gain) for p in result.points])
    assert inverted.phase_margin(inverted=True)[0] == pytest.approx(margin, abs=1e-6)
    assert inverted.gain_margin(inverted=True)[0] == pytest.approx(20 * math.log10(12), abs=0.01)


def test_margins_of_an_unstable_loop_are_negative():
    result = sweep(lambda f: 100 * loop(f), points=401)
    assert result.phase_margin()[0] < 0 and result.gain_margin()[0] < 0


def test_no_margins_without_crossover():
    result = sweep(lambda f: 0.1 * low_pass(f))
    assert math.isnan(result.phase_margin()[0]) and math.isnan(result.gain_margin()[0])
    assert math.isnan(bd.BodeResult().phase_margin()[0])
    assert bd.BodeResult().corner_frequencies() == [] and len(bd.BodeResult().phase_deg) == 0


def test_normalisation_removes_the_measuring_channel():
    fixture = sweep(lambda f: 0.8 * low_pass(f, 50_000.0))
    raw = sweep(lambda f: 0.8 * low_pass(f, 50_000.0) * low_pass(f), 20.0, 5e4, 33)
    clean = raw.normalised(fixture)
    np.testing.assert_allclose(np.abs(clean.gain), np.abs(low_pass(clean.frequency)), rtol=2e-3)
    np.testing.assert_allclose(clean.phase_deg, np.degrees(np.angle(low_pass(clean.frequency))), atol=0.2)
    outside = sweep(low_pass, 1.0, 100.0, 3).normalised(fixture)
    assert np.isnan(outside.magnitude_db[0]) and "Outside" in outside.points[0].message
    with pytest.raises(ValueError, match="reference sweep"):
        raw.normalised(bd.BodeResult())


def test_points_stay_sorted_and_are_replaced():
    result = bd.BodeResult()
    for f, g in ((100.0, 1), (10.0, 2), (100.0, 3), (50.0, complex(math.nan, math.nan))):
        result.add(bd.BodePoint(f, complex(g)))
    assert result.frequency.tolist() == [10, 50, 100]
    assert abs(result.gain[2]) == 3
    assert np.isnan(result.phase_deg[1]) and result.phase_deg[2] == 0


def test_csv_rows():
    rows = bd.BodeResult(
        [
            bd.BodePoint(1000.0, 0.5 + 0j, 1.0, 0.5, 60.0, 50.0),
            bd.BodePoint(2000.0, bd._NO_GAIN, message="gap"),
        ]
    ).csv_rows()
    assert rows[0][:3] == ["Frequency (Hz)", "Gain (dB)", "Phase (deg)"]
    assert rows[1] == ["1000", "-6.0206", "0", "1", "0.5", "60", "50", ""]
    assert rows[2] == ["2000", "", "", "", "", "", "", "gap"]
    assert len({len(r) for r in rows}) == 1


# ------------------------------------------------------------------ tone generation


def test_tone_samples():
    y = bd.tone_samples(1000.0, 0.5, 48_000, amplitude=0.25, ramp_s=0.01)
    assert y.dtype == np.float32 and len(y) == 24_000
    assert y[0] == 0 and abs(y[-1]) < 1e-4
    middle = y[4800:19_200].astype(float)
    assert np.sqrt(np.mean(middle**2)) == pytest.approx(0.25 / math.sqrt(2), rel=1e-4)
    # The envelope grows steadily: no step larger than that of the full tone.
    assert np.abs(np.diff(y)).max() <= 0.25 * 2 * np.pi * 1000 / 48_000 * 1.001
    assert len(bd.tone_samples(1000.0, 0.0)) == 0
    assert np.abs(bd.tone_samples(1000.0, 0.1, amplitude=7.0)).max() <= 1.0
    with pytest.raises(ValueError, match="sound output"):
        bd.tone_samples(30_000.0, 1.0, 48_000)


def test_generator_is_continuous_whatever_the_block_size():
    one, many = bd.ToneGenerator(48_000), bd.ToneGenerator(48_000)
    one.set(997.0, 0.8)
    many.set(997.0, 0.8)
    pieces = np.concatenate([many.next_block(n) for n in (1, 0, 7, 480, 512, 1000, 3000)])
    np.testing.assert_allclose(one.next_block(5000), pieces, atol=1e-6)


def test_generator_changes_without_clicks():
    g = bd.ToneGenerator(48_000, ramp_s=0.01)
    assert g.silent and not g.next_block(100).any()
    out = []
    for f, a in ((1000.0, 0.5), (3000.0, 0.5), (200.0, 0.1)):
        g.set(f, a)
        out += [g.next_block(333) for _ in range(6)]
    g.stop()
    out += [g.next_block(333) for _ in range(3)]
    assert g.silent
    y = np.concatenate(out).astype(float)
    assert np.abs(np.diff(y)).max() <= 0.5 * 2 * np.pi * 3000 / 48_000 + 1 / 480 + 1e-6
    steady = y[333 * 4 : 333 * 6]
    assert np.abs(steady).max() == pytest.approx(0.5, abs=1e-3)
    assert not y[-333:].any()


def test_generated_tone_can_be_measured():
    y = bd.tone_samples(440.0, 1.0, 48_000, amplitude=0.5, ramp_s=0.0)
    tone = bd.measure_tone(Trace("CH", y, 1 / 48_000), 440.0)
    assert tone.amplitude == pytest.approx(0.5, rel=1e-6)
    assert math.degrees(np.angle(tone.phasor)) == pytest.approx(-90, abs=1e-3)  # a sine
