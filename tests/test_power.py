# SPDX-License-Identifier: GPL-3.0-or-later
"""Power analysis against signals with known phasors."""

from __future__ import annotations

import math

import numpy as np
import pytest

from scopestudio.core.types import Trace
from scopestudio.dsp import power as pw

FS = 100e3


def volts(y, dt=1 / FS, t0=0.0):
    return Trace("CH1", np.asarray(y, dtype=float), dt, t0, "V")


def amps(y, dt=1 / FS, t0=0.0):
    return Trace("CH2", np.asarray(y, dtype=float), dt, t0, "A")


def mains(n=20_777, f=50.0, start=0.4):
    """Phase angle of the mains, deliberately no whole number of periods."""
    return 2 * np.pi * f * np.arange(n) / FS + start


def analyze(theta, v, i, **options):
    return pw.analyze_power(volts(v), amps(i), **options)


# ------------------------------------------------------------------ power


def test_lagging_current_with_third_harmonic():
    a = mains()
    r = analyze(a, 325 * np.sin(a), 2 * np.sin(a - np.pi / 6) + np.sin(3 * a))
    assert r.active == pytest.approx(325 * 2 / 2 * math.cos(math.pi / 6), rel=1e-4)  # 281.458 W
    assert r.reactive == pytest.approx(162.5, rel=1e-4)
    assert r.apparent == pytest.approx(325 / math.sqrt(2) * math.sqrt(2.5), rel=1e-4)
    assert r.nonactive == pytest.approx(229.81, rel=1e-3)
    assert r.displacement_factor == pytest.approx(math.cos(math.pi / 6), rel=1e-5)
    assert r.power_factor == pytest.approx(0.774597, rel=1e-4)
    assert r.phase == pytest.approx(30, abs=0.01)
    assert r.frequency == pytest.approx(50, rel=1e-6) and r.cycles == 9
    assert r.i_thd == pytest.approx(50, rel=1e-4) and r.v_thd == pytest.approx(0, abs=1e-3)
    assert r.k_factor == pytest.approx((4 + 9 * 1) / 5, rel=1e-4)
    assert r.v_crest == pytest.approx(math.sqrt(2), rel=1e-3)
    assert r.impedance == pytest.approx(162.5, rel=1e-4)
    assert r.notes == []


@pytest.mark.parametrize(("degrees", "sign"), [(90, 1), (-90, -1)])
def test_sign_of_reactive_power(degrees, sign):
    """Inductor: current lags, Q > 0.  Capacitor: current leads, Q < 0."""
    a = mains()
    r = analyze(a, 325 * np.sin(a), 2 * np.sin(a - np.radians(degrees)))
    assert r.reactive == pytest.approx(sign * 325, rel=1e-4)
    assert r.phase == pytest.approx(degrees, abs=0.01)
    assert r.active == pytest.approx(0, abs=0.1) and r.power_factor == pytest.approx(0, abs=1e-3)


def test_reversed_probe_gives_negative_power():
    a = mains()
    r = analyze(a, 325 * np.sin(a), -np.sin(a))
    assert r.active == pytest.approx(-162.5, rel=1e-4) and r.power_factor == pytest.approx(-1, rel=1e-5)


def test_result_does_not_depend_on_where_the_record_starts():
    results = []
    for start in np.linspace(0, 6, 7):
        a = mains(5_000 + int(start * 250), start=start)  # 2.5 to 3.25 periods
        results.append(analyze(a, 325 * np.sin(a), np.sin(a - 0.5) + 0.3 * np.sin(5 * a)))
    assert np.ptp([r.active for r in results]) < 1e-3 * results[0].active
    assert np.ptp([r.i_rms for r in results]) < 1e-3 * results[0].i_rms


def test_energy():
    a = mains(100_000)
    r = analyze(a, 325 * np.sin(a), np.sin(a))
    assert r.duration == pytest.approx(1.0)
    assert r.energy == pytest.approx(162.5, rel=1e-4)  # 50 whole periods
    assert r.energy_wh == pytest.approx(162.5 / 3600, rel=1e-4)


def test_direct_current():
    r = pw.analyze_power(volts(np.full(1000, 12.0)), amps(np.full(1000, 2.0)))
    assert (r.active, r.v_rms, r.i_rms, r.power_factor) == pytest.approx((24, 12, 2, 1))
    assert r.cycles == 0 and math.isnan(r.frequency) and math.isnan(r.phase) and r.harmonics == []
    assert r.harmonics_passed is None
    assert any("complete period" in note for note in r.notes)


def test_dc_supply_with_pulsating_current_uses_the_current_for_the_period():
    k = np.arange(10_300) % 100
    r = pw.analyze_power(volts(np.full(10_300, 12.0)), amps(np.where(k < 25, 4.0, 0.0)))
    assert r.active == pytest.approx(12.0, rel=1e-6)  # 12 V * 4 A * 25 %
    assert r.frequency == pytest.approx(1000, rel=1e-6)


def test_noise_does_not_disturb_the_period():
    rng = np.random.default_rng(0)
    a = mains(60_000)
    v = 325 * np.sin(a) + rng.normal(0, 5, len(a))
    r = analyze(a, v, np.sin(a - 0.3) + rng.normal(0, 0.02, len(a)))
    assert r.frequency == pytest.approx(50, rel=2e-4)
    assert r.active == pytest.approx(162.5 * math.cos(0.3), rel=2e-3)


def test_pwm_inverter_output_finds_the_fundamental():
    a = mains(50_000)
    carrier = 2 * np.abs((np.arange(50_000) / 25) % 1 * 2 - 1) - 1  # 4 kHz triangle
    v = np.where(0.8 * np.sin(a) > carrier, 300.0, -300.0)
    r = analyze(a, v, np.sin(a - 0.4), frequency=50.0)
    assert r.frequency == pytest.approx(50, rel=2e-3)
    assert r.harmonics[0].voltage == pytest.approx(0.8 * 300 / math.sqrt(2), rel=0.02)
    assert r.phase == pytest.approx(math.degrees(0.4), abs=1.5)


def test_traces_with_different_sampling():
    t1, t2 = np.arange(20_000) / FS, 1e-3 + np.arange(9_000) * 2e-5
    v = volts(325 * np.sin(2 * np.pi * 50 * t1))
    i = amps(np.sin(2 * np.pi * 50 * t2), dt=2e-5, t0=1e-3)
    assert pw.analyze_power(v, i).active == pytest.approx(162.5, rel=1e-3)


def test_notes_about_units_and_clipping():
    a = mains()
    v, i = volts(325 * np.sin(a)), volts(np.sin(a))
    v.clipped_high = True
    notes = " ".join(pw.analyze_power(v, i).notes)
    assert "not in A" in notes and "clipped" in notes


def test_nan_and_short_records():
    a = mains()
    v = 325 * np.sin(a)
    v[1000:1005] = np.nan
    assert analyze(a, v, np.sin(a)).active == pytest.approx(162.5, rel=1e-3)
    assert pw.analyze_power(volts([1.0]), amps([2.0])).active == pytest.approx(2.0)
    assert math.isnan(pw.analyze_power(volts(np.zeros(100)), amps(np.zeros(100))).power_factor)


# ------------------------------------------------------------------ harmonics and limits


def test_harmonic_table_of_a_square_wave():
    a = mains(40_000)
    r = analyze(a, 325 * np.sin(a), np.sign(np.sin(a)))
    assert [h.order for h in r.harmonics] == list(range(1, 41))
    for h in r.harmonics:
        expected = 4 / math.pi / h.order / math.sqrt(2) if h.order % 2 else 0.0
        assert h.current == pytest.approx(expected, abs=0.002)
        assert h.frequency == pytest.approx(50 * h.order)
    assert r.i_thd == pytest.approx(100 * math.sqrt(sum(1 / k**2 for k in range(3, 41, 2))), abs=0.5)


def test_harmonic_phases_count_from_the_voltage_zero_crossing():
    a = mains()
    r = analyze(a, 325 * np.sin(a) + 20 * np.sin(5 * a + 0.5), np.sin(a - 1.0) + 0.5 * np.sin(3 * a + 0.7))
    assert r.harmonics[0].voltage_phase == pytest.approx(0, abs=1e-6)
    assert r.harmonics[0].current_phase == pytest.approx(math.degrees(-1.0), abs=0.05)
    assert r.harmonics[2].current_phase == pytest.approx(math.degrees(0.7), abs=0.3)
    assert r.harmonics[4].voltage_phase == pytest.approx(math.degrees(0.5), abs=0.3)


def test_high_harmonics_are_not_attenuated_at_a_low_sample_rate():
    """100 samples per period: order 39 has only 2.6 samples per cycle."""
    t = np.arange(2_050) / 5000
    a = 2 * np.pi * 50 * t + 0.1
    y = np.sin(a) + 0.1 * np.sin(20 * a) + 0.1 * np.sin(39 * a)
    r = pw.analyze_power(volts(325 * np.sin(a), 1 / 5000), amps(y, 1 / 5000))
    assert r.harmonics[19].current_percent == pytest.approx(10, abs=0.3)
    assert r.harmonics[38].current_percent == pytest.approx(10, abs=2.5)


# IEC 61000-3-2 table 1 (class A), as printed in the literature, rounded to 0.01 A.
CLASS_A = {
    2: 1.08, 3: 2.30, 4: 0.43, 5: 1.14, 6: 0.30, 7: 0.77, 8: 0.23, 9: 0.40, 10: 0.18, 11: 0.33, 12: 0.15, 13: 0.21,
    14: 0.13, 15: 0.15, 16: 0.11, 17: 0.13, 18: 0.10, 19: 0.12, 20: 0.09, 21: 0.11, 25: 0.09, 30: 0.06, 39: 0.06, 40: 0.05,
}  # fmt: skip


def test_class_a_and_b_limits():
    for order, limit in CLASS_A.items():
        assert pw.iec_limit("A", order) == pytest.approx(limit, abs=0.0051), order
        assert pw.iec_limit("B", order) == pytest.approx(1.5 * pw.iec_limit("A", order))
    assert math.isnan(pw.iec_limit("A", 1)) and math.isnan(pw.iec_limit("A", 41))
    with pytest.raises(ValueError, match="class"):
        pw.iec_limit("E", 3)


def test_class_c_limits():
    options = {"power": 100.0, "fundamental": 2.0, "power_factor": 0.9}
    expected = {2: 0.04, 3: 0.54, 5: 0.2, 7: 0.14, 9: 0.1, 11: 0.06, 39: 0.06}  # 2, 27, 10, 7, 5, 3, 3 %
    for order, limit in expected.items():
        assert pw.iec_limit("C", order, **options) == pytest.approx(limit)
    assert math.isnan(pw.iec_limit("C", 4, **options))
    assert pw.iec_limit("C", 3, power=20.0) == pytest.approx(0.068)  # small lamps: 3.4 mA/W


def test_class_d_limits():
    for order, per_watt in {3: 3.4, 5: 1.9, 7: 1.0, 9: 0.5, 11: 0.35, 13: 0.296, 39: 0.0987}.items():
        assert pw.iec_limit("D", order, power=100.0) == pytest.approx(per_watt * 0.1, rel=2e-3)
    assert pw.iec_limit("D", 3, power=10_000.0) == 2.30  # never more than class A
    assert math.isnan(pw.iec_limit("D", 2, power=100.0))


def test_verdict():
    a = mains()
    v = 325 * np.sin(a)
    good = analyze(a, v, 2 * math.sqrt(2) * np.sin(a), iec_class="A")
    assert good.harmonics_passed is True
    bad = analyze(a, v, math.sqrt(2) * (2 * np.sin(a) + 1.2 * np.sin(5 * a)), iec_class="A")
    failing = [h.order for h in bad.harmonics if not h.passed]
    assert failing == [5] and bad.harmonics_passed is False
    assert bad.harmonics[4].limit == 1.14
    # The same current in class D: 460 W * 1.9 mA/W = 0.874 A.
    strict = analyze(a, v, math.sqrt(2) * (2 * np.sin(a) + 0.9 * np.sin(5 * a)), iec_class="D")
    assert (
        strict.harmonics[4].limit == pytest.approx(459.6 * 1.9e-3, rel=1e-3)
        and not strict.harmonics[4].passed
    )
    assert analyze(a, v, np.sin(a), iec_class="").harmonics_passed is None


def test_small_harmonics_are_ignored():
    a = mains()
    lamp = math.sqrt(2) * (
        0.05 * np.sin(a) + 0.004 * np.sin(11 * a)
    )  # 11.5 W, class C: 4.0 mA > 11.5 * 0.35 mA
    r = analyze(a, 325 * np.sin(a), lamp, iec_class="C")
    row = r.harmonics[10]
    assert row.current == pytest.approx(0.004, rel=0.02) and row.negligible and row.passed


def test_notes_on_the_scope_of_the_limits():
    a = mains()
    assert any("220 V" in n for n in analyze(a, 170 * np.sin(a), 3 * np.sin(a)).notes)
    assert any("75 W" in n for n in analyze(a, 325 * np.sin(a), 0.1 * np.sin(a)).notes)
    b = mains(f=400.0)
    assert any("50 Hz" in n for n in analyze(b, 325 * np.sin(b), 3 * np.sin(b)).notes)


def test_efficiency():
    assert pw.efficiency(50.0, 45.0) == pytest.approx((90, 5))
    assert pw.efficiency(pw.PowerResult(active=-20.0), 15.0) == pytest.approx((75, 5))
    assert math.isnan(pw.efficiency(0.0, 1.0)[0])


# ------------------------------------------------------------------ switching loss


def half_bridge(cycles=20, current=5.0, voltage=100.0):
    """Hard switching with straight edges: 200 samples per period at 20 MS/s.

    Turn-on: the current rises in 10 samples at full voltage, then the voltage falls in 10.
    Turn-off: the voltage rises in 10 samples at full current, then the current falls in 10.
    """
    k = np.arange(200)
    i = np.interp(k, [0, 20, 30, 120, 130, 200], [0, 0, current, current, 0, 0])
    v = np.interp(k, [0, 30, 40, 110, 120, 200], [voltage, voltage, 0, 0, voltage, voltage])
    return np.tile(v, cycles), np.tile(i, cycles)


def test_switching_energy_of_straight_edges():
    v, i = half_bridge()
    r = pw.switching_loss(volts(v, 5e-8), amps(i, 5e-8))
    # From 10 % of the current to 10 % of the voltage: V I dt * (integral of x from 0.1 to 1) twice.
    expected = 2 * 100 * 5 * 10 * 5e-8 * (1 - 0.1**2) / 2
    assert r.turn_on.mean_energy == pytest.approx(expected, rel=0.01)
    assert r.turn_off.mean_energy == pytest.approx(expected, rel=0.01)
    assert r.turn_on.mean_duration == pytest.approx(18 * 5e-8, rel=0.01)
    assert len(r.turn_on.energy) == len(r.turn_off.energy) == 20
    assert r.turn_on.peak_power == pytest.approx(np.full(20, 500.0))
    assert r.frequency == pytest.approx(100e3, rel=1e-9)
    assert r.switching_loss == pytest.approx(2 * expected * 100e3, rel=0.01)
    assert r.total_loss == pytest.approx(np.mean(v * i), rel=0.01)
    assert (r.v_off, r.i_on) == pytest.approx((100, 5), rel=0.01)
    assert r.conduction_loss == pytest.approx(0, abs=0.6) and r.off_loss == pytest.approx(0, abs=0.6)
    assert r.notes == []


def test_conduction_loss_from_on_resistance():
    v, i = half_bridge()
    r = pw.switching_loss(volts(v, 5e-8), amps(i, 5e-8), r_on=0.1)
    # Conducting without transition: from v = 10 % (sample 39) to v = 10 % (sample 111).
    assert r.conduction_loss == pytest.approx(5**2 * 0.1 * 72 / 200, rel=0.03)
    assert r.total_loss == pytest.approx(r.switching_loss + r.conduction_loss + r.off_loss)


def test_zero_current_turn_on():
    """The current starts from zero after the voltage has collapsed: hardly any loss."""
    k = np.arange(200)
    v = np.tile(np.interp(k, [0, 30, 40, 110, 120, 200], [100, 100, 0, 0, 100, 100]), 20)
    i = np.tile(np.interp(k, [0, 45, 115, 125, 200], [0, 0, 10, 0, 0]), 20)
    r = pw.switching_loss(volts(v, 5e-8), amps(i, 5e-8))
    assert abs(r.turn_on.mean_energy) < 0.01 * r.turn_off.mean_energy
    assert len(r.turn_on.energy) == 20


def test_switching_loss_with_noise():
    rng = np.random.default_rng(0)
    v, i = half_bridge(100)
    r = pw.switching_loss(
        volts(v + rng.normal(0, 0.5, len(v)), 5e-8), amps(i + rng.normal(0, 0.03, len(i)), 5e-8)
    )
    assert r.turn_on.mean_energy == pytest.approx(2.475e-4, rel=0.03)
    assert len(r.turn_on.energy) == 100


def test_switching_loss_without_switching():
    for y in (np.zeros(100), np.full(100, 5.0)):
        r = pw.switching_loss(volts(y), amps(y))
        assert r.notes and math.isnan(r.switching_loss) and math.isnan(r.turn_on.mean_energy)
    v, i = half_bridge(1)
    single = pw.switching_loss(volts(v[:100], 5e-8), amps(i[:100], 5e-8))
    assert single.turn_on.mean_energy > 0 and math.isnan(single.frequency) and single.notes


# ------------------------------------------------------------------ ripple


def test_ripple_with_spikes():
    k = np.arange(50_000)
    triangle = np.abs((k / 500) % 1 * 2 - 1) - 0.5  # 1 Vpp at 200 Hz ... FS / 500
    y = 12 + 0.1 * triangle
    y[::500] += 0.3  # one-sample switching spikes
    r = pw.analyze_ripple(volts(y))
    assert r.dc == pytest.approx(12, abs=0.001)
    assert r.frequency == pytest.approx(FS / 500, rel=1e-3)
    assert r.ripple == pytest.approx(0.1, abs=0.03)  # the spike has 0.3 V
    assert r.peak_to_peak == pytest.approx(0.4, abs=0.01)
    assert r.percent == pytest.approx(100 * r.ripple / 12, rel=1e-3)
    # The spikes sit on the maxima (+0.05 V): variance of the triangle, spikes, cross term.
    assert r.rms == pytest.approx(math.sqrt(0.01 / 12 + (0.3**2 + 2 * 0.3 * 0.05) / 500), rel=1e-3)


def test_ripple_of_noise_constant_and_nothing():
    noise = pw.analyze_ripple(volts(5 + np.random.default_rng(0).normal(0, 0.01, 10_000)))
    assert math.isnan(noise.frequency) and noise.rms == pytest.approx(0.01, rel=0.05)
    flat = pw.analyze_ripple(volts(np.full(100, 5.0)))
    assert (flat.dc, flat.ripple, flat.percent) == (5, 0, 0)
    assert math.isnan(pw.analyze_ripple(volts([])).dc)
