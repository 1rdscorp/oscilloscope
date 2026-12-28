# SPDX-License-Identifier: GPL-3.0-or-later
"""Comparator, coupling filters, edge trigger, search window, level finder, status text."""

from __future__ import annotations

import math
import time
import warnings

import numpy as np
import pytest

from scopestudio.core.types import (
    SerialTriggerSettings,
    Slope,
    TimeCondition,
    TriggerCoupling,
    TriggerMode,
    TriggerSettings,
    TriggerType,
)
from scopestudio.trigger import conditioning, engine
from scopestudio.trigger.conditioning import ConditionedSignal, EdgeTrack, condition
from scopestudio.trigger.engine import (
    TriggerInput,
    describe,
    find_triggers,
    level_50_percent,
    schmitt,
)
from timing import budget


def scalar_schmitt(y, level, hyst):
    """Sample-by-sample reference written from the definition of the comparator."""
    hi, lo = level + hyst / 2, level - hyst / 2
    state = initial = None
    positions, directions = [], []
    for k, v in enumerate(y):
        new = True if v > hi else False if v < lo else state
        if state is None:
            state = initial = new
        elif new != state:
            sign = 1.0 if new else -1.0
            i = k - 1
            while not (y[i] - level) * sign < 0:
                i -= 1
            j = i + 1
            while y[j] == level:
                j += 1
            if j == i + 1:
                positions.append(i + (level - y[i]) / (y[j] - y[i]))
            else:
                positions.append((i + j) / 2)
            directions.append(1 if new else -1)
            state = new
    if initial is None:
        initial = bool(len(y) and y[0] >= level)
    return initial, np.array(positions), np.array(directions)


def edges_of(y, s=None, *, dt=1e-6, vdiv=1.0, **kw):
    s = s or TriggerSettings()
    return find_triggers(TriggerInput({"CH1": np.asarray(y)}, dt, {"CH1": vdiv}), s, **kw)


# ---------------------------------------------------------------------------- schmitt


def test_schmitt_interpolates_the_level_crossing():
    initial, pos, direction = schmitt(np.array([0.0, 0.0, 1.0, 1.0, 0.0]), 0.25, 0.1)
    assert initial is False
    np.testing.assert_allclose(pos, [1.25, 3.75])
    assert direction.tolist() == [1, -1]


def test_schmitt_reports_level_not_hysteresis_limit():
    # A ramp of 0.1 per sample passes 0.52 at sample 5.2 but the limit 0.82 three samples later.
    y = np.arange(21) * 0.1
    _, pos, _ = schmitt(y, 0.52, 0.6)
    np.testing.assert_allclose(pos, [5.2])


def test_schmitt_uses_the_last_crossing_before_the_state_change():
    # Three upward crossings of 0; only the third one leads out of the band +-0.5.
    y = np.array([-1.0, -0.2, 0.2, -0.3, 0.1, -0.1, 0.3, 0.4, 1.0])
    initial, pos, direction = schmitt(y, 0.0, 1.0)
    assert initial is False
    np.testing.assert_allclose(pos, [5.25])
    assert direction.tolist() == [1]


def test_schmitt_ignores_signals_inside_the_band():
    rng = np.random.default_rng(1)
    initial, pos, _ = schmitt(rng.uniform(-0.45, 0.45, 5000), 0.0, 1.0)
    assert pos.size == 0
    assert isinstance(initial, bool)


@pytest.mark.parametrize(
    ("y", "expected"),
    [
        ([0.0, 0.5, 1.0], [1.0]),  # one sample exactly on the level
        ([0.0, 0.5, 0.5, 0.5, 1.0], [2.0]),  # the middle of a plateau on the level
        ([1.0, 0.5, 0.5, 0.0], [1.5]),
        ([0.0, 0.5, 0.5, 0.0, 1.0], [3.5]),  # the plateau was not the last crossing
        ([0.5, 0.5, 1.0], []),  # was never below
        ([0.0, 0.5, 0.5], []),  # never got above
        ([0.0, 1.0], [0.5]),
        ([1.0, 0.0], [0.5]),
        ([1.0], []),
        ([], []),
    ],
)
def test_schmitt_equal_samples_and_borders(y, expected):
    _, pos, _ = schmitt(np.array(y), 0.5, 0.0)
    np.testing.assert_allclose(pos, expected)


def test_schmitt_initial_state():
    assert schmitt(np.array([2.0, 2.0]), 1.0, 0.5)[0] is True
    assert schmitt(np.array([0.0, 2.0]), 1.0, 0.5)[0] is False
    # Undecided at first: the state is the one it turns out to have.
    assert schmitt(np.array([1.1, 0.9, 1.1, 2.0]), 1.0, 0.5)[0] is True
    assert schmitt(np.array([1.1, 0.9]), 1.0, 0.5)[0] is True
    assert schmitt(np.array([0.9, 1.1]), 1.0, 0.5)[0] is False


def test_schmitt_symmetry_under_inversion_and_reversal():
    rng = np.random.default_rng(5)
    y = np.round(20 * np.sin(np.arange(4000) / 37.0) + rng.normal(0, 1, 4000))
    _, pos, _ = schmitt(y, 3.0, 8.0)
    _, inverted, _ = schmitt(-y, -3.0, 8.0)
    np.testing.assert_allclose(pos, inverted)
    clean = np.round(20 * np.sin(np.arange(4000) / 37.0))
    _, pos, _ = schmitt(clean, 3.0, 8.0)
    _, reverse, _ = schmitt(clean[::-1], 3.0, 8.0)
    np.testing.assert_allclose(pos, 3999 - reverse[::-1])


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float32, np.float64, np.float16])
def test_schmitt_dtypes(dtype):
    y = np.array([10, 10, 20, 30, 30, 10], dtype=dtype)
    _, pos, _ = schmitt(y, 17.5, 5.0)
    np.testing.assert_allclose(pos, [1.75, 4.625])


def test_schmitt_does_not_modify_input_and_survives_nan_and_inf():
    y = np.array([0.0, np.nan, 1.0, np.nan, np.nan, 0.0, np.inf, 0.0, -np.inf, 1.0, np.nan])
    copy = y.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, pos, direction = schmitt(y, 0.5, 0.2)
        assert schmitt(np.full(10, np.nan), 0.5, 0.2)[1].size == 0
        assert schmitt(y, math.nan, 0.2)[1].size == 0
    np.testing.assert_array_equal(y, copy)
    assert np.all(np.isfinite(pos))
    assert np.all(np.diff(pos) >= 0)
    assert direction.tolist() == [1, -1, 1, -1, 1]
    # A gap of unknown samples: the edge is next to the last known one.
    assert 0 <= pos[0] <= 2 and 2 <= pos[1] <= 5


@pytest.mark.parametrize("seed", range(12))
def test_schmitt_matches_the_scalar_reference(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    monkeypatch.setattr(conditioning, "_BLOCK", int(rng.integers(1, 40)))
    n = int(rng.integers(1, 600))
    y = np.sin(np.arange(n) * rng.uniform(0.01, 1.0)) + rng.normal(0, rng.uniform(0, 0.5), n)
    if seed % 2:
        y = np.round(y * 5) / 5  # many samples exactly on the level
    level = 0.0 if seed % 3 else 0.2
    hyst = float(rng.choice([0.0, 0.1, 0.4, 1.0]))
    initial, pos, direction = schmitt(y, level, hyst)
    ref_initial, ref_pos, ref_direction = scalar_schmitt(y.tolist(), level, hyst)
    assert initial == ref_initial
    np.testing.assert_allclose(pos, ref_pos, atol=1e-9)
    np.testing.assert_array_equal(direction, ref_direction)


@pytest.mark.parametrize("seed", range(10))
def test_edge_track_extends_in_both_directions(seed, monkeypatch):
    """Whatever the order of scanning, the edges are those of one pass over everything."""
    rng = np.random.default_rng(100 + seed)
    y = np.sin(np.arange(900) * rng.uniform(0.005, 0.3)) + rng.normal(0, 0.3, 900)
    _, pos, direction = schmitt(y, 0.1, 0.8)
    monkeypatch.setattr(conditioning, "_BLOCK", int(rng.integers(1, 50)))
    monkeypatch.setattr(conditioning, "_FIRST_BACK_BLOCK", int(rng.integers(1, 50)))
    signal = ConditionedSignal(y, 1.0)
    origin = int(rng.integers(0, 900))
    track = EdgeTrack(signal, 0.1, 0.8, origin)
    stop = int(rng.integers(origin, 901))
    track.settle(stop)
    known = track.positions[(track.positions >= origin) & (track.positions < stop)]
    np.testing.assert_allclose(known, pos[(pos >= origin) & (pos < stop)])
    track.settle(900)
    track.cover(0)
    while track.extend_back():
        pass
    np.testing.assert_allclose(track.positions, pos)
    if len(pos):
        assert track.initial == (direction[0] < 0)
        between = 0.5 * (pos[1:] + pos[:-1])
        np.testing.assert_array_equal(track.state_at(between), direction[:-1] > 0)


def test_schmitt_is_fast():
    n = 10_000_000
    t = np.arange(n, dtype=np.float32)
    y = np.sin(t * np.float32(2 * np.pi / 1000)) + np.random.default_rng(0).normal(0, 0.05, n).astype("f4")

    def best(y):
        times = []
        for _ in range(3):
            begin = time.perf_counter()
            schmitt(y, 0.0, 0.3)
            times.append(time.perf_counter() - begin)
        return min(times)

    # Targets are 15 ms and 200 ms; the margin is for busy test machines.
    assert best(y[:1_000_000]) < budget(0.060)
    assert best(y) < budget(0.6)


# ---------------------------------------------------------------------------- coupling


def test_dc_and_noise_reject_leave_the_signal_alone():
    y = np.random.default_rng(0).normal(size=100)
    for coupling in (TriggerCoupling.DC, TriggerCoupling.NOISE_REJECT):
        np.testing.assert_array_equal(condition(y, 1e-6, coupling), y)


def gain_at(f, dt, coupling, n):
    t = np.arange(n) * dt
    out = condition(np.sin(2 * np.pi * f * t), dt, coupling)
    middle = slice(n // 4, 3 * n // 4)
    # The filters are zero phase: only the in-phase component may remain.
    basis = np.exp(-2j * np.pi * f * t[middle]) * np.hanning(n // 2)
    ratio = (basis @ out[middle]) / (basis @ np.sin(2 * np.pi * f * t[middle]))
    assert abs(ratio.imag) < 2e-3
    return ratio.real


@pytest.mark.parametrize("rate", [1e6, 4e6, 24e6, 48e6])
def test_reject_filters_have_their_corner_at_50_khz(rate):
    dt, n = 1 / rate, 2 * round(rate * 0.3e-3)
    assert gain_at(50e3, dt, TriggerCoupling.HF_REJECT, n) == pytest.approx(0.707, abs=0.05)
    assert gain_at(50e3, dt, TriggerCoupling.LF_REJECT, n) == pytest.approx(0.707, abs=0.05)
    assert gain_at(10e3, dt, TriggerCoupling.HF_REJECT, n) > 0.97
    assert abs(gain_at(200e3, dt, TriggerCoupling.HF_REJECT, n)) < 0.03
    assert gain_at(5e3, dt, TriggerCoupling.LF_REJECT, n) < 0.03
    assert gain_at(200e3, dt, TriggerCoupling.LF_REJECT, n) > 0.97


@pytest.mark.parametrize("rate", [2e4, 1e5, 4e5])
def test_reject_corners_move_with_low_sample_rates(rate):
    dt, n = 1 / rate, 4000
    assert gain_at(rate / 10, dt, TriggerCoupling.HF_REJECT, n) == pytest.approx(0.707, abs=0.06)
    assert gain_at(rate / 10, dt, TriggerCoupling.LF_REJECT, n) == pytest.approx(0.707, abs=0.06)


def test_ac_coupling_removes_offset_and_drift_but_keeps_the_signal():
    dt, n = 1e-5, 200_000  # 2 s, long enough for the 10 Hz corner
    t = np.arange(n) * dt
    wave = np.sin(2 * np.pi * 1e3 * t)
    out = condition(wave + 100.0 + 5 * t, dt, TriggerCoupling.AC)
    inner = slice(n // 5, -n // 5)
    np.testing.assert_allclose(out[inner], wave[inner], atol=0.02)


def test_ac_coupling_of_a_short_record_subtracts_the_mean():
    y = np.array([1.0, 1.0, 4.0, 4.0])
    np.testing.assert_allclose(condition(y, 1e-6, TriggerCoupling.AC), [-1.5, -1.5, 1.5, 1.5])


@pytest.mark.parametrize(
    "coupling", [TriggerCoupling.AC, TriggerCoupling.LF_REJECT, TriggerCoupling.HF_REJECT]
)
def test_filters_do_not_move_the_edge(coupling):
    """The 50 % point of a symmetric edge stays where it is, to a fraction of a sample."""
    dt, n = 1 / 48e6, 120_000
    x = np.arange(n)
    edge = 60_000.3
    y = 2.5 + 2.5 * np.tanh((x - edge) / 3.0)
    s = TriggerSettings(coupling=coupling, level=2.5 if coupling is TriggerCoupling.HF_REJECT else 0.0)
    hits = edges_of(y, s, dt=dt)
    assert len(hits) == 1
    assert hits[0] == pytest.approx(edge, abs=0.05)


@pytest.mark.parametrize(
    "coupling", [TriggerCoupling.AC, TriggerCoupling.LF_REJECT, TriggerCoupling.HF_REJECT]
)
def test_filters_cope_with_odd_input(coupling):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for n in (0, 1, 2, 3, 7, 100):
            assert len(condition(np.ones(n), 1e-6, coupling)) == n
        y = np.sin(np.arange(3000) / 5.0)
        y[1000:1010] = np.nan
        y[2000] = np.inf
        out = condition(y, 1e-6, coupling)
        assert np.isfinite(out[1500:1900]).all()
        assert np.isnan(out[1000:1010]).all()
        condition(np.full(3000, np.nan), 1e-6, coupling)
    constant = condition(np.full(5000, 7.0, np.float32), 1e-6, coupling)
    expected = 7.0 if coupling is TriggerCoupling.HF_REJECT else 0.0
    np.testing.assert_allclose(constant, expected, atol=1e-5)


def test_filtered_reads_do_not_depend_on_their_order():
    rng = np.random.default_rng(3)
    y = rng.normal(size=300_000).cumsum()
    whole = condition(y, 1e-6, TriggerCoupling.LF_REJECT)
    signal = ConditionedSignal(y, 1e-6, TriggerCoupling.LF_REJECT)
    for a, b in ((250_000, 260_000), (10, 20), (60_000, 140_000), (0, 300_000)):
        np.testing.assert_array_equal(signal.read(a, b), whole[a:b])


def test_lf_reject_leaves_nothing_of_a_slow_signal():
    rng = np.random.default_rng(8)
    y = np.sin(2 * np.pi * np.arange(50_250) / 1000) + rng.normal(0, 0.01, 50_250)
    s = TriggerSettings(coupling=TriggerCoupling.LF_REJECT, slope=Slope.EITHER)
    assert edges_of(y, s).size == 0
    fast = y + 0.5 * np.sin(2 * np.pi * (np.arange(50_250) + 0.25) / 8)
    s.slope = Slope.RISING
    np.testing.assert_allclose(np.diff(edges_of(fast, s)), 8.0, atol=0.4)


def test_hf_reject_ignores_glitches():
    dt = 1 / 10e6
    t = np.arange(20_000) * dt
    y = np.sin(2 * np.pi * 2e3 * t)
    y[np.arange(300, 20_000, 700)] += 3.0  # 100 ns spikes
    dc = edges_of(y, TriggerSettings(), dt=dt)
    hf = edges_of(y, TriggerSettings(coupling=TriggerCoupling.HF_REJECT), dt=dt)
    assert len(dc) > 10
    np.testing.assert_allclose(hf * dt * 2e3, [1, 2, 3], atol=0.01)


# ---------------------------------------------------------------------------- edge trigger


def test_edge_slopes_on_a_sine():
    n, period = 10_000, 400.0
    y = 2.0 * np.sin(2 * np.pi * np.arange(n) / period)
    level = 1.0  # crossed at 30 and 150 degrees
    rising = edges_of(y, TriggerSettings(level=level))
    falling = edges_of(y, TriggerSettings(level=level, slope=Slope.FALLING))
    both = edges_of(y, TriggerSettings(level=level, slope=Slope.EITHER))
    np.testing.assert_allclose(rising, period / 12 + period * np.arange(25), atol=2e-3)
    np.testing.assert_allclose(falling, 5 * period / 12 + period * np.arange(25), atol=2e-3)
    np.testing.assert_array_equal(both, np.sort(np.concatenate([rising, falling])))
    assert rising.dtype == np.float64


def test_edge_position_error_with_noise_and_quantisation():
    rng = np.random.default_rng(2)
    period = 97.3
    x = np.arange(200_000)
    y = np.round(100 * np.sin(2 * np.pi * x / period) + rng.normal(0, 0.6, len(x))) / 25
    hits = edges_of(y, TriggerSettings())
    expected = np.arange(1, math.ceil(len(x) / period)) * period
    np.testing.assert_allclose(hits[-len(expected) :], expected, atol=0.6)
    assert np.std(hits[-len(expected) :] - expected) < 0.15


def test_hysteresis_is_given_in_divisions():
    # Ripple of 0.4 V peak to peak on a slow ramp, 2 V/div.
    x = np.arange(2000)
    y = (x - 1000) / 100 + 0.2 * np.sin(x)
    assert len(edges_of(y, TriggerSettings(hysteresis_div=0.0), vdiv=2.0)) > 3
    assert len(edges_of(y, TriggerSettings(hysteresis_div=0.3), vdiv=2.0)) == 1
    assert len(edges_of(y, TriggerSettings(hysteresis_div=0.05), vdiv=2.0)) > 1


def test_noise_reject_doubles_the_hysteresis():
    x = np.arange(1000)
    y = np.sin(2 * np.pi * x / 100)
    y[420:430] = 0.2  # a dip in the positive half wave
    s = TriggerSettings(level=0.4, hysteresis_div=0.3)  # 0.4 +- 0.15: one more edge than periods
    assert len(edges_of(y, s)) == 11
    s.coupling = TriggerCoupling.NOISE_REJECT  # 0.4 +- 0.3
    assert len(edges_of(y, s)) == 10
    # At least 0.6 div, even if the hysteresis is switched off.
    ripple = (x - 500) / 100 + 0.25 * np.sin(x)
    s = TriggerSettings(hysteresis_div=0.0, coupling=TriggerCoupling.NOISE_REJECT)
    assert len(edges_of(ripple, s)) == 1
    s.coupling = TriggerCoupling.DC
    assert len(edges_of(ripple, s)) > 1


def test_small_signals_still_trigger():
    y = 0.01 * np.sin(2 * np.pi * np.arange(1000) / 100)  # 0.02 div, hysteresis 0.3 div
    hits = edges_of(y, TriggerSettings())
    np.testing.assert_allclose(hits, 100 * np.arange(1, 10), atol=1e-6)


def test_no_edge_without_a_signal():
    s = TriggerSettings(slope=Slope.EITHER)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for y in ([], [0.0], np.zeros(100), np.full(100, 5.0), np.full(100, np.nan)):
            assert edges_of(y, s).size == 0
    assert edges_of(np.arange(100.0), TriggerSettings(level=1000.0)).size == 0


def test_unusable_requests():
    y = np.sin(np.arange(1000) / 10)
    assert edges_of(y, TriggerSettings(source="CH2")).size == 0
    assert edges_of(y, start=1000).size == 0
    assert edges_of(y, start=500, stop=500).size == 0
    assert edges_of(y, max_hits=0).size == 0
    assert find_triggers(TriggerInput({}, 1e-6, {}), TriggerSettings()).size == 0
    with pytest.raises(ValueError, match="sample interval"):
        edges_of(y, dt=0.0)


def test_plain_strings_from_scripts_work():
    y = np.sin(np.arange(1000) / 10)
    s = TriggerSettings()
    s.slope = "falling"
    np.testing.assert_array_equal(edges_of(y, s), edges_of(y, TriggerSettings(slope=Slope.FALLING)))
    s.slope = "sideways"
    with pytest.raises(ValueError, match="sideways"):
        edges_of(y, s)


def test_math_channel_as_source_and_missing_scale():
    y = np.sin(2 * np.pi * np.arange(500) / 100)
    inp = TriggerInput({"MATH1": y}, 1e-6, {})
    assert len(find_triggers(inp, TriggerSettings(source="MATH1"))) == 4


# ---------------------------------------------------------------------------- search window


def test_start_stop_and_max_hits():
    y = np.sin(2 * np.pi * (np.arange(1000) - 0.5) / 100)
    y[0] = -1.0  # rising at 2/3, then at 100.5, 200.5, ...
    y[1] = 0.5
    everything = edges_of(y, TriggerSettings())
    np.testing.assert_allclose(everything, [2 / 3, *(0.5 + 100 * np.arange(1, 10))], atol=1e-6)
    np.testing.assert_allclose(edges_of(y, start=101), everything[2:])
    np.testing.assert_allclose(edges_of(y, start=100, stop=301), everything[1:4])
    np.testing.assert_allclose(edges_of(y, start=100, stop=300), everything[1:3])
    np.testing.assert_allclose(edges_of(y, start=100, max_hits=2), everything[1:3])
    np.testing.assert_allclose(edges_of(y, start=-5, stop=10**9, max_hits=99), everything)


def test_edge_just_before_stop_is_confirmed_by_later_samples():
    y = np.concatenate([np.full(10, -1.0), np.linspace(-1, 1, 21)])  # crosses 0 at 20
    s = TriggerSettings(hysteresis_div=1.0)
    np.testing.assert_allclose(edges_of(y, s, stop=21), [20.0])
    assert edges_of(y, s, stop=20).size == 0
    assert edges_of(y[:22], s).size == 0  # not confirmed yet: these samples are not there


def test_max_hits_stops_early(monkeypatch):
    x = np.arange(4_000_000)
    y = (np.sin(2 * np.pi * x / 1000) + np.sin(2 * np.pi * x / 10)).astype(np.float32)
    touched = []
    read = ConditionedSignal.read

    def spy(self, start, stop):
        touched.append(stop)
        return read(self, start, stop)

    monkeypatch.setattr(ConditionedSignal, "read", spy)
    for coupling in TriggerCoupling:
        touched.clear()
        hits = edges_of(y, TriggerSettings(coupling=coupling), start=1_000_000, max_hits=1)
        assert len(hits) == 1
        assert 1_000_000 <= hits[0] <= 1_001_001
        assert max(touched) < 1_600_000


@pytest.mark.parametrize("coupling", list(TriggerCoupling))
def test_window_results_equal_the_full_search(coupling, monkeypatch):
    rng = np.random.default_rng(11)
    monkeypatch.setattr(conditioning, "_BLOCK", 64)
    monkeypatch.setattr(conditioning, "_PAGE", 128)
    monkeypatch.setattr(engine, "_FIRST_SPAN", 100)
    x = np.arange(6000)
    y = np.sin(x / 15.0) + np.sin(x / 400.0) + rng.normal(0, 0.2, len(x))
    s = TriggerSettings(coupling=coupling, slope=Slope.EITHER)
    full = edges_of(y, s)
    assert len(full) > 20
    for _ in range(60):
        start, stop = sorted(rng.integers(0, 6001, 2).tolist())
        max_hits = [None, 1, 3][int(rng.integers(3))]
        expected = full[(full >= start) & (full < stop)][:max_hits]
        np.testing.assert_allclose(
            edges_of(y, s, start=start, stop=stop, max_hits=max_hits), expected, atol=1e-9
        )


# ---------------------------------------------------------------------------- 50 % level


def ringing_square(n=20_000, period=1000, low=-1.0, high=3.0, overshoot=0.4, duty=0.5):
    phase = np.arange(n) % period
    up = phase < duty * period
    since = np.where(up, phase, phase - duty * period)
    ring = overshoot * np.exp(-since / 12.0) * np.cos(since / 3.0)
    return np.where(up, high + (high - low) * ring, low - (high - low) * ring)


def test_level_50_percent_of_common_waveforms():
    x = np.arange(50_000)
    assert level_50_percent(3 + 2 * np.sin(x / 100)) == pytest.approx(3.0, abs=0.05)
    assert level_50_percent((x % 1000) / 1000.0) == pytest.approx(0.5, abs=0.01)
    assert level_50_percent(np.where(x % 100 < 50, 5.0, 0.0)) == pytest.approx(2.5)


def test_level_50_percent_is_robust():
    rng = np.random.default_rng(4)
    for duty in (0.05, 0.2, 0.5, 0.9):
        y = ringing_square(duty=duty) + rng.normal(0, 0.1, 20_000)
        assert level_50_percent(y) == pytest.approx(1.0, abs=0.1)
    spike = np.where(np.arange(10_000) % 100 < 50, 1.0, 0.0)
    spike[1234] = 80.0
    assert level_50_percent(spike) == pytest.approx(0.5)


def test_level_50_percent_of_rare_pulses_and_noise():
    rng = np.random.default_rng(6)
    noise = rng.normal(2.0, 0.01, 1_000_000)
    assert level_50_percent(noise) == pytest.approx(2.0, abs=0.01)
    pulses = noise.copy()
    pulses[500_000:500_010] += 1.0
    assert level_50_percent(pulses) == pytest.approx(2.5, abs=0.05)
    assert level_50_percent(4.0 - pulses) == pytest.approx(1.5, abs=0.05)


def test_level_50_percent_does_not_alias_with_the_signal():
    # 2^21 samples of a square wave whose period divides any obvious stride.
    y = np.where(np.arange(1 << 21) % 16 < 8, 1.0, -1.0)
    assert level_50_percent(y) == pytest.approx(0.0)


def test_level_50_percent_edge_cases():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert math.isnan(level_50_percent(np.empty(0)))
        assert math.isnan(level_50_percent(np.full(5, np.nan)))
        assert level_50_percent(np.full(100, 1.5)) == 1.5
        assert level_50_percent(np.array([3.0])) == 3.0
        assert level_50_percent(np.array([0.0, np.nan, 1.0, np.inf])) == pytest.approx(0.5)
        assert level_50_percent(np.array([0, 0, 255, 255], np.uint8)) == pytest.approx(127.5)


# ---------------------------------------------------------------------------- status text


def test_describe():
    T, C = TriggerType, TimeCondition
    dots = "\N{HORIZONTAL ELLIPSIS}"
    cases = [
        (TriggerSettings(level=1.2), "Edge CH1 rising 1.20 V"),
        (TriggerSettings(level=-0.05, slope=Slope.EITHER), "Edge CH1 either -50.0 mV"),
        (
            TriggerSettings(type=T.PULSE, source="CH2", condition=C.LESS, time_min=5e-6),
            "Pulse CH2 + < 5 \N{MICRO SIGN}s",
        ),
        (
            TriggerSettings(
                type=T.PULSE, slope=Slope.FALLING, condition=C.INSIDE, time_min=1e-3, time_max=2e-3
            ),
            f"Pulse CH1 - 1 ms {dots} 2 ms",
        ),
        (TriggerSettings(type=T.RUNT, level=2, level2=1, time_min=0), f"Runt CH1 + 1.00 V {dots} 2.00 V"),
        (
            TriggerSettings(type=T.WINDOW, level=2, level2=1, window_enter=False),
            f"Window CH1 leave 1.00 V {dots} 2.00 V",
        ),
        (TriggerSettings(type=T.TIMEOUT, slope=Slope.EITHER, time_min=0.01), "Timeout CH1 idle > 10 ms"),
        (TriggerSettings(type=T.INTERVAL, time_min=1e-3), "Interval CH1 rising > 1 ms"),
        (TriggerSettings(type=T.NTH_EDGE, nth=3, time_min=1e-3), "Edge no. 3 CH1 rising after 1 ms idle"),
        (TriggerSettings(type=T.PATTERN, pattern_ch1="H", pattern_ch2="L"), "Pattern CH1=H CH2=L entry"),
        (TriggerSettings(type=T.VIDEO, video_line=-1), "Video CH1 PAL odd field"),
        (TriggerSettings(type=T.VIDEO, video_line=23), "Video CH1 PAL line 23"),
        (TriggerSettings(type=T.SERIAL, serial=SerialTriggerSettings(value=0x55)), "Serial UART data = 0x55"),
        (TriggerSettings(coupling=TriggerCoupling.HF_REJECT), "Edge CH1 rising 0.00 V, HF reject"),
        (TriggerSettings(mode=TriggerMode.FREE), "Free run"),
    ]
    for settings, text in cases:
        assert describe(settings) == text
    assert describe(TriggerSettings(level=0.5), unit="A") == "Edge CH1 rising 500 mA"
    for kind in T:
        for condition_ in C:
            assert describe(TriggerSettings(type=kind, condition=condition_))
