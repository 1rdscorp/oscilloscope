# SPDX-License-Identifier: GPL-3.0-or-later
"""Pulse, runt, window, slope, timeout, interval, Nth edge and pattern triggers.

The waveforms are piecewise linear with known corner points, so every crossing is known
exactly.  Random trains are checked against scalar reference implementations that work on
the list of true crossings.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from scopestudio.core.types import Slope, TimeCondition, TriggerCoupling, TriggerSettings, TriggerType
from scopestudio.trigger import conditioning, engine
from scopestudio.trigger.engine import TriggerInput, find_triggers

DT = 1e-6
US = 1e-6
R, F, E = Slope.RISING, Slope.FALLING, Slope.EITHER
LESS, GREATER, EQUAL, INSIDE, OUTSIDE = (
    TimeCondition.LESS,
    TimeCondition.GREATER,
    TimeCondition.EQUAL,
    TimeCondition.INSIDE,
    TimeCondition.OUTSIDE,
)


def square(edges, n, low=0.0, high=1.0, start_high=False, ramp=3.0):
    """Two-level signal that passes the middle exactly at the positions ``edges``."""
    levels = [high, low] if start_high else [low, high]
    x, y = [-10.0], [levels[0]]
    for k, p in enumerate(edges):
        x += [p - ramp / 2, p + ramp / 2]
        y += [levels[k % 2], levels[(k + 1) % 2]]
    return np.interp(np.arange(n), x, y)


def polyline(points, n):
    x, y = zip(*points, strict=True)
    return np.interp(np.arange(n), x, y)


def run(signals, s, **kw):
    if not isinstance(signals, dict):
        signals = {"CH1": signals}
    return find_triggers(TriggerInput(signals, DT, {k: 1.0 for k in signals}), s, **kw)


def settings(kind, **kw):
    kw.setdefault("level", 0.5)
    kw.setdefault("hysteresis_div", 0.2)
    return TriggerSettings(type=kind, **kw)


# ---------------------------------------------------------------------------- pulse width

#: Positive pulses of 10, 20 and 40 samples; the gaps are 90, 80 and 60.
PULSES = [100.25, 110.25, 200.25, 220.25, 300.25, 340.25, 400.25]


@pytest.mark.parametrize(
    ("slope", "condition", "t_min", "t_max", "expected"),
    [
        (R, LESS, 15, 0, [110.25]),
        (R, GREATER, 15, 0, [220.25, 340.25]),
        (R, GREATER, 0, 0, [110.25, 220.25, 340.25]),
        (R, EQUAL, 20.9, 0, [220.25]),  # 5 %
        (R, EQUAL, 22, 0, []),
        (R, EQUAL, 10.9, 0, [110.25]),  # never tighter than one sample
        (R, EQUAL, 11.1, 0, []),
        (R, INSIDE, 10, 20, [110.25, 220.25]),  # limits included
        (R, INSIDE, 20, 10, [110.25, 220.25]),  # exchanged limits
        (R, INSIDE, 11, 19, []),
        (R, OUTSIDE, 10, 20, [340.25]),
        (R, OUTSIDE, 15, 30, [110.25, 340.25]),
        (F, LESS, 85, 0, [300.25, 400.25]),
        # The first low phase began before the record: at least 100 samples.
        (F, GREATER, 85, 0, [100.25, 200.25]),
        (F, INSIDE, 85, 200, [200.25]),
        (E, INSIDE, 40, 80, [300.25, 340.25, 400.25]),
    ],
)
def test_pulse_width(slope, condition, t_min, t_max, expected):
    y = square(PULSES, 500)
    s = settings(
        TriggerType.PULSE, slope=slope, condition=condition, time_min=t_min * US, time_max=t_max * US
    )
    np.testing.assert_allclose(run(y, s), expected, atol=1e-6)


def test_pulse_running_at_the_end_does_not_fire():
    y = square([100.25], 500)
    s = settings(TriggerType.PULSE, condition=GREATER, time_min=10 * US)
    assert run(y, s).size == 0


def test_glitch_among_wide_pulses():
    edges = [k * 50.0 for k in range(1, 60)] + [2963.0, 2965.0]
    y = square(edges, 3100, ramp=1.5)
    s = settings(TriggerType.PULSE, slope=E, condition=LESS, time_min=5 * US)
    np.testing.assert_allclose(run(y, s), [2965.0], atol=1e-6)


# ---------------------------------------------------------------------------- interval


def test_interval():
    rising = [100.0, 200.0, 350.0, 450.0]
    edges = sorted(rising + [p + 20 + k for k, p in enumerate(rising)])  # falling: 120, 221, 372, 473
    y = square(edges, 600)

    def hits(**kw):
        return run(y, settings(TriggerType.INTERVAL, **kw))

    np.testing.assert_allclose(hits(condition=EQUAL, time_min=100 * US), [200.0, 450.0], atol=1e-6)
    np.testing.assert_allclose(hits(condition=GREATER, time_min=120 * US), [350.0], atol=1e-6)
    np.testing.assert_allclose(
        hits(condition=INSIDE, time_min=140 * US, time_max=160 * US, slope=E), [350.0, 372.0], atol=1e-6
    )
    np.testing.assert_allclose(hits(condition=LESS, time_min=100.5 * US, slope=F), [], atol=1e-6)
    np.testing.assert_allclose(hits(condition=LESS, time_min=101.5 * US, slope=F), [221.0, 473.0], atol=1e-6)
    # Nothing is known about the time before the record, but it was quiet for 100 samples.
    np.testing.assert_allclose(hits(condition=GREATER, time_min=90 * US)[0], 100.0, atol=1e-6)
    np.testing.assert_allclose(hits(condition=GREATER, time_min=100.1 * US)[0], 350.0, atol=1e-6)


# ---------------------------------------------------------------------------- timeout


def test_timeout_polarity():
    y = square([100.0, 110.0, 200.0, 300.0], 1000)
    expected = {R: [250.0], F: [160.0, 350.0], E: [160.0, 250.0, 350.0]}
    for slope, positions in expected.items():
        s = settings(TriggerType.TIMEOUT, slope=slope, time_min=50 * US)
        np.testing.assert_allclose(run(y, s), positions, atol=1e-6)


def test_timeout_needs_the_time_to_pass_within_the_record():
    y = square([100.0], 200)
    s = settings(TriggerType.TIMEOUT, slope=E, time_min=99 * US)
    np.testing.assert_allclose(run(y, s), [199.0], atol=1e-6)
    s.time_min = 99.5 * US
    assert run(y, s).size == 0
    s.time_min = 1e9
    assert run(y, s).size == 0


def test_timeout_finds_a_missing_clock_pulse():
    edges = [k * 10.0 for k in range(1, 100) if k not in (60, 61)]
    s = settings(TriggerType.TIMEOUT, slope=E, time_min=15 * US)
    np.testing.assert_allclose(run(square(edges, 995), s), [605.0], atol=1e-6)


# ---------------------------------------------------------------------------- Nth edge


def test_nth_edge_after_idle():
    first = [500.0 + 10 * k for k in range(8)]
    second = [900.0 + 10 * k for k in range(6)]
    y = square(first + second, 1200)

    def hits(**kw):
        return run(y, settings(TriggerType.NTH_EDGE, time_min=100 * US, **kw)).tolist()

    assert hits(nth=1) == pytest.approx([500.0, 900.0])
    assert hits(nth=3) == pytest.approx([540.0, 940.0])
    assert hits(nth=4) == pytest.approx([560.0])
    assert hits(nth=5) == []
    assert hits(nth=1, slope=F) == pytest.approx([510.0, 910.0])
    assert hits(nth=6, slope=E) == pytest.approx([550.0, 950.0])
    assert hits(nth=0) == pytest.approx([500.0, 900.0])  # treated as 1


def test_nth_edge_counts_from_a_known_start_only():
    """A burst that is already running at the start of the record is not counted."""
    y = square([20.0 + 10 * k for k in range(20)] + [600.0, 610.0, 620.0], 700)
    s = settings(TriggerType.NTH_EDGE, time_min=100 * US, nth=2)
    np.testing.assert_allclose(run(y, s), [620.0], atol=1e-6)


# ---------------------------------------------------------------------------- runt


def runt_wave():
    """Full pulse, positive runt, full pulse, negative runt during the high state."""
    return polyline(
        [
            (0, 0), (100, 0), (110, 5), (200, 5), (210, 0),  # full
            (300, 0), (310, 2.5), (330, 2.5), (340, 0),  # positive runt
            (500, 0), (510, 5), (600, 5), (605, 2.5), (650, 2.5), (655, 5), (800, 5), (810, 0),  # negative
        ],
        1000,
    )  # fmt: skip


def test_runt():
    y = runt_wave()
    # Crossings: runt rises through 1 V at 304 and returns at 336; the negative one leaves
    # 4 V at 602 and returns at 653.
    s = settings(TriggerType.RUNT, level=4.0, level2=1.0, time_min=0.0)
    np.testing.assert_allclose(run(y, s), [336.0], atol=1e-6)
    s.slope = F
    np.testing.assert_allclose(run(y, s), [653.0], atol=1e-6)
    s.slope = E
    np.testing.assert_allclose(run(y, s), [336.0, 653.0], atol=1e-6)
    s.level, s.level2 = 1.0, 4.0  # exchanged levels
    np.testing.assert_allclose(run(y, s), [336.0, 653.0], atol=1e-6)


def test_runt_width():
    s = settings(TriggerType.RUNT, level=4.0, level2=1.0, slope=E, condition=LESS, time_min=40 * US)
    np.testing.assert_allclose(run(runt_wave(), s), [336.0], atol=1e-6)
    s.condition = GREATER
    np.testing.assert_allclose(run(runt_wave(), s), [653.0], atol=1e-6)
    s.condition, s.time_min, s.time_max = INSIDE, 31 * US, 33 * US
    np.testing.assert_allclose(run(runt_wave(), s), [336.0], atol=1e-6)


def test_runt_of_unknown_origin_does_not_fire():
    """The record begins between the levels: this may be the end of a full pulse."""
    y = runt_wave()[320:]
    s = settings(TriggerType.RUNT, level=4.0, level2=1.0, time_min=0.0)
    assert run(y, s).size == 0


def test_runt_next_to_a_full_pulse_with_noise():
    rng = np.random.default_rng(0)
    y = runt_wave() + rng.normal(0, 0.1, 1000)
    s = settings(TriggerType.RUNT, level=4.0, level2=1.0, slope=E, time_min=0.0, hysteresis_div=1.0)
    np.testing.assert_allclose(run(y, s), [336.0, 653.0], atol=1.0)


# ---------------------------------------------------------------------------- window


def test_window():
    y = polyline(
        [(0, 0), (100, 0), (110, 5), (200, 5), (220, 3), (300, 3), (320, 5), (400, 5), (410, 0)], 600
    )
    # Levels 1 and 4: in at 102, out at 108, in at 210, out at 310, in at 402, out at 408.
    s = settings(TriggerType.WINDOW, level=4.0, level2=1.0)
    np.testing.assert_allclose(run(y, s), [102, 210, 402], atol=1e-6)
    s.window_enter = False
    np.testing.assert_allclose(run(y, s), [108, 310, 408], atol=1e-6)
    s.level, s.level2 = s.level2, s.level
    np.testing.assert_allclose(run(y, s), [108, 310, 408], atol=1e-6)


def test_window_crossed_between_two_samples():
    y = np.array([0.0] * 10 + [5.0] * 10)
    s = settings(TriggerType.WINDOW, level=4.0, level2=1.0)
    np.testing.assert_allclose(run(y, s), [9.2])
    s.window_enter = False
    np.testing.assert_allclose(run(y, s), [9.8])


# ---------------------------------------------------------------------------- slope time


def ramps():
    """Rising in 10 and 50 samples, falling in 20 and 5 (0 to 5 V)."""
    return polyline(
        [(0, 0), (100, 0), (110, 5), (200, 5), (220, 0), (300, 0), (350, 5), (400, 5), (405, 0)], 500
    )


def test_slope_time():
    # Between 1 V and 4 V the transitions take 6, 12, 30 and 3 samples.
    def hits(**kw):
        return run(ramps(), settings(TriggerType.SLOPE, level=4.0, level2=1.0, **kw))

    np.testing.assert_allclose(hits(condition=GREATER, time_min=8 * US), [340.0], atol=1e-6)
    np.testing.assert_allclose(hits(condition=LESS, time_min=8 * US), [108.0], atol=1e-6)
    np.testing.assert_allclose(hits(condition=GREATER, time_min=8 * US, slope=F), [216.0], atol=1e-6)
    np.testing.assert_allclose(hits(condition=LESS, time_min=8 * US, slope=F), [404.0], atol=1e-6)
    np.testing.assert_allclose(
        hits(condition=OUTSIDE, time_min=5 * US, time_max=20 * US, slope=E), [340.0, 404.0], atol=1e-6
    )


def test_slope_ignores_incomplete_transitions():
    # 0 -> 2.5 -> 0, then 0 -> 5 -> 3 -> 5: only one complete rise, 120 .. 126.
    y = polyline([(0, 0), (50, 0), (60, 2.5), (70, 0), (118, 0), (128, 5), (150, 5), (160, 3), (170, 5)], 300)
    s = settings(TriggerType.SLOPE, level=4.0, level2=1.0, condition=GREATER, time_min=0.0, slope=E)
    np.testing.assert_allclose(run(y, s), [126.0], atol=1e-6)


# ---------------------------------------------------------------------------- pattern

CLOCK = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]  # high in 100-200, 300-400, 500-600
DATA = [150.0, 350.0, 520.0, 540.0]  # high in 150-350, 520-540


def pattern_hits(p1, p2, **kw):
    signals = {"CH1": square(CLOCK, 800, 0, 2), "CH2": square(DATA, 800, -1, 0)}
    s = settings(TriggerType.PATTERN, pattern_ch1=p1, pattern_ch2=p2, level_ch1=1.0, level_ch2=-0.5, **kw)
    return run(signals, s)


@pytest.mark.parametrize(
    ("p1", "p2", "entry", "exit_"),
    [
        ("H", "H", [150, 300, 520], [200, 350, 540]),
        ("L", "L", [400, 600], [100, 500]),
        ("H", "L", [100, 350, 500, 540], [150, 400, 520, 600]),
        ("H", "X", [100, 300, 500], [200, 400, 600]),
        ("X", "L", [350, 540], [150, 520]),
        ("X", "X", [], []),
        ("R", "X", [100, 300, 500], [100, 300, 500]),
        ("R", "H", [300], [300]),
        ("F", "H", [200], [200]),
        ("L", "R", [], []),
        ("H", "R", [150, 520], [150, 520]),
        ("X", "F", [350, 540], [350, 540]),
        ("h", " l ", [100, 350, 500, 540], [150, 400, 520, 600]),
        ("?", "H", [150, 520], [350, 540]),  # anything unknown is "do not care"
    ],
)
def test_pattern(p1, p2, entry, exit_):
    np.testing.assert_allclose(pattern_hits(p1, p2), entry, atol=1e-6)
    np.testing.assert_allclose(pattern_hits(p1, p2, pattern_entry=False, time_min=0.0), exit_, atol=1e-6)


def test_pattern_duration():
    # CH1 = H and CH2 = H lasts 50, 50 and 20 samples.
    def hits(**kw):
        return pattern_hits("H", "H", pattern_entry=False, **kw)

    np.testing.assert_allclose(hits(condition=LESS, time_min=30 * US), [540.0], atol=1e-6)
    np.testing.assert_allclose(hits(condition=GREATER, time_min=30 * US), [200.0, 350.0], atol=1e-6)
    np.testing.assert_allclose(hits(condition=INSIDE, time_min=19 * US, time_max=21 * US), [540.0], atol=1e-6)
    # Both low from the start of the record: 100 samples at least, nobody knows how many.
    low = [
        pattern_hits("L", "L", pattern_entry=False, condition=c, time_min=80 * US) for c in (GREATER, LESS)
    ]
    np.testing.assert_allclose(low[0], [100.0, 500.0], atol=1e-6)
    assert low[1].size == 0


def test_pattern_of_two_edges():
    signals = {
        "CH1": square([100.0, 200.0, 300.0, 400.0], 500),
        "CH2": square([100.6, 210.0, 303.0, 399.5], 500),
    }
    s = settings(TriggerType.PATTERN, pattern_ch1="R", pattern_ch2="R", level_ch1=0.5, level_ch2=0.5)
    np.testing.assert_allclose(run(signals, s), [100.6], atol=1e-6)
    s.pattern_ch1 = s.pattern_ch2 = "F"
    np.testing.assert_allclose(run(signals, s), [400.0], atol=1e-6)


def test_pattern_with_a_missing_channel():
    s = settings(TriggerType.PATTERN, pattern_ch1="H", pattern_ch2="H", level_ch1=0.5, level_ch2=0.5)
    y = square([100.0, 200.0], 300)
    assert run(y, s).size == 0
    s.pattern_ch2 = "X"
    np.testing.assert_allclose(run(y, s), [100.0], atol=1e-6)


def test_pattern_with_a_constant_channel():
    s = settings(TriggerType.PATTERN, pattern_ch1="R", pattern_ch2="H", level_ch1=0.5, level_ch2=0.5)
    signals = {"CH1": square([100.0, 200.0], 300), "CH2": np.full(300, 3.3)}
    np.testing.assert_allclose(run(signals, s), [100.0], atol=1e-6)
    signals["CH2"] = np.zeros(300)
    assert run(signals, s).size == 0


# ---------------------------------------------------------------------------- general


@pytest.mark.parametrize("kind", [t for t in TriggerType if t is not TriggerType.SERIAL])
def test_every_type_copes_with_degenerate_input(kind):
    inputs = [np.empty(0), np.zeros(1), np.zeros(5000), np.full(5000, np.nan), np.arange(5000.0)]
    choices = itertools.product(inputs, TimeCondition, Slope, (0.0, 1e-5, 1e30), TriggerCoupling)
    for y, condition, slope, t, coupling in itertools.islice(choices, 0, None, 7):
        s = settings(
            kind, condition=condition, slope=slope, time_min=t, coupling=coupling, pattern_ch1="H", nth=10**9
        )
        hits = run({"CH1": y, "CH2": y}, s)
        assert hits.dtype == np.float64
        assert np.all((hits >= 0) & (hits < max(1, len(y))))
        s.level2 = s.level  # no window at all
        run({"CH1": y, "CH2": y}, s)


# --- scalar references, written from the definitions, on the true crossings of a train ----


def satisfied(width, exact, condition, t1, t2):
    if condition is GREATER:
        return width > t1
    if condition is OUTSIDE:
        return width > max(t1, t2) or (exact and width < min(t1, t2))
    if not exact:
        return False
    if condition is LESS:
        return width < t1
    if condition is EQUAL:
        return abs(width - t1) <= max(0.05 * t1, 1.0)
    return min(t1, t2) <= width <= max(t1, t2)


def wanted(rising, slope):
    return slope is E or rising == (slope is R)


def ref_pulse(edges, s, t1, t2, _n):
    out = []
    for k, (p, rising) in enumerate(edges):
        width = p - edges[k - 1][0] if k else p
        if wanted(not rising, s.slope) and satisfied(width, k > 0, s.condition, t1, t2):
            out.append(p)
    return out


def ref_interval(edges, s, t1, t2, _n):
    out = []
    for k, (p, rising) in enumerate(edges):
        width = p - edges[k - 2][0] if k > 1 else p
        if wanted(rising, s.slope) and satisfied(width, k > 1, s.condition, t1, t2):
            out.append(p)
    return out


def ref_timeout(edges, s, t1, _t2, n):
    out = []
    for k, (p, rising) in enumerate(edges):
        following = edges[k + 1][0] if k + 1 < len(edges) else math.inf
        if wanted(rising, s.slope) and following > p + t1 and p + t1 <= n - 1:
            out.append(p + t1)
    return out


def ref_nth(edges, s, t1, _t2, _n):
    out, count = [], None
    for k, (p, rising) in enumerate(edges):
        if p - (edges[k - 1][0] if k else 0.0) > t1:
            count = 0
        if count is not None and wanted(rising, s.slope):
            count += 1
            if count == s.nth:
                out.append(p)
    return out


REFERENCES = {
    TriggerType.PULSE: ref_pulse,
    TriggerType.INTERVAL: ref_interval,
    TriggerType.TIMEOUT: ref_timeout,
    TriggerType.NTH_EDGE: ref_nth,
}


def shrink_blocks(monkeypatch, rng):
    """Small blocks, so that a short record exercises all the seams of the lazy search."""
    monkeypatch.setattr(conditioning, "_BLOCK", int(rng.integers(5, 80)))
    monkeypatch.setattr(conditioning, "_FIRST_BACK_BLOCK", int(rng.integers(5, 80)))
    monkeypatch.setattr(engine, "_FIRST_SPAN", int(rng.integers(5, 300)))


def check_windows(signals, s, full, rng, count=25):
    n = min(len(y) for y in signals.values())
    for _ in range(count):
        start, stop = sorted(rng.integers(0, n + 1, 2).tolist())
        max_hits = [None, 1, 2, 5][int(rng.integers(4))]
        expected = full[(full >= start) & (full < stop)][:max_hits]
        actual = run(signals, s, start=start, stop=stop, max_hits=max_hits)
        np.testing.assert_allclose(actual, expected, atol=1e-7)


@pytest.mark.parametrize("kind", list(REFERENCES))
@pytest.mark.parametrize("seed", range(6))
def test_random_trains_against_the_reference(kind, seed, monkeypatch):
    rng = np.random.default_rng([seed, 17])
    shrink_blocks(monkeypatch, rng)
    gaps = np.where(rng.random(120) < 0.15, rng.uniform(60, 200, 120), rng.uniform(5, 40, 120))
    positions = np.cumsum(gaps)
    n = int(positions[-1] + rng.integers(1, 60))
    start_high = bool(seed % 2)
    y = square(positions, n, start_high=start_high)
    edges = [(p, (k % 2 == 1) == start_high) for k, p in enumerate(positions.tolist()) if p < n - 2]
    for condition, slope in itertools.product(TimeCondition, Slope):
        t1, t2 = rng.uniform(8, 70), rng.uniform(20, 120)
        s = settings(
            kind, slope=slope, condition=condition, time_min=t1 * US, time_max=t2 * US,
            nth=int(rng.integers(1, 9)),
        )  # fmt: skip
        full = run(y, s)
        np.testing.assert_allclose(full, REFERENCES[kind](edges, s, t1, t2, n), atol=1e-6)
        check_windows({"CH1": y}, s, full, rng, 6)


def random_polyline(rng, n, levels=(0.0, 2.5, 5.0), noise=0.0):
    x, y = [0.0], [float(rng.choice(levels))]
    while x[-1] < n:
        x += [x[-1] + rng.uniform(5, 60), x[-1] + rng.uniform(62, 90)]
        y += [y[-1], float(rng.choice(levels))]
    return np.interp(np.arange(n), x, y) + rng.normal(0, noise, n)


def walk(y, low, high):
    """Crossings ``(position, "low" | "high", upwards)`` of two levels, without hysteresis."""
    events = []
    for k in range(1, len(y)):
        for name, level in (("low", low), ("high", high)):
            if (y[k - 1] < level) != (y[k] < level):
                events.append((k - 1 + (level - y[k - 1]) / (y[k] - y[k - 1]), name, bool(y[k] > level)))
    return sorted(events)


def ref_two_levels(y, s, t1, t2):
    """Hits of the runt, slope and window triggers, by following the signal through the zones."""
    events = walk(y, s.level2, s.level)
    out = {TriggerType.RUNT: [], TriggerType.SLOPE: [], TriggerType.WINDOW: []}
    for k, (p, name, up) in enumerate(events):
        if s.window_enter == (up == (name == "low")):
            out[TriggerType.WINDOW].append(p)
        if not k:
            continue
        p0, name0, up0 = events[k - 1]
        if name0 == name and up0 != up:  # into the zone between the levels and back
            inside = up0 == (name == "low")
            if inside and wanted(up0, s.slope) and satisfied(p - p0, True, s.condition, t1, t2):
                out[TriggerType.RUNT].append(p)
        crossed = name0 != name and up0 == up
        if crossed and wanted(up, s.slope) and satisfied(p - p0, True, s.condition, t1, t2):
            out[TriggerType.SLOPE].append(p)
    return out


@pytest.mark.parametrize("seed", range(8))
def test_random_steps_between_three_levels(seed, monkeypatch):
    rng = np.random.default_rng([seed, 23])
    shrink_blocks(monkeypatch, rng)
    y = random_polyline(rng, 3000)
    for condition, slope in itertools.product(TimeCondition, Slope):
        t1, t2 = rng.uniform(5, 70), rng.uniform(20, 120)
        for kind in (TriggerType.RUNT, TriggerType.SLOPE, TriggerType.WINDOW):
            s = settings(
                kind, level=4.0, level2=1.0, slope=slope, condition=condition,
                time_min=t1 * US, time_max=t2 * US, window_enter=bool(rng.integers(2)),
            )  # fmt: skip
            full = run(y, s)
            np.testing.assert_allclose(full, ref_two_levels(y, s, t1, t2)[kind], atol=1e-6)
            check_windows({"CH1": y}, s, full, rng, 4)


@pytest.mark.parametrize("seed", range(6))
def test_windows_of_noisy_signals_equal_the_full_search(seed, monkeypatch):
    rng = np.random.default_rng([seed, 31])
    shrink_blocks(monkeypatch, rng)
    signals = {"CH1": random_polyline(rng, 2500, noise=0.4), "CH2": random_polyline(rng, 2500, noise=0.4)}
    kinds = [t for t in TriggerType if t not in (TriggerType.SERIAL, TriggerType.VIDEO)]
    found = 0
    for kind, slope in itertools.product(kinds, Slope):
        s = settings(
            kind, slope=slope, level=3.75, level2=1.25, level_ch1=2.0, level_ch2=3.0,
            hysteresis_div=0.8, condition=list(TimeCondition)[int(rng.integers(5))],
            time_min=rng.uniform(1, 60) * US, time_max=rng.uniform(20, 200) * US,
            nth=int(rng.integers(1, 5)), pattern_ch1=str(rng.choice(list("HLRF"))),
            pattern_ch2=str(rng.choice(list("HLX"))), pattern_entry=bool(rng.integers(2)),
        )  # fmt: skip
        full = run(signals, s)
        assert np.all(np.diff(full) > 0)
        found += len(full)
        check_windows(signals, s, full, rng, 12)
    assert found > 100


@pytest.mark.parametrize("seed", range(4))
def test_random_patterns_against_the_reference(seed):
    rng = np.random.default_rng([seed, 41])
    n = 4000
    trains = [np.cumsum(rng.uniform(5, 80, 90)) for _ in range(2)]
    trains = [t[t < n - 5] for t in trains]
    signals = {f"CH{k + 1}": square(t, n) for k, t in enumerate(trains)}
    for p1, p2, entry in itertools.product("HLX", "HLX", (True, False)):
        s = settings(
            TriggerType.PATTERN, pattern_ch1=p1, pattern_ch2=p2, pattern_entry=entry,
            level_ch1=0.5, level_ch2=0.5, condition=GREATER, time_min=20 * US,
        )  # fmt: skip
        state = [False, False]

        def true(state=state, pattern=(p1, p2)):
            return all(p == "X" or v == (p == "H") for v, p in zip(state, pattern, strict=True))

        expected, value, since = [], true(), 0.0
        for p, ch in sorted([(p, 0) for p in trains[0]] + [(p, 1) for p in trains[1]]):
            state[ch] = not state[ch]
            if true() != value:
                value = not value
                if value and entry:
                    expected.append(p)
                if not value and not entry and p - since > 20:
                    expected.append(p)
                since = p
        np.testing.assert_allclose(run(signals, s), expected, atol=1e-6)
