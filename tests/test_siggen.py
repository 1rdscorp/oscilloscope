# SPDX-License-Identifier: GPL-3.0-or-later
"""Virtual signal generator: determinism, waveform parameters and bus framing.

The bus tests use small decoders written here from the protocol definitions, so they do not
depend on the encoder or on scopestudio.decoders.
"""

from __future__ import annotations

import math
import time
from fractions import Fraction

import numpy as np
import pytest
from scipy.special import jv

from scopestudio.device import siggen
from scopestudio.device.siggen import BLOCK, PAIRS, SIGNALS, EdgeWave, SignalDef, SignalSource

HOURS = 10 * 3600


def sources() -> list[tuple[str, SignalSource]]:
    found = [(key, definition()) for key, definition in SIGNALS.items()]
    for key, definition in PAIRS.items():
        pair = definition()
        found += [(f"{key}/1", pair.ch1), (f"{key}/2", pair.ch2)]
    return found


ALL_IDS = [*SIGNALS, *(f"{key}/{n}" for key in PAIRS for n in (1, 2))]


def build(name: str) -> SignalSource:
    key, _, line = name.partition("/")
    if not line:
        return SIGNALS[key]()
    pair = PAIRS[key]()
    return pair.ch1 if line == "1" else pair.ch2


def tone(y: np.ndarray, frequency: float, rate: float) -> complex:
    """Complex amplitude (peak) of a tone that fits the record a whole number of times."""
    t = np.arange(len(y)) / rate
    return complex(2 * np.mean(y * np.exp(-2j * np.pi * frequency * t)))


def crossings(y: np.ndarray, level: float, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Times of the rising and of the falling crossings of ``level`` with linear interpolation."""
    above = y >= level
    i = np.flatnonzero(above[1:] != above[:-1])
    a, b = y[i].astype(float), y[i + 1].astype(float)
    t = (i + (level - a) / (b - a)) / rate
    return t[above[i + 1]], t[~above[i + 1]]


class Line:
    """A logic line sampled over one period, readable at any time."""

    def __init__(self, source: SignalSource, rate: float, level: float, seconds: float | None = None) -> None:
        span = float(source.period) if seconds is None else seconds
        self.rate = rate
        self.high = source.samples(0, round(span * rate), rate) >= level
        i = np.flatnonzero(self.high[1:] != self.high[:-1]) + 1
        self.rising = i[self.high[i]] / rate
        self.falling = i[~self.high[i]] / rate

    def at(self, t: float) -> int:
        return int(self.high[min(round(t * self.rate), len(self.high) - 1)])

    def next_fall(self, t: float) -> float | None:
        later = self.falling[self.falling >= t]
        return float(later[0]) if len(later) else None

    def next_rise(self, t: float) -> float | None:
        later = self.rising[self.rising >= t]
        return float(later[0]) if len(later) else None


def number(bits: list[int], msb_first: bool = False) -> int:
    return sum(b << i for i, b in enumerate(reversed(bits) if msb_first else bits))


def read_uart(line: Line, baud: float, data_bits: int = 8, parity: bool = False, start: float = 0.0):
    """List of (value, parity bit or None, stop bit, start time) of all characters."""
    found = []
    t = line.next_fall(start)
    while t is not None and t + (data_bits + 2.5 + parity) / baud < len(line.high) / line.rate:
        assert line.at(t + 0.5 / baud) == 0
        bits = [line.at(t + (1.5 + k) / baud) for k in range(data_bits)]
        p = line.at(t + (1.5 + data_bits) / baud) if parity else None
        stop = line.at(t + (1.5 + data_bits + parity) / baud)
        found.append((number(bits), p, stop, t))
        t = line.next_fall(t + (1.2 + data_bits + parity) / baud)
    return found


# --------------------------------------------------------------------------------------
# Properties of every signal
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ALL_IDS)
@pytest.mark.parametrize("rate", [128e3, 5e6])
def test_any_split_gives_the_same_samples(name: str, rate: float) -> None:
    start = 48_000_000 * HOURS + 12_345
    n = 2 * BLOCK + 1000
    whole = build(name).samples(start, n, rate)
    assert whole.dtype == np.float32
    assert whole.shape == (n,)
    assert np.all(np.isfinite(whole))
    source = build(name)
    source.samples(17, 100, 24e6)  # another rate in between must not matter
    cuts = np.sort(np.random.default_rng(1).integers(0, n, 12))
    parts = np.split(np.arange(n), cuts)
    pieces = [source.samples(start + p[0], len(p), rate) for p in parts if len(p)]
    assert np.array_equal(np.concatenate(pieces), whole)


@pytest.mark.parametrize(
    "definition", [*SIGNALS.values(), *PAIRS.values()], ids=lambda d: f"{type(d).__name__}-{d.key}"
)
def test_every_limit_and_choice_of_every_parameter_works(definition) -> None:
    for param in definition.params:
        values = param.choices or [v for v in (param.min, param.max) if v is not None]
        if isinstance(param.default, bool):
            values = [True, False]
        for value in values:
            try:
                built = definition(**{param.key: value})
            except ValueError as exc:
                assert len(str(exc)) > 10  # combinations may be refused, with a reason
                continue
            for source in [built] if isinstance(definition, SignalDef) else [built.ch1, built.ch2]:
                y = source.limited(20e6)._render(0, 3000, Fraction(24_000_000))
                assert y.shape == (3000,)
                assert np.all(np.isfinite(y))
                assert np.max(np.abs(y)) < 200


@pytest.mark.parametrize("name", ALL_IDS)
def test_period_is_exact(name: str) -> None:
    source = build(name)
    if source.period is None:
        pytest.skip("not periodic")
    rate = 2e6
    shift = source.period * 2_000_000
    if shift.denominator != 1:
        pytest.skip("no whole number of samples")
    a = source._render(1000, 5000, Fraction(2_000_000))
    b = source._render(1000 + int(shift) * 7_000_001, 5000, Fraction(2_000_000))
    np.testing.assert_allclose(a, b, atol=2e-5)
    assert len(source.samples(-5, 10, rate)) == 10


@pytest.mark.parametrize("name", ALL_IDS)
def test_all_ways_to_compute_a_signal_agree(name: str) -> None:
    """Loops, tables and the exact computation give the same volts."""
    source = build(name).limited(20e6)
    for rate in (4_000_000, 24_000_000):
        start = 1_234_567_890_123 // BLOCK * BLOCK
        exact = source._render(start, BLOCK, Fraction(rate))
        height = np.ptp(exact) + 1e-3
        np.testing.assert_allclose(source.samples(start, BLOCK, rate), exact, atol=1e-4 * height)
        if source.period is not None:
            np.testing.assert_allclose(
                source._render_fast(start, BLOCK, Fraction(rate)), exact, atol=1e-4 * height
            )


@pytest.mark.parametrize("frequency", [9_876_543.21, 1_234_567.8])
def test_fast_square_is_exact_enough(frequency: float) -> None:
    source = SIGNALS["square"](frequency=frequency, duty=30).limited(20e6)
    exact = source._render(0, BLOCK, Fraction(24_000_000))
    y = source.samples(0, BLOCK, 24e6)
    assert source._table is not None
    np.testing.assert_allclose(y, exact, atol=3e-4)  # of 2 V


def test_registry_describes_a_form() -> None:
    for definition in [*SIGNALS.values(), *PAIRS.values()]:
        assert definition.label
        assert definition.group
        assert len(definition.description) > 10
        keys = [p.key for p in definition.params]
        assert len(set(keys)) == len(keys)
        for p in definition.params:
            assert p.label
            assert isinstance(p.default, (bool, int, float, str))
            assert p.check(p.default) == p.default
            if type(p.default) in (int, float) and not p.choices:
                assert p.min is not None
                assert p.min <= p.default <= p.max
    for pair in PAIRS.values():
        assert all(pair.lines)


def test_bad_parameters_are_refused_with_a_reason() -> None:
    for key, params, text in [
        ("sine", {"frequency": -1}, "outside"),
        ("sine", {"frequency": float("nan")}, "outside"),
        ("sine", {"frequency": "fast"}, "not valid"),
        ("sine", {"speed": 1}, "no parameter speed"),
        ("prbs", {"order": 8}, "choose one of"),
        ("events", {"every": 2.5}, "not valid"),
        ("uart", {"fault": "maybe"}, "not valid"),
        ("uart", {"text": ""}, "1 to 512"),
        ("lin", {"data": "xyz"}, "hexadecimal"),
        ("lin", {"data": "00 " * 9}, "At most 8"),
        ("lin", {"identifier": "0x40"}, "outside"),
        ("can", {"identifier": "0x800"}, "outside"),
        ("pulse", {"frequency": 1000, "width": 0.002}, "shorter"),
        ("two_tone", {"f1": 1000, "f2": 1000}, "different"),
    ]:
        with pytest.raises(ValueError, match=text):
            SIGNALS[key](**params)


def test_sample_arguments() -> None:
    sine = SIGNALS["sine"]()
    assert sine.samples(5, 0, 1e6).shape == (0,)
    assert sine.samples(5, -3, 1e6).shape == (0,)
    with pytest.raises(ValueError, match="positive"):
        sine.samples(0, 10, 0.0)


def test_result_belongs_to_the_caller() -> None:
    source = SIGNALS["sine"]()
    first = source.samples(0, 1000, 1e6)
    first[:] = 99.0
    assert np.max(source.samples(0, 1000, 1e6)) <= 1.0


# --------------------------------------------------------------------------------------
# Precision after hours
# --------------------------------------------------------------------------------------


def test_sine_phase_after_ten_hours() -> None:
    frequency, rate = 1_234_567.891, 24e6
    start = 24_000_000 * HOURS + 7
    y = SIGNALS["sine"](frequency=frequency, amplitude=2.0).samples(start, 50, rate)
    exact = Fraction("1234567.891") / 24_000_000
    expected = [math.sin(2 * math.pi * float((start + i) * exact % 1)) for i in range(50)]
    np.testing.assert_allclose(y, expected, atol=2e-6)


def test_edge_position_after_ten_hours() -> None:
    # 1 kHz + 1 mHz: the edge k lies at k / 1000.001 s.
    source = SIGNALS["square"](frequency=1000.001, rise_time=1e-6, amplitude=2.0)
    rate = 10e6
    k = 1000 * HOURS
    position = k / Fraction("1000.001") * 10_000_000
    start = math.floor(position) - 500
    rising, _ = crossings(source.samples(start, 1000, rate), 0.0, rate)
    assert len(rising) == 1
    assert rising[0] * rate == pytest.approx(float(position - start), abs=1e-3)


# --------------------------------------------------------------------------------------
# Waveforms
# --------------------------------------------------------------------------------------


def test_sine_parameters() -> None:
    y = SIGNALS["sine"](frequency=1000, amplitude=3.0, offset=0.7, phase=30).samples(0, 10_000, 1e6)
    a = tone(y, 1000, 1e6)
    assert y.mean() == pytest.approx(0.7, abs=1e-6)
    assert abs(a) == pytest.approx(1.5, rel=1e-6)
    # sin(x + 30 deg) = cos(x - 60 deg)
    assert math.degrees(np.angle(a)) == pytest.approx(-60, abs=1e-4)


@pytest.mark.parametrize(("bandwidth", "expected"), [(math.inf, 100e-9), (5e6, math.hypot(100e-9, 70e-9))])
def test_square_edges(bandwidth: float, expected: float) -> None:
    rate = 1e9
    source = SIGNALS["square"](frequency=1e5, amplitude=2.0, offset=0.5, duty=30, rise_time=100e-9)
    y = source.limited(bandwidth).samples(-1000, 10_000, rate)
    assert y.min() == pytest.approx(-0.5, abs=1e-6)
    assert y.max() == pytest.approx(1.5, abs=1e-6)
    up10, up90 = crossings(y, -0.3, rate)[0], crossings(y, 1.3, rate)[0]
    assert up90[0] - up10[0] == pytest.approx(expected, rel=0.01)
    rising, falling = crossings(y, 0.5, rate)
    assert rising[0] == pytest.approx(1e-6, abs=1e-10)  # the period starts at the rising edge
    assert falling[0] - rising[0] == pytest.approx(3e-6, abs=1e-10)


def test_square_overshoot_and_ringing() -> None:
    rate = 500e6
    source = SIGNALS["square"](
        frequency=10e3, amplitude=2.0, rise_time=5e-9, overshoot=25, ring_frequency=2e6, ring_cycles=4
    )
    y = source.samples(0, 50_000, rate).astype(float)
    tail = y[:20_000]
    assert tail.max() == pytest.approx(1.5, abs=0.01)  # 25 % of the 2 V step
    peaks = 1 + np.flatnonzero((tail[1:-1] > tail[:-2]) & (tail[1:-1] >= tail[2:]) & (tail[1:-1] > 1.02))
    assert np.diff(peaks[:5]).mean() / rate == pytest.approx(0.5e-6, rel=0.01)
    ratio = (tail[peaks[1]] - 1) / (tail[peaks[0]] - 1)
    assert ratio == pytest.approx(math.exp(-1 / 4), rel=0.02)
    assert y[24_000] == pytest.approx(1.0, abs=1e-3)


def test_probe_compensation() -> None:
    ideal = SIGNALS["probe_comp"]().samples(0, 10_000, 10e6)
    assert ideal[100] == 2.0
    assert ideal[5100] == 0.0
    over = SIGNALS["probe_comp"](compensation=20).samples(0, 10_000, 10e6)
    assert over[5] == pytest.approx(2.4, abs=0.01)
    assert over[500] == pytest.approx(2 + 0.4 * math.exp(-1), abs=0.005)  # tau is 50 us
    assert over[4990] == pytest.approx(2.0, abs=0.001)
    under = SIGNALS["probe_comp"](compensation=-20).samples(0, 10_000, 10e6)
    assert under[5] == pytest.approx(1.6, abs=0.01)


def test_triangle_and_ramp() -> None:
    y = SIGNALS["triangle"](frequency=100, amplitude=4, offset=1, symmetry=25).samples(0, 10_000, 1e6)
    assert (y[0], y[1250], y[2500], y[6250]) == pytest.approx((-1, 1, 3, 1), abs=1e-5)
    y = SIGNALS["ramp"](frequency=100, amplitude=4, flyback=1e-4).samples(0, 10_000, 1e6)
    assert (y[0], y[4950], y[9900], y[9950]) == pytest.approx((-2, 0, 2, 0), abs=1e-5)
    falling = SIGNALS["ramp"](frequency=100, amplitude=4, flyback=1e-4, falling=True).samples(0, 10_000, 1e6)
    np.testing.assert_allclose(falling, -y, atol=1e-6)


def test_pulse_width_and_separate_edges() -> None:
    rate = 1e9
    source = SIGNALS["pulse"](frequency=1e5, width=2e-6, high=5, low=1, rise_time=50e-9, fall_time=200e-9)
    y = source.samples(-500, 5000, rate)
    rising, falling = crossings(y, 3.0, rate)
    assert falling[0] - rising[0] == pytest.approx(2e-6, abs=1e-10)
    assert crossings(y, 4.6, rate)[0][0] - crossings(y, 1.4, rate)[0][0] == pytest.approx(50e-9, rel=0.01)
    assert crossings(y, 1.4, rate)[1][0] - crossings(y, 4.6, rate)[1][0] == pytest.approx(200e-9, rel=0.01)


def test_rc_curve() -> None:
    # Period 40 tau: charging starts from 0 V and reaches the full level.
    y = SIGNALS["rc"](frequency=25, tau=1e-3, duty=50, high=4, low=0).samples(0, 40_000, 1e6)
    assert y[1000] == pytest.approx(4 * (1 - math.exp(-1)), abs=1e-5)
    assert y[21_000] == pytest.approx(4 * math.exp(-1), abs=1e-5)
    # Fast drive: the mean must equal the mean of the drive.
    y = SIGNALS["rc"](frequency=2000, tau=1e-3, duty=30, high=4, low=1).samples(0, 5000, 10e6)
    assert y.mean() == pytest.approx(1 + 3 * 0.3, abs=1e-3)
    assert y[0] == pytest.approx(y.min(), abs=1e-6)
    # A time constant of 10^9 periods: a constant voltage, without loss of precision.
    y = SIGNALS["rc"](frequency=20e6, tau=100, duty=25, high=4, low=0).samples(0, 100, 24e6)
    np.testing.assert_allclose(y, 1.0, atol=1e-6)


def test_damped_oscillation() -> None:
    y = SIGNALS["damped"](frequency=10e3, cycles=5, repetition=100, amplitude=2, offset=1).samples(
        0, 10_000, 1e6
    )
    t = np.arange(10_000) / 1e6
    np.testing.assert_allclose(y, 1 + 2 * np.exp(-t * 2000) * np.sin(2 * np.pi * 1e4 * t), atol=1e-5)


def test_staircase_levels() -> None:
    y = SIGNALS["staircase"](frequency=100, steps=5, amplitude=4, offset=0).samples(0, 10_000, 1e6)
    assert [y[1000 + 2000 * i] for i in range(5)] == pytest.approx([-2, -1, 0, 1, 2])


def test_am_sidebands() -> None:
    y = SIGNALS["am"](frequency=100e3, modulation=1000, depth=60, amplitude=4).samples(0, 10_000, 1e6)
    assert abs(tone(y, 100e3, 1e6)) == pytest.approx(2.0, rel=1e-5)
    assert abs(tone(y, 101e3, 1e6)) == pytest.approx(0.6, rel=1e-5)
    assert abs(tone(y, 99e3, 1e6)) == pytest.approx(0.6, rel=1e-5)


def test_fm_spectrum_follows_bessel_functions() -> None:
    y = SIGNALS["fm"](frequency=100e3, modulation=1000, deviation=2000, amplitude=2).samples(0, 10_000, 1e6)
    for order in range(5):
        assert abs(tone(y, 100e3 + order * 1e3, 1e6)) == pytest.approx(abs(jv(order, 2.0)), abs=1e-5)


@pytest.mark.parametrize("log", [False, True])
def test_sweep_frequency_and_continuity(log: bool) -> None:
    rate = 1e6
    y = SIGNALS["sweep"](start=1000, stop=9000, duration=0.0101, log=log, amplitude=2).samples(
        0, 60_000, rate
    )
    rising = crossings(y, 0.0, rate)[0]
    middle, frequency = (rising[1:] + rising[:-1]) / 2, 1 / np.diff(rising)
    x = middle / 0.0101 % 1
    expected = 1000 * 9**x if log else 1000 + 8000 * x
    inside = (x > 0.1) & (x < 0.9)
    np.testing.assert_allclose(frequency[inside], expected[inside], rtol=0.02)
    assert np.max(np.abs(np.diff(y))) < 2 * np.pi * 9000 / rate * 1.01  # no phase jump at the restart


def test_multitone_and_distortion_levels() -> None:
    y = SIGNALS["multitone"](frequency=2000, spacing=500, count=6, amplitude=0.25).samples(0, 20_000, 1e6)
    assert [abs(tone(y, 2000 + 500 * k, 1e6)) for k in range(6)] == pytest.approx([0.25] * 6, rel=1e-5)
    y = SIGNALS["distorted"](frequency=1000, amplitude=2, h2=3, h3=4, h4=0, h5=0).samples(0, 10_000, 1e6)
    assert [abs(tone(y, 1000 * k, 1e6)) for k in (1, 2, 3, 4)] == pytest.approx([1, 0.03, 0.04, 0], abs=1e-6)


def test_two_tone_products() -> None:
    source = SIGNALS["two_tone"](f1=20e3, f2=19e3, amplitude=1, imd2=-60, imd3=-40)
    y = source.samples(0, 10_000, 1e6)
    level = {f: abs(tone(y, f, 1e6)) for f in (19e3, 20e3, 1e3, 39e3, 18e3, 21e3)}
    assert level[19e3] == pytest.approx(1, rel=1e-5)
    assert (level[1e3], level[39e3]) == pytest.approx((1e-3, 1e-3), rel=1e-3)
    assert (level[18e3], level[21e3]) == pytest.approx((1e-2, 1e-2), rel=1e-3)
    SIGNALS["two_tone"](f1=1000, f2=2000).samples(0, 100, 1e6)  # 2 f1 - f2 is DC


def test_noise_is_white_and_reproducible() -> None:
    noise = SIGNALS["noise"](rms=0.5, offset=0.1, seed=5)
    y = noise.samples(0, 400_000, 1e6).astype(float)
    assert y.mean() == pytest.approx(0.1, abs=5 * 0.5 / math.sqrt(4e5))
    assert y.std() == pytest.approx(0.5, rel=0.01)
    z = y - y.mean()
    for lag in (1, 2, 7, 100):
        assert abs(np.mean(z[lag:] * z[:-lag])) / z.var() < 0.01
    assert np.array_equal(
        SIGNALS["noise"](rms=0.5, offset=0.1, seed=5).samples(0, 100, 1e6), y[:100].astype("f4")
    )
    assert not np.array_equal(SIGNALS["noise"](rms=0.5, seed=6).samples(0, 100, 1e6), y[:100])


def test_bandwidth_limits_tones() -> None:
    sine = SIGNALS["sine"](frequency=20e6, amplitude=2).limited(20e6)
    y = sine.samples(0, 1000, 100e6)
    a = tone(y, 20e6, 100e6)
    assert abs(a) == pytest.approx(1 / math.sqrt(2), rel=1e-4)
    assert math.degrees(np.angle(a)) == pytest.approx(-90 - 45, abs=0.01)
    assert sine.limited(1e9).bandwidth == 20e6  # a second limit never widens


def test_mean() -> None:
    assert SIGNALS["pulse"](frequency=1000, width=1e-4, high=3, low=1).mean() == pytest.approx(1.2, abs=1e-3)
    assert SIGNALS["sine"](frequency=0.05, offset=0.3).mean() == pytest.approx(0.3, abs=1e-5)
    assert SIGNALS["dc"](voltage=-1.5).mean() == -1.5


def test_audio_is_periodic_and_has_the_requested_level() -> None:
    y = SIGNALS["audio"](amplitude=0.8, tempo=8).samples(0, 48_000, 48e3)
    assert np.max(np.abs(y)) == pytest.approx(0.8, rel=0.02)
    assert abs(y.mean()) < 0.01


# --------------------------------------------------------------------------------------
# Edge lists
# --------------------------------------------------------------------------------------


def test_edge_wave_both_renderers_agree() -> None:
    random = np.random.default_rng(3)
    times = np.sort(random.uniform(0, 1e-3, 400))
    wave = EdgeWave(Fraction(1, 1000), times, random.uniform(-2, 2, 400), 3e-6)  # edges overlap
    fs = Fraction(1_000_000)
    np.testing.assert_allclose(
        wave._render(300, 5000, fs), wave._render_undersampled(300, 5000, fs), atol=1e-9
    )


def test_far_more_edges_than_samples() -> None:
    # 10 MHz sampled at 20 kS/s would need 65 million edges per block.
    source = SIGNALS["square"](frequency=10e6 + 1000, duty=25, amplitude=2, rise_time=1e-9)
    y = source.samples(0, 20_000, 20e3)
    rising = np.flatnonzero((y[1:] > 0) & (y[:-1] <= 0))
    assert np.diff(rising) == pytest.approx(20)  # the alias has 1 kHz
    assert np.mean(y > 0) == pytest.approx(0.25, abs=0.06)


def test_edge_wave_checks_its_input() -> None:
    with pytest.raises(ValueError, match="as many levels"):
        EdgeWave(Fraction(1), [0.1], [1, 2], 1e-3)
    with pytest.raises(ValueError, match="ascend"):
        EdgeWave(Fraction(1), [0.5, 0.2], [1, 2], 1e-3)
    with pytest.raises(ValueError, match="ascend"):
        EdgeWave(Fraction(1), [0.5, 1.0], [1, 2], 1e-3)
    assert np.all(EdgeWave(Fraction(1), [0.5], [1.5], 1e-3).samples(0, 10, 10) == 1.5)


# --------------------------------------------------------------------------------------
# Rare events, PRBS, power, video
# --------------------------------------------------------------------------------------


def _widths(line: Line) -> tuple[np.ndarray, np.ndarray]:
    """Widths of the high and of the low pulses inside the record, in seconds."""
    rising, falling = line.rising, line.falling
    high = falling[falling > rising[0]][: len(rising)] - rising[: np.sum(falling > rising[0])]
    low = rising[rising > falling[0]][: len(falling)] - falling[: np.sum(rising > falling[0])]
    return high, low


def test_rare_events() -> None:
    def line(event: str, level: float = 1.65) -> Line:
        return Line(
            SIGNALS["events"](event=event, every=50, frequency=10e3, glitch_width=300e-9), 20e6, level
        )

    high, low = _widths(line("glitch"))
    assert np.sum(high < 1e-6) == 1
    assert high.min() == pytest.approx(300e-9, abs=60e-9)
    assert np.sum(np.abs(high - 50e-6) < 1e-7) >= 48
    assert np.sum(low < 30e-6) == 2  # the glitch splits one low phase

    high, _ = _widths(line("wide"))
    assert np.sum(np.abs(high - 75e-6) < 1e-7) == 1

    _, low = _widths(line("missing"))
    assert np.sum(np.abs(low - 150e-6) < 1e-7) == 1

    assert len(line("runt", 1.0).falling) - len(line("runt", 2.0).falling) == 1
    assert SIGNALS["events"](event="runt", every=50, runt_height=40).samples(25_250, 1, 10e6)[
        0
    ] == pytest.approx(1.32)

    y = SIGNALS["events"](event="slow edge", every=50).samples(0, 100_000, 20e6)
    t10, t90 = crossings(y, 0.33, 20e6)[0], crossings(y, 2.97, 20e6)[0]
    rise = np.sort(t90[-49:] - t10[-49:])
    assert rise[-1] == pytest.approx(25e-6, rel=0.01)
    assert rise[-2] < 1e-7


@pytest.mark.parametrize("order", [7, 9, 11, 15])
def test_prbs_is_a_maximum_length_sequence(order: int) -> None:
    source = SIGNALS["prbs"](order=order, bit_rate=1e6, jitter=3)
    length = 2**order - 1
    rate = 20e6
    y = source.samples(0, 20 * 2 * length, rate)
    # Edges lie 0.45 of a bit after the start of the bit, so sample just before the next one.
    bits = y[19::20] > 0
    assert np.array_equal(bits[:length], bits[length : 2 * length])
    assert np.sum(bits[:length]) == 2 ** (order - 1)
    windows = {tuple(np.roll(bits[:length], -i)[:order]) for i in range(min(length, 511))}
    assert len(windows) == min(length, 511)  # every state occurs only once
    assert source.period * 1_000_000 % length == 0


def test_prbs_jitter() -> None:
    rate = 100e6
    source = SIGNALS["prbs"](jitter=2, rise_time=100e-9)
    rising, falling = crossings(source.samples(0, 800_000, rate), 0.0, rate)
    error = (np.concatenate([rising, falling]) * 1e6) % 1
    assert len(error) > 3000
    assert error.std() == pytest.approx(0.02, rel=0.06)


def test_pwm_follows_a_sine() -> None:
    source = SIGNALS["pwm"](frequency=10e3, modulation=50, duty=50, depth=40)
    assert source.period == Fraction(1, 50)
    line = Line(source, 10e6, 1.65)
    high, _ = _widths(line)
    k = np.round(line.rising[: len(high)] * 10e3)
    np.testing.assert_allclose(high * 10e3, 0.5 + 0.4 * np.sin(2 * np.pi * k / 200), atol=0.003)


def test_ecg_rate_and_amplitude() -> None:
    y = SIGNALS["ecg"](rate=75, amplitude=1.2, noise=0).samples(0, 40_000, 10e3)
    rising, _ = crossings(y, 0.7, 10e3)
    assert np.diff(rising) == pytest.approx(0.8, abs=1e-4)
    assert y.max() == pytest.approx(1.2, rel=0.02)


def test_mains_voltage_and_current() -> None:
    pair = PAIRS["mains"](voltage=230, divider=200, current=2, phase=60, rectifier=0, clamp=0.1)
    y = pair.samples(0, 20_000, 1e6).astype(float)
    v, i = y[:, 0] * 200, y[:, 1] / 0.1
    assert math.sqrt(np.mean(v**2)) == pytest.approx(230, rel=1e-4)
    assert math.sqrt(np.mean(i**2)) == pytest.approx(2, rel=1e-3)
    fundamental = 230 / math.hypot(1, 0.02)
    assert np.mean(v * i) == pytest.approx(fundamental * 2 * math.cos(math.radians(60)), rel=2e-3)
    i = PAIRS["mains"](current=0, rectifier=3, clamp=0.1).ch2.samples(0, 20_000, 1e6) / 0.1
    assert i.max() == pytest.approx(3, rel=1e-3)
    assert np.mean(np.abs(i) > 0.03) == pytest.approx(60 / 180, abs=0.03)
    np.testing.assert_allclose(i[:10_000], -i[10_000:], atol=1e-3)


def test_switching_transistor_overlap() -> None:
    y = PAIRS["switching"](frequency=50e3, duty=40, voltage=4, current=1, transition=2).samples(
        0, 2000, 100e6
    )
    v, i = y[:, 0], y[:, 1]
    assert (v[500], i[1500]) == pytest.approx((0.1, 0.0), abs=0.05)
    overlap = (v > 0.4) & (i > 0.1)
    assert 0.01 < np.mean(overlap) < 0.05


def test_component_curves() -> None:
    y = PAIRS["iv_curve"](component="resistor", drive=5, resistor=1000).samples(0, 20_000, 1e6)
    np.testing.assert_allclose(y[:, 0], y[:, 1], atol=1e-4)
    assert y[:, 0].max() == pytest.approx(2.5, abs=1e-4)
    y = PAIRS["iv_curve"](component="diode", drive=5).samples(0, 20_000, 1e6)
    assert 0.5 < y[:, 0].max() < 0.75
    assert y[:, 0].min() == pytest.approx(-5, abs=1e-3)
    y = PAIRS["iv_curve"](component="zener", drive=5).samples(0, 20_000, 1e6)
    assert -3.3 < y[:, 0].min() < -2.7
    # A capacitor whose reactance equals the resistor: both voltages 90 degrees apart.
    y = PAIRS["iv_curve"](component="capacitor", drive=4, frequency=50).samples(0, 20_000, 1e6)
    ratio = tone(y[:, 1], 50, 1e6) / tone(y[:, 0], 50, 1e6)
    assert ratio == pytest.approx(1j, abs=1e-4)


def test_transistor_curves() -> None:
    y = PAIRS["transistor"](steps=4, frequency=100, gain=200, base_step=1e-5, shunt=100, early=1e2)
    y = y.samples(0, 40_000, 1e6)
    middle = y[5000::10_000]  # Vce = 4.8 V in the middle of each sweep
    np.testing.assert_allclose(middle[:, 0], 4.8, atol=1e-3)
    np.testing.assert_allclose(middle[:, 1], 0.2 * 1.048 * np.arange(1, 5), rtol=1e-3)


def test_lissajous_and_filter() -> None:
    y = PAIRS["lissajous"](frequency=1000, ratio_x=1, ratio_y=1, phase=90, amplitude=2).samples(0, 1000, 1e6)
    np.testing.assert_allclose(np.hypot(y[:, 0], y[:, 1]), 2, atol=1e-5)
    y = PAIRS["filter"](frequency=2000, corner=1000).samples(0, 1000, 1e6)
    ratio = tone(y[:, 1], 2000, 1e6) / tone(y[:, 0], 2000, 1e6)
    assert ratio == pytest.approx(1 / (1 + 2j), abs=1e-4)


@pytest.mark.parametrize(
    ("standard", "line_us", "lines", "broad", "equalising", "line_sync", "levels"),
    [
        ("PAL", 64.0, 625, 10, 20, 610, (-0.3, 0.7)),
        ("NTSC", 1e6 / 15734.2657, 525, 12, 24, 507, (-0.2857, 0.7143)),
    ],
)
def test_video_sync(standard, line_us, lines, broad, equalising, line_sync, levels) -> None:
    rate = 24e6
    source = SIGNALS["video"](standard=standard)
    frame = float(source.period)
    assert frame * 1e6 == pytest.approx(lines * line_us, rel=1e-6)
    n = round(frame * rate)
    y = source.samples(-100, 2 * n + 200, rate)
    assert (y.min(), y.max()) == pytest.approx(levels, abs=1e-3)
    rising, falling = crossings(y, levels[0] / 2, rate)
    begins = falling[:-1][falling[:-1] < frame]
    width = (np.array([rising[rising > t][0] for t in begins]) - begins) * 1e6
    assert np.sum((width > 26) & (width < 28)) == broad
    assert np.sum((width > 2.0) & (width < 2.6)) == equalising
    assert np.sum((width > 4.5) & (width < 4.9)) == line_sync
    assert len(width) == broad + equalising + line_sync
    # Interlace: the vertical syncs are half a frame apart, i.e. 312.5 or 262.5 lines.
    vertical = begins[(width > 26)]
    first = vertical[np.diff(vertical, prepend=-1) > 1e-3]
    assert np.diff(first)[0] * 1e6 / line_us == pytest.approx(lines / 2, abs=1e-3)
    # All sync edges lie on a grid of half lines.
    grid = (begins - begins[0]) * 1e6 / (line_us / 2)
    np.testing.assert_allclose(grid, np.round(grid), atol=2e-3)


def test_video_picture() -> None:
    rate = 100e6
    y = SIGNALS["video"](standard="PAL").samples(round(99 * 64e-6 * rate), 6400, rate)  # line 100
    centres = [round((10.5 + 6.5 * (k + 0.5)) * 100) for k in range(8)]
    expected = [0.7 * (1 - k / 7) for k in range(8)]
    assert np.sum(np.abs(y[centres] - expected) < 0.01) >= 7  # the diagonal may cover one centre
    assert np.all(np.abs(y[600:1000]) < 1e-3)  # back porch
    # The marker moves to the right from line to line.
    a = SIGNALS["video"]().samples(round(99 * 64e-6 * rate), 6400, rate)
    b = SIGNALS["video"]().samples(round(119 * 64e-6 * rate), 6400, rate)
    changed = np.flatnonzero(np.abs(a - b) > 0.2) / 100
    assert changed.min() > 10.5
    assert changed.max() - changed.min() == pytest.approx(20 / 287.5 * 51 + 1, abs=0.4)


# --------------------------------------------------------------------------------------
# Checksums with published values
# --------------------------------------------------------------------------------------


def test_published_checksums() -> None:
    assert siggen.crc8_maxim(b"123456789") == 0xA1
    assert siggen.crc8_maxim(bytes.fromhex("50054B467FFF0C10")) == 0x1C  # DS18B20 power-up scratchpad
    assert siggen.crc16_modbus(b"123456789") == 0x4B37
    # SAE J2716 example nibbles for the recommended CRC.
    for nibbles, crc in [((5, 3, 14, 5, 3, 14), 15), ((7, 4, 8, 7, 4, 8), 3), ((0,) * 6, 5)]:
        assert siggen.crc4_sent(nibbles) == crc
    # Identifier table of the LIN specification.
    for identifier, protected in [
        (0x00, 0x80),
        (0x01, 0xC1),
        (0x02, 0x42),
        (0x10, 0x50),
        (0x3C, 0x3C),
        (0x3D, 0x7D),
    ]:
        assert siggen.lin_protected_id(identifier) == protected


def _remainder(bits: list[int], polynomial: int, order: int) -> int:
    """Remainder of the bit string in polynomial division, by long division of integers."""
    value = number(bits, msb_first=True)
    while value.bit_length() > order:
        value ^= polynomial << (value.bit_length() - order - 1)
    return value


# --------------------------------------------------------------------------------------
# Buses with one line
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data_bits", "parity", "stop_bits", "inverted"),
    [(8, "none", 1.0, False), (7, "even", 2.0, False), (8, "odd", 1.5, True), (8, "mark", 1.0, False)],
)
def test_uart(data_bits: int, parity: str, stop_bits: float, inverted: bool) -> None:
    source = SIGNALS["uart"](
        baud=9600, text="Scope\\x01\\n", data_bits=data_bits, parity=parity, stop_bits=stop_bits,
        inverted=inverted, interval=0.02, high=5, low=-5,
    )  # fmt: skip
    line = Line(source, 1e6, 0.0)
    if inverted:
        line.high = ~line.high
        line.rising, line.falling = line.falling, line.rising
    found = read_uart(line, 9600, data_bits, parity != "none")
    assert bytes(f[0] for f in found) == b"Scope\x01\n"
    for value, p, stop, _ in found:
        assert stop == 1
        if parity != "none":
            expected = {"even": value.bit_count() % 2, "odd": 1 - value.bit_count() % 2, "mark": 1}
            assert p == expected[parity]
    spacing = (1 + data_bits + (parity != "none") + stop_bits) / 9600
    assert np.diff([f[3] for f in found]) == pytest.approx(spacing, abs=3e-6)
    assert source.period == Fraction(1, 50)


def test_uart_faults_and_long_messages() -> None:
    line = Line(SIGNALS["uart"](baud=9600, text="AB", parity="even", fault=True), 1e6, 1.65)
    found = read_uart(line, 9600, 8, True)
    assert [f[1] for f in found] == [0, 1]  # both letters have an even number of ones
    line = Line(SIGNALS["uart"](baud=9600, text="AB", fault=True), 1e6, 1.65)
    assert [f[2] for f in read_uart(line, 9600)] == [1, 0]
    source = SIGNALS["uart"](baud=1200, text="x" * 100, interval=0.01)
    assert 0.83 < float(source.period) < 1.0
    assert len(read_uart(Line(source, 100e3, 1.65), 1200)) == 100


def test_midi_and_dmx() -> None:
    found = read_uart(Line(SIGNALS["midi"](channel=2), 1e6, 1.65), 31250)
    data = bytes(f[0] for f in found)
    assert data[:5] == bytes([0xC1, 5, 0xB1, 7, 100])
    assert data[5:11] == bytes([0x91, 60, 100, 0x81, 60, 64])

    source = SIGNALS["dmx"](channels=5)
    line = Line(source, 10e6, 1.65)
    start = line.next_fall(0)
    end = line.next_rise(start)
    assert end - start == pytest.approx(176e-6, abs=1e-6)
    assert line.next_fall(end) - end == pytest.approx(12e-6, abs=1e-6)
    found = read_uart(line, 250e3, start=end)
    assert [f[0] for f in found] == [0, 16, 53, 90, 127, 164]
    assert np.diff([f[3] for f in found]) == pytest.approx(44e-6, abs=2e-7)  # 11 bits
    assert float(SIGNALS["dmx"](channels=512).period) > 512 * 44e-6


def test_modbus() -> None:
    line = Line(SIGNALS["modbus"](baud=19200), 1e6, 1.65)
    found = read_uart(line, 19200, parity=True)
    data = bytes(f[0] for f in found)
    assert data[:8] == bytes.fromhex("010300000002C40B")  # request known from the Modbus literature
    assert data[8:13] == bytes.fromhex("01030400E6")
    assert siggen.crc16_modbus(data[8:]) == 0  # residue property
    gaps = np.diff([f[3] for f in found]) * 19200 / 11
    assert np.sum(gaps > 3.5) == 1
    bad = bytes(f[0] for f in read_uart(Line(SIGNALS["modbus"](fault=True), 1e6, 1.65), 19200, parity=True))
    assert siggen.crc16_modbus(bad[8:]) != 0


def test_lin() -> None:
    # Checksum example of the LIN specification: 4A 55 93 E5 -> E6 (classic).
    source = SIGNALS["lin"](identifier="0x10", data="4A 55 93 E5", checksum="classic", baud=10000)
    line = Line(source, 1e6, 0.6)
    start = line.next_fall(0)
    end = line.next_rise(start)
    assert (end - start) * 10000 == pytest.approx(13, abs=0.1)
    data = [f[0] for f in read_uart(line, 10000, start=end)]
    assert data == [0x55, 0x50, 0x4A, 0x55, 0x93, 0xE5, 0xE6]
    enhanced = Line(SIGNALS["lin"](identifier="10", data="01", baud=10000), 1e6, 0.6)
    start = enhanced.next_rise(enhanced.next_fall(0))
    assert [f[0] for f in read_uart(enhanced, 10000, start=start)][-1] == 0xFF - 0x51


def _can_frames(line: Line, bit: float):
    """Unstuffed frames as (bits up to the CRC, ack bit) or None for a stuff error."""
    frames = []
    t = line.next_fall(0)
    while t is not None and t + 160 * bit < len(line.high) / line.rate:
        raw = [line.at(t + (k + 0.5) * bit) for k in range(160)]
        bits: list[int] = []
        run, position = 0, 0
        length = None
        while length is None or len(bits) < length:
            b = raw[position]
            run = run + 1 if position and b == raw[position - 1] else 1
            position += 1
            assert run <= 5
            bits.append(b)
            if run == 5:
                assert raw[position] == 1 - b
                position += 1
                run = 1
            if length is None and len(bits) >= 19:
                extended = bits[13]
                size = 39 if extended else 19
                if len(bits) >= size:
                    remote = bits[32] if extended else bits[12]
                    count = number(bits[size - 4 : size], msb_first=True)
                    length = size + (0 if remote else 8 * count) + 15
        delimiter, ack, ack_delimiter = raw[position : position + 3]
        assert delimiter == ack_delimiter == 1
        frames.append((bits, ack, raw[position + 3 : position + 13]))
        t = line.next_fall(t + (position + 13) * bit)
    return frames


@pytest.mark.parametrize("line_name", ["CAN_H", "CAN_L", "RX"])
def test_can(line_name: str) -> None:
    source = SIGNALS["can"](line=line_name, bit_rate=500e3, identifier="0x2AA", data="DE AD", fault=True)
    y = source.samples(0, 1000, 20e6)
    recessive = {"CAN_H": 2.5, "CAN_L": 2.5, "RX": 3.3}[line_name]
    dominant = {"CAN_H": 3.5, "CAN_L": 1.5, "RX": 0.0}[line_name]
    assert y[0] == pytest.approx(recessive)
    line = Line(source, 20e6, (recessive + dominant) / 2)
    if dominant > recessive:
        line.high = ~line.high
        line.rising, line.falling = line.falling, line.rising
    frames = _can_frames(line, 2e-6)
    assert len(frames) == 5
    remainders = [_remainder(bits, 0xC599, 15) for bits, _, _ in frames]
    assert remainders[:4] == [0, 0, 0, 0]
    assert remainders[4] != 0
    assert [ack for _, ack, _ in frames] == [0, 0, 0, 0, 1]
    assert all(end == [1] * 10 for _, _, end in frames[:4])
    assert frames[4][2][:6] == [0] * 6  # error flag
    first = frames[0][0]
    assert number(first[1:12], msb_first=True) == 0x2AA
    assert number(first[19:35], msb_first=True) == 0xDEAD
    extended = frames[1][0]
    assert extended[12:14] == [1, 1]
    assert number(extended[1:12] + extended[14:32], msb_first=True) == 0x18DAF110
    assert frames[2][0][12] == 1  # remote frame


def test_can_pair_is_differential() -> None:
    y = PAIRS["can"]().samples(0, 20_000, 10e6)
    np.testing.assert_allclose(y.sum(axis=1), 5.0, atol=1e-5)
    assert (y[:, 0] - y[:, 1]).max() == pytest.approx(2.0, abs=1e-5)


def test_onewire() -> None:
    line = Line(SIGNALS["onewire"](temperature=-10.125), 2e6, 2.5)
    lows = line.rising - line.falling[: len(line.rising)]
    resets = np.flatnonzero(lows > 400e-6)
    assert len(resets) == 2
    messages = []
    for begin, end in ((resets[0], resets[1]), (resets[1], len(lows))):
        assert 60e-6 <= lows[begin + 1] <= 240e-6  # presence pulse
        assert 15e-6 <= line.falling[begin + 1] - line.rising[begin] <= 60e-6
        bits = [int(w < 15e-6) for w in lows[begin + 2 : end]]
        assert len(bits) % 8 == 0
        messages.append(bytes(number(bits[i : i + 8]) for i in range(0, len(bits), 8)))
    rom, scratchpad = messages
    assert rom[:2] == b"\x33\x28"
    assert len(rom) == 9
    assert siggen.crc8_maxim(rom[1:]) == 0
    assert scratchpad[:4] == bytes.fromhex("CCBE5EFF")  # -10.125 degrees in the data sheet: FF5E
    assert len(scratchpad) == 11
    assert siggen.crc8_maxim(scratchpad[2:]) == 0
    absent = Line(SIGNALS["onewire"](present=False), 2e6, 2.5)
    assert len(absent.falling) == 2


def test_sent() -> None:
    line = Line(SIGNALS["sent"](tick=3, fault=True), 20e6, 2.5)
    ticks = np.diff(line.falling) / 3e-6
    np.testing.assert_allclose(ticks, np.round(ticks), atol=0.04)
    ticks = np.round(ticks).astype(int)
    syncs = np.flatnonzero(ticks == 56)
    good = 0
    for s in syncs:
        assert ticks[s + 1 : s + 9].min() >= 12
        assert ticks[s + 1 : s + 9].max() <= 27
        status, *data, crc = (int(n) for n in ticks[s + 1 : s + 9] - 12)
        assert status == 0
        first = data[0] << 8 | data[1] << 4 | data[2]
        second = data[5] << 8 | data[4] << 4 | data[3]
        assert first + second == 4095
        good += siggen.crc4_sent(data) == crc
    assert len(syncs) == 32
    assert good == 31
    assert set(np.diff(line.falling[syncs]).round(7)) == {900e-6}  # 300 ticks
    without = SIGNALS["sent"](pause=False)
    assert float(without.period) < 32 * 900e-6


def test_manchester() -> None:
    for convention, one in (("IEEE 802.3", 1), ("G. E. Thomas", 0)):
        source = SIGNALS["manchester"](bit_rate=10e3, data="C3 5A", preamble=1, convention=convention)
        line = Line(source, 1e6, 1.65)
        bits = []
        for k in range(24):
            t = 0.3e-3 + k * 100e-6
            first, second = line.at(t + 25e-6), line.at(t + 75e-6)
            assert first != second
            bits.append(int(second == one))
        assert number(bits, msb_first=True) == 0x55C35A


def test_infrared() -> None:
    line = Line(SIGNALS["nec"](address="0x04", command="0x18"), 1e6, 1.65)
    lows = (line.rising - line.falling) * 1e6
    assert lows[0] == pytest.approx(9000, abs=2)
    assert lows[1:34] == pytest.approx(562.5, abs=2)
    pitch = np.diff(line.falling) * 1e6
    assert pitch[0] == pytest.approx(13500, abs=2)
    bits = [int(p > 1700) for p in pitch[1:33]]
    assert number(bits).to_bytes(4, "little") == bytes([0x04, 0xFB, 0x18, 0xE7])
    assert (line.falling[34] - line.falling[0]) == pytest.approx(0.108, abs=1e-5)  # repeat code
    assert pitch[34] == pytest.approx(11250, abs=2)

    carrier = SIGNALS["nec"](address="0x1234", command="0x18", carrier=True)
    burst = Line(carrier, 5e6, 1.65)
    assert np.median(np.diff(burst.rising)) == pytest.approx(1 / 38e3, abs=3e-7)
    assert np.sum(burst.rising < 5e-3 + 9.1e-3) == 342  # 9 ms at 38 kHz

    line = Line(SIGNALS["rc5"](address="5", command="0x35"), 1e6, 1.65)
    messages = []
    for start in (5e-3, 5e-3 + 0.113778):
        halves = [1 - line.at(start + (k + 0.5) * 889e-6) for k in range(28)]
        assert all(a != b for a, b in zip(halves[::2], halves[1::2], strict=True))
        messages.append(halves[1::2])  # a 1 has its mark in the second half
    first, second = messages
    assert first[:2] == [1, 1]
    assert (first[2], second[2]) == (0, 1)
    assert number(first[3:8], msb_first=True) == 5
    assert number(first[8:], msb_first=True) == 0x35


def test_ws2812() -> None:
    line = Line(SIGNALS["ws2812"](leds=3, brightness=255), 100e6, 1.65)
    high = line.falling - line.rising
    assert len(high) == 72
    assert np.all((np.abs(high - 0.4e-6) < 0.02e-6) | (np.abs(high - 0.8e-6) < 0.02e-6))
    bits = [int(w > 0.6e-6) for w in high]
    data = bytes(number(bits[i : i + 8], msb_first=True) for i in range(0, 72, 8))
    assert data == bytes([0, 255, 0, 255, 0, 0, 0, 0, 255])  # red, green, blue in GRB order


def test_dali_and_dcc() -> None:
    line = Line(SIGNALS["dali"](address="0xFF", command="0x05", answer=False), 200e3, 0.8)
    start = line.next_fall(0)
    halves = [line.at(start + (k + 0.5) / 2400) for k in range(38)]
    assert all(a != b for a, b in zip(halves[:34:2], halves[1:34:2], strict=True))
    bits = halves[1:34:2]  # a 1 is low, then high
    assert bits[0] == 1
    assert number(bits[1:], msb_first=True) == 0xFF05
    assert halves[34:] == [1, 1, 1, 1]

    line = Line(SIGNALS["dcc"](address=3, speed=10), 2e6, 0.0, seconds=0.05)
    half = np.diff(np.sort(np.concatenate([line.rising, line.falling])))
    assert np.all((np.abs(half - 58e-6) < 1e-6) | (np.abs(half - 100e-6) < 1e-6))
    ones = np.diff(line.rising) < 160e-6
    text = "".join("1" if b else "0" for b in ones)
    packet = text[text.index("1" * 14 + "0") :].lstrip("1")
    data = [int(packet[1 + 9 * k : 9 + 9 * k], 2) for k in range(4)]
    assert data == [3, 0x3F, 0x8B, 3 ^ 0x3F ^ 0x8B]


# --------------------------------------------------------------------------------------
# Buses with two lines
# --------------------------------------------------------------------------------------


def read_i2c(scl: Line, sda: Line) -> list:
    """Sequence of "S", "P" and (byte, acknowledged) from the edges of both lines."""
    events = [(t, "up") for t in scl.rising]
    events += [(t, "S") for t in sda.falling if scl.at(t)]
    events += [(t, "P") for t in sda.rising if scl.at(t)]
    result: list = []
    bits: list[int] = []
    for t, what in sorted(events):
        if what == "up":
            bits.append(sda.at(t + 0.2e-6))
            if len(bits) == 9:
                result.append((number(bits[:8], msb_first=True), bits[8] == 0))
                bits = []
        else:
            assert len(bits) <= 1  # the clock edge that belongs to the condition
            bits = []
            result.append(what)
    return result


def test_i2c() -> None:
    pair = PAIRS["i2c"](address="0x48", temperature=25.0, stretch=50e-6, frequency=100e3)
    scl, sda = Line(pair.ch1, 20e6, 1.65), Line(pair.ch2, 20e6, 1.65)
    events = read_i2c(scl, sda)
    assert events[:9] == [
        "S",
        (0x90, True),
        (0x00, True),
        "S",
        (0x91, True),
        (25, True),
        (0x00, False),
        "P",
        "S",
    ]
    assert (25, True) in events
    assert (0x80, False) in events  # 25.5 degrees
    assert events[-3:] == ["S", (0x46, False), "P"]
    low = scl.rising[1:] - scl.falling[: len(scl.rising) - 1]
    assert np.sum(low > 50e-6) >= 4  # stretched clock
    high = scl.falling[1:] - scl.rising[: len(scl.falling) - 1]
    assert high[:8] == pytest.approx(5e-6, abs=1e-7)


@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_spi_modes(mode: int) -> None:
    pair = PAIRS["spi"](mode=mode, data="9F 01 A5", frequency=1e6, word_gap=3)
    clk, mosi = Line(pair.ch1, 50e6, 1.65), Line(pair.ch2, 50e6, 1.65)
    assert clk.at(0) == mode >> 1
    edges = clk.rising if mode in (0, 3) else clk.falling
    assert len(edges) == 24
    bits = [mosi.at(t) for t in edges]
    assert number(bits, msb_first=True) == 0x9F01A5
    # Data is stable for half a clock on both sides of the sampling edge.
    changes = np.concatenate([mosi.rising, mosi.falling])
    assert min(np.min(np.abs(changes - t)) for t in edges) > 0.4e-6
    lsb = PAIRS["spi"](mode=mode, data="01", lsb_first=True, frequency=1e6)
    clk, mosi = Line(lsb.ch1, 50e6, 1.65), Line(lsb.ch2, 50e6, 1.65)
    edges = clk.rising if mode in (0, 3) else clk.falling
    assert [mosi.at(t) for t in edges] == [1, 0, 0, 0, 0, 0, 0, 0]


def test_i2s() -> None:
    pair = PAIRS["i2s"](sample_rate=8000, bits=16, frames=16, level=100)
    assert pair.ch1.period == Fraction(16, 8000)
    clock, data = Line(pair.ch1, 20e6, 1.65), Line(pair.ch2, 20e6, 1.65)
    bits = [data.at(t) for t in clock.rising]
    assert len(bits) == 16 * 32
    words = np.array([number(bits[1 + 16 * k : 17 + 16 * k], msb_first=True) for k in range(31)])
    words = np.where(words >= 32768, words - 65536, words)
    expected = np.round(32767 * np.sin(2 * np.pi * np.arange(16) / 16))
    np.testing.assert_allclose(words[0::2], expected, atol=1)
    np.testing.assert_allclose(words[1::2], expected[:15] / 2, atol=1)


def _quadrature_position(pair, rate: float) -> np.ndarray:
    a = pair.ch1.samples(0, round(float(pair.ch1.period) * rate), rate) > 1.65
    b = pair.ch2.samples(0, round(float(pair.ch2.period) * rate), rate) > 1.65
    gray = np.array([[0, 3], [1, 2]])[a.astype(int), b.astype(int)]
    step = (np.diff(gray) + 1) % 4 - 1
    assert np.abs(step).max() == 1
    return np.cumsum(step)


def test_quadrature() -> None:
    position = _quadrature_position(PAIRS["quadrature"](cycles=25, duration=0.1), 1e6)
    assert position.max() == 100
    assert position[-1] == 0
    assert np.argmax(position) == pytest.approx(50_000, abs=2500)
    position = _quadrature_position(PAIRS["quadrature"](cycles=25, duration=0.1, reverse=False), 1e6)
    assert position[-1] == 200
    assert position.min() >= 0


def test_ps2() -> None:
    pair = PAIRS["ps2"](codes="1C F0 1C", fault=True)
    clk, data = Line(pair.ch1, 5e6, 2.5), Line(pair.ch2, 5e6, 2.5)
    bits = [data.at(t) for t in clk.falling]
    assert len(bits) == 33
    frames = [bits[i : i + 11] for i in range(0, 33, 11)]
    assert [number(f[1:9]) for f in frames] == [0x1C, 0xF0, 0x1C]
    assert all(f[0] == 0 and f[10] == 1 for f in frames)
    assert [sum(f[1:10]) % 2 for f in frames] == [1, 1, 0]  # odd parity, the last one is wrong
    assert np.diff(clk.falling)[0] == pytest.approx(80e-6, abs=1e-6)


# --------------------------------------------------------------------------------------
# Speed
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "params"),
    [
        *((name, {}) for name in ("probe_comp", "uart", "video", "events", "mains/2", "i2c/1")),
        # Frequencies without a common measure with the sample rate: no repeating pattern.
        ("square", {"frequency": 9_876_543.21}),
        ("square", {"frequency": 1003.1717, "overshoot": 20}),
        ("distorted", {"frequency": 98_765.4321}),
        ("prbs", {"bit_rate": 9_876_543.21}),
    ],
)
def test_periodic_signals_leave_most_of_a_core_free(name: str, params: dict) -> None:
    source = (SIGNALS[name](**params) if params else build(name)).limited(20e6)
    source.samples(0, 10, 24e6)
    used = []
    for run in range(3):  # the fastest run is the least disturbed one
        began = time.thread_time()
        for block in range(30):
            source.samples((30 * run + block) * BLOCK + 1, BLOCK, 24e6)
        used.append(time.thread_time() - began)
    assert min(used) < 0.7 * 30 * BLOCK / 24e6
