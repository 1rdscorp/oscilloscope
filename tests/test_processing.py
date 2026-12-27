# SPDX-License-Identifier: GPL-3.0-or-later
"""Conversion of raw samples to traces, reduction, sub-sample timing and accumulators."""

import math

import numpy as np
import pytest

from scopestudio.acquisition.processing import (
    AC_CORNER_HZ,
    SHIFT_TAPS,
    Averager,
    ChannelScale,
    DcTracker,
    EnvelopeAccumulator,
    EtsAccumulator,
    StreamDecimator,
    apply_channel,
    block_mean,
    block_minmax,
    high_pass,
    raw_to_trace,
    refine_crossing,
    shift_samples,
)
from scopestudio.core.types import ChannelSettings, Coupling, FilterKind, FilterSettings
from scopestudio.device.base import Calibration

SCALE = ChannelScale(zero=130.0, volts_per_count=0.04)
RNG = np.random.default_rng(3)


def convert(raw, settings=None, **options):
    options.setdefault("dt", 1e-6)
    return raw_to_trace(np.asarray(raw), "CH1", settings or ChannelSettings(), SCALE, **options)


# -- scaling ---------------------------------------------------------------------------


def test_scale_comes_from_the_calibration():
    cal = Calibration()
    cal.offset["CH2"][5] = -3.5
    cal.gain["CH2"][5] = 1.02
    cal.offset_hs = {"CH2": {5: 2.0}}
    scale = ChannelScale.of(cal, "CH2", 5, 1e6)
    assert scale.zero == 124.5
    assert scale.volts_per_count == pytest.approx(1.02 / 126.25)
    assert ChannelScale.of(cal, "CH2", 5, 30e6).zero == 130.0


def test_every_step_from_code_to_channel_units():
    s = ChannelSettings(
        probe=10.0,
        unit="A",
        unit_per_volt=2.0,
        unit_offset=0.5,
        user_offset_v=0.01,
        invert=True,
        label="shunt",
    )
    trace = convert(np.array([130, 155, 105], np.uint8), s, t0=-1e-6)
    volts = np.array([0.0, 1.0, -1.0]) + 0.01  # the correction is added
    np.testing.assert_allclose(trace.y, -volts * 10 * 2 + 0.5, atol=1e-5)
    assert trace.y.dtype == np.float32
    assert (trace.unit, trace.label, trace.t0, trace.dt) == ("A", "shunt", -1e-6, 1e-6)
    assert trace.lsb == pytest.approx(0.04 * 20)


def test_input_is_not_modified():
    raw = np.array([1, 2, 3], np.uint8)
    convert(raw)
    np.testing.assert_array_equal(raw, [1, 2, 3])
    volts = np.array([1.0, 2.0], np.float32)
    apply_channel(volts, 1e-6, ChannelSettings(probe=10, coupling=Coupling.AC))
    np.testing.assert_array_equal(volts, [1, 2])


def test_empty_record():
    trace = convert(np.empty(0, np.uint8), ChannelSettings(coupling=Coupling.AC))
    assert len(trace.y) == 0 and not trace.clipped_low


def test_ground_is_a_flat_line():
    trace = convert(np.array([0, 255, 7], np.uint8), ChannelSettings(coupling=Coupling.GND, unit_offset=3))
    np.testing.assert_array_equal(trace.y, np.zeros(3))
    assert not trace.clipped_low and not trace.clipped_high


def test_clip_flags_follow_the_displayed_polarity():
    low, high, inside = (np.array(v, np.uint8) for v in ([0, 100], [100, 255], [1, 254]))
    assert (convert(low).clipped_low, convert(low).clipped_high) == (True, False)
    assert (convert(high).clipped_low, convert(high).clipped_high) == (False, True)
    assert (convert(inside).clipped_low, convert(inside).clipped_high) == (False, False)
    flipped = convert(low, ChannelSettings(invert=True))
    assert (flipped.clipped_low, flipped.clipped_high) == (False, True)


def test_clipping_in_the_padding_does_not_count():
    trace = convert(np.array([0, 100, 100, 255], np.uint8), pad=(1, 1))
    assert len(trace.y) == 2 and trace.t0 == pytest.approx(1e-6)
    assert not trace.clipped_low and not trace.clipped_high


def test_deskew_moves_the_trace():
    assert convert(np.zeros(3, np.uint8), ChannelSettings(deskew_s=3e-9), t0=1e-6).t0 == pytest.approx(
        1.003e-6
    )


# -- AC coupling -----------------------------------------------------------------------


def test_software_ac_removes_the_mean_or_the_given_dc():
    raw = np.array([140, 150] * 10, np.uint8)
    ac = ChannelSettings(coupling=Coupling.AC, probe=10, user_offset_v=5.0)
    np.testing.assert_allclose(convert(raw, ac).y, [-2.0, 2.0] * 10, atol=1e-5)
    np.testing.assert_allclose(convert(raw, ac, dc=0.4).y, [0.0, 4.0] * 10, atol=1e-5)
    # The hardware does it itself; then the zero correction is needed.
    np.testing.assert_allclose(convert(raw, ac, hardware_ac=True).y, [54, 58] * 10, atol=1e-4)


def test_high_pass_has_its_corner_where_it_should():
    dt = 1e-3
    t = np.arange(20_000) * dt
    for frequency, gain in ((AC_CORNER_HZ, 1 / math.sqrt(2)), (160.0, 1.0)):
        y = high_pass(np.sin(2 * np.pi * frequency * t) + 5, dt, AC_CORNER_HZ)[10_000:]
        assert np.sqrt(2 * np.mean(y**2)) == pytest.approx(gain, rel=0.01)
    assert np.abs(high_pass(np.full(1000, 7.0), dt, 1.6)).max() < 1e-6


def test_roll_mode_ac_does_not_change_old_samples():
    raw = RNG.integers(100, 160, 5000).astype(np.uint8)
    ac = ChannelSettings(coupling=Coupling.AC)
    short, long = convert(raw[:4000], ac, roll=True, dt=1e-3), convert(raw, ac, roll=True, dt=1e-3)
    np.testing.assert_allclose(long.y[:4000], short.y, atol=1e-6)


def test_dc_tracker():
    tracker = DcTracker(seconds=0.5)
    assert tracker.value is None
    tracker.update(2.0, 0.1)
    tracker.update(4.0, 0.1)
    assert tracker.value == pytest.approx(3.0)  # plain mean at first
    for _ in range(100):
        tracker.update(10.0, 0.1)
    assert tracker.value == pytest.approx(10.0, abs=1e-3)  # then it follows
    tracker.update(math.nan, 0.1)
    tracker.update(5.0, 0.0)
    assert tracker.value == pytest.approx(10.0, abs=1e-3)
    other = DcTracker(0.5)
    other.adopt(tracker)
    assert other.value == tracker.value


# -- reduction -------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 5, 11, 12, 13, 100])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_block_reduction_matches_a_plain_loop(n, dtype):
    x = RNG.integers(0, 256, 1234).astype(dtype)
    blocks = [x[i : i + n].astype(float) for i in range(0, len(x) - n + 1, n)]
    np.testing.assert_allclose(block_mean(x, n), [b.mean() for b in blocks], rtol=1e-6)
    low, high = block_minmax(x, n)
    np.testing.assert_array_equal(low, [b.min() for b in blocks])
    np.testing.assert_array_equal(high, [b.max() for b in blocks])


def test_high_resolution_trace():
    raw = np.array([130, 131, 132, 133, 140, 140, 140, 140, 99], np.uint8)  # the last one is left over
    trace = convert(raw, reduce=4, t0=-4e-6, bits_gained=1.0)
    np.testing.assert_allclose(trace.y, [1.5 * 0.04, 10 * 0.04], atol=1e-6)
    assert trace.dt == pytest.approx(4e-6)
    assert trace.t0 == pytest.approx(-4e-6 + 1.5e-6)  # centre of the first four samples
    assert trace.y_min is None and trace.enob_gain == 1.0


def test_averaging_noise_gains_half_a_bit_per_octave():
    raw = np.clip(np.rint(130 + 3 * RNG.standard_normal(1 << 18)), 0, 255).astype(np.uint8)
    plain, fine = convert(raw).y.std(), convert(raw, reduce=64).y.std()
    assert math.log2(plain / fine) == pytest.approx(0.5 * math.log2(64), abs=0.1)


def test_peak_detect_keeps_single_sample_glitches():
    raw = np.full(1000, 130, np.uint8)
    raw[517], raw[733] = 230, 30
    trace = convert(raw, ChannelSettings(probe=10), reduce=100, peak=True)
    assert trace.y_max[5] == pytest.approx(100 * 0.4)
    assert trace.y_min[7] == pytest.approx(-100 * 0.4)
    assert trace.y[5] == pytest.approx(0.4, abs=1e-5)
    assert np.all(trace.y_min <= trace.y) and np.all(trace.y <= trace.y_max)
    flipped = convert(raw, ChannelSettings(probe=10, invert=True), reduce=100, peak=True)
    np.testing.assert_allclose(flipped.y_min, -trace.y_max, atol=1e-5)
    np.testing.assert_allclose(flipped.y_max, -trace.y_min, atol=1e-5)


def test_peak_detect_with_ac_coupling_and_ground():
    raw = np.tile(np.array([140, 160], np.uint8), 100)
    trace = convert(raw, ChannelSettings(coupling=Coupling.AC), reduce=10, peak=True)
    np.testing.assert_allclose(trace.y_min, -0.4, atol=1e-5)
    np.testing.assert_allclose(trace.y_max, 0.4, atol=1e-5)
    trace = convert(raw, ChannelSettings(coupling=Coupling.GND), reduce=10, peak=True)
    assert not trace.y_min.any() and not trace.y_max.any()


@pytest.mark.parametrize("factor", [1, 7, 100, 4096])
@pytest.mark.parametrize("channels", [1, 2])
def test_stream_decimator_matches_blocks_for_any_chunking(factor, channels):
    raw = RNG.integers(0, 256, (20_000, channels)).astype(np.uint8)
    decimator, parts, i = StreamDecimator(channels, factor), [], 0
    while i < len(raw):
        n = int(RNG.integers(0, 3000))
        parts.append(decimator.push(raw[i : i + n]))
        i += n
    out = np.concatenate(parts)
    m = len(raw) // factor
    assert out.shape == (m, 3 * channels) and decimator.pending == len(raw) - m * factor
    blocks = raw[: m * factor].reshape(m, factor, channels).astype(float)
    for c in range(channels):
        np.testing.assert_allclose(out[:, 3 * c] / 256, blocks[:, :, c].mean(axis=1), atol=0.51 / 256)
        np.testing.assert_array_equal(out[:, 3 * c + 1] / 256, blocks[:, :, c].min(axis=1))
        np.testing.assert_array_equal(out[:, 3 * c + 2] / 256, blocks[:, :, c].max(axis=1))


def test_stream_decimator_reset_drops_the_started_block():
    decimator = StreamDecimator(1, 4)
    decimator.push(np.array([[255], [255], [255]], np.uint8))
    decimator.reset()
    out = decimator.push(np.array([[1], [2], [3], [4]], np.uint8))
    np.testing.assert_array_equal(out / 256, [[2.5, 1, 4]])
    with pytest.raises(ValueError):
        StreamDecimator(1, 0)


def test_reduced_data_give_the_same_volts_as_raw_data():
    raw = RNG.integers(0, 256, 1000).astype(np.uint8)
    out = StreamDecimator(1, 10).push(raw[:, None])
    trace = convert(out[:, 0].copy(), low=out[:, 1].copy(), high=out[:, 2].copy(), dt=1e-5)
    direct = convert(raw, reduce=10, peak=True)
    np.testing.assert_allclose(trace.y, direct.y, atol=0.04 / 256)
    np.testing.assert_allclose(trace.y_min, direct.y_min, atol=1e-5)
    np.testing.assert_allclose(trace.y_max, direct.y_max, atol=1e-5)
    assert trace.clipped_low == (raw.min() == 0) and trace.clipped_high == (raw.max() == 255)
    again = convert(out[:, 0].copy(), low=out[:, 1].copy(), high=out[:, 2].copy(), dt=1e-5, reduce=5)
    np.testing.assert_allclose(again.y, direct.y.reshape(-1, 5).mean(axis=1), atol=0.04 / 128)


# -- filters ---------------------------------------------------------------------------


def test_channel_filter_removes_the_high_tone():
    t = np.arange(8000) * 1e-6
    raw = np.rint(130 + 40 * np.sin(2 * np.pi * 1e3 * t) + 40 * np.sin(2 * np.pi * 2e5 * t)).astype(np.uint8)
    s = ChannelSettings(filter=FilterSettings(FilterKind.LOWPASS, high_hz=2e4))
    trace = convert(raw, s, pad=(1000, 1000))
    assert len(trace.y) == 6000
    np.testing.assert_allclose(trace.y, 1.6 * np.sin(2 * np.pi * 1e3 * trace.t), atol=0.05)
    peak = convert(raw, s, reduce=10, peak=True, pad=(1000, 1000))
    assert len(peak.y) == 600
    assert peak.y_max.max() == pytest.approx(1.6, abs=0.06)  # the envelope is that of the filtered signal
    assert np.all(peak.y_max - peak.y_min < 0.2)


# -- sub-sample timing -----------------------------------------------------------------


@pytest.mark.parametrize("cycles_per_sample", [0.01, 0.1, 0.3, 0.42])
def test_refined_crossing_beats_a_straight_line(cycles_per_sample):
    worst_line = worst = 0.0
    for phase in np.linspace(0, 1, 23, endpoint=False):
        true = 20 + phase
        y = np.sin(2 * np.pi * cycles_per_sample * (np.arange(42) - true)) + 0.2
        line = 20 + (0.2 - y[20]) / (y[21] - y[20]) if y[20] < 0.2 <= y[21] else None
        if line is None:
            continue
        worst_line = max(worst_line, abs(line - true))
        worst = max(worst, abs(refine_crossing(y.astype(np.float32), line, 0.2) - true))
    assert worst < max(0.004, 0.1 * worst_line)


def test_refine_crossing_gives_up_gracefully():
    y = np.array([0.0, 0.0, 1.0, 1.0])
    assert refine_crossing(y, 2.5, 0.5) == 2.5  # no crossing there
    assert refine_crossing(y, -3.0, 0.5) == -3.0
    assert refine_crossing(y, 3.2, 0.5) == 3.2
    assert refine_crossing(np.array([0.0, np.nan, 0.0, 1.0]), 2.5, 0.5) == 2.5
    assert 1.0 < refine_crossing(y, 1.5, 0.5) < 2.0


@pytest.mark.parametrize("fraction", [0.0, 0.25, 0.5, 0.99])
def test_shift_samples(fraction):
    x = np.arange(200)
    for f in (0.0, 0.05, 0.3):
        y = np.cos(2 * np.pi * f * x + 0.4)
        shifted = shift_samples(y, fraction)
        inner = x[SHIFT_TAPS:-SHIFT_TAPS] + fraction
        np.testing.assert_allclose(shifted, np.cos(2 * np.pi * f * inner + 0.4), atol=0.004)
    assert len(shift_samples(np.zeros(5), 0.3)) == 0


# -- accumulators ----------------------------------------------------------------------


def test_averager_is_linear_first_and_exponential_later():
    a = Averager(4)
    for v in (1.0, 2.0, 3.0, 6.0):
        a.add(np.full(3, v))
    np.testing.assert_allclose(a.result, 3.0)
    assert a.bits_gained == 1.0
    a.add(np.full(3, 7.0))
    np.testing.assert_allclose(a.result, 3.0 + 4.0 / 4)
    assert a.count == 5 and a.bits_gained == 1.0
    a.add(np.zeros(5))  # another record length starts again
    assert a.count == 1 and len(a.result) == 5


def test_averager_result_is_a_copy():
    a = Averager(2)
    a.add(np.ones(3))
    first = a.result
    a.add(np.zeros(3))
    np.testing.assert_array_equal(first, 1.0)


def test_envelope_of_all_records():
    e = EnvelopeAccumulator()
    assert len(e.result[0]) == 0
    for v in (3.0, -1.0, 2.0):
        e.add(np.array([v, 0.0]))
    e.add(np.array([0.0, -5.0]), np.array([1.0, 5.0]))
    low, high = e.result
    np.testing.assert_array_equal(low, [-1, -5])
    np.testing.assert_array_equal(high, [3, 5])


@pytest.mark.parametrize("target", [1, 2, 5, 16])
def test_limited_envelope_forgets(target):
    e = EnvelopeAccumulator(target)
    values = RNG.integers(-100, 100, 200).astype(float)
    for i, v in enumerate(values):
        e.add(np.array([v]))
        low, high = (float(x[0]) for x in e.result)
        window = values[max(0, i + 1 - target) : i + 1]
        newest = values[max(0, i + 1 - max(1, target // 2)) : i + 1]
        assert low >= window.min() and high <= window.max()  # nothing older than ``target``
        if target > 1:
            assert low <= newest[-1] <= high


def test_ets_rebuilds_a_signal_near_the_nyquist_limit():
    factor, n, cycles = 20, 64, 0.43
    ets = EtsAccumulator(factor, target=16)
    for _ in range(400):
        fraction = RNG.random()
        ets.add(np.sin(2 * np.pi * cycles * (np.arange(n) - fraction)), fraction)
    assert ets.coverage == 1.0
    t = np.arange(n * factor) / factor
    core = slice(factor, -factor)
    np.testing.assert_allclose(ets.result[core], np.sin(2 * np.pi * cycles * t)[core], atol=0.06)
    assert ets.bits_gained > 1


def test_ets_interpolates_empty_bins():
    ets = EtsAccumulator(10)
    assert len(ets.result) == 0 and ets.coverage == 0
    ets.add(np.arange(20.0), 0.0)
    np.testing.assert_allclose(ets.result[:190], np.arange(190) / 10, atol=1e-5)
    assert 0.05 < ets.coverage < 0.2
    ets.add(np.arange(5.0), 0.5)  # another record length starts again
    assert ets.count == 1 and len(ets.result) == 50
