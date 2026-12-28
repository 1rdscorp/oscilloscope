# SPDX-License-Identifier: GPL-3.0-or-later
"""Cases in which the live acquisition once lost, invented or misplaced something."""

import itertools
import math
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from scopestudio.acquisition import engine as engine_module
from scopestudio.acquisition.autoset import run_autoset
from scopestudio.acquisition.engine import AcquisitionEngine, TriggerSearch, _Store
from scopestudio.acquisition.history import FrameHistory
from scopestudio.acquisition.messages import LONGEST, message_seconds
from scopestudio.acquisition.planner import (
    DEFAULT_CAPABILITIES,
    HISTORY_BYTES,
    RAW_REDUCE_LIMIT,
    SERIAL_SAMPLES,
    plan,
)
from scopestudio.acquisition.processing import StreamDecimator
from scopestudio.acquisition.ring import RingBuffer
from scopestudio.core.types import (
    AcqMode,
    Frame,
    RunState,
    ScopeSettings,
    SerialTriggerSettings,
    Slope,
    TimeCondition,
    Trace,
    TriggerCoupling,
    TriggerMode,
    TriggerSettings,
    TriggerType,
)
from scopestudio.decoders import REGISTRY
from scopestudio.device.base import COUNTS_PER_VOLT, Calibration
from scopestudio.device.demo import DemoDevice
from scopestudio.device.siggen import SIGNALS
from scopestudio.trigger.engine import TriggerInput, find_triggers
from scopestudio.trigger.video import PAL, separate_sync
from test_acquisition_engine import Bench, quiet, sine, square, value_at
from test_trigger_video_serial import Composite
from timing import budget

CAPS = DEFAULT_CAPABILITIES


@pytest.fixture
def bench():
    made: list[Bench] = []

    def make(*args, **options) -> Bench:
        made.append(Bench(*args, **options))
        return made[-1]

    yield make
    for b in made:
        b.engine.close()


def make(seconds_per_div: float = 1e-3, channels: int = 1, **groups) -> ScopeSettings:
    """Settings with ``trigger={"level": ...}`` style overrides; the trigger mode is normal."""
    s = ScopeSettings()
    s.ch2.enabled = channels == 2
    s.timebase.seconds_per_div = seconds_per_div
    s.trigger.mode = TriggerMode.NORMAL
    for group, values in groups.items():
        for key, value in values.items():
            assert hasattr(getattr(s, group), key)
            setattr(getattr(s, group), key, value)
    return s


def codes(volts: np.ndarray, settings: ScopeSettings, noise: float = 0.7, seed: int = 0) -> np.ndarray:
    """ADC codes of CH1 with ``noise`` steps rms, one column per channel that is sampled."""
    p = plan(settings, CAPS)
    steps = np.random.default_rng(seed).normal(0, noise, len(volts)) if noise else 0.0
    raw = np.rint(volts * COUNTS_PER_VOLT[p.range_ch1] + 128 + steps)
    column = np.clip(raw, 0, 255).astype(np.uint8)[:, None]
    return np.repeat(column, len(p.channels), axis=1)


def in_pieces(
    raw: np.ndarray, settings: ScopeSettings, piece: float = 0.01, seed: int | None = None
) -> tuple[np.ndarray, TriggerSearch]:
    """Hits of a live search that gets ``piece`` seconds at a time (random pieces with ``seed``)."""
    p = plan(settings, CAPS)
    ring, search = (
        RingBuffer(raw.shape[1], len(raw), dtype=raw.dtype),
        TriggerSearch(p, settings, Calibration()),
    )
    size = max(1, round(piece * p.storage_rate))
    rng, found, i = np.random.default_rng(seed), [], 0
    while i < len(raw):
        n = size if seed is None else int(rng.integers(1, 2 * size))
        ring.append(raw[i : i + n])
        i += n
        before = None
        while before != (search.position, search.reached):
            before = search.position, search.reached
            found.append(search.advance(ring, ring.end))
    return np.concatenate(found), search


def at_once(raw: np.ndarray, settings: ScopeSettings) -> np.ndarray:
    """Hits if the whole recording is searched in one go."""
    p = plan(settings, CAPS)
    volts = ((raw[:, 0] - 128.0) / COUNTS_PER_VOLT[p.range_ch1]).astype(np.float32)
    signals = dict.fromkeys(p.channels, volts)
    per_div = dict.fromkeys(p.channels, settings.ch1.volts_per_div)
    return find_triggers(TriggerInput(signals, 1 / p.sample_rate, per_div), settings.trigger)


# -- video -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def video():
    """Four fields at the automatic rate, on the 0.2 V/div range."""
    signal = Composite("PAL", 24e6, first_line=600, lines=1250)
    noise = np.random.default_rng(1).normal(0, 0.7, len(signal.y))
    signal.raw = np.rint(signal.y * COUNTS_PER_VOLT[5] + 128 + noise).astype(np.uint8)[:, None]
    return signal


def video_settings(line: int, seconds_per_div: float = 2e-5) -> ScopeSettings:
    trigger = {"type": TriggerType.VIDEO, "video_line": line}
    return make(seconds_per_div, ch1={"volts_per_div": 0.2}, trigger=trigger)


@pytest.mark.parametrize("line", [0, -1, -2, 1, 100, 400, 625])
def test_live_video_trigger_at_the_automatic_rate(video, line):
    settings = video_settings(line)
    assert plan(settings, CAPS).sample_rate == video.rate
    hits, search = in_pieces(video.raw, settings)
    expected = {0: video.all_lines(), -1: video.positions(video.frame_h == 0)}.get(line, None)
    if line == -2:
        expected = video.positions(video.frame_h == 625)
    elif line > 0:
        expected = video.line(line)
    assert search.position > len(video.raw) - 0.045 * video.rate
    np.testing.assert_allclose(hits, expected[expected < search.position], atol=0.6)  # 25 ns
    assert len(hits) >= 1


@pytest.mark.parametrize("line", [0, -1, 100])
def test_live_video_trigger_keeps_up_with_the_signal(video, line):
    begun = time.thread_time()
    in_pieces(video.raw, video_settings(line))
    # About 0.4 s per second of signal; it once took 1.9 s for fields and 8 s for a line number.
    assert time.thread_time() - begun < 1.3 * len(video.raw) / video.rate


@pytest.mark.parametrize("line", [1, 625])
def test_choosing_a_video_line_for_a_stopped_record_ends(bench, line):
    b = bench(sine(1000))
    b.run()
    b.device.seconds(0.2)
    b.until(lambda: b.frames)
    b.engine.stop()
    b.apply(trigger={"type": TriggerType.VIDEO, "video_line": line})
    frames = []
    worker = threading.Thread(target=lambda: frames.append(b.engine.reprocess()), daemon=True)
    worker.start()
    worker.join(20)
    assert not worker.is_alive()
    assert not frames[0].triggered


@pytest.mark.parametrize("coupling", [TriggerCoupling.DC, TriggerCoupling.HF_REJECT])
@pytest.mark.parametrize("kind", list(TriggerType))
def test_every_search_can_take_a_step(kind, coupling):
    """One piece of data must hold at least the part that is searched and the one held back."""
    for rate, screen, seconds in itertools.product((0, 24e6, 1e5), (1e-7, 1e-4, 1e-2, 1.0), (1e-6, 0.1, 2.0)):
        s = make(screen, timebase={"sample_rate": rate, "roll": "off"})
        s.trigger.type, s.trigger.coupling = kind, coupling
        s.trigger.time_min, s.trigger.video_line = seconds, 7
        search = TriggerSearch(plan(s, CAPS), s, Calibration())
        assert search.piece >= search.hop + search.tail


def test_noise_is_no_video():
    for seed in range(12):
        noise = np.random.default_rng(seed).normal(size=400_000).astype(np.float32)
        assert separate_sync(noise, 1 / 4e6, PAL) is None


# -- hysteresis ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "coupling", [TriggerCoupling.DC, TriggerCoupling.NOISE_REJECT, TriggerCoupling.HF_REJECT]
)
@pytest.mark.parametrize("hysteresis", [0.3, 2.0])
def test_a_quiet_input_never_triggers(hysteresis, coupling):
    """The level is exactly that of the input, as with factory settings and nothing connected."""
    s = make(1e-3, trigger={"level": 0.0, "hysteresis_div": hysteresis, "coupling": coupling})
    raw = codes(np.zeros(3_000_000), s, noise=0.55)
    hits, search = in_pieces(raw, s)
    assert len(hits) == 0 and search.reached > 2_500_000


def test_single_waits_for_the_event(bench):
    noise = np.random.default_rng(3).normal(0, 0.7 / COUNTS_PER_VOLT[1], 1 << 20)
    b = bench(lambda t: np.resize(noise, len(t)) + 3.3 * (np.abs(t - 0.45) < 1e-3))
    b.apply(trigger={"level": 0.1, "mode": TriggerMode.AUTO}, timebase={"seconds_per_div": 1e-3})
    b.single()
    b.device.seconds(0.4)
    b.settle()
    assert b.engine.state is not RunState.STOPPED
    b.device.seconds(0.1)
    b.until(lambda: b.engine.state is RunState.STOPPED and b.frames)
    assert b.last.triggered and b.last.stream_time == pytest.approx(0.449, abs=1e-5)


def test_hysteresis_ignores_the_ripple_it_was_set_for():
    """1.2 div of ripple around the level, 1.5 div of hysteresis, and a step now and then."""

    def signal(t):
        return (
            0.6 * np.sin(2 * np.pi * 5e3 * t)
            + np.where(t % 0.5 > 0.45, 3.0, 0.0)
            - np.where(t % 0.5 < 0.05, 3.0, 0.0)
        )

    s = make(1e-3, timebase={"sample_rate": 1e6}, trigger={"level": 0.0, "hysteresis_div": 1.5})
    raw = codes(signal(np.arange(1_600_000) / 1e6), s)
    hits, _ = in_pieces(raw, s)
    # Every step up is an edge, although the signal has rested inside the band for long before.
    np.testing.assert_allclose(hits / 1e6, [0.45, 0.95, 1.45], atol=2.5e-4)


@pytest.mark.parametrize("seconds_per_div", [1e-3, 0.1])
@pytest.mark.parametrize("coupling", [TriggerCoupling.DC, TriggerCoupling.LF_REJECT])
def test_slow_sine_triggers_once_per_period(seconds_per_div, coupling):
    s = make(seconds_per_div, timebase={"sample_rate": 1e6}, trigger={"coupling": coupling})
    raw = codes(1.5 * np.sin(2 * np.pi * (np.arange(3_000_000) / 1e6 + 0.7)), s)
    hits, _ = in_pieces(raw, s, seed=2)
    expected = [0.3, 1.3, 2.3] if coupling is TriggerCoupling.DC else []  # only noise is left
    np.testing.assert_allclose(hits / 1e6, expected, atol=0.01)


def test_a_complete_record_of_noise_has_no_edges_if_the_adc_step_is_known():
    noise = np.rint(np.random.default_rng(0).normal(0, 0.7, 300_000)) * 0.04
    data = TriggerInput({"CH1": noise}, 1e-6, {"CH1": 1.0}, lsb={"CH1": 0.04})
    assert len(find_triggers(data, TriggerSettings())) == 0
    # A signal a little larger than that still triggers with any hysteresis.
    data.signals["CH1"] = noise + 0.3 * np.sin(np.arange(300_000) / 1000)
    assert len(find_triggers(data, TriggerSettings(hysteresis_div=5.0))) == 47


# -- edges that take their time --------------------------------------------------------


@pytest.mark.parametrize(
    "coupling", [TriggerCoupling.DC, TriggerCoupling.NOISE_REJECT, TriggerCoupling.HF_REJECT]
)
@pytest.mark.parametrize("rise", [0.02, 0.05, 2.5])
def test_no_slow_edge_is_lost_between_two_searches(coupling, rise):
    """A supply that is switched on: one event, whose edge spans many pieces of data."""
    s = make(1e-5, timebase={"sample_rate": 1e6}, trigger={"level": 1.65, "coupling": coupling})
    rng, n = np.random.default_rng(0), round((0.1 + 1.2 * rise) * 1e6)
    for seed in range(25 if rise < 1 else 3):
        begin = 0.06 + 0.02 * rng.random()
        volts = 3.3 * np.clip((np.arange(n) / 1e6 - begin) / rise, 0, 1)
        hits, _ = in_pieces(codes(volts, s, seed=seed), s)
        assert len(hits) == 1
        assert hits[0] / 1e6 - begin == pytest.approx(rise / 2, abs=0.08 * rise)


@pytest.mark.parametrize("coupling", [TriggerCoupling.HF_REJECT, TriggerCoupling.LF_REJECT])
def test_filtered_search_in_pieces_equals_the_whole(coupling):
    s = make(0.05, timebase={"sample_rate": 5e5}, trigger={"level": 0.3, "coupling": coupling})
    t = np.arange(2_000_000) / 5e5
    signal = 1.5 * np.sin(2 * np.pi * 3 * t) + 1.0 * np.sin(2 * np.pi * 9e4 * t) * (t % 0.1 < 0.01)
    raw = codes(signal, s)
    expected = at_once(raw, s)
    for seed in range(2):
        hits, search = in_pieces(raw, s, seed=seed)
        np.testing.assert_allclose(hits, expected[expected < search.position], atol=0.05)
        assert len(hits) > 5


@pytest.mark.parametrize("coupling", [TriggerCoupling.DC, TriggerCoupling.HF_REJECT])
def test_events_do_not_wait_for_a_signal_that_rests_at_the_other_level(coupling):
    """The signal falls into the window and stays exactly at its lower limit."""
    s = make(1e-4, timebase={"sample_rate": 1e6}, trigger={"type": TriggerType.WINDOW, "coupling": coupling})
    s.trigger.level, s.trigger.level2 = 2.0, 0.0
    volts = np.full(1_500_000, 3.0)
    volts[300_000:1_400_000] = 0.0
    raw = codes(volts, s, noise=0.5)
    hits, _ = in_pieces(raw[:340_000], s)
    np.testing.assert_allclose(hits, [300_000], atol=2)
    for seed in range(2):  # and nothing else until it leaves the window again
        hits, _ = in_pieces(raw, s, seed=seed)
        assert len(hits) == 1
    s.trigger.window_enter = False
    hits, _ = in_pieces(raw, s)
    np.testing.assert_allclose(hits, [1_400_000], atol=2)


@pytest.mark.parametrize("kind", [TriggerType.PATTERN, TriggerType.TIMEOUT])
def test_pattern_with_a_channel_that_rests_at_its_level(kind):
    """CH2 was high once and has been at its logic level ever since, so it still counts as high."""
    s = make(1e-4, 2, timebase={"sample_rate": 1e6}, trigger={"type": kind, "level": 1.5, "time_min": 3e-4})
    s.trigger.pattern_ch1, s.trigger.pattern_ch2, s.trigger.level_ch1 = "H", "H", 1.5
    t = np.arange(800_000) / 1e6
    one = codes(np.where((t * 1000) % 1 < 0.5, 3.0, 0.0), s)[:, 0]
    two = codes(np.where(t < 0.05, 3.0, 0.0), s, noise=0.5, seed=1)[:, 0]
    begun = time.thread_time()
    hits, search = in_pieces(np.stack([one, two], axis=1), s)
    assert time.thread_time() - begun < budget(1.0)
    expected = np.arange(1000 if kind is TriggerType.PATTERN else 300, 800_000, 1000)
    hits = hits[hits > 400] if kind is TriggerType.PATTERN else hits[hits > 900]
    expected = expected[(expected > 900) & (expected <= hits[-1] + 1)]
    np.testing.assert_allclose(hits, expected, atol=1.5)
    assert len(hits) > 700 and search.reached > 780_000


def test_state_from_before_the_record():
    """A signal inside the hysteresis band from the first sample on, and what it was before."""
    y = np.concatenate([np.linspace(-0.1, 0.1, 200), np.full(50, 1.0), np.full(50, -1.0)])

    def hits(**before):
        data = TriggerInput({"CH1": y}, 1e-6, {"CH1": 1.0}, before=before)
        return find_triggers(data, TriggerSettings(slope=Slope.EITHER)).tolist()

    assert hits() == [pytest.approx(249.5)]
    assert hits(CH1=-1.0) == [pytest.approx(99.5), pytest.approx(249.5)]
    assert hits(CH1=1.0) == [pytest.approx(249.5)]
    y = y[120:]  # the level was crossed before the first sample: the edge is not in the record
    data = TriggerInput({"CH1": y}, 1e-6, {"CH1": 1.0}, before={"CH1": -1.0})
    assert find_triggers(data, TriggerSettings(), start=1).size == 0


# -- reduced data ----------------------------------------------------------------------


def reduced(volts: np.ndarray, settings: ScopeSettings, noise: float = 0.7) -> np.ndarray:
    """What is stored of ``volts`` at a timebase where samples are reduced before that."""
    p = plan(settings, CAPS)
    assert p.stream_decimation > 1
    raw = codes(volts, settings, noise)
    return StreamDecimator(raw.shape[1], p.stream_decimation).push(raw)


def slow_settings(mode: AcqMode = AcqMode.PEAK, **trigger) -> ScopeSettings:
    """10 s on the screen in blocks of 1000 samples."""
    timebase = {"sample_rate": 1e6, "roll": "off"}
    return make(1.0, timebase=timebase, acquisition={"mode": mode}, trigger={"level": 1.5, **trigger})


BLOCK = 1000


def raw_index(hits: np.ndarray) -> np.ndarray:
    """Raw samples that belong to positions in reduced data, whose blocks count from their centre."""
    return (hits + 0.5) * BLOCK


@pytest.mark.parametrize("mode", [AcqMode.PEAK, AcqMode.HIRES])
@pytest.mark.parametrize(
    ("rest", "peak", "slope"), [(0.0, 3.3, Slope.RISING), (3.3, 0.0, Slope.FALLING), (3.0, 0.0, Slope.RISING)]
)
def test_trigger_sees_the_glitches_that_the_trace_shows(rest, peak, slope, mode):
    s = slow_settings(mode, slope=slope)
    volts, begins = np.full(3_000_000, rest), np.arange(100_300, 3_000_000, 200_100)
    for begin in begins:
        volts[begin : begin + 20] = peak
    data = reduced(volts, s)
    hits, search = in_pieces(data, s, piece=0.05)
    expected = begins[begins / BLOCK < search.position]
    assert len(hits) == len(expected) > 10
    assert np.abs(raw_index(hits) - expected).max() < BLOCK


@pytest.mark.parametrize("slope", list(Slope))
def test_steps_in_reduced_data_are_single_edges(slope):
    """Wherever in a block a step lies, it must not look like a pulse."""
    s = slow_settings(slope=slope)
    edges = np.arange(1, 60) * 50_000 + np.random.default_rng(1).integers(0, 1000, 59)
    volts = np.where(np.searchsorted(edges, np.arange(3_000_000), side="right") % 2, 3.3, 0.0)
    data = reduced(volts, s)
    expected = {Slope.RISING: edges[::2], Slope.FALLING: edges[1::2], Slope.EITHER: edges}[slope]
    for seed in range(3):
        hits, search = in_pieces(data, s, piece=0.05, seed=seed)
        wanted = expected[expected / BLOCK < search.position]
        assert len(hits) == len(wanted)
        assert np.abs(raw_index(hits) - wanted).max() < BLOCK


@pytest.mark.parametrize("invert", [False, True])
def test_window_and_runt_triggers_on_reduced_data(invert):
    sign = -1 if invert else 1
    volts = np.zeros(3_000_000)
    for i, begin in enumerate(range(100_300, 2_900_000, 100_100)):
        volts[begin : begin + 20] = 1.5 if i % 4 == 0 else 3.3  # every fourth one is a runt
    levels = {"level": sign * 2.5, "level2": sign * 0.7, "time_min": 0.0}
    s = slow_settings(type=TriggerType.RUNT, slope=Slope.FALLING if invert else Slope.RISING, **levels)
    s.ch1.invert = invert
    hits, _ = in_pieces(reduced(volts, s), s, piece=0.05)
    np.testing.assert_allclose(raw_index(hits), np.arange(100_300, 2_900_000, 400_400), atol=1500)
    s = slow_settings(type=TriggerType.WINDOW, window_enter=False, **{**levels, "level2": -sign * 1.0})
    s.ch1.invert = invert
    hits, _ = in_pieces(reduced(volts, s), s, piece=0.05)
    assert len(hits) == 21


def test_quiet_reduced_data_do_not_trigger():
    s = slow_settings()
    s.trigger.level = 0.0
    hits, _ = in_pieces(reduced(np.zeros(5_000_000), s, noise=0.55), s, piece=0.05)
    assert len(hits) == 0


def test_peak_detect_frame_of_a_rare_glitch(bench):
    b = bench(lambda t: 3.3 * (np.abs(t - 7.0004) < 1e-5))
    b.apply(
        acquisition={"mode": AcqMode.PEAK},
        timebase={"seconds_per_div": 1.0, "sample_rate": 1e6},
        trigger={"level": 1.5},
    )
    b.run()
    b.device.seconds(13)
    b.until(lambda: b.frames)
    trace = b.last["CH1"]
    assert b.last.triggered and b.last.stream_time == pytest.approx(7.0004, abs=1e-3)
    assert trace.y_max.max() > 3.2 and abs(trace.t[np.argmax(trace.y_max)]) < 1.5e-3


def test_short_times_are_judged_on_every_sample():
    """Blocks of reduced data say that there was a pulse, but not how long it lasted."""
    s = make(0.1, acquisition={"mode": AcqMode.PEAK})
    assert (plan(s, CAPS).sample_rate, plan(s, CAPS).stream_decimation) == (24e6, 2400)
    for kind, condition in (
        (TriggerType.PULSE, TimeCondition.LESS),
        (TriggerType.INTERVAL, TimeCondition.INSIDE),
        (TriggerType.TIMEOUT, TimeCondition.GREATER),
    ):
        s.trigger.type, s.trigger.condition = kind, condition
        s.trigger.time_min, s.trigger.time_max = 2e-5, 1e-3
        p = plan(s, CAPS)
        assert (p.sample_rate, p.stream_decimation, p.frame_decimation) == (4e6, 1, 400)
        assert p.sample_rate * p.screen_seconds <= RAW_REDUCE_LIMIT and p.notes
        s.trigger.time_min = s.trigger.time_max = 5e-3  # 50 blocks
        assert plan(s, CAPS).sample_rate == 24e6 and not plan(s, CAPS).notes
    s.trigger.type, s.trigger.time_min, s.trigger.condition = TriggerType.RUNT, 0.0, TimeCondition.GREATER
    assert plan(s, CAPS).sample_rate == 24e6  # any duration
    s.trigger.type, s.trigger.source = TriggerType.EDGE, "MATH1"
    assert plan(s, CAPS).stream_decimation == 1
    s.timebase.seconds_per_div = 1000.0  # impossible: 20 kS/s are the least that the scope can do
    p = plan(s, CAPS)
    assert p.stream_decimation > 1 and p.notes


# -- segments --------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [AcqMode.SAMPLE, AcqMode.PEAK, AcqMode.HIRES])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("segments", [2, 100, 1000, 10_000])
def test_all_segments_fit_into_the_history(segments, channels, mode):
    for seconds_per_div in (2e-8, 1e-4, 1e-3, 1e-2, 0.5, 100.0):
        s = make(seconds_per_div, channels, acquisition={"mode": mode, "segments": segments})
        p = plan(s, CAPS)
        envelope = mode is AcqMode.PEAK or p.stream_decimation > 1
        assert p.segments == segments
        assert p.record_samples * (12 if envelope else 4) * channels * segments <= HISTORY_BYTES
        assert p.duration >= p.screen_seconds * (1 - 1e-6)
        s.acquisition.segments = 1
        plain = plan(s, CAPS)
        assert bool(p.notes) == (p.effective_rate < plain.effective_rate)


def test_segments_that_cannot_fit_are_not_promised():
    s = make(1e-3, 2, acquisition={"segments": 100}, timebase={"record_length": 4_000_000})
    p = plan(s, CAPS)
    assert p.segments == HISTORY_BYTES // (4_000_000 * 4 * 2) == 8
    assert any("8 segments" in note for note in p.notes)
    s.acquisition.segments = 5
    assert plan(s, CAPS).segments == 5 and not plan(s, CAPS).notes
    s.timebase.roll = "on"
    assert plan(s, CAPS).segments == 1


@pytest.mark.parametrize(("record_length", "expected"), [(0, 60), (10_000, 25)])
def test_segments_are_all_there_in_the_end(bench, record_length, expected):
    b = bench(sine(3000), history_bytes=1_000_000)
    b.apply(acquisition={"segments": 60}, timebase={"record_length": record_length})
    assert b.engine.plan.notes
    b.run()
    b.device.seconds(0.09)
    b.until(lambda: b.engine.state is RunState.STOPPED)
    assert [f.segment for f in b.engine.history] == list(range(expected))
    assert {f.segments for f in b.engine.history} == {expected}
    assert b.engine.history.nbytes <= 1_000_000 and not b.errors


def test_history_never_drops_segments_of_the_same_acquisition():
    def frame(segment: int, segments: int) -> Frame:
        trace = Trace("CH1", np.zeros(100, np.float32), 1e-6)
        return Frame(0, {"CH1": trace}, 1e6, segment=segment, segments=segments)

    history = FrameHistory(3, max_bytes=2000)
    for _ in range(4):
        history.add(frame(0, 1))
    for i in range(8):
        history.add(frame(i, 8))
    assert [f.segment for f in history] == list(range(8))
    history.add(frame(0, 8))  # the next acquisition
    assert [f.segment for f in history] == [6, 7, 0]


# -- roll mode -------------------------------------------------------------------------


@pytest.fixture
def clock(monkeypatch):
    """The time as the engine sees it."""

    class Clock:
        now = 1000.0

        perf_counter = staticmethod(lambda: Clock.now)
        time = staticmethod(lambda: Clock.now + 1.7e9)

    monkeypatch.setattr(engine_module, "time", Clock)
    return Clock


def roll_settings(seconds_per_div: float = 1.0, **groups) -> ScopeSettings:
    s = make(seconds_per_div, **groups)
    s.trigger.mode = TriggerMode.AUTO
    return s


def test_store_knows_how_much_is_missing(clock):
    store = _Store(plan(roll_settings(timebase={"sample_rate": 1e5}), CAPS))
    rate = store.plan.storage_rate
    assert rate == 1e5
    for samples, pause in ((1000, 0.0), (2000, 0.5), (3000, 0.25)):
        clock.now += pause + samples / rate
        store.append(np.zeros((samples, 1), np.uint8), pause > 0)
    assert store.gaps_between(0, 6000) == ((1000, 50_000), (3000, 25_000))
    assert store.time_of(5999) == pytest.approx(0.75 + 0.05999)
    # Counted back from the end: 3000 samples, 25 000 lost, 2000 samples, 50 000 lost, 1000 samples
    for span, first in (
        (10, 5990),
        (3000, 3000),
        (20_000, 3000),
        (28_500, 2500),
        (40_000, 1000),
        (90_000, 0),
    ):
        assert store.start_of(6000, span) == first
    store.pause()
    clock.now += 1.0
    store.append(np.zeros((10, 1), np.uint8), False)
    assert store.gaps_between(5000, 6010)[0][0] == 6000 and store.gaps == 2


def push(b: Bench, seconds: float) -> None:
    n = round(seconds * b.device.config.sample_rate)
    for i in range(0, n, 1 << 20):
        b.device.push(min(1 << 20, n - i))


def test_a_loss_does_not_wipe_the_roll_recording(bench):
    b = bench(sine(0.05))
    b.settings = roll_settings(10.0)
    b.apply()
    b.run()
    push(b, 60)
    b.device.push(1000, skip=500)
    push(b, 5)
    b.until(lambda: b.frames and b.last["CH1"].duration > 64)
    b.settle()
    trace, rate = b.last["CH1"], b.engine.plan.effective_rate
    assert b.last.overrun and b.last.roll
    assert trace.duration == pytest.approx(65, abs=0.1)
    gap = np.flatnonzero(np.isnan(trace.y))
    assert len(gap) and (len(trace.y) - gap[-1]) / rate == pytest.approx(5.01, abs=0.02)
    for lost in (trace.y_min, trace.y_max) if trace.y_min is not None else ():
        np.testing.assert_array_equal(np.flatnonzero(np.isnan(lost)), gap)
    # Both sides are the signal at their time.
    good = np.isfinite(trace.y)
    at = trace.t[good] + b.last.stream_time
    np.testing.assert_allclose(trace.y[good], 2 * np.sin(2 * np.pi * 0.05 * at), atol=0.06)
    b.engine.stop()
    frame = b.engine.reprocess()
    assert frame.overrun and frame["CH1"].duration == pytest.approx(trace.duration, abs=0.1)
    assert np.isnan(frame["CH1"].y).sum() == len(gap)
    b.apply(ch1={"volts_per_div": 0.5}, trigger={"position": 0.2})
    assert b.engine.reprocess()["CH1"].t[-1] == frame["CH1"].t[-1] == pytest.approx(50, abs=0.1)


def test_a_request_to_the_scope_does_not_wipe_the_roll_recording(bench):
    b = bench(sine(0.05))
    b.settings = roll_settings(10.0)
    b.apply()
    b.run()
    push(b, 60)
    b.settle()
    assert b.engine.call_device(lambda device: device.streaming) is False
    b.until(lambda: b.device.streaming)
    push(b, 5)
    b.until(lambda: b.last["CH1"].duration > 64.5)
    assert b.last.overrun and b.engine.statistics.gaps == 0
    assert b.engine.state is RunState.ROLL and not b.errors
    # Another range or rate cannot continue the recording.
    b.apply(ch1={"volts_per_div": 0.1})
    b.until(lambda: b.device.starts == 3)
    push(b, 5)
    b.until(lambda: b.last["CH1"].duration < 6)


@pytest.mark.parametrize("mode", [AcqMode.SAMPLE, AcqMode.PEAK, AcqMode.HIRES])
def test_time_axis_of_a_recording_with_many_losses(clock, mode):
    """Whatever the reduction, every group of samples is where its time says."""
    s = roll_settings(0.2, acquisition={"mode": mode}, timebase={"sample_rate": 1e6})
    s.trigger.mode = TriggerMode.AUTO
    p = plan(s, CAPS)
    assert p.roll and (p.frame_decimation > 1) == (mode is not AcqMode.SAMPLE)
    store, rng = _Store(p), np.random.default_rng(4)
    begun = clock.now
    for _ in range(12):
        n = int(rng.integers(50_000, 200_000))
        clock.now += float(rng.random()) * 0.02
        first = clock.now
        clock.now += n / p.sample_rate
        t = first - begun + np.arange(n) / p.sample_rate
        store.append(np.rint(128 + 40 * np.sin(2 * np.pi * 3 * t)).astype(np.uint8)[:, None], True)
    end = store.ring.end
    first = store.start_of(end, 1_000_000)
    record = engine_module.RawRecord(
        store.ring.read_all(first, end), first, p, float(end), float(end), False, 0.0, 0.0,
        gaps=store.gaps_between(first, end),
    )  # fmt: skip
    assert len(record.gaps) > 4
    trace = engine_module.build_traces(record, first, end, s, p, Calibration(), roll=True)["CH1"]
    assert trace.duration == pytest.approx(1.0, abs=1e-3)
    good = np.isfinite(trace.y)
    assert 0.8 < good.mean() < 0.99
    true = 40 / COUNTS_PER_VOLT[1] * np.sin(2 * np.pi * 3 * (trace.t[good] + clock.now - begun))
    np.testing.assert_allclose(trace.y[good], true, atol=0.025)


# -- long times ------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [AcqMode.SAMPLE, AcqMode.PEAK, AcqMode.HIRES])
def test_a_manual_rate_yields_to_long_trigger_times(mode):
    s = make(1e-3, timebase={"sample_rate": 24e6}, acquisition={"mode": mode})
    s.trigger.type, s.trigger.time_min = TriggerType.TIMEOUT, 0.5
    p = plan(s, CAPS)
    assert p.sample_rate == 12e6 and len(p.notes) == 1
    s.trigger.time_min = 2e-3
    assert plan(s, CAPS).sample_rate == 24e6 and not plan(s, CAPS).notes
    s.trigger.time_min, s.trigger.mode, s.timebase.roll = 0.5, TriggerMode.AUTO, "on"
    assert plan(s, CAPS).sample_rate == 24e6


def test_a_long_timeout_fires_at_a_manual_rate():
    s = make(1e-3, timebase={"sample_rate": 24e6}, trigger={"type": TriggerType.TIMEOUT, "time_min": 0.4})
    rate = plan(s, CAPS).sample_rate
    raw = codes(np.where(np.arange(round(0.9 * rate)) / rate > 0.1, 3.0, -1.0), s)
    hits, _ = in_pieces(raw, s, piece=0.05)
    np.testing.assert_allclose(hits / rate, [0.5], atol=1e-6)


# -- burst rates -----------------------------------------------------------------------


@pytest.mark.parametrize("mode", [AcqMode.PEAK, AcqMode.HIRES])
def test_a_burst_rate_is_only_used_in_blocks(mode):
    for seconds_per_div, channels in itertools.product((1e-6, 1e-3, 1e-2, 2e-2, 0.1, 1.0), (1, 2)):
        rate = 30e6 if channels == 1 else 15e6
        s = make(seconds_per_div, channels, timebase={"sample_rate": rate}, acquisition={"mode": mode})
        p = plan(s, CAPS)
        gapless = CAPS.rates(channels, burst=False)
        assert p.block or p.sample_rate in gapless
        if p.stream_decimation > 1:
            assert p.sample_rate == gapless[-1] and p.notes
        else:
            assert p.sample_rate == rate and p.block > p.stored_record


# -- hold-off and the automatic display ------------------------------------------------


def test_a_long_hold_off_does_not_make_auto_mode_run_free(bench):
    b = bench(sine(997), speed=1.0)
    b.apply(trigger={"mode": TriggerMode.AUTO, "holdoff_s": 0.25})
    b.run()
    b.until(lambda: len(b.frames) >= 4)
    assert all(f.triggered for f in b.frames)
    assert RunState.AUTO not in b.states


def test_auto_mode_with_a_hold_off_still_runs_free_without_a_trigger(bench):
    b = bench(quiet)
    b.apply(trigger={"mode": TriggerMode.AUTO, "level": 1.0, "holdoff_s": 0.25})
    b.run()
    b.device.seconds(0.15)
    b.until(lambda: b.frames)
    assert not b.last.triggered


# -- serial messages -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("signal", "protocol", "event", "count"),
    [
        ("nec", "ir_nec", "frame", 3),
        ("nec", "ir_nec", "address", 3),
        ("nec", "ir_nec", "command", 3),
        ("rc5", "ir_rc5", "frame", 6),
        ("dali", "dali", "address", 12),
    ],
)
@pytest.mark.parametrize("seconds_per_div", [5e-5, 1e-3, 1e-2])
def test_long_messages_trigger_at_every_timebase(signal, protocol, event, count, seconds_per_div):
    s = make(seconds_per_div, trigger={"type": TriggerType.SERIAL})
    s.trigger.serial = SerialTriggerSettings(protocol, {}, event)
    rate = plan(s, CAPS).sample_rate
    volts = SIGNALS[signal]().samples(0, round(1.0 * rate), rate)
    raw = codes(volts, s)
    hits, search = in_pieces(raw, s)
    expected = at_once(raw, s)
    np.testing.assert_allclose(hits, expected[expected < search.position], atol=5.0)
    assert len(hits) >= count


@pytest.mark.parametrize("options", [{}, {"baud": 1200.0}])
def test_dense_slow_characters(options):
    """1200 baud without any pause: only a long piece shows where the characters begin."""
    s = make(1e-3, trigger={"type": TriggerType.SERIAL})
    s.trigger.serial = SerialTriggerSettings("uart", options, "data", 0x41)
    rate, rng = plan(s, CAPS).sample_rate, np.random.default_rng(5)
    text = np.where(rng.random(150) < 0.15, 0x41, rng.integers(32, 127, 150))
    bits = np.concatenate([[1] * 20, *([0, *((c >> np.arange(8)) & 1), 1] for c in text)])
    index = np.minimum((np.arange(round(len(bits) / 1200 * rate)) * 1200 / rate).astype(int), len(bits) - 1)
    hits, search = in_pieces(codes(3.3 * bits[index], s), s)
    true = (20 + 10 * np.flatnonzero(text == 0x41) + 9) / 1200 * rate
    true = true[true < search.position]
    assert len(true) > 5
    np.testing.assert_allclose(hits, true, atol=0.6 * rate / 1200)


def test_message_seconds():
    def seconds(protocol, event="data", screen=math.inf, **options):
        return message_seconds(SerialTriggerSettings(protocol, options, event), screen)

    assert seconds("uart", baud=9600.0) == pytest.approx(20 * 11 / 9600)
    assert seconds("uart", "packet", baud=9600.0) > 256 * 10 / 9600
    assert seconds("uart", baud=0.0) == seconds("uart") == seconds("uart", baud="fast")
    assert seconds("uart", screen=1e-5) < 0.01 < seconds("uart", screen=1e-2)
    assert seconds("ir_nec") >= 0.11
    assert seconds("uart", baud=1.0) == LONGEST
    assert seconds("no such bus") > 0
    for name, decoder in REGISTRY.items():
        for event in decoder.trigger_events:
            assert 0.001 < seconds(name, event, **{o.key: o.default for o in decoder.options}) < 0.5


@pytest.mark.parametrize("rate", [0.0, 24e6])
def test_the_rate_leaves_room_for_long_messages(rate):
    s = make(1e-3, timebase={"sample_rate": rate}, trigger={"type": TriggerType.SERIAL})
    s.trigger.serial = SerialTriggerSettings("ir_nec", {}, "frame")
    p = plan(s, CAPS)
    message = message_seconds(s.trigger.serial)
    assert 1e6 <= p.sample_rate <= SERIAL_SAMPLES / (2 * message)
    assert bool(p.notes) == (rate > 0)
    search = TriggerSearch(p, s, Calibration())
    assert search.context >= 2 * message * p.sample_rate - 1
    assert search.tail >= message * p.sample_rate
    # The ring still has the record when the event is found.
    assert p.capacity > search.latency + search.context + p.stored_record
    s.trigger.serial = SerialTriggerSettings("spi", {}, "data")
    assert plan(s, CAPS).sample_rate == (15e6 if rate else 12e6)


def test_the_trigger_knows_the_adc_step():
    """Without it a decoder takes the noise of an idle line for traffic."""
    s = make(1e-3, ch1={"probe": 10.0}, trigger={"type": TriggerType.SERIAL})
    s.trigger.serial = SerialTriggerSettings("uart", {}, "data")
    rate = plan(s, CAPS).sample_rate
    raw = codes(np.full(round(0.5 * rate), 3.3), s, noise=0.3)
    hits, search = in_pieces(raw, s)
    assert len(hits) == 0 and search.position > 0.2 * rate


# -- auto-set --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "frequency"),
    [("square", 25.0), ("square", 50.0), ("triangle", 50.0), ("ramp", 40.0), ("ramp", 100.0), ("sine", 70.0)],
)
def test_autoset_finds_slow_signals_of_any_shape(key, frequency):
    device = DemoDevice(time_scale=math.inf)
    device.open()
    device.set_signal("CH2", "dc", voltage=0.0)
    for amplitude in (0.2, 2.0):
        device.set_signal("CH1", key, frequency=frequency, amplitude=amplitude)
        result = run_autoset(device, ScopeSettings())
        assert result.channels["CH1"].frequency == pytest.approx(frequency, rel=0.05)
        assert 1.5 <= 10 * result.settings.timebase.seconds_per_div * frequency <= 6


# -- time stamps and memory ------------------------------------------------------------


def test_wall_time_follows_the_real_time(clock):
    """3 % of the samples are lost without notice, or the crystal is wrong by as much."""
    store = _Store(plan(make(1e-3), CAPS))
    rate, rng, latest = store.plan.sample_rate, np.random.default_rng(0), []
    begun = clock.now
    for i in range(1, 801):
        clock.now = begun + 0.01 * i + 0.002 * rng.random()  # the data arrive a little late
        store.append(np.zeros((round(0.0097 * rate), 1), np.uint8), i == 1)
        latest.append(clock.now + 1.7e9 - store.wall_time_of(store.ring.end))
    assert max(np.abs(latest)) < 0.045  # it was 0.24 s in the end
    assert store.time_of(store.ring.end) == pytest.approx(7.76, abs=0.01)  # sample accurate


def test_equivalent_time_records_stay_within_reason():
    s = make(1e-7, 2, acquisition={"mode": AcqMode.ETS}, timebase={"record_length": 2_000_000})
    p = plan(s, CAPS)
    assert p.record_samples * p.ets_factor <= 4_000_000 and p.notes
    s.timebase.record_length = 0
    assert plan(s, CAPS).ets_factor == 50


def test_custom_finders_keep_their_signature():
    calls = []

    def finder(signals, dt, units_per_div, trigger, start, stop, max_hits):
        calls.append((set(signals), dt, units_per_div, trigger.level, start, stop, max_hits))
        return np.empty(0)

    engine = AcquisitionEngine(lambda f: None, lambda s: None, lambda e: None, trigger_finder=finder)
    engine.close()
    s = make(1e-3, trigger={"level": 0.5})
    search = TriggerSearch(plan(s, CAPS), s, Calibration(), finder=engine.trigger_finder)
    raw = codes(np.where(np.arange(1_000_000) % 1000 < 500, 1.0, 0.0), s)
    ring = RingBuffer(1, len(raw))
    ring.append(raw)
    search.advance(ring, ring.end, max_hits=7)
    assert calls == [({"CH1"}, 1 / 24e6, {"CH1": 1.0}, 0.5, 0, search.position, 7)]


def test_trace_values_next_to_a_trigger_that_was_decided_late(bench):
    """The slow edge is shown at its crossing, not where the search noticed it."""
    b = bench(lambda t: 1.0 * t - 0.5)
    b.apply(timebase={"seconds_per_div": 1e-4, "sample_rate": 2e6}, trigger={"level": 0.0})
    b.run()
    for _ in range(35):
        b.device.seconds(0.02)
        time.sleep(0.004)
    b.settle()
    assert len(b.engine.history) == 1
    frame = b.engine.history[0]
    assert frame.triggered and value_at(frame["CH1"], 0) == pytest.approx(0.0, abs=0.045)


def test_square_wave_at_a_level_far_from_its_middle(bench):
    b = bench(square(200, 0.0, 3.0), speed=1.0)
    b.apply(trigger={"level": 0.4})
    b.run()
    b.until(lambda: len(b.frames) > 5)
    assert all(f.triggered for f in b.frames)
    assert replace(b.engine.statistics).skipped_s == 0
