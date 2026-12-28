# SPDX-License-Identifier: GPL-3.0-or-later
"""The acquisition engine with a fake device whose signals are known functions of time."""

import itertools
import math
import threading
import time
from collections.abc import Callable

import numpy as np
import pytest

from scopestudio.acquisition.engine import AcquisitionEngine, TriggerSearch, spaced
from scopestudio.acquisition.history import FrameHistory, frame_bytes
from scopestudio.acquisition.planner import DEFAULT_CAPABILITIES, plan
from scopestudio.acquisition.ring import RingBuffer
from scopestudio.core.types import (
    AcqMode,
    Coupling,
    FilterKind,
    Frame,
    RunState,
    ScopeSettings,
    SerialTriggerSettings,
    Slope,
    TimeCondition,
    Trace,
    TriggerCoupling,
    TriggerMode,
    TriggerType,
)
from scopestudio.device.base import (
    COUNTS_PER_VOLT,
    Calibration,
    DeviceConfig,
    DeviceDisconnected,
    DeviceError,
    DeviceInfo,
    DeviceNotFound,
    ScopeDevice,
)
from scopestudio.trigger.engine import TriggerInput, find_triggers
from timing import budget

Signal = Callable[[np.ndarray], np.ndarray]


def sine(frequency: float, amplitude: float = 2.0, offset: float = 0.0, phase: float = 0.0) -> Signal:
    return lambda t: offset + amplitude * np.sin(2 * np.pi * (frequency * t + phase))


def square(frequency: float, low: float = 0.0, high: float = 3.0, duty: float = 0.5) -> Signal:
    return lambda t: np.where((t * frequency) % 1.0 < duty, high, low)


def quiet(t: np.ndarray) -> np.ndarray:
    return np.zeros(len(t))


class FakeDevice(ScopeDevice):
    """Sample ``i`` of channel ``c`` is ``signals[c](i / rate)``, quantised like the 6022BE.

    Without ``speed`` a test feeds the stream itself with :meth:`push`; otherwise a thread
    delivers ``speed`` seconds of signal per second.
    """

    def __init__(self, ch1: Signal = quiet, ch2: Signal = quiet, speed: float = 0.0) -> None:
        self.signals = {"CH1": ch1, "CH2": ch2}
        self.info = DeviceInfo("Fake")
        self.capabilities = DEFAULT_CAPABILITIES
        self.calibration = Calibration()
        self.speed = speed
        self.config = DeviceConfig()
        self.configs: list[DeviceConfig] = []
        self.starts = 0
        self.fail_start: Exception | None = None
        self.index = 0
        self.on_data = self.on_error = None
        self.first = True
        self.thread: threading.Thread | None = None
        self.halt = threading.Event()

    def open(self) -> None: ...

    def close(self) -> None:
        self.stop()

    def configure(self, config: DeviceConfig) -> DeviceConfig:
        self.stop()
        self.config = config
        self.configs.append(config)
        return config

    def start(self, on_data, on_error) -> None:
        if self.fail_start:
            raise self.fail_start
        self.starts += 1
        self.index, self.first = 0, True
        self.on_data, self.on_error = on_data, on_error
        self.halt.clear()
        if self.speed:
            self.thread = threading.Thread(target=self._stream, daemon=True)
            self.thread.start()

    def stop(self) -> None:
        self.halt.set()
        if self.thread:
            self.thread.join()
            self.thread = None
        self.on_data = None

    @property
    def streaming(self) -> bool:
        return self.on_data is not None

    @property
    def throughput(self) -> float:
        return 0.75

    def raw(self, start: int, n: int) -> np.ndarray:
        t = np.arange(start, start + n) / self.config.sample_rate
        volts = np.stack([self.signals[c](t) for c in self.config.channels], axis=1)
        counts = np.array([COUNTS_PER_VOLT[self.config.range_of(c)] for c in self.config.channels])
        return np.clip(np.rint(volts * counts + 128), 0, 255).astype(np.uint8)

    def push(self, n: int, *, skip: int = 0, new_block: bool = False) -> None:
        """Deliver ``n`` samples after losing ``skip`` of them; nothing if stopped."""
        callback = self.on_data
        if callback is None:
            return
        self.index += skip
        data = self.raw(self.index, n)
        self.index += n
        gap, self.first = self.first or skip > 0 or new_block, False
        callback(data, gap)

    def seconds(self, duration: float) -> None:
        """Push ``duration`` seconds of signal in USB-sized pieces."""
        n, chunk = round(duration * self.config.sample_rate), 1 << 16
        for i in range(0, n, chunk):
            self.push(min(chunk, n - i))

    def _stream(self) -> None:
        begun, chunk = time.perf_counter(), max(1, round(0.004 * self.config.sample_rate))
        while not self.halt.is_set():
            due = (time.perf_counter() - begun) * self.speed * self.config.sample_rate
            if self.index + chunk <= due:
                self.push(chunk)
            else:
                self.halt.wait(0.001)


class Bench:
    """An engine with a fake device, recording everything that comes out."""

    def __init__(self, ch1: Signal = quiet, ch2: Signal = quiet, speed: float = 0.0, **options) -> None:
        self.frames: list[Frame] = []
        self.states: list[RunState] = []
        self.errors: list[Exception] = []
        self.engine = AcquisitionEngine(self.frames.append, self.states.append, self.errors.append, **options)
        self.device = FakeDevice(ch1, ch2, speed)
        self.engine.set_device(self.device)
        self.settings = ScopeSettings()
        self.settings.ch2.enabled = ch2 is not quiet
        self.settings.trigger.mode = TriggerMode.NORMAL
        self.settings.timebase.seconds_per_div = 1e-4

    def apply(self, **groups) -> None:
        for group, values in groups.items():
            for key, value in values.items():
                assert hasattr(getattr(self.settings, group), key)
                setattr(getattr(self.settings, group), key, value)
        self.engine.update_settings(self.settings)

    def run(self) -> None:
        self.engine.run()
        self.until(lambda: self.device.streaming)

    def single(self) -> None:
        self.engine.single()
        self.until(lambda: self.device.streaming)

    def until(self, condition: Callable[[], bool], timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline, (
                f"timeout: {self.states} {self.errors} {len(self.frames)} frames"
            )
            time.sleep(0.002)

    def settle(self) -> None:
        """Wait until the engine has handled everything that was pushed."""
        store = self.engine._store
        previous = None
        while store is not None and self.engine._store is store:
            acquisition = self.engine.acquisition
            now = (len(self.frames), acquisition and acquisition.search and acquisition.search.position)
            if now == previous:
                return
            previous = now
            time.sleep(0.06)

    @property
    def last(self) -> Frame:
        return self.frames[-1]


@pytest.fixture
def bench():
    made: list[Bench] = []

    def make(*args, **options) -> Bench:
        made.append(Bench(*args, **options))
        return made[-1]

    yield make
    for b in made:
        b.engine.close()
        assert not b.engine._thread.is_alive()
        assert not b.device.streaming


def value_at(trace: Trace, t: float) -> float:
    return float(np.interp(t, trace.t, trace.y))


def off_grid(periods: float) -> float:
    """Distance from the nearest whole number of periods."""
    return periods - round(periods)


# -- hold-off chain --------------------------------------------------------------------


def test_spaced_is_a_chain():
    hits = np.array([0.0, 1.0, 2.0, 2.5, 7.0, 7.1, 9.0])
    np.testing.assert_array_equal(spaced(hits, 2.0), [0, 2, 7, 9])
    np.testing.assert_array_equal(spaced(hits, 2.0, not_before=0.5), [1, 7, 9])
    np.testing.assert_array_equal(spaced(hits, 0.0), hits)
    assert len(spaced(np.empty(0), 1.0)) == 0


# -- incremental search ----------------------------------------------------------------


def random_levels(t: np.ndarray, changes_per_second: float = 200.0) -> np.ndarray:
    rng = np.random.default_rng(17)
    return np.where(np.cumsum(rng.random(len(t)) < changes_per_second * (t[1] - t[0])) % 2, 0.6, -0.6)


def runts(t: np.ndarray) -> np.ndarray:
    """Every third pulse is only half as high."""
    phase = t * 1237.0
    return np.where(phase % 1 < 0.4, np.where(np.floor(phase) % 3 == 0, 0.05, 0.6), -0.6)


SEARCHES = {
    "edge": (sine(777, 0.6), {}),
    "either edge": (sine(777, 0.6), {"slope": Slope.EITHER}),
    "slow edge": (sine(7, 0.6), {}),
    "noise reject": (sine(1777, 0.6), {"coupling": TriggerCoupling.NOISE_REJECT}),
    "LF reject": (sine(150e3, 0.6), {"coupling": TriggerCoupling.LF_REJECT}),
    "HF reject": (sine(1777, 0.6), {"coupling": TriggerCoupling.HF_REJECT}),
    "pulse": (random_levels, {"type": TriggerType.PULSE, "time_min": 1e-3, "time_max": 5e-3,
                              "condition": TimeCondition.INSIDE}),
    "long pulse": (random_levels, {"type": TriggerType.PULSE, "time_min": 1.2e-2}),
    "interval": (random_levels, {"type": TriggerType.INTERVAL, "time_min": 5e-3,
                                 "condition": TimeCondition.LESS}),
    "timeout": (random_levels, {"type": TriggerType.TIMEOUT, "time_min": 1e-2, "slope": Slope.EITHER}),
    "nth edge": (random_levels, {"type": TriggerType.NTH_EDGE, "time_min": 1e-2, "nth": 3}),
    "runt": (runts, {"type": TriggerType.RUNT, "level": 0.3, "level2": -0.3, "time_min": 0.0}),
    "window": (sine(77, 0.6), {"type": TriggerType.WINDOW, "level": 0.3, "level2": -0.3}),
    "slope": (sine(77, 0.6), {"type": TriggerType.SLOPE, "level": 0.3, "level2": -0.3, "time_min": 1e-3}),
    "pattern": (random_levels, {"type": TriggerType.PATTERN, "pattern_ch1": "H", "pattern_ch2": "H"}),
}  # fmt: skip


def incremental_hits(raw: np.ndarray, settings: ScopeSettings, seed: int) -> tuple[np.ndarray, int]:
    """Hits of a search over a ring that is filled in random pieces, and how far it got."""
    p = plan(settings, DEFAULT_CAPABILITIES)
    ring, search = RingBuffer(raw.shape[1], len(raw)), TriggerSearch(p, settings, Calibration())
    rng, found, i = np.random.default_rng(seed), [], 0
    while i < len(raw):
        n = int(rng.integers(1, 40_000))
        ring.append(raw[i : i + n])
        i += n
        position = None
        while position != search.position:
            position = search.position
            found.append(search.advance(ring, ring.end))
    return np.concatenate(found), search.position


def whole_hits(raw: np.ndarray, settings: ScopeSettings) -> np.ndarray:
    """What the trigger finds if it gets all data at once."""
    p = plan(settings, DEFAULT_CAPABILITIES)
    scale = 1 / COUNTS_PER_VOLT[p.range_ch1]
    signals = {c: ((raw[:, i] - 128.0) * scale).astype(np.float32) for i, c in enumerate(p.channels)}
    per_div = dict.fromkeys(p.channels, settings.ch1.volts_per_div)
    return find_triggers(TriggerInput(signals, 1 / p.sample_rate, per_div), settings.trigger)


@pytest.mark.parametrize("name", SEARCHES)
def test_search_in_pieces_finds_what_a_search_of_the_whole_does(name):
    signal, trigger = SEARCHES[name]
    settings = ScopeSettings()
    settings.ch2.enabled = False
    settings.timebase.sample_rate = 1e6
    settings.timebase.seconds_per_div = 1e-4
    for c in (settings.ch1, settings.ch2):
        c.volts_per_div = 0.2
    for key, value in trigger.items():
        setattr(settings.trigger, key, value)
    t = np.arange(800_000) / 1e6
    noise = 0.02 * np.random.default_rng(3).standard_normal(len(t))
    codes = np.clip(np.rint((signal(t) + noise) * 126.25 + 128), 0, 255).astype(np.uint8)
    raw = np.stack([codes] * len(plan(settings, DEFAULT_CAPABILITIES).channels), axis=1)
    expected = whole_hits(raw, settings)
    assert len(expected) > 3
    for seed in range(3):
        hits, reached = incremental_hits(raw, settings, seed)
        assert reached > len(raw) - 60_000
        np.testing.assert_allclose(hits, expected[expected < reached], atol=0.02)


def test_serial_trigger_across_chunks():
    pytest.importorskip("scopestudio.decoders.uart")
    settings = ScopeSettings()
    settings.ch2.enabled = False
    settings.timebase.sample_rate, settings.timebase.seconds_per_div = 1e6, 2e-3
    settings.trigger.type, settings.trigger.level = TriggerType.SERIAL, 1.5
    settings.trigger.serial = SerialTriggerSettings("uart", {"baud": 9600.0}, "data", 0x55)
    rng = np.random.default_rng(4)
    codes, bits = rng.integers(0, 256, 300), [np.ones(20)]
    codes[::7] = 0x55
    for code in codes:
        bits += [np.zeros(1), (int(code) >> np.arange(8)) & 1, np.ones(1 + int(rng.integers(0, 12)))]
    line = np.repeat(np.concatenate(bits), 104)
    raw = np.rint(3.0 * line * 24.75 + 128).astype(np.uint8)[:, None]
    raw = np.concatenate([raw, np.full((60_000, 1), raw[-1, 0], np.uint8)])
    both = np.repeat(raw, 2, axis=1)  # a serial trigger always samples both channels
    hits, _ = incremental_hits(both, settings, 1)
    assert len(hits) == np.count_nonzero(codes == 0x55)
    expected = whole_hits(both, settings)
    np.testing.assert_allclose(hits, expected, atol=0.02)


def test_ac_trigger_coupling_follows_the_mean(bench):
    b = bench(sine(1000, 0.5, 2.5))
    b.apply(trigger={"coupling": TriggerCoupling.AC, "level": 0.0})
    b.run()
    for _ in range(20):
        b.device.seconds(0.02)
        time.sleep(0.004)
    b.until(lambda: b.frames)
    b.settle()
    trace = b.last["CH1"]
    assert value_at(trace, 0) == pytest.approx(2.5, abs=0.05)  # the trace itself keeps its DC
    assert value_at(trace, 0.25e-3) == pytest.approx(3.0, abs=0.05)
    b.engine.stop()
    b.apply(trigger={"level": 0.25})
    frame = b.engine.reprocess()
    assert frame.triggered and value_at(frame["CH1"], 0) == pytest.approx(2.75, abs=0.05)


# -- triggered frames ------------------------------------------------------------------


def test_edge_trigger_puts_the_crossing_at_zero(bench):
    b = bench(sine(1000, phase=0.3))
    b.apply(trigger={"level": 0.8, "slope": Slope.FALLING, "position": 0.2})
    b.run()
    b.device.seconds(0.02)
    b.until(lambda: b.frames)
    frame, trace = b.frames[0], b.frames[0]["CH1"]
    assert frame.triggered and not frame.overrun and frame.averages == 1
    assert (frame.sample_rate, trace.dt) == (24e6, 1 / 24e6)
    assert value_at(trace, 0) == pytest.approx(0.8, abs=0.03)
    # The rest of the trace is the signal seen from this instant.
    true = math.asin(0.4)
    np.testing.assert_allclose(trace.y, 2 * np.sin(np.pi - true + 2 * np.pi * 1000 * trace.t), atol=0.05)
    assert trace.t[0] <= -0.2e-3 and trace.t[-1] >= 0.8e-3
    assert frame.settings.trigger.level == 0.8
    # It says when that was, in seconds of the stream.
    phase = (1000 * frame.stream_time + 0.3) % 1
    assert phase == pytest.approx(0.5 - true / (2 * np.pi), abs=2.5e-3)  # +-1/2 LSB
    b.until(lambda: b.states[-1] is RunState.TRIGGERED)


def test_sub_sample_trigger_instant(bench):
    """At 5 MHz a sample is 0.2 periods wide, yet the crossing is found to 1 % of a sample."""
    frequency = 5.0123e6
    b = bench(sine(frequency, 4.0))
    b.apply(timebase={"seconds_per_div": 1e-7}, acquisition={"segments": 40})
    b.run()
    b.device.seconds(0.01)
    b.until(lambda: b.engine.state is RunState.STOPPED)
    phases = np.array([off_grid(f.stream_time * frequency) for f in b.engine.history])
    assert len(phases) == 40
    assert np.abs(phases).max() * 24e6 / frequency < 0.03


def test_two_channels_share_the_time_axis(bench):
    b = bench(sine(1000), sine(1000, 1.0, phase=0.25))
    b.apply(ch2={"probe": 10.0, "label": "ref"})
    b.run()
    b.device.seconds(0.01)
    b.until(lambda: b.frames)
    one, two = b.frames[0]["CH1"], b.frames[0]["CH2"]
    assert (one.t0, one.dt, len(one.y)) == (two.t0, two.dt, len(two.y))
    assert (two.label, value_at(two, 0)) == ("ref", pytest.approx(10.0, abs=0.5))


def test_trigger_on_a_channel_that_is_not_displayed(bench):
    b = bench(square(500), sine(1000))
    b.apply(ch2={"enabled": False}, trigger={"source": "CH2"})
    b.run()
    b.device.seconds(0.01)
    b.until(lambda: b.frames)
    assert set(b.frames[0].traces) == {"CH1"}
    assert b.device.config.channels == ("CH1", "CH2")
    assert off_grid(1000 * b.frames[0].stream_time) == pytest.approx(0, abs=0.01)


def test_pre_trigger_is_always_filled(bench):
    b = bench(sine(1000))
    b.apply(trigger={"position": 0.9, "level": 1.0})
    taps = []
    b.engine.add_frame_tap(taps.append)
    b.run()
    for _ in range(12):
        b.device.seconds(0.002)
        time.sleep(0.01)
    b.settle()
    assert taps
    # The first rising crossing at 83 us has too little in front of it.
    assert taps[0].stream_time == pytest.approx(1e-3 + math.asin(0.5) / (2000 * np.pi), abs=1e-6)
    assert all(f["CH1"].t[0] <= -0.9e-3 and f["CH1"].t[-1] >= 0.1e-3 for f in taps)


def test_every_event_exactly_once_whatever_the_chunk_size(bench):
    b = bench(sine(10_000, phase=0.13))
    b.apply(timebase={"seconds_per_div": 1e-6}, acquisition={"segments": 300, "history_depth": 5})
    b.run()
    rng = np.random.default_rng(5)
    while b.device.streaming and b.device.index < 24e6 * 0.1:
        b.device.push(int(rng.integers(1, 60_000)))
        if rng.random() < 0.3:
            time.sleep(0.002)
    b.until(lambda: b.engine.state is RunState.STOPPED)
    times = np.array([f.stream_time for f in b.engine.history])
    assert len(times) == 300
    np.testing.assert_allclose(np.diff(times), 1e-4, atol=2e-9)
    assert times[0] == pytest.approx(0.87e-4, abs=1e-8)
    assert [f.segment for f in b.engine.history] == list(range(300))
    assert {f.segments for f in b.engine.history} == {300}


def test_hold_off_is_exact(bench):
    b = bench(sine(10_000))
    b.apply(timebase={"seconds_per_div": 1e-6}, trigger={"holdoff_s": 2.5e-4}, acquisition={"segments": 50})
    b.run()
    b.device.seconds(0.04)
    b.until(lambda: b.engine.state is RunState.STOPPED)
    times = np.array([f.stream_time for f in b.engine.history])
    np.testing.assert_allclose(np.diff(times), 3e-4, atol=2e-9)
    assert b.engine.statistics.triggers >= 50


def test_delay_moves_the_time_axis(bench):
    b = bench(sine(1000))
    b.apply(trigger={"delay_s": 0.25e-3}, timebase={"seconds_per_div": 1e-5})
    b.run()
    b.device.seconds(0.01)
    b.until(lambda: b.frames)
    assert value_at(b.frames[0]["CH1"], 0) == pytest.approx(2.0, abs=0.05)
    assert value_at(b.frames[0]["CH1"], -4e-5) == pytest.approx(2 * math.cos(2 * np.pi * 0.04), abs=0.05)


def test_negative_delay_shows_what_came_before(bench):
    b = bench(square(100))
    b.apply(trigger={"delay_s": -1e-3, "level": 1.5}, timebase={"seconds_per_div": 1e-5})
    b.run()
    b.device.seconds(0.03)
    b.until(lambda: b.frames)
    assert off_grid((b.frames[0].stream_time + 1e-3) * 100) == pytest.approx(0, abs=1e-3)
    assert not b.frames[0]["CH1"].y.any()


def test_pulse_width_trigger_ignores_the_others(bench):
    """A 2 us glitch once per 10 ms among 50 us pulses."""

    def signal(t):
        return np.where((t * 1e4) % 1 < 0.5, 3.0, 0.0) * (t % 0.01 < 0.009) + 3.0 * (
            np.abs(t % 0.01 - 0.0095) < 1e-6
        )

    b = bench(signal)
    b.apply(
        trigger={
            "type": TriggerType.PULSE, "condition": TimeCondition.LESS, "time_min": 5e-6, "level": 1.5,
        },
        timebase={"seconds_per_div": 1e-5}, acquisition={"segments": 3},
    )  # fmt: skip
    b.run()
    b.device.seconds(0.04)
    b.until(lambda: b.engine.state is RunState.STOPPED)
    times = [f.stream_time for f in b.engine.history]
    np.testing.assert_allclose(times, np.array([0.009501, 0.019501, 0.029501]), atol=2e-7)


def test_a_slow_ramp_is_found_although_it_needs_many_chunks(bench):
    """The crossing of the hysteresis band takes longer than several searches."""
    b = bench(lambda t: 4 * t - 1)  # 0 V after 0.25 s, 0.3 V of hysteresis take 75 ms
    b.apply(ch2={"enabled": True}, acquisition={"segments": 2})  # two channels: 12 MS/s
    b.run()
    for _ in range(50):
        b.device.seconds(0.01)
        time.sleep(0.003)
    b.settle()
    assert len(b.engine.history) == 1
    assert b.engine.history[0].stream_time == pytest.approx(0.25, abs=0.011)  # one ADC step is 10 ms


# -- modes -----------------------------------------------------------------------------


def test_normal_mode_waits_and_force_ends_it(bench):
    b = bench(sine(1000, 0.5))
    b.apply(trigger={"level": 2.0})
    b.run()
    b.device.seconds(0.5)
    b.settle()
    assert not b.frames and b.engine.state is RunState.ARMED
    b.engine.force_trigger()
    b.until(lambda: b.frames)
    assert not b.last.triggered
    b.settle()
    assert len(b.frames) == 1


def test_auto_mode_runs_free_after_the_timeout(bench):
    b = bench(sine(1000, 0.5))
    b.apply(trigger={"level": 2.0, "mode": TriggerMode.AUTO, "auto_timeout_s": 0.1})
    b.run()
    b.device.seconds(0.09)
    b.settle()
    assert not b.frames
    b.device.seconds(0.02)
    b.until(lambda: b.frames)
    assert not b.last.triggered
    b.until(lambda: b.states[-1] is RunState.AUTO)
    trace = b.last["CH1"]
    assert trace.t[0] <= -0.5e-3 and trace.t[-1] >= 0.5e-3 and len(trace.y) >= 24_000


def test_auto_mode_prefers_triggers(bench):
    b = bench(sine(100), speed=1.0)  # every 10 ms, far below the timeout of 0.1 s
    b.apply(trigger={"mode": TriggerMode.AUTO})
    b.run()
    b.until(lambda: len(b.frames) > 10)
    assert all(f.triggered for f in b.frames)
    assert RunState.AUTO not in b.states


def test_free_mode_does_not_look_for_triggers(bench):
    def fail(*args):
        raise AssertionError("the trigger search was called")

    b = bench(sine(1000), trigger_finder=fail)
    b.apply(trigger={"mode": TriggerMode.FREE})
    b.run()
    b.device.seconds(0.01)
    b.until(lambda: b.frames)
    assert not b.last.triggered and not b.errors
    assert b.engine.state is RunState.AUTO


def test_single_stops_after_one_and_shows_the_whole_buffer(bench):
    b = bench(sine(1000))
    b.apply(trigger={"mode": TriggerMode.AUTO, "level": 1.0})
    b.single()
    b.device.seconds(0.05)
    b.until(lambda: b.states[-1:] == [RunState.STOPPED] and b.frames)
    assert not b.device.streaming
    assert len(b.frames) == 1 and b.last.triggered
    trace = b.last["CH1"]
    assert value_at(trace, 0) == pytest.approx(1.0, abs=0.05)
    assert trace.duration > 5e-3  # the screen is 1 ms
    true = math.asin(0.5)
    np.testing.assert_allclose(trace.y[::97], 2 * np.sin(true + 2 * np.pi * 1000 * trace.t[::97]), atol=0.05)
    assert len(b.engine.history) == 1


def test_single_ignores_events_before_the_button(bench):
    b = bench(square(20, duty=0.001))
    b.apply(trigger={"level": 1.5})
    b.run()
    b.device.seconds(0.06)
    b.until(lambda: b.frames)
    b.engine.single()
    b.until(lambda: b.engine.acquisition.single)
    b.device.seconds(0.03)
    b.settle()
    assert b.engine.state is not RunState.STOPPED
    b.device.seconds(0.03)
    b.until(lambda: b.engine.state is RunState.STOPPED)
    b.until(lambda: b.last.stream_time > 0.09)
    assert b.last.stream_time == pytest.approx(0.1, abs=1e-6)
    assert b.device.starts == 1


def test_force_when_stopped_takes_one_record(bench):
    b = bench(sine(1000, 0.5))
    b.apply(trigger={"level": 3.0})
    b.engine.force_trigger()
    b.until(lambda: b.device.streaming)
    b.device.seconds(0.005)
    b.until(lambda: b.engine.state is RunState.STOPPED and b.frames)
    assert not b.last.triggered


def test_segments_do_not_overlap_and_have_no_dead_time(bench):
    """The period is slightly longer than the part of a record after its trigger."""
    b = bench(sine(1 / 0.52e-3))
    b.apply(acquisition={"segments": 20})  # 1 ms screens, trigger in the centre
    b.run()
    b.device.seconds(0.02)
    b.until(lambda: b.engine.state is RunState.STOPPED)
    times = np.array([f.stream_time for f in b.engine.history])
    np.testing.assert_allclose(np.diff(times), 0.52e-3, atol=1e-8)
    assert len(times) == 20 and b.engine.statistics.frames >= 1
    b.until(lambda: b.last.segment == 19)


def test_free_running_segments_follow_each_other_without_a_gap(bench):
    b = bench(sine(1000))
    b.apply(trigger={"mode": TriggerMode.FREE}, acquisition={"segments": 5})
    b.run()
    for _ in range(3):
        b.device.seconds(0.02)
        time.sleep(0.02)
    b.until(lambda: b.engine.state is RunState.STOPPED)
    frames = list(b.engine.history)
    assert len(frames) == 5
    for one, two in itertools.pairwise(frames):
        n = len(one["CH1"].y)
        assert two.stream_time - one.stream_time == pytest.approx(n / 24e6, abs=1e-9)


# -- gaps ------------------------------------------------------------------------------


def test_no_frame_crosses_a_gap(bench):
    """A chirp: any jump inside a frame would show as a step."""
    b = bench(sine(2000, 3.0))
    b.apply(timebase={"seconds_per_div": 2e-4})
    taps = []
    b.engine.add_frame_tap(taps.append)
    b.run()
    for _ in range(12):
        b.device.push(90_000, skip=5003)
        time.sleep(0.012)
    b.settle()
    assert len(taps) >= 6
    step = 3.0 * 2 * np.pi * 2000 / 24e6 + 0.05
    assert max(np.abs(np.diff(f["CH1"].y)).max() for f in taps) < step
    assert b.engine.statistics.gaps == 11
    late = [f for f in taps if f.overrun]
    assert late  # frames right behind a loss say so


def test_burst_blocks(bench):
    b = bench(sine(1e5))
    b.apply(timebase={"seconds_per_div": 1e-6, "sample_rate": 30e6})
    b.run()
    block = b.device.config.block
    assert block == b.engine.plan.block >= 2 * b.engine.plan.record_samples
    for _ in range(6):
        b.device.push(block, new_block=True)
        time.sleep(0.01)
    b.until(lambda: len(b.frames) >= 2)
    b.settle()
    assert all(f.triggered and not f.overrun for f in b.frames)
    assert b.engine.statistics.gaps == 0
    # Time between the blocks passes although no samples exist from it.
    assert b.last.stream_time > 0.02
    for f in b.frames:
        assert value_at(f["CH1"], 0) == pytest.approx(0, abs=0.05)


# -- roll mode -------------------------------------------------------------------------


def test_roll_grows_and_then_scrolls(bench):
    b = bench(sine(0.5))
    b.apply(timebase={"seconds_per_div": 0.2}, trigger={"mode": TriggerMode.AUTO, "position": 0.25})
    b.run()
    rate = b.device.config.sample_rate
    b.device.seconds(0.5)
    b.until(lambda: b.frames)
    b.settle()
    trace = b.last["CH1"]
    assert b.last.roll and not b.last.triggered and b.engine.state is RunState.ROLL
    assert len(trace.y) == round(0.5 * rate)
    assert trace.t[-1] == pytest.approx(0.75 * 2.0 - trace.dt)  # newest sample at the right edge
    b.device.seconds(3.0)
    b.until(lambda: len(b.last["CH1"].y) > 1.9 * rate)
    b.settle()
    trace = b.last["CH1"]
    assert 2.0 * rate <= len(trace.y) <= 2.01 * rate
    absolute = trace.t + 3.5 - 1.5
    np.testing.assert_allclose(trace.y, 2 * np.sin(np.pi * absolute), atol=0.05)
    assert len(b.engine.history) == 0
    b.engine.stop()
    frame = b.engine.reprocess()
    assert frame.roll and len(frame["CH1"].y) == round(3.5 * rate)
    assert frame["CH1"].t[-1] == pytest.approx(1.5 - frame["CH1"].dt)


def test_glitch_survives_at_1000_seconds_per_division(bench):
    def signal(t):
        return 1.0 + 3.0 * (np.abs(t - 3.0) < 0.6e-5)  # one or two raw samples of 10 us

    b = bench(signal)
    b.apply(timebase={"seconds_per_div": 1000.0}, trigger={"mode": TriggerMode.AUTO})
    b.run()
    assert b.engine.plan.stream_decimation == 5000
    b.device.seconds(10.0)
    b.until(lambda: b.frames and len(b.last["CH1"].y) >= 190)
    trace = b.last["CH1"]
    assert trace.dt == pytest.approx(0.05)
    assert trace.y_max.max() == pytest.approx(4.0, abs=0.05)
    assert trace.y.max() < 1.05 and trace.y.min() > 0.95
    assert trace.enob_gain > 6


def test_single_in_roll_mode_stops_with_a_full_screen(bench):
    b = bench(sine(3))
    b.apply(timebase={"seconds_per_div": 0.01, "roll": "on"}, trigger={"mode": TriggerMode.FREE})
    b.single()
    b.device.seconds(0.05)
    b.settle()
    assert b.engine.state is RunState.ROLL
    b.device.seconds(0.06)
    b.until(lambda: b.engine.state is RunState.STOPPED)


# -- acquisition modes -----------------------------------------------------------------


def noisy(signal: Signal, sigma: float) -> Signal:
    rng = np.random.default_rng(7)
    return lambda t: signal(t) + sigma * rng.standard_normal(len(t))


def test_average_reduces_noise_and_keeps_the_edge(bench):
    b = bench(noisy(sine(10_000), 0.04))
    b.apply(timebase={"seconds_per_div": 1e-5}, acquisition={"mode": AcqMode.AVERAGE, "average_count": 64})
    b.single()
    while b.device.streaming and b.device.index < 24e6 * 0.1:
        b.device.seconds(0.002)
        time.sleep(0.002)
    b.until(lambda: b.engine.state is RunState.STOPPED)
    b.until(lambda: b.last.averages == 64)
    trace = b.last["CH1"]
    error = trace.y - 2 * np.sin(2 * np.pi * 10_000 * trace.t)
    assert trace.enob_gain == pytest.approx(3.0)
    assert np.diff(error).std() / math.sqrt(2) < 0.04 / 7  # differences: without the trigger jitter
    assert np.any(np.abs(trace.t) < 1e-12)  # a sample lies exactly at the trigger


def test_accumulation_starts_again_when_it_must(bench):
    b = bench(sine(10_000))
    b.apply(timebase={"seconds_per_div": 1e-5}, acquisition={"mode": AcqMode.AVERAGE})
    b.run()

    def count_after(**groups) -> int:
        b.device.seconds(0.02)
        b.settle()
        before = b.engine.statistics.averages
        assert before > 3
        b.apply(**groups)
        b.until(lambda: b.engine.acquisition.settings is b.engine._settings)
        return b.engine.statistics.averages - before

    assert count_after(display={"theme": "light"}) == 0
    assert count_after(ch1={"position_div": 1.0, "color": "#fff"}) == 0
    assert count_after(trigger={"level": 0.5}) < 0
    assert count_after(ch1={"probe": 10.0}) < 0
    assert b.device.starts == 1


def test_envelope(bench):
    def signal(t):
        return np.sin(2 * np.pi * 10_000 * t) * (2.0 + np.sin(2 * np.pi * 170 * t))

    b = bench(signal)
    b.apply(timebase={"seconds_per_div": 1e-5}, acquisition={"mode": AcqMode.ENVELOPE})
    b.run()
    for _ in range(10):
        b.device.seconds(0.004)
        time.sleep(0.02)
    b.settle()
    trace = b.last["CH1"]
    peak = int(np.argmin(np.abs(trace.t - 25e-6)))
    assert trace.y_max[peak] == pytest.approx(3.0, abs=0.1)
    assert trace.y_min[peak] == pytest.approx(1.0, abs=0.1)
    assert b.last.averages > 20


def test_equivalent_time_sampling(bench):
    """3 MHz with a strong third harmonic, 2.6 samples per period of it, 50 points per sample."""

    def true(t):
        return 2 * np.sin(2 * np.pi * 3.0131e6 * t) + 1.0 * np.sin(2 * np.pi * 9.0393e6 * t)

    b = bench(true)
    b.apply(
        timebase={"seconds_per_div": 5e-8}, acquisition={"mode": AcqMode.ETS, "average_count": 8},
        trigger={"level": 0.0},
    )  # fmt: skip
    b.run()
    for _ in range(60):
        b.device.seconds(0.005)
        time.sleep(0.01)
        if b.engine.statistics.averages > 500:
            break
    b.settle()
    screen = b.last["CH1"].slice(-2.5e-7, 2.5e-7)
    assert screen.dt == pytest.approx(1 / 24e6 / b.engine.plan.ets_factor)
    assert b.engine.plan.ets_factor >= 20
    np.testing.assert_allclose(screen.y, true(screen.t), atol=0.12)
    assert np.sqrt(np.mean((screen.y - true(screen.t)) ** 2)) < 0.03


def test_high_resolution_and_peak_frames(bench):
    def signal(t):
        return 0.5 + 3.0 * ((t % 1e-3) < 1e-7)

    b = bench(signal, sine(1000))
    b.apply(timebase={"seconds_per_div": 1e-3}, trigger={"source": "CH2"}, acquisition={"mode": AcqMode.PEAK})
    b.run()
    b.device.seconds(0.05)
    b.until(lambda: b.frames)
    trace = b.last["CH1"]
    assert trace.dt == pytest.approx(1e-6)
    assert 9 <= np.count_nonzero(trace.y_max > 3.4) <= 11
    b.apply(acquisition={"mode": AcqMode.HIRES})
    b.frames.clear()
    b.device.seconds(0.05)
    b.until(lambda: b.frames and b.last["CH1"].y_max is None)
    trace = b.last["CH1"]
    assert trace.enob_gain == pytest.approx(0.5 * math.log2(12))
    assert trace.y.max() < 1.0 and b.device.starts == 1


# -- AC coupling -----------------------------------------------------------------------


def test_software_ac_coupling_with_trigger_and_automatic_range(bench):
    """50 mV of ripple on 3 V: the range for 20 mV/div is overloaded by the hidden DC."""
    b = bench(sine(1000, 0.05, 3.0))
    b.apply(ch1={"volts_per_div": 0.02, "coupling": Coupling.AC}, trigger={"mode": TriggerMode.AUTO})
    b.run()
    assert b.device.config.range_ch1 == 10
    for _ in range(300):
        if b.device.config.range_ch1 == 1 and any(f.triggered for f in b.frames):
            break
        b.device.seconds(0.01)
        time.sleep(0.005)
    assert [c.range_ch1 for c in b.device.configs] == [10, 5, 2, 1]
    b.settle()
    trace = next(f for f in reversed(b.frames) if f.triggered)["CH1"]
    assert not trace.clipped_high
    assert trace.y.mean() == pytest.approx(0.0, abs=0.02)
    assert trace.y.max() == pytest.approx(0.05, abs=0.03)
    # A new vertical setting tries the sensitive range again.
    b.apply(ch1={"volts_per_div": 0.05})
    assert b.engine.plan.range_ch1 == 10


# -- the stopped record ----------------------------------------------------------------


def stopped_bench(bench, *signals, **groups) -> Bench:
    b = bench(*signals)
    b.apply(**groups)
    b.run()
    b.device.seconds(0.05)
    b.until(lambda: b.frames)
    b.settle()
    b.engine.stop()
    b.until(lambda: b.states[-1] is RunState.STOPPED)
    return b


def test_stop_freezes_the_whole_buffer(bench):
    b = stopped_bench(bench, sine(1000))
    assert not b.device.streaming and b.engine.state is RunState.STOPPED
    assert b.frames[-1].seq == b.frames[-2].seq
    assert b.frames[-1].stream_time == b.frames[-2].stream_time
    whole, screen = b.frames[-1]["CH1"], b.frames[-2]["CH1"]
    assert len(whole.y) == round(0.05 * 24e6) and len(screen.y) == 24_064
    same = whole.slice(screen.t[0], screen.t[-1])
    np.testing.assert_allclose(same.y, screen.y, atol=1e-6)


def test_reprocess_with_other_settings(bench):
    b = stopped_bench(bench, sine(1000, phase=0.4))
    before = b.last
    b.apply(ch1={"probe": 10.0, "invert": True, "unit": "A", "deskew_s": 1e-6, "position_div": 2.0})
    b.apply(trigger={"level": 5.0})
    frame = b.engine.reprocess()
    trace = frame["CH1"]
    assert trace.unit == "A" and frame.triggered and frame.seq == before.seq
    # Inverted and times ten: the nearest rising crossing of 5 is where the input falls through -0.5.
    assert value_at(trace, 1e-6) == pytest.approx(5.0, abs=0.3)
    assert value_at(trace, 1e-5) > value_at(trace, -1e-5)
    assert abs(frame.stream_time - before.stream_time) <= 0.5e-3 + 1e-6
    assert b.device.starts == 1
    assert b.engine.reprocess().stream_time == frame.stream_time


def test_reprocess_moves_to_the_nearest_event_or_stays(bench):
    b = stopped_bench(bench, sine(1000))
    before = b.last.stream_time
    b.apply(trigger={"level": 1.0})
    moved = b.engine.reprocess()
    assert moved.triggered
    assert moved.stream_time - before == pytest.approx(math.asin(0.5) / (2000 * np.pi), abs=1e-6)
    b.apply(trigger={"level": 4.0})
    stays = b.engine.reprocess()
    assert not stays.triggered and stays.stream_time == pytest.approx(before, abs=1e-9)
    b.apply(trigger={"level": 0.0, "delay_s": 1e-3, "position": 0.1})
    late = b.engine.reprocess()
    assert late.stream_time - before == pytest.approx(1e-3, abs=1e-9)
    assert late.triggered


def test_reprocess_with_filter_coupling_and_mode(bench):
    b = stopped_bench(bench, lambda t: sine(1000, 1.0, 1.0)(t) + sine(1e6, 0.5)(t), trigger={"level": 1.0})
    b.apply(ch1={"coupling": Coupling.AC})
    b.settings.ch1.filter.kind, b.settings.ch1.filter.high_hz = FilterKind.LOWPASS, 50e3
    b.apply(trigger={"level": 0.0})
    trace = b.engine.reprocess()["CH1"].slice(-2e-3, 0.0)
    assert trace.y.mean() == pytest.approx(0, abs=0.02)
    assert trace.y.max() == pytest.approx(1.0, abs=0.05)
    b.apply(acquisition={"mode": AcqMode.HIRES}, timebase={"seconds_per_div": 1e-3})
    trace = b.engine.reprocess()["CH1"]
    assert trace.dt == pytest.approx(1e-6) and trace.enob_gain > 2


def test_reprocess_accumulates_again(bench):
    b = bench(noisy(sine(10_000), 0.04))
    b.apply(timebase={"seconds_per_div": 1e-5})
    b.run()
    b.device.seconds(0.01)
    b.until(lambda: b.frames)
    b.settle()
    b.engine.stop()
    b.apply(acquisition={"mode": AcqMode.AVERAGE, "average_count": 1000})
    frame = b.engine.reprocess()
    assert 95 <= frame.averages <= 100
    error = frame["CH1"].y - 2 * np.sin(2 * np.pi * 10_000 * frame["CH1"].t)
    assert np.diff(error).std() / math.sqrt(2) < 0.04 / 7


def test_record_survives_after_the_ring_has_moved_on(bench):
    """Stopped long after the only event: its samples are gone from the ring, but not lost."""
    b = bench(lambda t: 3.0 * (np.abs(t - 0.01) < 1e-4))
    b.apply(trigger={"level": 1.5})
    b.run()
    b.device.seconds(0.02)
    b.until(lambda: b.frames)
    for _ in range(3):
        b.device.seconds(0.3)
        b.settle()
    assert b.engine._store.ring.first > 0.02 * 24e6
    b.engine.stop()
    frame = b.engine.reprocess()
    assert frame.triggered and frame.stream_time == pytest.approx(0.0099, abs=1e-6)
    assert value_at(frame["CH1"], 5e-5) == pytest.approx(3.0, abs=0.05)


def test_stop_without_any_trigger_still_gives_the_data(bench):
    b = bench(sine(1000))
    b.apply(trigger={"level": 4.0})
    b.run()
    b.device.seconds(0.01)
    b.settle()
    b.engine.stop()
    assert not b.frames
    frame = b.engine.reprocess()
    assert not frame.triggered and len(frame["CH1"].y) == 240_000
    b.apply(trigger={"level": 0.0})
    assert b.engine.reprocess().triggered


def test_stopped_record_keeps_its_calibration_after_unplugging(bench):
    b = bench(lambda t: np.full(len(t), 1.0))
    b.device.calibration.offset["CH1"][1] = 10.0
    b.apply(trigger={"mode": TriggerMode.FREE})
    b.run()
    b.device.seconds(0.01)
    b.until(lambda: b.frames)
    b.engine.stop()
    expected = (np.rint(24.75) - 10) / 24.75
    assert b.engine.reprocess()["CH1"].y[0] == pytest.approx(expected, abs=1e-5)
    b.device.calibration.offset["CH1"][1] = 0.0  # calibrated anew: applies to the old data, too
    assert b.engine.reprocess()["CH1"].y[0] == pytest.approx(np.rint(24.75) / 24.75, abs=1e-5)
    b.engine.set_device(None)
    assert b.engine.reprocess()["CH1"].y[0] == pytest.approx(np.rint(24.75) / 24.75, abs=1e-5)


def test_nothing_to_reprocess(bench):
    b = bench(sine(1000))
    assert b.engine.reprocess() is None
    b.apply()
    b.run()
    assert b.engine.reprocess() is None
    b.engine.stop()
    assert b.engine.reprocess() is None


# -- settings --------------------------------------------------------------------------


def test_stream_restarts_only_for_the_hardware(bench):
    b = bench(sine(1000))
    b.apply()
    b.run()
    for groups in (
        {"trigger": {"level": 0.3}},
        {"trigger": {"position": 0.1}},
        {"ch1": {"position_div": 1.0}},
        {"ch1": {"volts_per_div": 2.0}},
        {"timebase": {"seconds_per_div": 2e-4}},
        {"acquisition": {"mode": AcqMode.HIRES}},
    ):
        b.apply(**groups)
        b.device.seconds(0.002)
        b.settle()
    assert b.device.starts == 1
    b.apply(ch1={"volts_per_div": 0.5})
    b.until(lambda: b.device.starts == 2)
    assert b.device.config.range_ch1 == 2


def test_a_turning_knob_does_not_restart_for_every_step(bench):
    b = bench(sine(1000))
    b.apply()
    b.run()
    started = time.perf_counter()
    for i in range(400):
        b.apply(ch1={"volts_per_div": (0.1, 0.2, 0.5, 1.0)[i % 4]})
    elapsed = time.perf_counter() - started
    assert elapsed / 400 < budget(0.003)
    b.apply(ch1={"volts_per_div": 0.2})
    b.until(lambda: b.device.config.range_ch1 == 5 and b.device.streaming)
    assert b.device.starts <= 3 + elapsed / 0.04
    assert b.engine.plan.range_ch1 == 5


def test_settings_are_copied(bench):
    b = bench(sine(1000))
    b.apply(trigger={"level": 0.5})
    b.settings.trigger.level = 9.0
    assert b.engine.settings.trigger.level == 0.5


def test_position_can_be_dragged_while_a_long_record_fills(bench):
    """Each change must not throw away the part of the record that is already there."""
    b = bench(sine(3))
    b.apply(timebase={"seconds_per_div": 0.05})
    b.run()
    for i in range(40):
        b.device.seconds(0.03)
        b.apply(trigger={"position": 0.3 + 0.001 * (i % 50)})
        time.sleep(0.003)
    b.settle()
    assert b.frames


# -- math trigger ----------------------------------------------------------------------


def test_math_channel_as_trigger_source(bench):
    seen = []

    def evaluate(expression, traces):
        seen.append((expression, tuple(sorted(traces))))
        if expression == "MATH1 * 2":
            return Trace("x", traces["MATH1"].y * 2, traces["MATH1"].dt)
        assert expression == "CH1 - CH2"
        return Trace("x", traces["CH1"].y - traces["CH2"].y, traces["CH1"].dt)

    b = bench(sine(1000), sine(1000, 1.0, phase=0.5), math_evaluator=evaluate)
    b.settings.math[0].expression, b.settings.math[2].expression = "CH1 - CH2", "MATH1 * 2"
    b.apply(trigger={"source": "MATH3", "level": 3.0})
    b.run()
    b.device.seconds(0.02)
    b.until(lambda: b.frames)
    trace = b.frames[0]["CH1"]
    assert value_at(trace, 0) == pytest.approx(1.0, abs=0.05)  # 2 * (3 * sin) = 3
    assert ("MATH1 * 2", ("CH1", "CH2", "MATH1")) in seen


def test_math_trigger_with_the_real_evaluator(bench):
    b = bench(sine(1000), sine(1000, 1.0, phase=0.5))
    b.settings.math[0].expression = "CH1 - CH2"
    b.apply(trigger={"source": "MATH1", "level": 1.5})
    b.run()
    b.device.seconds(0.02)
    b.until(lambda: b.frames)
    assert value_at(b.frames[0]["CH1"], 0) == pytest.approx(1.0, abs=0.05)


def test_broken_math_is_reported_once_and_auto_mode_goes_on(bench):
    b = bench(sine(1000))
    b.settings.math[0].expression = "MATH1 + CH1"
    b.apply(trigger={"source": "MATH1", "mode": TriggerMode.AUTO})
    b.run()
    b.device.seconds(0.2)
    b.until(lambda: b.frames)
    b.device.seconds(0.2)
    b.settle()
    assert len(b.errors) == 1 and not b.last.triggered


# -- device errors ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "state"),
    [(DeviceError("bad"), RunState.ERROR), (DeviceDisconnected("gone"), RunState.DISCONNECTED)],
)
def test_device_error_is_reported_once(bench, error, state):
    b = bench(sine(1000))
    b.apply()
    b.run()
    b.device.seconds(0.01)
    b.until(lambda: b.frames)
    report = b.device.on_error
    report(error)
    report(DeviceError("second"))
    b.until(lambda: b.engine.state is state and b.errors)
    b.until(lambda: b.states[-1] is state)
    assert b.errors == [error] and not b.device.streaming
    report(DeviceError("late"))
    time.sleep(0.03)
    assert b.errors == [error]
    assert b.engine.reprocess() is not None  # the data are still there
    b.run()  # and it can be started again
    b.until(lambda: b.device.starts == 2)
    assert b.engine.state is RunState.ARMED


def test_failing_start(bench):
    b = bench(sine(1000))
    b.device.fail_start = DeviceError("no")
    b.engine.run()
    b.until(lambda: b.errors)
    b.until(lambda: b.states[-1] is RunState.ERROR)
    b.device.fail_start = OSError("odd")
    b.engine.run()
    b.until(lambda: len(b.errors) == 2)
    assert isinstance(b.errors[1], DeviceError) and "odd" in str(b.errors[1])


def test_without_a_device(bench):
    b = bench()
    b.engine.set_device(None)
    assert b.engine.state is RunState.DISCONNECTED
    for call in (b.engine.run, b.engine.single, b.engine.force_trigger):
        with pytest.raises(DeviceNotFound):
            call()
    with pytest.raises(DeviceNotFound):
        b.engine.call_device(lambda d: d)
    b.engine.stop()
    b.engine.update_settings(b.settings)
    assert b.engine.plan.sample_rate == 12e6 or b.engine.plan.sample_rate == 24e6


def test_changing_the_device_releases_the_old_one(bench):
    b = bench(sine(1000))
    b.apply()
    b.run()
    other = FakeDevice(sine(1000))
    b.engine.set_device(other)
    assert not b.device.streaming and b.engine.state is RunState.STOPPED
    b.engine.run()
    b.until(lambda: other.streaming)
    b.engine.set_device(None)
    assert not other.streaming


def test_call_device_pauses_the_stream(bench):
    b = bench(sine(1000))
    b.apply()
    assert b.engine.call_device(lambda d: d.info.model) == "Fake"
    b.run()
    was_streaming = b.engine.call_device(lambda d: d.streaming)
    assert was_streaming is False
    b.until(lambda: b.device.starts == 2 and b.device.streaming)
    with pytest.raises(ZeroDivisionError):
        b.engine.call_device(lambda d: 1 / 0)
    assert b.engine.running


# -- callbacks and threads -------------------------------------------------------------


def test_callbacks_may_call_the_engine(bench):
    b = bench(sine(1000))
    b.apply()
    done = threading.Event()
    calls = []

    def on_frame(frame: Frame) -> None:
        calls.append(frame)
        if len(calls) == 1:
            b.apply(trigger={"level": 0.5})
            assert b.engine.call_device(lambda d: d.info.model) == "Fake"
        elif len(calls) == 2:
            b.engine.stop()
            assert b.engine.state is RunState.STOPPED
            assert b.engine.reprocess() is not None
            done.set()

    b.engine._on_frame = on_frame
    b.run()
    deadline = time.monotonic() + 5
    while not done.is_set() and time.monotonic() < deadline:
        b.device.seconds(0.01)
        time.sleep(0.005)
    assert done.is_set()
    b.until(lambda: b.states[-1] is RunState.STOPPED)


def test_stop_in_a_frame_tap_keeps_the_frame_that_caused_it(bench):
    """Mask test with stop on failure: many events are handled in one go."""
    b = bench(lambda t: sine(1000)(t) + 2.0 * (np.abs(t - 0.01325) < 2e-5))
    b.apply()
    failed = []

    def test_mask(frame: Frame) -> None:
        if frame["CH1"].y.max() > 3.0 and not failed:
            failed.append(frame)
            b.engine.stop()

    b.engine.add_frame_tap(test_mask)
    b.run()
    for _ in range(20):
        b.device.seconds(0.002)
        time.sleep(0.01)
    b.until(lambda: b.engine.state is RunState.STOPPED and b.frames)
    assert failed
    assert b.last.stream_time == failed[0].stream_time and b.last.seq == failed[0].seq


def test_stop_from_the_reader_thread_does_not_deadlock(bench):
    b = bench(sine(1000), speed=1.0)
    b.apply()

    def tap(samples, discontinuity, plan):
        b.engine.stop()

    b.engine.add_stream_tap(tap)
    b.engine.run()
    b.until(lambda: RunState.STOPPED in b.states[2:] or b.engine.state is RunState.STOPPED)


def test_stream_tap_sees_every_sample(bench):
    b = bench(sine(1000), sine(300))
    b.apply()
    pieces, broken = [], []

    def failing(samples, discontinuity, plan):
        broken.append(1)
        raise RuntimeError("tap")

    remove = b.engine.add_stream_tap(lambda s, d, p: pieces.append((s.copy(), d, p.sample_rate)))
    b.engine.add_stream_tap(failing)
    b.run()
    for _ in range(5):
        b.device.push(1000)
    b.device.push(1000, skip=10)
    assert [d for _, d, _ in pieces] == [True, False, False, False, False, True]
    data = np.concatenate([s for s, _, _ in pieces])
    np.testing.assert_array_equal(data[:5000], b.device.raw(0, 5000))
    assert pieces[0][2] == 12e6
    assert broken == [1]  # removed after its first failure
    remove()
    b.device.push(1000)
    assert len(pieces) == 6
    refused = []

    def pausing(samples, discontinuity, plan):
        try:
            b.engine.call_device(lambda d: None)
        except RuntimeError as exc:
            refused.append(exc)

    b.engine.add_stream_tap(pausing)
    b.device.push(1000)
    assert refused


def test_failing_frame_callback_does_not_stop_the_engine(bench):
    b = bench(sine(1000))
    b.apply()
    count = []

    def on_frame(frame):
        count.append(1)
        raise RuntimeError("consumer")

    b.engine._on_frame = on_frame
    b.run()
    for _ in range(4):
        b.device.seconds(0.01)
        time.sleep(0.03)
    b.until(lambda: len(count) >= 2)
    assert b.engine.running


def test_concurrent_control_from_many_threads(bench):
    b = bench(sine(1000), speed=1.0)
    b.apply(timebase={"seconds_per_div": 1e-3, "sample_rate": 1e6})
    stop = time.monotonic() + 0.8

    def work(seed: int) -> None:
        rng = np.random.default_rng(seed)
        settings = ScopeSettings()
        settings.ch2.enabled = False
        while time.monotonic() < stop:
            action = rng.integers(0, 7)
            if action == 0:
                b.engine.run()
            elif action == 1:
                b.engine.stop()
            elif action == 2:
                b.engine.single()
            elif action == 3:
                b.engine.force_trigger()
            elif action == 4:
                b.engine.reprocess()
            else:
                settings.trigger.level = float(rng.random())
                settings.ch1.volts_per_div = float(rng.choice([0.2, 0.5, 1.0]))
                settings.timebase.sample_rate = float(rng.choice([1e6, 5e5]))
                b.engine.update_settings(settings)
            _ = b.engine.statistics
            time.sleep(float(rng.random()) * 0.01)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
        assert not t.is_alive()
    b.engine.stop()
    assert b.engine.state is RunState.STOPPED and not b.device.streaming
    assert not b.errors


def test_close_twice_and_from_a_callback():
    engine = AcquisitionEngine(lambda f: None, lambda s: engine.close(), lambda e: None)
    engine.set_device(FakeDevice())
    engine._thread.join(5)
    assert not engine._thread.is_alive()
    engine.close()
    engine.stop()  # harmless
    with pytest.raises(RuntimeError):
        engine.run()


# -- statistics and limits -------------------------------------------------------------


def test_real_time_stream_is_shown_at_no_more_than_60_fps(bench):
    b = bench(sine(5000), speed=1.0)
    b.apply(timebase={"seconds_per_div": 1e-4, "sample_rate": 2e6})
    b.run()
    b.until(lambda: b.engine.statistics.frames > 25, timeout=10)
    s = b.engine.statistics
    assert 5 < s.fps <= 63
    assert s.triggers_per_second == pytest.approx(5000, rel=0.02)
    assert s.link_quality == 0.75
    assert 0 < s.buffer_fill <= 1 and s.backlog_s < 1.0 and s.gaps == 0
    seqs = [f.seq for f in b.frames]
    assert seqs == sorted(set(seqs))
    b.engine.max_fps = 10
    n, started = s.frames, time.perf_counter()
    time.sleep(0.5)
    assert b.engine.statistics.frames - n <= 10 * (time.perf_counter() - started) + 2


def test_far_too_many_triggers_do_not_block_the_engine(bench):
    b = bench(sine(5e6), speed=0.5)
    b.apply(timebase={"seconds_per_div": 1e-7})
    b.run()
    b.until(lambda: len(b.frames) > 10, timeout=10)
    assert b.engine.statistics.triggers_per_second == pytest.approx(5e6, rel=0.02)


# -- history ---------------------------------------------------------------------------


def make_frame(seq: int, n: int = 10) -> Frame:
    return Frame(seq, {"CH1": Trace("CH1", np.zeros(n, np.float32), 1e-6)}, 1e6)


def test_history_depth_index_and_search():
    history = FrameHistory(3)
    for i in range(5):
        history.add(make_frame(i))
    assert len(history) == 3 and [f.seq for f in history] == [2, 3, 4]
    assert history[0].seq == 2 and history[-1].seq == 4 and [f.seq for f in history[1:]] == [3, 4]
    assert history.find(lambda f: f.seq >= 3) == 1
    assert history.find(lambda f: f.seq < 4, -1, reverse=True) == 1
    assert history.find(lambda f: f.seq > 9) is None
    assert history.search(lambda f: f.seq != 3) == [0, 2]
    history.depth = 1
    assert [f.seq for f in history] == [4]
    history.clear()
    assert len(history) == 0 and history.nbytes == 0
    assert history.find(lambda f: True, -1, reverse=True) is None
    with pytest.raises(IndexError):
        history[0]


def test_history_memory_limit():
    history = FrameHistory(100, max_bytes=1000)
    frame = make_frame(0, 100)
    assert frame_bytes(frame) == 400
    for i in range(5):
        history.add(make_frame(i, 100))
    assert len(history) == 2 and history.nbytes == 800
    history.add(make_frame(9, 1000))
    assert [f.seq for f in history] == [9]  # the newest one always stays
    history.max_bytes = 10
    assert len(history) == 1


def test_clear_empties_history_and_accumulators(bench):
    b = bench(sine(10_000))
    b.apply(timebase={"seconds_per_div": 1e-5}, acquisition={"mode": AcqMode.AVERAGE})
    b.run()
    b.device.seconds(0.02)
    b.settle()
    assert len(b.engine.history) and b.engine.statistics.averages
    b.engine.clear()
    b.until(lambda: b.engine.statistics.averages == 0)
    assert len(b.engine.history) == 0


# -- with the colleagues' devices ------------------------------------------------------


def test_demo_device():
    demo = pytest.importorskip("scopestudio.device.demo")
    device = demo.DemoDevice()
    device.open()
    frames, errors = [], []
    engine = AcquisitionEngine(frames.append, lambda s: None, errors.append)
    try:
        device.set_signal("CH1", "sine", frequency=1000.0, amplitude=1.0, offset=0.0)
        engine.set_device(device)
        settings = ScopeSettings()
        settings.ch2.enabled = False
        settings.timebase.seconds_per_div = 1e-4
        settings.timebase.sample_rate = 1e6
        engine.update_settings(settings)
        engine.run()
        deadline = time.monotonic() + 5
        while sum(f.triggered for f in frames) < 5 and time.monotonic() < deadline:
            time.sleep(0.01)
        engine.stop()
    finally:
        engine.close()
        device.close()
    assert not errors
    trace = [f for f in frames if f.triggered][-1]["CH1"]
    assert value_at(trace, 0) == pytest.approx(0, abs=0.1)
