# SPDX-License-Identifier: GPL-3.0-or-later
"""Demo device: front-end model, pacing, block mode, EEPROM and scenarios."""

from __future__ import annotations

import itertools
import math
import threading
import time
from collections.abc import Callable

import numpy as np
import pytest

from scopestudio.core.types import ScopeSettings, Trace, to_dict
from scopestudio.device import demo, protocol
from scopestudio.device.base import COUNTS_PER_VOLT, RANGES, DeviceConfig, DeviceError
from scopestudio.device.demo import SCENARIOS, DemoDevice
from scopestudio.device.siggen import PAIRS, SIGNALS
from timing import budget

BOTH = ("CH1", "CH2")


class Recorder:
    """Collects a stream until ``count`` samples have arrived."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.chunks: list[np.ndarray] = []
        self.flags: list[bool] = []
        self.errors: list[DeviceError] = []
        self.full = threading.Event()
        self._total = 0

    def on_data(self, samples: np.ndarray, discontinuity: bool) -> None:
        self.chunks.append(samples.copy())
        self.flags.append(discontinuity)
        self._total += len(samples)
        if self._total >= self.count:
            self.full.set()

    def on_error(self, error: DeviceError) -> None:
        self.errors.append(error)
        self.full.set()

    @property
    def data(self) -> np.ndarray:
        return np.concatenate(self.chunks)


@pytest.fixture
def device():
    d = DemoDevice(time_scale=math.inf, noise_lsb=0.0)
    d.open()
    yield d
    d.close()


def record(device: DemoDevice, config: DeviceConfig, count: int) -> Recorder:
    device.configure(config)
    recorder = Recorder(count)
    device.start(recorder.on_data, recorder.on_error)
    assert recorder.full.wait(10)
    device.stop()
    assert not recorder.errors
    return recorder


def volts(device: DemoDevice, raw: np.ndarray, channel: str, gain: int, rate: float) -> np.ndarray:
    cal = device.calibration
    return (raw - cal.zero(channel, gain, rate)) * cal.volts_per_count(channel, gain)


# --------------------------------------------------------------------------------------
# Streaming
# --------------------------------------------------------------------------------------


def test_stream_is_continuous_and_matches_the_signal(device: DemoDevice) -> None:
    device.set_signal("CH1", "sine", frequency=1234.5, amplitude=8)
    device.set_signal("CH2", "triangle", frequency=321, amplitude=3)
    recorder = record(device, DeviceConfig(1e6, BOTH, range_ch1=1, range_ch2=2), 100_000)
    assert recorder.flags[0] is True
    assert not any(recorder.flags[1:])
    assert all(c.dtype == np.uint8 and c.shape[1] == 2 for c in recorder.chunks)
    raw = recorder.data.astype(float)
    t = np.arange(len(raw)) / 1e6
    # Half a count of rounding, plus the fraction that is missing in the factory EEPROM.
    sine = 4 * np.sin(2 * np.pi * 1234.5 * t)
    error = volts(device, raw[:, 0], "CH1", 1, 1e6) - sine
    assert np.max(np.abs(error)) < 1.02 / COUNTS_PER_VOLT[1]
    triangle = 1.5 - 6 * np.abs((321 * t) % 1 - 0.5)
    error = volts(device, raw[:, 1], "CH2", 2, 1e6) - triangle
    assert np.max(np.abs(error)) < 1.02 / COUNTS_PER_VOLT[2]


def test_stream_time_runs_on_between_runs(device: DemoDevice) -> None:
    device.set_signal("CH1", "sine", frequency=1000, amplitude=8)
    first = record(device, DeviceConfig(100e3, ("CH1",)), 1234)
    second = record(device, DeviceConfig(100e3, ("CH1",)), 1000)
    n = len(first.data)
    expected = 4 * np.sin(2 * np.pi * 1000 * (n + np.arange(len(second.data))) / 100e3)
    got = volts(device, second.data[:, 0].astype(float), "CH1", 1, 100e3)
    np.testing.assert_allclose(got, expected, atol=1.1 / COUNTS_PER_VOLT[1])


def test_configure_returns_what_is_possible(device: DemoDevice) -> None:
    def applied(**kwargs) -> DeviceConfig:
        return device.configure(DeviceConfig(**kwargs))

    assert applied(sample_rate=24e6, channels=BOTH).sample_rate == 15e6
    assert applied(sample_rate=24e6, channels=("CH1",)).sample_rate == 24e6
    assert applied(sample_rate=48e6, channels=("CH1",), block=9000).block == 2048
    assert applied(sample_rate=1, channels=("CH1",)).sample_rate == 20e3
    assert applied(channels=("CH2",)).channels == BOTH
    assert applied(block=-5).block == 0
    for bad in (
        {"range_ch1": 3},
        {"range_ch2": 0},
        {"channels": ()},
        {"channels": ("CH3",)},
        {"sample_rate": float("nan")},
    ):
        with pytest.raises(DeviceError):
            applied(**bad)
    assert device.capabilities.sample_rates_1ch[-1] == 24e6
    assert device.capabilities.sample_rates_2ch[-1] == 12e6


def test_life_cycle() -> None:
    device = DemoDevice()
    with pytest.raises(DeviceError, match="not open"):
        device.configure(DeviceConfig())
    device.open()
    recorder = Recorder(1)
    device.start(recorder.on_data, recorder.on_error)
    assert device.streaming
    device.configure(DeviceConfig(sample_rate=2e6))  # stops the stream
    assert not device.streaming
    device.start(recorder.on_data, recorder.on_error)
    device.close()
    assert not device.streaming
    count = len(recorder.chunks)
    time.sleep(0.05)
    assert len(recorder.chunks) == count  # no callback after stop
    device.close()
    device.stop()
    assert device.info.is_demo
    with pytest.raises(ValueError, match="time_scale"):
        DemoDevice(time_scale=0)


def test_stop_from_the_callback_does_not_deadlock(device: DemoDevice) -> None:
    calls = []

    def on_data(samples: np.ndarray, discontinuity: bool) -> None:
        calls.append(len(samples))
        device.stop()

    device.configure(DeviceConfig(1e6))
    device.start(on_data, pytest.fail)
    deadline = time.monotonic() + 5
    while not calls or device.streaming:
        assert time.monotonic() < deadline
        time.sleep(0.005)
    time.sleep(0.05)
    assert len(calls) == 1


def test_failing_callback_is_reported(device: DemoDevice) -> None:
    errors: list[DeviceError] = []
    reported = threading.Event()

    def on_data(samples: np.ndarray, discontinuity: bool) -> None:
        raise RuntimeError("ring buffer is gone")

    def on_error(error: DeviceError) -> None:
        errors.append(error)
        reported.set()

    device.start(on_data, on_error)
    assert reported.wait(5)
    assert "ring buffer is gone" in str(errors[0])
    device.stop()
    assert not device.streaming


def test_block_mode(device: DemoDevice) -> None:
    device.set_signal("CH1", "ramp", frequency=50, amplitude=8, flyback=1e-5)
    recorder = record(device, DeviceConfig(1e6, ("CH1",), block=15_000), 60_000)
    starts = [i for i, flag in enumerate(recorder.flags) if flag]
    lengths = [sum(len(c) for c in recorder.chunks[a:b]) for a, b in itertools.pairwise(starts)]
    assert lengths[:3] == [15_000] * 3
    # The gap between two blocks: 1.5 ms plus the 4096 samples that the scope discards.
    y = volts(device, recorder.data[:, 0].astype(float), "CH1", 1, 1e6)
    phase = (y + 4) / 8 * 20_000  # position in the ramp in samples
    missing = (phase[15_000] - phase[14_999]) % 20_000
    assert missing == pytest.approx(5596, abs=300)
    assert np.sum(np.abs(np.diff(y[:15_000])) > 0.09) <= 2  # nothing but a flyback inside a block


@pytest.mark.parametrize(("rate", "channels"), [(100e3, BOTH), (24e6, ("CH1",)), (12e6, BOTH)])
def test_real_time_pace(rate: float, channels: tuple[str, ...]) -> None:
    device = DemoDevice()
    device.open()
    device.configure(DeviceConfig(rate, channels))
    recorder = Recorder(round(0.4 * rate))
    began = time.monotonic()
    device.start(recorder.on_data, recorder.on_error)
    assert recorder.full.wait(5)
    elapsed = time.monotonic() - began
    assert 0.39 <= elapsed < budget(1.0)  # never early; late only on a busy machine
    assert device.throughput == 1.0
    assert sum(recorder.flags) == 1
    device.close()


def test_time_scale() -> None:
    device = DemoDevice(time_scale=20)
    device.open()
    device.configure(DeviceConfig(50e3))
    recorder = Recorder(200_000)  # four seconds of stream time
    began = time.monotonic()
    device.start(recorder.on_data, recorder.on_error)
    assert recorder.full.wait(5)
    assert 0.19 <= time.monotonic() - began < 1.0
    device.close()


def test_slow_consumer_loses_samples_like_the_real_scope() -> None:
    device = DemoDevice(noise_lsb=0)
    device.open()
    device.set_signal("CH1", "ramp", frequency=0.25, amplitude=8, flyback=1e-5)
    device.configure(DeviceConfig(20e3, ("CH1",)))
    recorder = Recorder(12_000)

    def on_data(samples: np.ndarray, discontinuity: bool) -> None:
        if len(recorder.chunks) == 3:
            time.sleep(0.8)
        recorder.on_data(samples, discontinuity)

    device.start(on_data, recorder.on_error)
    while len(recorder.chunks) < 12:
        time.sleep(0.01)
    assert device.throughput < 0.95
    device.stop()
    assert sum(recorder.flags) == 2
    # The signal has moved on by the time that is missing.
    at = sum(len(c) for c in recorder.chunks[: recorder.flags.index(True, 1)])
    y = volts(device, recorder.data[:, 0].astype(float), "CH1", 1, 20e3)
    assert 0.75 < (y[at] - y[at - 1]) / 2 < 2  # the ramp rises by 2 V per second


# --------------------------------------------------------------------------------------
# Front end
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("gain", list(RANGES))
@pytest.mark.parametrize("rate", [1e6, 30e6])
def test_calibration_corrects_offset_and_gain(device: DemoDevice, gain: int, rate: float) -> None:
    level = 0.7 * RANGES[gain]
    channels = ("CH1",) if rate > 24e6 else BOTH
    config = DeviceConfig(rate, channels, range_ch1=gain, range_ch2=gain, block=20_000)
    for value in (0.0, level, -level):
        for channel in BOTH:
            device.set_signal(channel, "dc", voltage=value)
        raw = record(device, config, 10_000).data.astype(float)
        for column, channel in enumerate(channels):
            measured = volts(device, raw[:, column], channel, gain, rate).mean()
            assert measured == pytest.approx(value, abs=1.05 / COUNTS_PER_VOLT[gain])


def test_clipping_and_ranges(device: DemoDevice) -> None:
    device.set_signal("CH1", "sine", frequency=1000, amplitude=14)
    raw = record(device, DeviceConfig(1e6, ("CH1",)), 5000).data
    assert raw.min() == 0
    assert raw.max() == 255
    # A 5 V input drives the codes to the ends of the +-0.5 V range.
    raw = record(device, DeviceConfig(1e6, ("CH1",), range_ch1=10), 5000).data
    assert np.mean((raw == 0) | (raw == 255)) > 0.9


def test_noise_level() -> None:
    device = DemoDevice(time_scale=math.inf, noise_lsb=1.0)
    device.open()
    device.set_signal("CH1", "dc", voltage=0)
    device.set_signal("CH2", "dc", voltage=0)
    raw = record(device, DeviceConfig(1e6), 200_000).data.astype(float)
    # Rounding adds 1/12 LSB² of variance.
    assert raw.std(axis=0) == pytest.approx(math.sqrt(1 + 1 / 12), rel=0.03)
    assert abs(np.corrcoef(raw.T)[0, 1]) < 0.02
    device.close()


def test_bandwidth(device: DemoDevice) -> None:
    device.set_signal("CH1", "sine", frequency=20e6, amplitude=8)
    raw = record(device, DeviceConfig(48e6, ("CH1",)), 40_000).data[:2040, 0].astype(float)
    y = volts(device, raw, "CH1", 1, 48e6)
    # 20 MHz sampled at 48 MS/s repeats after 12 samples.
    amplitude = 2 * abs(np.mean(y * np.exp(-2j * np.pi * 20 / 48 * np.arange(len(y)))))
    assert amplitude == pytest.approx(4 / math.sqrt(2), rel=0.02)


def test_ac_coupling(device: DemoDevice) -> None:
    device.set_signal("CH1", "sine", frequency=1000, amplitude=2, offset=3)
    device.set_signal("CH2", "sine", frequency=1.5915, amplitude=6, offset=0)
    ac = record(device, DeviceConfig(20e3, BOTH, ac_ch1=True, ac_ch2=True), 100_000).data.astype(float)
    y = volts(device, ac[:, 0], "CH1", 1, 20e3)
    assert y[:200].mean() == pytest.approx(0, abs=0.03)  # settled from the first sample on
    assert y.max() == pytest.approx(1, abs=0.06)
    slow = volts(device, ac[-40_000:, 1], "CH2", 1, 20e3)
    assert (slow.max() - slow.min()) / 2 == pytest.approx(3 / math.sqrt(2), abs=0.06)  # corner at 1.6 Hz
    dc = record(device, DeviceConfig(20e3, BOTH), 2000).data.astype(float)
    assert volts(device, dc[:, 0], "CH1", 1, 20e3).mean() == pytest.approx(3, abs=0.05)


# --------------------------------------------------------------------------------------
# Generator control and EEPROM
# --------------------------------------------------------------------------------------


def test_signals_can_be_changed_while_running(device: DemoDevice) -> None:
    device.set_signal("CH1", "dc", voltage=-2)
    device.configure(DeviceConfig(1e6, ("CH1",)))
    recorder = Recorder(10_000)
    device.start(recorder.on_data, recorder.on_error)
    assert recorder.full.wait(5)
    device.set_signal("CH1", "dc", voltage=2)
    count = len(recorder.chunks)
    while len(recorder.chunks) < count + 3:
        time.sleep(0.001)
    device.stop()
    assert recorder.chunks[0].mean() < 100
    assert recorder.chunks[-1].mean() > 150


def test_signal_info_and_pairs(device: DemoDevice) -> None:
    device.set_signal("CH1", "sine", frequency=50)
    info = device.signal("CH1")
    assert (info.key, info.params["frequency"], info.pair) == ("sine", 50.0, False)
    assert info.params["amplitude"] == 2.0  # defaults are included
    device.set_pair("i2c", frequency=400e3)
    assert (device.signal("CH1").line, device.signal("CH2").line) == ("SCL", "SDA")
    assert device.signal("CH2").pair
    device.set_signal("CH2", "dc")
    assert device.signal("CH1").pair
    assert device.signal("CH2").key == "dc"
    for call in (
        lambda: device.set_signal("CH3", "sine"),
        lambda: device.set_signal("CH1", "nothing"),
        lambda: device.set_pair("sine"),
        lambda: device.set_signal("CH1", "sine", frequency=-1),
    ):
        with pytest.raises(ValueError):
            call()
    assert device.signal("CH1").key == "i2c"  # a refused change leaves the old signal


def test_calibration_output_drives_the_probe_compensation_signal(device: DemoDevice) -> None:
    device.set_signal("CH1", "probe_comp", compensation=10)
    device.set_signal("CH2", "sine")
    real = device.set_cal_frequency(3000)
    assert real == pytest.approx(2e6 / 666)
    assert device.signal("CH1").params == {"frequency": real, "compensation": 10.0}
    assert device.signal("CH2").params["frequency"] == 1000
    y = record(device, DeviceConfig(1e6, ("CH1",)), 200_000).data[:200_000, 0].astype(int)
    high = y > 150
    assert np.sum(high[1:] & ~high[:-1]) == pytest.approx(0.2 * real, abs=1.1)
    device.set_signal("CH2", "probe_comp")
    assert device.signal("CH2").params["frequency"] == real
    with pytest.raises(DeviceError):
        device.set_cal_frequency(float("nan"))


def test_eeprom(device: DemoDevice) -> None:
    image = device.read_eeprom(0, 256)
    assert image[:8].hex() == "c0b4042260000000"
    assert set(image[56:88]) == {0xFF}  # like a real one: no fine offsets from the factory
    assert device.calibration.source == "eeprom"
    assert device.calibration.offset["CH1"][10] == -6.0
    assert device.calibration.gain["CH2"][10] == pytest.approx(1.036, abs=0.001)
    for call in (
        lambda: device.write_eeprom(0, b"\0"),
        lambda: device.write_eeprom(7, bytes(4)),
        lambda: device.write_eeprom(250, bytes(10)),
        lambda: device.read_eeprom(200, 100),
        lambda: device.read_eeprom(-1, 4),
    ):
        with pytest.raises(DeviceError):
            call()
    device.write_eeprom(8, bytes([128 + 5]))  # CH1, 20 mV/div
    assert device.read_eeprom(8, 1) == bytes([133])
    device.close()
    device.open()
    assert device.calibration.offset["CH1"][10] == 5.0


# --------------------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------------------


def _unknown_keys(patch: dict, reference: dict, path: str = "") -> list[str]:
    found = []
    for key, value in patch.items():
        if key not in reference:
            found.append(path + key)
        elif isinstance(value, dict) and key not in ("options", "sources"):
            found += _unknown_keys(value, reference[key], f"{path}{key}.")
    return found


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenario_settings_are_valid(name: str, device: DemoDevice) -> None:
    scenario = SCENARIOS[name]
    assert scenario.description.endswith(".")
    assert scenario.group
    assert not _unknown_keys(scenario.settings, to_dict(ScopeSettings()))
    before = ScopeSettings()
    before.display.theme = "light"
    before.display.xy_mode = True
    before.device.has_ac_mod = True
    before.ch1.probe = 100.0
    settings = device.load_scenario(name, before)
    # Values of a wrong type or an unknown enum member would have been replaced by defaults.
    applied = to_dict(settings)
    for section, values in scenario.settings.items():
        if isinstance(values, dict):
            for key, value in values.items():
                if not isinstance(value, dict):
                    assert applied[section][key] == value, f"{section}.{key}"
    assert settings.display.theme == "light"
    assert settings.device.has_ac_mod
    assert settings.display.xy_mode == scenario.settings.get("display", {}).get("xy_mode", False)
    assert settings.ch1.probe == scenario.settings["ch1"].get("probe", 1.0)
    assert before.ch1.probe == 100.0  # the argument is not modified
    # Every trace fits the input range that its volts/div setting selects.
    for channel in settings.enabled_channels:
        source = device._sources[channel]
        span = max(float(source.period or 0.1), 1e-3)
        y = source.samples(0, 20_000, 20_000 / span)
        knob = settings.channel(channel).volts_per_div
        limit = 5.13 if knob >= 1 else 8 * knob
        if name != "Clipped sine":
            assert np.max(np.abs(y)) < limit


def _raw_traces(device: DemoDevice, settings: ScopeSettings, rate: float, seconds: float) -> dict[str, Trace]:
    count = round(rate * seconds)
    raw = record(device, DeviceConfig(rate, BOTH), count).data[:count].astype(float)
    return {
        ch: Trace(ch, volts(device, raw[:, i], ch, 1, rate) * settings.channel(ch).scale, 1 / rate)
        for i, ch in enumerate(BOTH)
    }


@pytest.mark.parametrize("name", [n for n, s in SCENARIOS.items() if s.settings.get("decoders")])
def test_scenario_decodes_without_errors(name: str) -> None:
    decoders = pytest.importorskip("scopestudio.decoders")
    device = DemoDevice(time_scale=math.inf)
    device.open()
    settings = device.load_scenario(name)
    (decoder,) = settings.decoders
    definition = decoders.REGISTRY.get(decoder.protocol)
    if definition is None:
        pytest.skip(f"no decoder {decoder.protocol}")
    assert set(decoder.options) <= {o.key for o in definition.options}
    assert set(decoder.sources) <= {line.key for line in definition.lines}
    span = float(device._sources["CH1"].period)
    rate = protocol.nearest_rate(min(12e6, 2.5e6 / span), device.capabilities.sample_rates_2ch)
    found = decoders.run_decoder(decoder, _raw_traces(device, settings, rate, 1.3 * span))
    device.close()
    assert len(found) > 3
    errors = [a.text for a in found if a.error and a.t_start > 0.02 * span and a.t_stop < 1.25 * span]
    if name == "UART parity error":
        assert any("arity" in e for e in errors)
    elif name == "I2C sensor":
        assert all("NACK" in e or "no answer" in e.lower() for e in errors)
    else:
        assert not errors


def test_all_definitions_run_on_the_device(device: DemoDevice) -> None:
    connect: list[Callable[[], None]] = [lambda k=k: device.set_signal("CH1", k) for k in SIGNALS]
    connect += [lambda k=k: device.set_pair(k) for k in PAIRS]
    for choose in connect:
        choose()
        recorder = record(device, DeviceConfig(200e3, BOTH), 4000)
        assert recorder.data.shape[1] == 2


def test_factory_eeprom_matches_the_simulated_errors() -> None:
    cal = protocol.decode_calibration(demo._factory_eeprom())
    for channel in BOTH:
        for gain in RANGES:
            assert abs(cal.offset[channel][gain] - demo._OFFSET[channel][gain]) <= 0.5
            assert abs(cal.offset_hs[channel][gain] - demo._OFFSET_HS[channel][gain]) <= 0.5
            assert abs(cal.gain[channel][gain] - demo._GAIN[channel][gain]) <= 0.001


@pytest.mark.parametrize(
    "name", [n for n, s in SCENARIOS.items() if s.settings["trigger"].get("mode") == "normal"]
)
def test_scenario_triggers(name: str) -> None:
    """Every scenario that waits for a trigger gets one, always at the same place of the pattern."""
    engine = pytest.importorskip("scopestudio.trigger.engine")
    device = DemoDevice(time_scale=math.inf)
    device.open()
    settings = device.load_scenario(name)
    span = float(device._sources["CH1"].period)
    rate = protocol.nearest_rate(min(12e6, 2.5e6 / span), device.capabilities.sample_rates_2ch)
    traces = _raw_traces(device, settings, rate, 2.1 * span)
    device.close()
    inputs = engine.TriggerInput(
        {key: trace.y for key, trace in traces.items()},
        1 / rate,
        {key: settings.channel(key).units_per_div for key in traces},
    )
    hits = engine.find_triggers(inputs, settings.trigger) / rate
    accepted = [hits[0]]
    for t in hits[1:]:
        if t - accepted[-1] >= settings.trigger.holdoff_s:
            accepted.append(t)
    if settings.trigger.type in ("pulse", "runt", "timeout", "slope", "serial"):
        assert np.diff(hits) == pytest.approx(span, abs=2 / rate + 1e-6)  # the event, once per period
    if name not in ("MIDI", "SENT pressure sensor", "Infrared remote (RC-5)"):  # several messages per period
        assert accepted[1] - accepted[0] == pytest.approx(span, abs=2 / rate + 1e-6)


def test_scenarios_use_existing_measurements_and_windows() -> None:
    measurements = pytest.importorskip("scopestudio.dsp.measurements")
    spectrum = pytest.importorskip("scopestudio.dsp.spectrum")
    for scenario in SCENARIOS.values():
        settings = scenario.apply_to(ScopeSettings())
        for request in settings.measurements:
            definition = measurements.REGISTRY[request.kind]
            assert definition.two_channel == bool(request.source2), request.kind
        assert settings.spectrum.window in spectrum.WINDOWS
