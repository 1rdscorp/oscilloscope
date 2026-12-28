# SPDX-License-Identifier: GPL-3.0-or-later
"""Auto-set on a fake device that delivers known signals faster than real time."""

import math
import threading
import time

import numpy as np
import pytest

from scopestudio.acquisition.autoset import (
    AutosetResult,
    ChannelFinding,
    autoset,
    choose_settings,
    run_autoset,
    unalias,
)
from scopestudio.acquisition.engine import AcquisitionEngine
from scopestudio.core.types import (
    SECONDS_PER_DIV,
    VOLTS_PER_DIV,
    AcqMode,
    ChannelSettings,
    Coupling,
    RunState,
    ScopeSettings,
    TriggerMode,
    TriggerType,
)
from scopestudio.device.base import DeviceDisconnected, DeviceError
from test_acquisition_engine import FakeDevice, Signal, quiet, sine, square
from timing import budget


class FastDevice(FakeDevice):
    """Delivers as fast as it can, with a real scope's noise of about one count."""

    sigma = 0.002

    def __init__(self, ch1: Signal = quiet, ch2: Signal = quiet) -> None:
        rng = np.random.default_rng(11)
        noise = rng.standard_normal(1 << 16) * self.sigma

        def noisy(signal: Signal) -> Signal:
            return lambda t: signal(t) + np.resize(noise, len(t))

        super().__init__(noisy(ch1), noisy(ch2))

    def start(self, on_data, on_error) -> None:
        super().start(on_data, on_error)
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def _pump(self) -> None:
        while not self.halt.is_set():
            self.push(1 << 17)


def run(ch1: Signal = quiet, ch2: Signal = quiet, settings: ScopeSettings | None = None) -> AutosetResult:
    device = FastDevice(ch1, ch2)
    device.configure(device.config)
    before = settings or ScopeSettings()
    copy = before.copy()
    started = time.perf_counter()
    result = run_autoset(device, before)
    assert time.perf_counter() - started < budget(2.0)
    assert not device.streaming
    assert before == copy  # the input is not changed
    return result


def visible(channel: ChannelSettings, volts_low: float, volts_high: float) -> tuple[float, float]:
    """Screen positions in divisions of two voltages at the BNC."""
    y = sorted(v * channel.scale + channel.unit_offset for v in (volts_low, volts_high))
    return tuple(v / channel.units_per_div + channel.position_div for v in y)


def periods(settings: ScopeSettings, frequency: float) -> float:
    return 10 * settings.timebase.seconds_per_div * frequency


@pytest.mark.parametrize("frequency", [10.0, 50.0, 1e3, 33e3, 1e6, 4.4e6])
def test_sine_fills_the_screen(frequency):
    result = run(sine(frequency, 1.7))
    s = result.settings
    assert result.signal_found
    assert result.channels["CH1"].frequency == pytest.approx(frequency, rel=0.02)
    assert 1.9 <= periods(s, frequency) <= 4.8
    assert (s.ch1.enabled, s.ch2.enabled) == (True, False)
    low, high = visible(s.ch1, -1.7, 1.7)
    assert 2 <= high <= 3.6 and -3.6 <= low <= -2
    assert s.trigger.source == "CH1" and s.trigger.level == pytest.approx(0, abs=0.1)


def test_logic_signal_is_centred_with_the_zero_line_on_the_screen():
    s = run(square(9600.0, 0.0, 4.9)).settings
    low, high = visible(s.ch1, 0.0, 4.9)
    assert -4 <= low < high <= 4 and high - low >= 3
    assert abs(low + high) < 0.3
    assert abs(s.ch1.position_div) <= 4
    assert s.trigger.level == pytest.approx(2.45, abs=0.1)
    assert (s.trigger.type, s.trigger.mode) == (TriggerType.EDGE, TriggerMode.AUTO)


def test_two_channels_share_the_screen():
    s = run(square(5000.0, 0.0, 3.3), sine(1000.0, 0.25)).settings
    low1, high1 = visible(s.ch1, 0.0, 3.3)
    low2, high2 = visible(s.ch2, -0.25, 0.25)
    assert 0 <= low1 < high1 <= 4
    assert -4 <= low2 < high2 <= 0
    assert s.trigger.source == "CH2"  # the slower one
    assert s.trigger.level == pytest.approx(0.0, abs=0.03)
    assert 1.9 <= periods(s, 1000.0) <= 4.8


def test_only_the_second_channel_has_a_signal():
    s = run(quiet, sine(400.0)).settings
    assert (s.ch1.enabled, s.ch2.enabled) == (False, True)
    assert s.trigger.source == "CH2"


def test_equal_frequencies_trigger_on_the_first_channel():
    s = run(sine(1000.0), sine(1000.0, phase=0.2)).settings
    assert s.trigger.source == "CH1"


def test_no_signal_gives_defaults_and_says_so():
    before = ScopeSettings()
    before.ch2.enabled = False
    before.ch1.volts_per_div, before.ch1.position_div = 0.01, 3.0
    result = run(settings=before)
    s = result.settings
    assert not result.signal_found
    assert (s.ch1.enabled, s.ch2.enabled) == (True, False)
    assert (s.ch1.volts_per_div, s.ch1.position_div, s.timebase.seconds_per_div) == (1.0, 0.0, 1e-3)
    assert s.trigger.level == 0.0


def test_no_signal_with_all_channels_off_enables_one():
    before = ScopeSettings()
    before.ch1.enabled = before.ch2.enabled = False
    assert run(settings=before).settings.enabled_channels == ("CH1",)


def test_direct_voltage():
    result = run(lambda t: np.full(len(t), 1.5))
    s = result.settings
    assert result.signal_found and result.channels["CH1"].kind == "dc"
    line, _ = visible(s.ch1, 1.5, 1.5)
    assert 1 <= line <= 3.5 and s.ch1.position_div == 0  # zero line in the middle
    s = run(lambda t: np.full(len(t), -4.0)).settings
    assert -3.5 <= visible(s.ch1, -4.0, -4.0)[0] <= -1


def test_small_signal_in_noise():
    result = run(sine(1000.0, 0.008))
    s = result.settings
    assert result.channels["CH1"].frequency == pytest.approx(1000, rel=0.02)
    assert s.ch1.volts_per_div <= 0.02


def test_slower_than_the_measurement():
    result = run(sine(3.0))
    assert result.signal_found and result.channels["CH1"].frequency == 0
    assert result.settings.timebase.seconds_per_div == 0.1


@pytest.mark.parametrize("frequency", [7.3e6, 10e6, 15.3e6])
def test_signals_above_the_nyquist_frequency(frequency):
    s = run(sine(frequency, 1.0))
    assert s.channels["CH1"].frequency == pytest.approx(frequency, rel=0.01)
    assert 1.5 <= periods(s.settings, frequency) <= 5


def test_unalias():
    def seen(f, rate):
        return abs(f - round(f / rate) * rate)

    for f in (1e6, 7e6, 11.9e6, 17.7e6, 25.1e6):
        assert unalias(seen(f, 12e6), 12e6, seen(f, 10e6), 10e6) == pytest.approx(f, rel=1e-9)
    assert unalias(1000.0, 12e6, 1000.4, 10e6) == 1000.0
    assert unalias(1.234e6, 12e6, 4.9e6, 10e6) == 1.234e6  # nothing explains this pair


def test_overloaded_input():
    result = run(sine(1000.0, 8.0))
    assert result.signal_found
    assert result.settings.ch1.volts_per_div == 2.0


def test_ripple_on_a_supply_with_ac_coupling():
    before = ScopeSettings()
    before.ch1.coupling = Coupling.AC
    result = run(sine(10e3, 0.1, 3.0), settings=before)
    s = result.settings
    assert s.ch1.coupling is Coupling.AC
    assert s.ch1.volts_per_div in (0.05, 0.1)
    assert s.ch1.position_div == 0 and s.trigger.level == 0
    assert result.channels["CH1"].frequency == pytest.approx(10e3, rel=0.02)


def test_probe_unit_and_inversion_are_kept():
    before = ScopeSettings()
    before.ch1.probe, before.ch1.unit, before.ch1.label = 10.0, "A", "coil"
    before.ch1.unit_per_volt, before.ch1.unit_offset, before.ch1.invert = 0.5, 2.0, True
    before.ch1.coupling, before.ch1.hw_range = Coupling.GND, 1
    s = run(sine(1000.0, 0.4, 0.5), settings=before).settings
    c = s.ch1
    assert (c.probe, c.unit, c.label, c.unit_per_volt, c.invert) == (10.0, "A", "coil", 0.5, True)
    assert (c.coupling, c.hw_range) == (Coupling.DC, 0)
    low, high = visible(c, 0.1, 0.9)
    assert abs(low + high) < 0.4 and 2.7 <= high - low <= 7
    assert s.trigger.level == pytest.approx(-0.5 * 5 + 2.0, abs=0.2)


def test_other_settings_are_reset_or_kept():
    before = ScopeSettings()
    before.acquisition.mode, before.acquisition.segments = AcqMode.AVERAGE, 10
    before.timebase.sample_rate, before.timebase.record_length = 1e6, 5000
    before.timebase.roll, before.trigger.delay_s, before.trigger.holdoff_s = "on", 1.0, 1.0
    before.display.theme = "light"
    s = run(sine(1000.0), settings=before).settings
    assert (s.acquisition.mode, s.acquisition.segments) == (AcqMode.SAMPLE, 1)
    assert (s.timebase.sample_rate, s.timebase.record_length, s.timebase.roll) == (0, 0, "auto")
    assert (s.trigger.delay_s, s.trigger.holdoff_s, s.trigger.position) == (0, 0, 0.5)
    assert s.display.theme == "light"


def test_steps_are_those_of_the_knobs():
    for frequency in np.geomspace(10, 20e6, 60):
        for amplitude in (0.004, 0.03, 0.7, 5.0):
            found = {"CH1": ChannelFinding("signal", -amplitude, amplitude, float(frequency))}
            s = choose_settings(ScopeSettings(), found)
            assert s.timebase.seconds_per_div in SECONDS_PER_DIV and s.ch1.volts_per_div in VOLTS_PER_DIV
            assert not math.isnan(s.trigger.level)


def test_device_problems_are_reported():
    class Silent(FastDevice):
        def _pump(self):
            pass

    with pytest.raises(DeviceError):
        run_autoset(Silent(), ScopeSettings())

    class Broken(FastDevice):
        def _pump(self):
            self.on_error(DeviceDisconnected("gone"))

    with pytest.raises(DeviceDisconnected):
        run_autoset(Broken(), ScopeSettings())


def test_running_engine_shows_the_signal_afterwards():
    frames, states = [], []
    engine = AcquisitionEngine(frames.append, states.append, lambda e: None)
    device = FakeDevice(sine(2000.0, 0.3, 1.0), quiet, speed=1.0)
    try:
        engine.set_device(device)
        settings = ScopeSettings()
        settings.timebase.seconds_per_div = 1e-6
        engine.update_settings(settings)
        engine.run()
        started = time.perf_counter()
        new = autoset(engine, settings)
        assert time.perf_counter() - started < budget(2.0)
        assert engine.running  # it goes on with the old settings until told otherwise
        engine.update_settings(new)
        deadline = time.monotonic() + 5
        while not (frames and frames[-1].triggered and frames[-1].settings.trigger.level > 0.5):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        trace = frames[-1]["CH1"].slice(-5e-4, 5e-4)
        assert trace.y.max() == pytest.approx(1.3, abs=0.05)
        assert trace.y.min() == pytest.approx(0.7, abs=0.05)
        engine.stop()
        assert engine.state is RunState.STOPPED
        assert autoset(engine, settings).timebase == new.timebase  # works while stopped, too
    finally:
        engine.close()


def test_demo_device():
    demo = pytest.importorskip("scopestudio.device.demo")
    device = demo.DemoDevice()
    device.open()
    try:
        device.set_signal("CH1", "sine", frequency=2000.0, amplitude=0.5, offset=0.0)
        device.set_signal("CH2", "dc", voltage=0.0)
        started = time.perf_counter()
        result = run_autoset(device, ScopeSettings())
        assert time.perf_counter() - started < budget(2.0)
    finally:
        device.close()
    assert result.channels["CH1"].frequency == pytest.approx(2000, rel=0.02)
    assert 1.9 <= periods(result.settings, 2000) <= 4.8
