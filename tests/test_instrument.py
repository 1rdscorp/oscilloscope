# SPDX-License-Identifier: GPL-3.0-or-later
"""The headless instrument on the demo device and on the emulated scope."""

import math
import threading
import time

import pytest

from scopestudio.core import types as T
from scopestudio.device.demo import SCENARIOS, DemoDevice
from scopestudio.instrument import Instrument


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("SCOPESTUDIO_HOME", str(tmp_path))


@pytest.fixture
def scope():
    instrument = Instrument()
    device = DemoDevice()
    device.set_signal("CH1", "sine", frequency=1000.0, amplitude=2.0)
    instrument.connect(device)
    yield instrument
    instrument.close()


def wait_until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_capture_and_measure(scope):
    scope.device.set_signal("CH1", "sine", frequency=1000.0, amplitude=2.0)
    scope.update_many({"ch1.volts_per_div": 0.5, "timebase.seconds_per_div": 5e-4})
    result = scope.capture(timeout=5)
    assert result.frame.triggered
    assert scope.measure("freq") == pytest.approx(1000, rel=1e-3)
    assert scope.measure("vrms") == pytest.approx(1 / math.sqrt(2), rel=0.03)
    assert scope.state is T.RunState.STOPPED


def test_stopped_record_follows_settings(scope):
    scope.device.set_signal("CH1", "sine", frequency=1000.0, amplitude=2.0)
    scope.capture()
    before = scope.measure("vpp")
    scope.update("ch1.probe", 10.0)
    assert wait_until(lambda: scope.measure("vpp") == pytest.approx(10 * before, rel=1e-3))
    scope.update_many({"math.0.enabled": True, "math.0.expression": "CH1 * 2"})
    assert wait_until(lambda: "MATH1" in scope.last.frame.traces)


def test_statistics_count_a_frame_once(scope):
    scope.update("measurements", [T.MeasurementRequest("vpp", "CH1")])
    result = scope.capture()
    assert result.measurements[0].stats.count == 1
    scope.reprocess()
    time.sleep(0.2)
    assert scope.last.measurements[0].stats.count == 1


def test_update_rejects_nonsense(scope):
    for path, value, error in (
        ("ch1.nonsense", 1, KeyError),
        ("ch3.probe", 1, KeyError),
        ("trigger.type", "wrong", ValueError),
        ("ch1.probe", float("nan"), ValueError),
        ("ch1.enabled", 1, ValueError),
        ("math.9.enabled", True, KeyError),
        ("ch1.__class__", 1, KeyError),
    ):
        with pytest.raises(error):
            scope.update(path, value)


def test_mask_counts_every_trigger_and_stops_on_failure(scope):
    scope.device.set_signal("CH1", "square", frequency=1000.0, amplitude=2.0)
    scope.capture()
    scope.mask_from_current()
    scope.update("mask.enabled", True)
    scope.run()
    assert wait_until(lambda: scope.mask_counters.passed > 5)
    assert scope.mask_counters.failed == 0
    failures = []
    scope.subscribe("mask_fail", failures.append)
    scope.update("mask.stop_on_fail", True)
    scope.device.set_signal("CH1", "square", frequency=1000.0, amplitude=4.0)
    assert wait_until(lambda: scope.state is T.RunState.STOPPED)
    assert scope.mask_counters.failed >= 1 and failures


def test_observer_errors_do_not_stop_the_others(scope):
    seen = threading.Event()
    scope.subscribe("result", lambda result: 1 / 0)
    scope.subscribe("result", lambda result: seen.set())
    scope.capture()
    assert seen.wait(2)


def test_autoset_finds_the_signal(scope):
    scope.device.set_signal("CH1", "sine", frequency=20_000.0, amplitude=0.6)
    scope.device.set_signal("CH2", "dc", voltage=0.0)
    assert scope.autoset()
    assert 5e-6 <= scope.settings.timebase.seconds_per_div <= 5e-5
    assert scope.settings.ch1.volts_per_div in (0.1, 0.2)


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_demo_scenario_shows_what_it_promises(name):
    """Each scenario must deliver frames, without errors, and trigger if its mode asks for that."""
    instrument = Instrument()
    errors = []
    instrument.subscribe("error", errors.append)
    try:
        instrument.connect(DemoDevice())
        instrument.load_scenario(name)
        settings = instrument.settings
        needs_trigger = settings.trigger.mode in (T.TriggerMode.NORMAL, T.TriggerMode.SINGLE)
        assert wait_until(
            lambda: instrument.last is not None and (instrument.last.frame.triggered or not needs_trigger),
            9.0,
        ), f"no frame: {instrument.state}"
        result = instrument.last
        assert not errors and not result.errors, (errors, result.errors)
        for index, decoder in enumerate(settings.decoders):
            if decoder.enabled:
                assert wait_until(lambda i=index: bool(instrument.last.annotations[i]), 5.0), (
                    "nothing decoded"
                )
    finally:
        instrument.close()


def test_reconnects_after_unplugging(monkeypatch):
    from scopestudio.device.discovery import open_device
    from scopestudio.device.emulator import EmulatedBus

    monkeypatch.setattr(Instrument, "RECONNECT_INTERVAL", 0.05)
    bus = EmulatedBus()
    chip = bus.add_device()
    instrument = Instrument()
    try:
        instrument.connect(open_device(backend=bus))
        instrument.update("ch1.volts_per_div", 0.5)
        instrument.run()
        assert instrument.wait_for_result(5) is not None
        chip.unplug()
        assert wait_until(lambda: instrument.reconnecting)
        assert instrument.last is not None
        chip.plug_in()
        assert wait_until(lambda: instrument.device is not None, 10)
        assert instrument.wait_for_result(5) is not None
        assert instrument.settings.ch1.volts_per_div == 0.5
    finally:
        instrument.close()
