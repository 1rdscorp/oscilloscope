# SPDX-License-Identifier: GPL-3.0-or-later
"""The headless instrument on the demo device and on the emulated scope."""

import math
import threading
import time

import numpy as np
import pytest

from scopestudio.acquisition.engine import _Store
from scopestudio.core import types as T
from scopestudio.device.demo import SCENARIOS, DemoDevice
from scopestudio.instrument import Instrument
from timing import budget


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


def test_capture_while_running(scope):
    """Every call returns a new record that contains nothing from before the call."""
    scope.update_many({"timebase.seconds_per_div": 2e-4, "trigger.mode": "normal"})
    seen = set()
    for i in range(12):
        amplitude = 2.0 if i % 2 else 4.0
        scope.run()
        assert scope.wait_for_result(5) is not None
        time.sleep(0.013 * i % 0.03)
        scope.device.set_signal("CH1", "sine", frequency=1000.0, amplitude=amplitude)
        result = scope.capture(timeout=2)
        assert scope.state is T.RunState.STOPPED and result is scope.last
        assert result.frame.triggered and result.frame.seq not in seen
        seen.add(result.frame.seq)
        y = result.frame.traces["CH1"].y
        assert float(np.ptp(y[: len(y) // 4])) == pytest.approx(amplitude, abs=0.4)


def test_capture_does_not_depend_on_the_clock(scope, monkeypatch):
    """The time stamps of a long run may be far off, and a delayed trigger lies in the past."""
    clock = _Store.wall_time_of
    for error in (-3600.0, 3600.0):
        monkeypatch.setattr(_Store, "wall_time_of", lambda store, index, e=error: clock(store, index) + e)
        scope.run()
        assert scope.wait_for_result(5) is not None
        assert scope.capture(timeout=2).frame.triggered
    assert scope.capture(timeout=2).frame.triggered


def test_capture_returns_complete_averages(scope):
    scope.update_many({"acquisition.mode": "average", "acquisition.average_count": 16})
    for _ in range(3):
        assert scope.capture().frame.averages == 16
        scope.run()
        assert scope.wait_for_result(5) is not None


def test_capture_right_after_other_commands(scope):
    for prepare in (scope.run, scope.single, scope.stop, scope.force_trigger, scope.reprocess):
        before = scope.last.frame.seq if scope.last else 0
        prepare()
        assert scope.capture(timeout=2).frame.seq > before


def test_capture_without_a_trigger(scope):
    scope.run()
    assert scope.wait_for_result(5) is not None
    scope.update_many({"trigger.mode": "normal", "trigger.level": 3.0})
    begin = time.monotonic()
    with pytest.raises(TimeoutError):
        scope.capture(timeout=0.3)
    assert time.monotonic() - begin < 2
    assert scope.state is T.RunState.STOPPED


def test_completed_since(scope):
    assert scope.acquisition == 0 and scope.completed_since(0) is None
    scope.capture()
    number = scope.acquisition
    assert number == 1
    assert scope.completed_since(0) is scope.last
    assert scope.completed_since(number) is None
    scope.run()
    assert scope.wait_for_result(5) is not None
    assert scope.acquisition == 2 and scope.completed_since(number) is None
    scope.stop()
    assert wait_until(lambda: scope.completed_since(number) is not None)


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


def foreign_frame(level=42.0, n=1000):
    return T.Frame(
        seq=-5, traces={"CH1": T.Trace("CH1", np.full(n, level, np.float32), 1e-6)}, sample_rate=1e6
    )


def test_shown_frame_survives_the_end_of_the_acquisition_and_settings_changes(scope):
    scope.run()
    assert wait_until(lambda: scope.last is not None)
    scope.show_frame(foreign_frame())
    time.sleep(0.3)
    assert scope.last.frame.seq == -5
    scope.update_many({"ch1.volts_per_div": 0.5, "trigger.level": 0.1})
    scope.update("measurements", [T.MeasurementRequest("vmax")])
    assert scope.wait_idle() and scope.last.frame.seq == -5
    assert scope.last.measurements[0].value == 42.0
    scope.run()
    assert wait_until(lambda: scope.last.frame.seq != -5)


def test_many_changes_are_computed_once_and_elsewhere(scope):
    scope.update("timebase.record_length", 2_000_000)
    scope.capture()
    results = []
    scope.subscribe("result", results.append)
    begun = time.perf_counter()
    for k in range(40):
        scope.update("trigger.level", k / 100)
    assert time.perf_counter() - begun < budget(0.5)
    assert scope.wait_idle(10)
    assert results[-1].settings.trigger.level == 0.39 and len(results) < 40


def test_long_spectra_do_not_slow_down_the_trace(scope):
    scope.update_many({"timebase.seconds_per_div": 5e-3, "spectrum.enabled": True, "trigger.mode": "auto"})
    instrument_seconds = []
    compute = scope._compute_spectra

    def slow(result):
        time.sleep(0.25)
        compute(result)
        instrument_seconds.append(time.perf_counter())
        scope._spectrum_seconds = 0.25

    scope._compute_spectra = slow
    times = []
    scope.run()
    assert wait_until(lambda: len(instrument_seconds) >= 1)
    remove = scope.subscribe(
        "result", lambda result: times.append((time.perf_counter(), bool(result.spectra)))
    )
    time.sleep(1.0)
    remove()
    assert len(times) > 8, "the display follows the spectrum"
    assert all(present for _, present in times[2:])


def test_captured_record_has_its_own_spectrum(scope):
    scope.update("spectrum.enabled", True)
    scope._spectrum_seconds = 1.0
    result = scope.capture()
    assert "CH1" in result.spectra
    peak = result.spectra["CH1"]
    assert peak.freq[np.argmax(peak.rms)] == pytest.approx(1000, rel=0.05)


def test_spectrum_average_counts_a_frame_once_and_restarts(scope):
    scope.update_many({"spectrum.enabled": True, "spectrum.average": "rms", "spectrum.average_count": 50})
    scope.capture()
    scope.update_many({"ch1.label": "x"})
    assert scope.wait_idle()
    assert scope.last.spectra["CH1"].averages == 1
    scope.run()
    assert wait_until(lambda: scope.last.spectra["CH1"].averages > 5)
    scope.stop()
    assert scope.wait_idle()
    scope.reset_spectrum_averages()
    assert scope.wait_idle() and scope.last.spectra["CH1"].averages == 1


def test_scale_of_references_with_gaps(scope):
    scope.store_reference("REF1", T.Trace("CH1", np.array([1, np.nan, 6, np.inf], np.float32), 1e-3))
    assert scope.units_per_div("REF1") == 2.0
    scope.store_reference("REF2", T.Trace("CH1", np.full(3, np.nan, np.float32), 1e-3))
    assert scope.units_per_div("REF2") == 1.0


def test_session_is_shown_completely(scope):
    scope.store_reference("REF3", foreign_frame(1.0)["CH1"])
    settings = T.ScopeSettings()
    settings.ch1.volts_per_div = 0.2
    scope.show_session(
        settings, foreign_frame(), {"REF1": foreign_frame(2.0)["CH1"]}, [foreign_frame(k) for k in range(3)]
    )
    assert scope.wait_idle()
    assert set(scope.references) == {"REF1"} and len(scope.engine.history) == 3
    assert scope.last.frame.seq == -5 and scope.settings.ch1.volts_per_div == 0.2


def test_late_report_of_a_stop_does_not_cancel_a_new_single(monkeypatch):
    """On a busy computer the engine reports a stop some time after stop() has returned."""
    report = Instrument._on_state

    def late(self, state):
        if state is T.RunState.STOPPED:
            time.sleep(0.15)
        report(self, state)

    monkeypatch.setattr(Instrument, "_on_state", late)
    device = DemoDevice()
    device.set_signal("CH1", "sine", frequency=1000.0, amplitude=2.0)
    scope = Instrument()
    try:
        scope.connect(device)
        for _ in range(3):
            scope.run()
            assert wait_until(lambda: scope.running)
            scope.engine.stop()
            scope.update_many({"trigger.mode": "normal", "trigger.level": 100.0})
            scope.single()
            assert scope.pending
            time.sleep(0.3)
            assert scope.pending
            scope.update("trigger.level", 0.0)
            assert wait_until(lambda: not scope.pending) and scope.last.frame.triggered
    finally:
        scope.close()
