# SPDX-License-Identifier: GPL-3.0-or-later
"""Stopped, stored and awaited records under changed settings, lost scopes, and settings without sense."""

import dataclasses
import json
import math
import time
import typing

import numpy as np
import pytest

from scopestudio.acquisition import engine as engine_module
from scopestudio.acquisition.autoset import run_autoset
from scopestudio.acquisition.planner import DEFAULT_CAPABILITIES, plan
from scopestudio.acquisition.stored import follow_settings
from scopestudio.core import types as T
from scopestudio.device.base import DeviceDisconnected
from scopestudio.device.demo import DemoDevice
from scopestudio.device.discovery import open_device
from scopestudio.device.emulator import EmulatedBus
from scopestudio.device.protocol import FirmwareState
from scopestudio.dsp import filters, spectrum
from scopestudio.dsp.measurements import REGISTRY, measure, measure_many
from scopestudio.instrument import Instrument
from scopestudio.io.session import settings_from_json
from test_acquisition_engine import Bench, sine, value_at
from timing import budget


@pytest.fixture
def bench():
    made: list[Bench] = []

    def make(*args, **options) -> Bench:
        made.append(Bench(*args, **options))
        return made[-1]

    yield make
    for b in made:
        b.engine.close()


@pytest.fixture
def scope():
    instrument = Instrument()
    device = DemoDevice(noise_lsb=0.05)
    device.set_signal("CH1", "sine", frequency=1000.0, amplitude=4.0)
    instrument.connect(device)
    instrument.update("ch2.enabled", False)
    instrument.update("measurements", [T.MeasurementRequest("vpp", "CH1")])
    yield instrument
    instrument.close()


def wait_until(condition, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return False


def triggered_record(scope):
    """Run until something is on the display that came from the present settings."""
    scope.run()
    assert wait_until(lambda: scope.last is not None and scope.last.settings is scope.settings)
    assert scope.wait_for_result(5) is not None


def stop(scope):
    scope.stop()
    assert wait_until(lambda: not scope.pending)


def wait_for_event(scope):
    """Leave the scope waiting for a trigger with a record on the display."""
    scope.update_many({"trigger.mode": "normal", "trigger.level": 0.0})
    triggered_record(scope)
    scope.update("trigger.level", 30.0)
    assert wait_until(lambda: scope.state is T.RunState.ARMED)
    time.sleep(0.15)
    assert scope.wait_idle()


def vpp(scope):
    assert scope.wait_idle()
    return scope.last.measurements[0].value


def text(problem):
    """Every text for the user is a sentence."""
    assert problem and problem[0].isupper() and problem.endswith("."), problem
    return problem


# --------------------------------------------------------------------------------------
# A scope that disappears while nothing is going on
# --------------------------------------------------------------------------------------


@pytest.fixture
def plugged(monkeypatch):
    """An instrument with an emulated scope: (instrument, chip, events)."""
    monkeypatch.setattr(Instrument, "RECONNECT_INTERVAL", 0.05)
    bus = EmulatedBus()
    chip = bus.add_device(state=FirmwareState.READY)
    instrument, events = Instrument(), []
    for event in ("error", "device"):
        instrument.subscribe(event, lambda payload, event=event: events.append((event, payload)))
    instrument.connect(open_device(backend=bus))
    events.clear()
    yield instrument, chip, events
    instrument.close()


def test_a_request_that_finds_the_scope_gone_starts_the_reconnection(plugged, monkeypatch):
    monkeypatch.setattr(engine_module, "_PRESENCE_INTERVAL", 60.0, raising=False)
    instrument, chip, events = plugged
    instrument.run()
    assert instrument.wait_for_result(5) is not None
    stop(instrument)
    chip.drop_out(0.02)  # as after a sleep of the computer: it is back, but the handle is dead
    time.sleep(0.05)
    with pytest.raises(DeviceDisconnected):
        instrument.autoset()
    assert wait_until(lambda: [e for e, _ in events] == ["error", "device", "device"])
    assert isinstance(events[0][1], DeviceDisconnected) and events[1][1] is None
    assert instrument.device is not None and instrument.state is T.RunState.STOPPED
    instrument.autoset()
    assert instrument.running


def test_an_unplugged_scope_is_missed_while_stopped(plugged, monkeypatch):
    monkeypatch.setattr(engine_module, "_PRESENCE_INTERVAL", 0.1, raising=False)
    instrument, chip, events = plugged
    instrument.run()
    assert instrument.wait_for_result(5) is not None
    stop(instrument)
    shown = instrument.last.frame.seq
    time.sleep(0.3)
    assert not events, "a scope that is there must not be reported"
    chip.unplug()
    assert wait_until(lambda: [e for e, _ in events] == ["error", "device"])
    assert instrument.reconnecting and instrument.device is None
    assert instrument.state is T.RunState.DISCONNECTED
    instrument.update("ch1.probe", 10.0)  # the record can still be examined
    assert instrument.wait_idle() and instrument.last.frame.seq == shown
    chip.plug_in()
    assert wait_until(lambda: instrument.device is not None)
    assert instrument.state is T.RunState.STOPPED and not instrument.reconnecting
    time.sleep(0.3)
    assert sum(e == "error" for e, _ in events) == 1


def test_a_request_during_a_run_reports_the_loss_once(bench):
    b = bench(sine(1000))
    b.apply()
    b.run()

    def gone(device):
        raise DeviceDisconnected("gone")

    with pytest.raises(DeviceDisconnected):
        b.engine.call_device(gone)
    b.until(lambda: b.errors)
    assert len(b.errors) == 1 and b.engine.state is T.RunState.DISCONNECTED
    assert not b.device.streaming and b.device.starts == 1


# --------------------------------------------------------------------------------------
# Times of a stopped roll record
# --------------------------------------------------------------------------------------


def test_time_per_division_does_not_move_a_stopped_roll_record(bench):
    b = bench(lambda t: 3.0 * (np.abs(t - 2.0) < 0.05))
    b.settings.trigger.mode = T.TriggerMode.AUTO
    b.apply(timebase={"seconds_per_div": 0.5}, trigger={"position": 0.5})
    b.run()
    for _ in range(25):
        b.device.seconds(0.1)
        b.settle()
    b.engine.stop()
    b.until(lambda: b.states[-1] is T.RunState.STOPPED)

    def pulse(frame):
        trace = frame["CH1"]
        return float(trace.t[trace.y > 1.5].mean())

    assert b.last.roll and b.last["CH1"].t[-1] == pytest.approx(2.5, abs=0.01)
    before, stream_time = pulse(b.last), b.last.stream_time
    for change in (
        {"timebase": {"seconds_per_div": 0.1}},
        {"timebase": {"seconds_per_div": 2.0}},
        {"trigger": {"position": 0.2}},
    ):
        b.apply(**change)
        frame = b.engine.reprocess()
        assert pulse(frame) == pytest.approx(before, abs=2 * frame["CH1"].dt)
        assert frame.stream_time == pytest.approx(stream_time, abs=1e-9)


# --------------------------------------------------------------------------------------
# The measured part of a record
# --------------------------------------------------------------------------------------


def chirp(n=100_000, dt=1e-6, t0=-0.05, **options):
    """100 ms whose frequency rises from 500 Hz to 5 kHz."""
    t = np.arange(n) * dt
    y = 2 * np.sin(2 * np.pi * (500 * t + 22_500 * t * t))
    frame = T.Frame(-7, {"CH1": T.Trace("CH1", y.astype(np.float32), dt, t0)}, 1 / dt, **options)
    return frame


@pytest.mark.parametrize("roll", [False, True])
def test_the_screen_gate_follows_the_moved_view(scope, roll):
    scope.update("measurements", [T.MeasurementRequest("freq", "CH1")])
    scope.show_frame(chirp(roll=roll))
    results = []
    scope.subscribe("result", results.append)
    for offset in (0.0, 0.03, -0.02):
        scope.update("timebase.view_offset_s", offset)
        assert scope.wait_idle()
        wanted = measure("freq", scope.last.frame["CH1"].slice(offset - 0.005, offset + 0.005))
        assert scope.last.measurements[0].value == pytest.approx(wanted, rel=1e-9)
        assert scope.measure("freq") == pytest.approx(wanted, rel=1e-9)
        assert not scope.last.notes
    assert results[-1].settings.timebase.view_offset_s == -0.02


def test_moving_the_view_is_cheap(scope):
    """Only the measurements are made again, and only if they look at the screen."""
    scope.update_many({"spectrum.enabled": True, "math.0.enabled": True, "timebase.record_length": 200_000})
    scope.capture()
    count = scope.last.measurements[0].stats.count
    made, processed = scope._compute_spectra, scope.engine.reprocess
    calls = []
    scope._compute_spectra = lambda result: calls.append("spectrum") or made(result)
    scope.engine.reprocess = lambda: calls.append("record") or processed()
    before = scope.last
    scope.update("timebase.view_offset_s", 1e-3)
    assert scope.wait_idle() and scope.last is not before
    assert scope.last.spectra == before.spectra and scope.last.frame.traces is before.frame.traces
    assert scope.last.measurements[0].stats.count == count == 1
    scope.update("analysis.gate", "record")
    assert scope.wait_idle()
    calls.clear()
    before = scope.last
    scope.update_many({
        "timebase.view_offset_s": 2e-3, "timebase.zoom_enabled": True, "timebase.zoom_center": 1e-3,
        "cursors.mode": "time", "cursors.t1": 0.0, "display.grid": "half",
    })  # fmt: skip
    assert scope.wait_idle() and scope.last is before and not calls


def test_the_next_acquisition_shows_the_trigger_again(scope):
    scope.capture()
    changed = []
    scope.subscribe("settings", changed.append)
    for start in (scope.run, scope.single, scope.force_trigger):
        stop(scope)
        scope.update("timebase.view_offset_s", 0.01)
        changed.clear()
        start()
        assert scope.settings.timebase.view_offset_s == 0.0
        assert {"timebase.view_offset_s"} in changed
    scope.run()
    scope.update("timebase.view_offset_s", 1e-4)  # a long record may be scrolled while it is renewed
    time.sleep(0.3)
    assert scope.settings.timebase.view_offset_s == 1e-4


def test_cursors_measure_again_when_they_are_moved(scope):
    scope.update_many({"measurements": [T.MeasurementRequest("vavg", "CH1")], "analysis.gate": "cursors"})
    scope.capture()
    for t1, sign in ((0.0, 1), (0.5e-3, -1)):
        scope.update_many({"cursors.t1": t1, "cursors.t2": t1 + 0.5e-3})
        assert scope.wait_idle()
        value = scope.last.measurements[0]
        assert value.value == pytest.approx(sign * 4 / math.pi, rel=0.05)
        assert value.stats.count == 0, "older values belong to another part of the waveform"
    scope.update_many({"cursors.t1": 50.0, "cursors.t2": 60.0})
    assert scope.wait_idle()
    assert math.isnan(scope.last.measurements[0].value) and math.isnan(scope.measure("vavg"))
    assert "outside" in text(scope.last.notes["CH1"])
    for width, word in ((2e-7, "rough"), (1e-12, "No sample")):
        scope.update_many({"cursors.t1": 1e-9, "cursors.t2": 1e-9 + width})
        assert scope.wait_idle()
        assert word in text(scope.last.notes["CH1"])


def test_cursors_restart_the_statistics_of_a_running_scope(scope):
    scope.update_many({"measurements": [T.MeasurementRequest("vavg", "CH1")], "analysis.gate": "cursors"})
    scope.update_many({"cursors.t1": 0.0, "cursors.t2": 0.5e-3})
    scope.run()
    assert wait_until(lambda: scope.last and scope.last.measurements[0].stats.count > 3)
    scope.update_many({"cursors.t1": 0.5e-3, "cursors.t2": 1e-3})
    assert wait_until(lambda: scope.last.settings is scope.settings)
    assert wait_until(lambda: scope.last.measurements[0].stats.count > 3)
    assert scope.last.measurements[0].stats.max < 0


def test_the_zoom_gate(scope):
    scope.update_many({"analysis.gate": "zoom", "timebase.zoom_enabled": True})
    scope.update("measurements", [T.MeasurementRequest("vmax", "CH1")])
    scope.show_frame(chirp())
    scope.update_many({"timebase.zoom_center": 9.0, "timebase.zoom_seconds_per_div": 1e-4})
    assert scope.wait_idle()
    assert math.isnan(scope.last.measurements[0].value) and "zoom window" in text(scope.last.notes["CH1"])
    scope.update("timebase.zoom_enabled", False)  # then it is the screen
    assert scope.wait_idle()
    assert scope.last.measurements[0].value == pytest.approx(2, abs=0.01) and not scope.last.notes


@pytest.mark.parametrize("seconds_per_div", [5e-9, 1e-8, 2e-8, 5e-8])
def test_a_few_samples_are_not_measured(scope, seconds_per_div):
    scope.device.set_signal("CH1", "sine", frequency=1.2345e6, amplitude=4.0)
    scope.update_many({"ch2.enabled": True, "timebase.seconds_per_div": seconds_per_div})
    values = []
    scope.subscribe("result", lambda result: values.append(result.measurements[0].value))
    scope.run()
    assert wait_until(lambda: len(values) > 20)
    assert min(values[2:]) > 3.8 and max(values[2:]) < 4.5
    assert "whole record" in text(scope.last.notes["CH1"])
    scope.update("timebase.seconds_per_div", 1e-6)
    assert wait_until(lambda: not scope.last.notes)


def test_a_view_beside_the_record_measures_the_whole_one(scope):
    scope.show_frame(chirp())
    scope.update("timebase.view_offset_s", 5.0)
    assert vpp(scope) == pytest.approx(4, abs=0.01)
    assert "does not show" in text(scope.last.notes["CH1"])


def test_nothing_can_be_measured_without_samples():
    empty = T.Trace("CH1", np.empty(0, np.float32), 1e-6)
    requests = [T.MeasurementRequest(kind, "CH1", "CH1") for kind in REGISTRY]
    values = measure_many(requests, {"CH1": empty}, thresholds=(0.1, 0.5, 0.9))
    assert not any(math.isfinite(v) and v for v in values)


# --------------------------------------------------------------------------------------
# AC coupling of the trigger, and other places that once forgot the zero correction
# --------------------------------------------------------------------------------------


def triangle(t):
    return 1.0 + 4.0 * np.abs((t * 1000.0) % 1.0 - 0.5) * 2 - 2.0  # 4 V peak to peak around 1 V


@pytest.mark.parametrize("coupling", [T.Coupling.DC, T.Coupling.AC])
@pytest.mark.parametrize(
    "corrections",
    [{}, {"user_offset_v": -1.0}, {"unit_offset": 3.0}, {"unit_offset": -7.0, "invert": True, "probe": 10.0},
     {"user_offset_v": 0.5, "unit_offset": 3.0, "unit_per_volt": 2.0}],
)  # fmt: skip
def test_ac_trigger_coupling_counts_from_the_mean_of_the_trace(bench, coupling, corrections):
    b = bench(triangle)
    scale = abs(T.ChannelSettings(**corrections).scale)
    b.apply(ch1={"coupling": coupling, **corrections}, timebase={"seconds_per_div": 2e-4})
    b.apply(trigger={"coupling": T.TriggerCoupling.AC, "level": 0.5 * scale})
    b.run()
    b.device.seconds(0.6)
    b.until(lambda: b.frames)
    b.settle()
    trace = b.last["CH1"]
    assert b.last.triggered
    period = trace.slice(-0.5e-3, 0.5e-3 - trace.dt)
    assert value_at(trace, 0.0) == pytest.approx(period.y.mean() + 0.5 * scale, abs=0.08 * scale)


def test_the_input_range_covers_what_a_zero_correction_shows():
    """After Null on 3 V DC the screen shows the input from 1 to 5 V."""
    s = T.ScopeSettings()
    s.ch1.volts_per_div, s.ch1.user_offset_v = 0.5, -3.0
    assert plan(s, DEFAULT_CAPABILITIES).range_ch1 == 1
    s.ch1.position_div = 6.0
    assert plan(s, DEFAULT_CAPABILITIES).range_ch1 == 2  # the lower part of it: -2 to 2 V
    s.ch1.invert = True
    assert plan(s, DEFAULT_CAPABILITIES).range_ch1 == 1
    s.ch1.position_div = -6.0
    assert plan(s, DEFAULT_CAPABILITIES).range_ch1 == 2
    s.ch1.coupling = T.Coupling.AC
    assert plan(s, DEFAULT_CAPABILITIES).range_ch1 == 1  # the position alone


def test_auto_set_counts_the_zero_correction():
    device = DemoDevice()
    device.set_signal("CH1", "sine", frequency=1000.0, amplitude=1.0, offset=3.0)
    device.set_signal("CH2", "dc", voltage=0.0)
    device.open()
    try:
        settings = T.ScopeSettings()
        settings.ch1.user_offset_v = -3.0
        found = run_autoset(device, settings).settings
    finally:
        device.close()
    assert found.trigger.level == pytest.approx(0, abs=0.1)
    assert found.ch1.volts_per_div <= 0.2 and abs(found.ch1.position_div) < 1


# --------------------------------------------------------------------------------------
# Records on display while the scope waits for a trigger
# --------------------------------------------------------------------------------------


def test_an_awaited_trigger_does_not_freeze_the_controls(scope):
    wait_for_event(scope)
    seq, count = scope.last.frame.seq, scope.last.measurements[0].stats.count
    assert vpp(scope) == pytest.approx(4, abs=0.15)
    before = scope.last.frame["CH1"]
    for changes, expected in (
        ({"ch1.probe": 10.0, "trigger.level": 300.0}, 40.0),
        ({"ch1.unit_per_volt": 0.5, "ch1.unit": "A"}, 20.0),
        ({"ch1.probe": 1.0, "ch1.unit_per_volt": 1.0, "ch1.filter.kind": "highpass",
          "ch1.filter.low_hz": 50e3}, 0.05),
        ({"ch1.filter.kind": "none", "ch1.coupling": "GND"}, 0.0),
    ):  # fmt: skip
        scope.update_many(changes)
        assert vpp(scope) == pytest.approx(expected, rel=0.05, abs=0.1)
        assert scope.last.settings is scope.settings and not scope.last.errors
        assert scope.last.frame.seq == seq and scope.last.frame.triggered
    scope.update_many({"ch1.coupling": "DC", "ch1.invert": True, "ch1.deskew_s": 1e-5, "ch1.unit": "V"})
    assert scope.wait_idle()
    after = scope.last.frame["CH1"]
    np.testing.assert_allclose(after.y, -before.y, atol=1e-5)
    assert after.t0 - before.t0 == pytest.approx(1e-5, abs=1e-9)
    assert scope.state is T.RunState.ARMED and count >= 1
    assert scope.last.measurements[0].stats.count <= 1


def test_math_references_and_measurements_while_waiting(scope):
    wait_for_event(scope)
    scope.store_reference("REF1", scope.last.frame["CH1"])
    assert scope.wait_idle() and "REF1" in scope.last.frame.traces
    scope.update_many({"math.0.enabled": True, "math.0.expression": "CH1 * 2"})
    assert scope.wait_idle() and float(np.ptp(scope.last.frame["MATH1"].y)) == pytest.approx(8, abs=0.4)
    scope.update("measurements", [T.MeasurementRequest("freq", "CH1")])
    assert scope.wait_idle() and scope.last.measurements[0].value == pytest.approx(1000, rel=1e-3)
    assert scope.last.repeated
    scope.clear_reference("REF1")
    assert scope.wait_idle() and "REF1" not in scope.last.frame.traces
    assert scope.state is T.RunState.ARMED


def test_settings_for_the_next_record_leave_the_present_one_alone(scope):
    """Whoever sets a level and measures wants a record with this level, not the old one again."""
    wait_for_event(scope)
    before = scope.last
    scope.update_many({"trigger.level": 25.0, "acquisition.mode": "peak", "timebase.sample_rate": 1e6})
    time.sleep(0.3)
    assert scope.wait_idle() and scope.last is before
    scope.update("measurements", [T.MeasurementRequest("cycles", "CH1")])
    for changes, cycles in (
        ({"timebase.seconds_per_div": 5e-4}, 5), ({"timebase.view_offset_s": 2e-3}, 5),
        ({"trigger.position": 0.0, "timebase.view_offset_s": 1e-3, "timebase.seconds_per_div": 3e-4}, 3),
    ):  # fmt: skip
        scope.update_many(changes)  # but what is on the screen of it does change
        assert scope.wait_idle() and scope.last.repeated
        assert scope.last.measurements[0].value == pytest.approx(cycles, abs=1)
        assert scope.last.frame.seq == before.frame.seq
    scope.update("trigger.level", 0.0)
    assert scope.wait_for_result(5).frame.seq > before.frame.seq and not scope.last.repeated


def test_the_stopped_record_stays_until_the_first_event(scope):
    """After Run the old record is still on display and follows the settings, also with a new filter."""
    scope.update("trigger.mode", "normal")
    scope.capture()
    seq, samples = scope.last.frame.seq, len(scope.last.frame["CH1"].y)
    scope.update_many({"trigger.level": 1.0})
    assert scope.wait_idle()
    at = value_at(scope.last.frame["CH1"], 0.0)
    scope.update("trigger.level", 30.0)
    assert scope.wait_idle()
    scope.run()
    assert wait_until(lambda: scope.engine.acquisition is not None)
    scope.update_many({"ch1.probe": 10.0, "trigger.level": 300.0})
    assert scope.wait_idle()
    trace = scope.last.frame["CH1"]
    assert scope.last.frame.seq == seq and len(trace.y) == samples
    assert at == pytest.approx(1.0, abs=0.1) and float(np.ptp(trace.y)) == pytest.approx(42, abs=3)
    scope.update_many({"ch1.filter.kind": "highpass", "ch1.filter.low_hz": 50e3})
    assert vpp(scope) < 5 and not scope.last.errors


def test_an_average_follows_while_waiting(scope):
    scope.update_many({"acquisition.mode": "average", "acquisition.average_count": 8})
    wait_for_event(scope)
    frame = scope.last.frame
    assert frame.averages > 1
    scope.update_many({"ch1.probe": 10.0, "trigger.level": 300.0})
    assert vpp(scope) == pytest.approx(40, abs=1)
    assert scope.last.frame.averages == frame.averages and not scope.last.errors
    scope.update_many({"ch1.filter.kind": "lowpass", "ch1.filter.high_hz": 100.0})
    assert vpp(scope) < 4 and not scope.last.errors


def test_live_records_are_not_computed_twice(scope):
    """While they keep coming, a change of settings waits for the next one."""
    scope.run()
    assert scope.wait_for_result(5) is not None
    calls, processed = [], scope.engine.reprocess
    scope.engine.reprocess = lambda: calls.append(1) or processed()
    for k in range(20):
        scope.update("ch1.probe", float(1 + k % 2 * 9))
        time.sleep(0.01)
        settings = scope.last.settings
        assert scope.last.frame["CH1"].y.max() == pytest.approx(2 * settings.ch1.probe, rel=0.15)
    assert len(calls) <= 3


# --------------------------------------------------------------------------------------
# Stored records
# --------------------------------------------------------------------------------------


def test_a_record_of_the_history_follows_the_channel_settings(scope):
    scope.run()
    assert wait_until(lambda: len(scope.engine.history) > 5)
    stop(scope)
    old = scope.engine.history[2]
    scope.show_frame(old)
    assert vpp(scope) == pytest.approx(4, abs=0.15)
    assert scope.shown is old and scope.last.stored
    high_pass = {"ch1.filter.kind": "highpass", "ch1.filter.low_hz": 50e3}
    for changes, expected in (
        ({"ch1.probe": 10.0}, 40.0), ({"ch1.invert": True}, 40.0), ({"ch1.probe": 1.0}, 4.0),
        (high_pass, 0.05), ({"ch1.filter.kind": "none", "ch1.coupling": "GND"}, 0.0),
        ({"ch1.coupling": "DC", "ch1.invert": False}, 4.0),
    ):  # fmt: skip
        scope.update_many(changes)
        assert vpp(scope) == pytest.approx(expected, rel=0.05, abs=0.1)
        assert not scope.last.errors and scope.last.frame.seq == old.seq
    np.testing.assert_array_equal(scope.last.frame["CH1"].y, old["CH1"].y)


def test_the_newest_record_of_the_history_is_the_stopped_one(scope):
    scope.run()
    assert wait_until(lambda: len(scope.engine.history) > 5)
    stop(scope)
    samples = len(scope.last.frame["CH1"].y)
    scope.show_frame(scope.engine.history[0])
    assert scope.wait_idle() and scope.shown is not None and len(scope.last.frame["CH1"].y) < samples
    scope.show_frame(scope.engine.history[-1])
    assert scope.wait_idle() and scope.shown is None and not scope.last.stored
    assert len(scope.last.frame["CH1"].y) == samples
    scope.update_many({"ch1.filter.kind": "highpass", "ch1.filter.low_hz": 20e3})
    assert vpp(scope) < 0.5 and not scope.last.errors and len(scope.last.frame["CH1"].y) == samples


def test_what_a_stored_record_cannot_show_is_explained(scope):
    scope.update_many({"ch1.filter.kind": "lowpass", "ch1.filter.high_hz": 2000.0})
    scope.run()
    assert wait_until(lambda: len(scope.engine.history) > 3)
    stop(scope)
    old = scope.engine.history[0]
    scope.show_frame(old)
    scope.update_many({"ch1.filter.kind": "none", "ch1.probe": 10.0})
    assert scope.wait_idle()
    assert "filter" in text(scope.last.errors["CH1"])
    np.testing.assert_allclose(scope.last.frame["CH1"].y, 10 * old["CH1"].y, rtol=1e-5)
    assert scope.last.frame.settings.ch1.filter.kind is T.FilterKind.LOWPASS, "what the trace really is"
    assert scope.last.settings.ch1.filter.kind is T.FilterKind.NONE
    scope.update("ch1.filter.kind", "lowpass")
    assert scope.wait_idle() and not scope.last.errors


def test_imported_waveforms_follow_from_what_they_were_shown_with(scope):
    y = np.sin(np.arange(1000) / 50).astype(np.float32) + 5
    scope.update_many({"ch1.probe": 10.0, "ch1.coupling": "DC"})
    scope.show_frame(T.Frame(-3, {"CH1": T.Trace("CH1", y, 1e-6)}, 1e6))
    assert scope.wait_idle()
    np.testing.assert_array_equal(scope.last.frame["CH1"].y, y)
    assert scope.record_settings is None and scope.shown.seq == -3
    scope.update("ch1.probe", 100.0)
    assert scope.wait_idle()
    np.testing.assert_allclose(scope.last.frame["CH1"].y, 10 * y, rtol=1e-6)
    scope.update("trigger.mode", "normal")
    scope.update("trigger.level", 3000.0)
    scope.run()  # as long as no trigger comes it is still the file that is shown
    assert wait_until(lambda: scope.state is T.RunState.ARMED) and scope.shown.seq == -3
    scope.force_trigger()
    assert wait_until(lambda: scope.shown is None) and scope.record_settings is not None


def random_channel(rng, coupling):
    return T.ChannelSettings(
        coupling=coupling,
        probe=float(rng.choice([1, 10])),
        unit_per_volt=float(rng.uniform(0.5, 3)),
        unit_offset=float(rng.uniform(-5, 5)),
        user_offset_v=float(rng.uniform(-1, 1)),
        invert=bool(rng.integers(2)),
        deskew_s=float(rng.uniform(-1e-5, 1e-5)),
        unit="AV"[rng.integers(2)],
        label=str(rng.integers(100)),
    )


@pytest.mark.parametrize("kind", ["none", "lowpass", "highpass", "bandpass", "bandstop"])
@pytest.mark.parametrize("couplings", ["DC DC", "AC AC", "DC AC", "DC GND"])
def test_a_finished_trace_becomes_what_the_samples_would_give(kind, couplings):
    """Rescaling a trace has the same result as making it again from the samples."""
    from scopestudio.acquisition.processing import ChannelScale, raw_to_trace

    rng, dt, scale = np.random.default_rng(1), 1e-6, ChannelScale(127.0, 0.04)
    t = np.arange(40_000) * dt
    raw = np.rint(140 + 50 * np.sin(2 * np.pi * 1000 * t) + 10 * np.sin(2 * np.pi * 50e3 * t)).astype(
        np.uint8
    )
    before, after = (T.Coupling(name) for name in couplings.split())
    for _ in range(4):
        made, wanted = T.ScopeSettings(), T.ScopeSettings()
        made.ch1, wanted.ch1 = random_channel(rng, before), random_channel(rng, after)
        for s in (made, wanted):
            s.ch1.filter = T.FilterSettings(T.FilterKind(kind), 5e3, 20e3)
        options = {"dt": dt, "low": raw - 3, "high": raw + 2} if kind == "none" else {"dt": dt}
        trace = raw_to_trace(raw, "CH1", made.ch1, scale, **options)
        expected = raw_to_trace(raw, "CH1", wanted.ch1, scale, **options)
        frame, problems = follow_settings(T.Frame(1, {"CH1": trace}, 1e6, settings=made), made, wanted)
        result = frame["CH1"]
        assert not problems and frame.settings is wanted
        for name in ("y", "y_min", "y_max"):
            ours, theirs = getattr(result, name), getattr(expected, name)
            assert (ours is None) == (theirs is None)
            if ours is not None:
                np.testing.assert_allclose(ours, theirs, atol=2e-3 * abs(wanted.ch1.scale))
                assert ours.dtype == np.float32
        for name in ("unit", "label", "clipped_low", "clipped_high"):
            assert getattr(result, name) == getattr(expected, name)
        assert result.lsb == pytest.approx(expected.lsb) and result.t0 == pytest.approx(expected.t0)


def test_a_stored_trace_keeps_what_cannot_be_undone():
    y = np.linspace(-1, 1, 100, dtype=np.float32)
    for changes, wanted, word in (
        ({"coupling": T.Coupling.GND}, {}, "grounded"),
        ({"coupling": T.Coupling.AC}, {}, "AC coupling"),
        ({"filter": T.FilterSettings(T.FilterKind.LOWPASS)}, {}, "filter"),
    ):
        made, now = T.ScopeSettings(), T.ScopeSettings()
        made.ch1 = T.ChannelSettings(**changes)
        now.ch1 = T.ChannelSettings(probe=10.0, **wanted)
        frame = T.Frame(1, {"CH1": T.Trace("CH1", y, 1e-6)}, 1e6, settings=made)
        result, problems = follow_settings(frame, made, now)
        assert word in text(problems["CH1"])
        name = next(iter(changes))
        assert getattr(result.settings.ch1, name) == changes[name] and result.settings.ch1.probe == 10.0
        assert now.ch1.coupling is T.Coupling.DC
        # Corners that the kind of filter does not use make no difference.
        now.ch1 = T.ChannelSettings(probe=10.0, **changes)
        now.ch1.filter.low_hz = 7.0
        assert not follow_settings(frame, made, now)[1]


def test_looking_at_stored_records_is_not_measuring(scope):
    scope.update_many({"spectrum.enabled": True, "spectrum.average": "rms", "spectrum.average_count": 64})
    scope.run()
    assert wait_until(lambda: len(scope.engine.history) > 8)
    scope.device.set_signal("CH1", "sine", frequency=20_000.0, amplitude=1.0)
    count = len(scope.engine.history)
    assert wait_until(lambda: len(scope.engine.history) > count + 4)
    stop(scope)
    stats, averages = scope.last.measurements[0].stats, scope.last.spectra["CH1"].averages
    before = stats.count, stats.mean, averages
    for index in (6, 7, 6, 7, -2):
        scope.show_frame(scope.engine.history[index])
        assert scope.wait_idle()
    own = scope.last.spectra["CH1"]
    assert own.freq[np.argmax(own.rms)] == pytest.approx(20_000, rel=0.05) and own.averages == 1
    scope.show_frame(scope.engine.history[-1])
    assert scope.wait_idle()
    stats = scope.last.measurements[0].stats
    assert (stats.count, stats.mean, scope.last.spectra["CH1"].averages) == before


def test_record_settings_are_those_of_the_acquisition(scope):
    assert scope.record_settings is None and scope.shown is None
    scope.update_many({"timebase.sample_rate": 1e6, "ch1.volts_per_div": 2.0})
    scope.capture()
    scope.update_many({"timebase.sample_rate": 2e6, "ch1.volts_per_div": 0.1})
    assert scope.wait_idle()
    taken = scope.record_settings
    assert taken.timebase.sample_rate == 1e6 and taken.ch1.volts_per_div == 2.0
    assert scope.last.frame.sample_rate == 1e6 and scope.settings.timebase.sample_rate == 2e6


# --------------------------------------------------------------------------------------
# Mask test
# --------------------------------------------------------------------------------------


def test_records_without_a_trigger_are_no_failures(scope):
    scope.device.set_signal("CH1", "pulse", frequency=5.0, width=2e-3, high=2.0, low=0.0)
    scope.update_many({"trigger.level": 1.0, "trigger.position": 0.2, "trigger.mode": "normal"})
    scope.capture()
    scope.mask_from_current()
    untriggered, failed = [], []
    scope.engine.add_frame_tap(lambda frame: None if frame.triggered else untriggered.append(frame))
    scope.subscribe("mask_fail", failed.append)
    scope.update_many({"mask.enabled": True, "mask.stop_on_fail": True, "trigger.mode": "auto"})
    scope.run()
    assert wait_until(lambda: scope.mask_counters.passed >= 3)
    assert untriggered and not failed and scope.running
    assert wait_until(lambda: not scope.last.frame.triggered)
    assert scope.last.mask is None and text(scope.last.notes["mask"])
    scope.update("trigger.mode", "free")  # whoever asks for this wants all of them tested
    assert wait_until(lambda: failed)
    assert not failed[0].triggered and failed[0].settings.trigger.mode is T.TriggerMode.FREE


# --------------------------------------------------------------------------------------
# Averaged spectra
# --------------------------------------------------------------------------------------


def level(scope, frequency=1000.0):
    s = scope.last.spectra["CH1"]
    return float(s.values()[round(frequency / s.df) - 2 : round(frequency / s.df) + 3].max())


def test_averaged_spectrum_of_a_stopped_record(scope):
    scope.update_many({"spectrum.enabled": True, "spectrum.average": "rms", "timebase.seconds_per_div": 2e-3})
    triggered_record(scope)
    assert wait_until(lambda: scope.last.spectra and scope.last.spectra["CH1"].averages > 5)
    stop(scope)
    count, dbv = scope.last.spectra["CH1"].averages, level(scope)
    assert dbv == pytest.approx(3, abs=0.5)
    for changes, difference in (
        ({"spectrum.units": "dBm"}, 13.0), ({"spectrum.dbm_ohms": 600.0}, 2.2), ({"spectrum.units": "dBu"}, 2.2),
    ):  # fmt: skip
        scope.update_many(changes)
        assert scope.wait_idle()
        assert level(scope) - dbv == pytest.approx(difference, abs=0.05)
        assert scope.last.spectra["CH1"].averages == count, "the average itself is the same"
    scope.update_many({"ch1.label": "x", "ch1.position_div": 1.0, "timebase.view_offset_s": 1e-3})
    assert scope.wait_idle() and scope.last.spectra["CH1"].averages == count
    scope.update_many({"spectrum.units": "dBV", "ch1.probe": 10.0})
    assert scope.wait_idle() and level(scope) == pytest.approx(23, abs=0.5)
    scope.update_many({"ch1.filter.kind": "highpass", "ch1.filter.low_hz": 50e3})
    assert scope.wait_idle() and level(scope) < -20


def test_peak_hold_forgets_another_scale(scope):
    scope.update_many({"spectrum.enabled": True, "spectrum.average": "peak_hold"})
    scope.update("timebase.seconds_per_div", 2e-3)
    triggered_record(scope)
    for _ in range(3):
        for probe, wanted in ((10.0, 23), (1.0, 3)):
            scope.update("ch1.probe", probe)
            assert wait_until(lambda wanted=wanted: abs(level(scope) - wanted) < 0.7)
    scope.update("spectrum.average", "off")
    assert wait_until(lambda: scope.last.settings is scope.settings)
    before = scope.last.frame.seq
    scope.update("spectrum.average", "peak_hold")
    assert wait_until(lambda: scope.last.settings is scope.settings)

    def anew():  # a long spectrum comes later than the rest of its result
        last = scope.last
        return "CH1" in last.spectra and last.spectra["CH1"].averages <= last.frame.seq - before + 1

    assert wait_until(anew)


# --------------------------------------------------------------------------------------
# The last record of an acquisition
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("segments", [1, 5])
def test_a_forced_record_is_the_result(scope, segments):
    scope.capture()
    scope.device.set_signal("CH1", "sine", frequency=5000.0, amplitude=4.0)
    before = scope.last.frame.seq
    scope.update_many({"acquisition.segments": segments, "trigger.mode": "normal", "trigger.level": 30.0})
    assert scope.wait_idle()
    number = scope.acquisition
    scope.single()
    scope.force_trigger()
    assert wait_until(lambda: not scope.pending)
    result = scope.completed_since(number)
    assert result is scope.last and result.frame.seq > before and not result.frame.triggered
    assert scope.measure("freq") == pytest.approx(5000, rel=0.01)


def test_forcing_ends_an_average_with_what_there_is(bench):
    b = bench(sine(1000))
    b.apply(acquisition={"mode": T.AcqMode.AVERAGE, "average_count": 1000})
    b.single()
    b.device.seconds(0.02)
    b.until(lambda: b.frames)
    b.settle()
    collected = b.engine.statistics.averages
    b.device.seconds(0.001)
    b.engine.force_trigger()
    b.until(lambda: b.states[-1] is T.RunState.STOPPED)
    assert b.last.triggered and collected <= b.last.averages < 1000


def test_the_last_segment_and_average_reach_the_display(bench):
    """They may come faster than the display, but the one that stays has to be the newest."""
    for changes in ({"segments": 1000}, {"mode": T.AcqMode.AVERAGE, "average_count": 1000}):
        b = bench(sine(1000))
        b.engine.max_fps = 0.5  # one frame, and then nothing for two seconds
        b.apply(acquisition=changes)
        b.run()
        b.device.seconds(0.05)
        b.until(lambda b=b: b.frames)
        b.settle()
        first = b.last
        b.engine.stop()
        b.until(lambda b=b: b.states[-1] is T.RunState.STOPPED)
        assert b.last.seq > first.seq and (b.last.averages > 5 or b.last.segment > 5)
        assert b.last.seq == b.engine.history[-1].seq


def test_a_tap_that_stops_keeps_its_frame_on_the_display(bench):
    b = bench(sine(1000))
    b.engine.max_fps = 0.5
    seen = []

    def tap(frame):
        seen.append(frame)
        if len(seen) == 7:
            b.engine.stop()

    b.engine.add_frame_tap(tap)
    b.apply(acquisition={"segments": 1000})
    b.run()
    b.device.seconds(0.05)
    b.until(lambda: b.states[-1] is T.RunState.STOPPED)
    assert len(seen) == 7 and b.last is seen[-1]


# --------------------------------------------------------------------------------------
# Settings without sense
# --------------------------------------------------------------------------------------


def settings_classes(cls=T.ScopeSettings):
    """All parts of the settings, with their fields and types."""
    hints = typing.get_type_hints(cls)
    for f in dataclasses.fields(cls):
        tp = hints[f.name]
        inner = [a for a in typing.get_args(tp) if dataclasses.is_dataclass(a)]
        if dataclasses.is_dataclass(tp) or inner:
            yield from settings_classes(inner[0] if inner else tp)
        else:
            yield cls, f.name, tp


def test_every_number_has_limits_that_hold_its_default():
    numbers = 0
    for cls, name, tp in settings_classes():
        limits, choices = T.LIMITS.get(cls, {}).get(name), T.CHOICES.get(cls, {}).get(name)
        default = getattr(cls(), name)
        if tp in (int, float):
            numbers += 1
            assert limits or choices, f"{cls.__name__}.{name}"
        if limits and tp in (int, float):
            assert limits.clamp(default) == default and type(limits.clamp(default)) is tp
        if choices:
            assert set(default if isinstance(default, list) else [default]) <= set(choices)
    assert numbers > 80
    known = {(cls, name) for cls, name, _ in settings_classes()}
    for table in (T.LIMITS, T.CHOICES):
        assert {(cls, name) for cls, names in table.items() for name in names} <= known


def test_the_choices_are_those_of_the_parts_that_use_them():
    choices = T.CHOICES
    assert choices[T.FilterSettings]["design"] == tuple(filters.DESIGNS)
    assert choices[T.SpectrumSettings]["units"] == spectrum.UNITS
    assert set(choices[T.SpectrumSettings]["average"]) == set(spectrum.SpectrumAverager.MODES)


def leaves(value, path=()):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaves(item, (*path, key))
    elif isinstance(value, list):
        yield from leaves(value[0], (*path, 0)) if value else ()
    else:
        yield path, value


def test_no_number_in_a_file_gets_through(scope):
    """Every single value is replaced by extremes, and the plan can still be made."""
    settings = T.ScopeSettings()
    settings.measurements = [T.MeasurementRequest()]
    settings.decoders = [T.DecoderSettings(thresholds={"CH1": 1.0})]
    base = json.loads(json.dumps(T.to_dict(settings)))
    checked = 0
    for path, value in list(leaves(base)):
        if isinstance(value, bool) or value is None:
            continue
        for bad in (0, -1, 1e300, -1e300, 1e-300, 2**70, "", "x" * 50):
            data = json.loads(json.dumps(base))
            target = data
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = bad
            loaded = settings_from_json(data)
            assert T.to_dict(loaded.copy()) == T.to_dict(loaded), path
            made = plan(loaded, DEFAULT_CAPABILITIES)
            assert made.record_samples > 0 and made.screen_seconds >= 5e-8
            for channel in (loaded.ch1, loaded.ch2):
                assert channel.units_per_div > 0 and channel.scale
            checked += 1
    assert checked > 800
    data = json.loads(json.dumps(base))
    data["timebase"]["seconds_per_div"] = 0
    data["trigger"] |= {"source": "", "position": 1e300, "nth": 1e300}
    data["cursors"] |= {"mode": "nonsense", "source": "x"}
    scope.apply_settings(settings_from_json(data))
    s = scope.settings
    assert s.timebase.seconds_per_div == 5e-9 and s.trigger.position == 1.0 and s.trigger.nth == 1_000_000
    assert (s.trigger.source, s.cursors.mode, s.cursors.source) == ("CH1", "off", "CH1")
    assert scope.capture().frame["CH1"].y.size


def test_settings_that_were_given_as_objects_are_checked_as_well(scope):
    """Not every caller goes through a file: apply_settings and update take objects."""
    settings = T.ScopeSettings()
    settings.timebase.seconds_per_div = 0.0
    settings.ch1.unit_per_volt = 0.0
    scope.apply_settings(settings)
    assert scope.settings.timebase.seconds_per_div == 5e-9 and scope.settings.ch1.units_per_div > 0
    scope.update("timebase", T.TimebaseSettings(seconds_per_div=-3.0))
    assert scope.settings.timebase.seconds_per_div == 5e-9
    request = T.MeasurementRequest("vpp", "CH1")
    scope.update("measurements", [request])
    request.kind = "changed later"
    assert scope.settings.measurements[0].kind == "vpp"


def test_update_moves_numbers_into_their_limits(scope):
    changed = []
    scope.subscribe("settings", changed.append)
    for path, value, wanted in (
        ("timebase.seconds_per_div", 0, 5e-9), ("timebase.seconds_per_div", 1e9, 1000.0),
        ("ch1.unit_per_volt", 0, 1e-9), ("ch1.unit_per_volt", -1e30, -1e9), ("trigger.position", -2, 0.0),
        ("acquisition.average_count", 10**400, 65_536), ("timebase.record_length", -5, 0),
        ("timebase.record_length", 3, 16), ("timebase.sample_rate", 0, 0.0), ("timebase.sample_rate", 1e-9, 1.0),
        ("math.1.units_per_div", -1.0, 1e-15), ("trigger.serial.mask", 1e300, 2**64 - 1),
    ):  # fmt: skip
        scope.update(path, value)
        assert scope.get(path) == wanted and type(scope.get(path)) is type(wanted), path
    changed.clear()
    scope.update("timebase.seconds_per_div", 1e10)
    scope.update("trigger.position", -7.0)
    assert not changed, "nothing has changed"


@pytest.mark.parametrize(
    ("path", "value"),
    [("cursors.mode", "nonsense"), ("trigger.source", ""), ("trigger.source", "REF1"), ("ch1.hw_range", 3),
     ("spectrum.sources", ["CH1", "CH7"]), ("ch1.probe", math.inf), ("trigger.nth", math.inf),
     ("trigger.serial.thresholds.CH1", "high"), ("timebase.roll", "sometimes")],
)  # fmt: skip
def test_update_refuses_unknown_words(scope, path, value):
    before = scope.settings
    with pytest.raises(ValueError, match=path.replace(".", r"\.")):
        scope.update(path, value)
    assert scope.settings is before


@pytest.mark.parametrize(
    ("scale", "place"),
    [("timebase.seconds_per_div", "timebase.view_offset_s"),
     ("timebase.zoom_seconds_per_div", "timebase.zoom_center")],
)  # fmt: skip
def test_a_window_is_never_so_far_away_that_its_borders_meet(scope, scale, place):
    for sign in (-1, 1):
        scope.update_many({scale: 0.0, place: sign * 1e300})
        width, middle = scope.get(scale) * T.H_DIVS, scope.get(place)
        assert (middle + width) - middle == pytest.approx(width, rel=0.01)


def test_updates_are_quick(scope):
    begun = time.perf_counter()
    for k in range(100):
        scope.update("timebase.view_offset_s", k * 1e-6 + 1e-7)
    assert (time.perf_counter() - begun) / 100 < budget(0.02)
