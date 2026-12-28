# SPDX-License-Identifier: GPL-3.0-or-later
"""Losing the scope and getting it back: bad contacts, interference on the bus, failed requests.

How the system behaves while that happens differs.  On Linux a scope that returns has a new
address.  libusb on Windows shows it as if it had never left while the old handle is open, and
WinUSB fails requests on that handle with "no such device" or with a general error.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from scopestudio.core import types as T
from scopestudio.device.base import DeviceConfig, DeviceDisconnected, DeviceError
from scopestudio.device.demo import DemoDevice
from scopestudio.device.discovery import DeviceState, find_devices, open_device
from scopestudio.device.emulator import EmulatedBus
from scopestudio.device.hantek import Hantek6022
from scopestudio.device.protocol import DSO_6022BE, FirmwareState, Request
from scopestudio.device.transport import UsbFault, UsbIoError
from scopestudio.instrument import Instrument
from scopestudio.io import paths
from test_hantek_emulated import LibUsbOnEmulator

READY = FirmwareState.READY


@pytest.fixture(params=["linux", "windows", "windows, general error", "emulator"])
def backend(request):
    """One bus with nothing attached; ``backend.bus`` is the emulator behind it."""
    bus = EmulatedBus()
    bus.hides_returns = request.param != "linux"
    if request.param in ("windows, general error", "emulator"):
        bus.dead_handle_fault = UsbFault.IO
    if request.param == "emulator":
        bus.bus = bus
        yield bus
        return
    result = LibUsbOnEmulator(bus)
    result.bus = bus
    yield result
    result.close()


@pytest.fixture
def bus():
    return EmulatedBus()


@pytest.fixture
def instrument(monkeypatch):
    monkeypatch.setattr(Instrument, "RECONNECT_INTERVAL", 0.1)
    result = Instrument()
    result.log = []  # (event, payload) of everything about the device
    for event in ("error", "device", "state"):
        result.subscribe(event, lambda payload, event=event: result.log.append((event, payload)))
    yield result
    result.close()


def wait_until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return False


def errors(instrument):
    return [payload for event, payload in instrument.log if event == "error"]


def losses(instrument):
    return sum(event == "device" and payload is None for event, payload in instrument.log)


def connect(instrument, backend):
    """A scope with running firmware, connected to ``instrument``."""
    chip = backend.bus.add_device(state=READY)
    instrument.connect(open_device(backend=backend))
    return chip


def wait_for_return(instrument, number=1):
    assert wait_until(lambda: losses(instrument) == number and instrument.device is not None)


def is_delivering(instrument):
    return instrument.wait_for_result(5) is not None and instrument.wait_for_result(5) is not None


class Pulses:
    """Input signal: 1 ms pulses of 2 V, 3 V, 4 V, ... whenever :meth:`fire` is called."""

    def __init__(self, bus):
        self._bus, self._times = bus, []

    def __call__(self, channel, start, n, rate):
        t = (start + np.arange(n)) / rate
        volts = np.zeros(n)
        for number, begin in enumerate(tuple(self._times)):
            volts[(t >= begin) & (t < begin + 1e-3)] = 2.0 + number
        return volts

    def fire(self):
        self._times.append(self._bus.now() + 0.1)


def peak(instrument):
    return float(instrument.last.frame.traces["CH1"].y.max())


# --------------------------------------------------------------------------------------
# The scope leaves the bus for a moment
# --------------------------------------------------------------------------------------


def test_short_dropout_while_running(instrument, backend):
    """The scope is back before anybody looks, with its firmware still running."""
    chip = connect(instrument, backend)
    instrument.run()
    assert is_delivering(instrument)
    for number, seconds in ((1, 0.02), (2, 0.0)):
        chip.drop_out(seconds)
        wait_for_return(instrument, number)
        assert is_delivering(instrument)
        assert len(errors(instrument)) == number
    assert all(isinstance(e, DeviceDisconnected) for e in errors(instrument))
    assert not [r for r in chip.requests if r[0] == Request.MEMORY], "no upload is needed"
    assert len(backend._transports) == 1


def test_short_dropout_while_stopped(instrument, backend):
    """Only the next request finds out; it is carried out when the scope is back."""
    chip = connect(instrument, backend)
    chip.drop_out(0.02)
    time.sleep(0.05)
    instrument.run()
    wait_for_return(instrument)
    assert is_delivering(instrument)
    instrument.stop()
    chip.drop_out(0.02)
    time.sleep(0.05)
    instrument.update("device.cal_frequency_hz", 2000.0)
    wait_for_return(instrument, 2)
    assert chip.cal_frequency == 2000.0
    assert len(errors(instrument)) == 2


def test_connect_after_a_dropout(instrument, backend):
    """Whoever gives up waiting can connect the scope by hand."""
    instrument.RECONNECT_INTERVAL = 60.0
    chip = connect(instrument, backend)
    instrument.run()
    assert is_delivering(instrument)
    chip.drop_out(0.02)
    assert wait_until(lambda: losses(instrument) == 1 and chip.present)
    assert [d.state for d in find_devices(backend=backend)] == [DeviceState.READY]
    instrument.connect(open_device(find_devices(backend=backend)[0], backend=backend))
    assert not instrument.reconnecting and instrument.state is T.RunState.STOPPED
    instrument.run()
    assert is_delivering(instrument)


def test_lost_transport_makes_room_for_a_new_one(backend):
    chip = backend.bus.add_device(state=READY)
    scope = open_device(backend=backend)
    chip.drop_out(0.0)
    with pytest.raises(DeviceDisconnected):
        scope.configure(DeviceConfig())
    assert not scope.connected
    other = open_device(find_devices(backend=backend)[0], backend=backend)
    assert other.connected and not scope.connected
    scope.close()
    other.configure(DeviceConfig(2e6))
    assert chip.rate == 2e6
    other.close()
    assert not backend._transports


def test_open_again_without_close(backend):
    chip = backend.bus.add_device(state=READY)
    scope = open_device(backend=backend)
    scope.configure(DeviceConfig(4e6))
    chip.drop_out(0.0)
    with pytest.raises(DeviceDisconnected):
        scope.set_cal_frequency(100)
    chip.rate = 1e6
    scope.open()
    assert scope.connected and chip.rate == 4e6
    scope.close()


def test_failed_request_is_not_a_lost_scope(backend):
    chip = backend.bus.add_device(state=READY)
    scope = open_device(backend=backend)
    for fault in (UsbFault.IO, UsbFault.STALL):
        chip.fail_request(Request.CHANNELS, fault, times=3)
        with pytest.raises(UsbIoError):
            scope.configure(DeviceConfig())
        assert scope.connected
    scope.configure(DeviceConfig())
    scope.close()


# --------------------------------------------------------------------------------------
# Problems during the reconnection
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "problem",
    [
        DeviceDisconnected("the contact bounced"),
        UsbIoError("transfer error"),
        paths.FileError("folder"),
        OSError("disk"),
    ],
    ids=lambda e: type(e).__name__,
)
def test_reconnection_is_repeated_until_it_succeeds(instrument, backend, problem, monkeypatch):
    chip = connect(instrument, backend)
    instrument.run()
    assert is_delivering(instrument)
    failures = [problem, problem]
    original = Hantek6022.open

    def open_and_fail(self):
        original(self)
        if failures:
            chip.drop_out(0.0)
            raise failures.pop()

    monkeypatch.setattr(Hantek6022, "open", open_and_fail)
    chip.unplug()
    assert wait_until(lambda: instrument.reconnecting)
    chip.plug_in()
    wait_for_return(instrument)
    assert not failures and is_delivering(instrument)
    assert len(errors(instrument)) == 1, "the user is told once"
    assert len(backend._transports) == 1


def test_contact_bounces_after_opening(instrument, backend, monkeypatch):
    """The scope vanishes between opening it and the first request afterwards."""
    chip = connect(instrument, backend)
    instrument.run()
    assert is_delivering(instrument)
    original, bounces = Hantek6022.open, [1, 2]

    def open_and_bounce(self):
        original(self)
        if bounces:
            bounces.pop()
            chip.unplug()
            chip.plug_in()

    monkeypatch.setattr(Hantek6022, "open", open_and_bounce)
    chip.unplug()
    assert wait_until(lambda: instrument.reconnecting)
    chip.plug_in()
    wait_for_return(instrument)
    assert not bounces and is_delivering(instrument)
    assert len(errors(instrument)) == 1


def test_giving_up_releases_the_scope(instrument, backend):
    instrument.RECONNECT_INTERVAL = 60.0
    chip = connect(instrument, backend)
    instrument.run()
    chip.unplug()
    assert wait_until(lambda: instrument.reconnecting)
    instrument.disconnect()
    chip.plug_in()
    assert not instrument.reconnecting
    instrument._join_reconnection(5)
    assert instrument.device is None and not backend._transports
    assert chip.state is FirmwareState.NONE


def test_another_device_chosen_during_the_reconnection(instrument, bus, monkeypatch):
    """The old scope comes back while the user switches to the demo device."""
    chip = bus.add_device(state=READY)
    instrument.connect(open_device(backend=bus))
    old = instrument.device
    instrument.run()
    entered, proceed = threading.Event(), threading.Event()
    original = Hantek6022.open

    def slow_open(self):
        original(self)
        entered.set()
        assert proceed.wait(10)

    monkeypatch.setattr(Hantek6022, "open", slow_open)
    chip.unplug()
    chip.plug_in()
    assert entered.wait(10)
    demo = DemoDevice()
    instrument.connect(demo)
    proceed.set()
    instrument._join_reconnection(5)
    assert instrument.device is demo and instrument.engine.device is demo
    assert not old.connected and not bus._transports
    instrument.run()
    assert is_delivering(instrument)


def test_same_device_connected_by_hand_during_the_reconnection(instrument, bus, monkeypatch):
    chip = bus.add_device(state=READY)
    instrument.connect(open_device(backend=bus))
    device = instrument.device
    instrument.run()
    entered, original = threading.Event(), Hantek6022.open

    def slow_open(self):
        entered.set()
        time.sleep(0.1)
        original(self)

    monkeypatch.setattr(Hantek6022, "open", slow_open)
    chip.unplug()
    chip.plug_in()
    assert entered.wait(10)
    instrument.connect(device)
    assert instrument.device is device and device.connected and not instrument.reconnecting
    instrument.run()
    assert is_delivering(instrument)


def test_settings_changed_while_waiting_reach_the_device(instrument, bus):
    chip = bus.add_device(state=READY)
    instrument.connect(open_device(backend=bus))
    instrument.run()
    chip.unplug()
    assert wait_until(lambda: instrument.reconnecting)
    instrument.update_many({"device.cal_frequency_hz": 5000.0, "device.has_ac_mod": True})
    chip.plug_in()
    wait_for_return(instrument)
    assert chip.cal_frequency == 5000.0
    assert instrument.device.capabilities.ac_coupling


# --------------------------------------------------------------------------------------
# What goes on afterwards
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["normal", "auto"])
def test_armed_single_survives(instrument, bus, mode):
    pulses = Pulses(bus)
    chip = bus.add_device(state=READY, signal=pulses)
    instrument.connect(open_device(backend=bus))
    instrument.update_many({"trigger.mode": mode, "trigger.level": 1.0, "ch1.volts_per_div": 1.0})
    instrument.single()
    assert wait_until(lambda: instrument.state is T.RunState.ARMED)
    chip.unplug()
    assert wait_until(lambda: instrument.reconnecting)
    chip.plug_in()
    wait_for_return(instrument)
    assert wait_until(lambda: instrument.running)
    time.sleep(0.3)
    assert instrument.state is T.RunState.ARMED and instrument.last is None
    pulses.fire()
    assert wait_until(lambda: instrument.state is T.RunState.STOPPED and instrument.last is not None)
    assert peak(instrument) == pytest.approx(2.0, abs=0.1)
    pulses.fire()
    time.sleep(0.4)
    assert peak(instrument) == pytest.approx(2.0, abs=0.1), "the captured event must stay"


def test_stopped_record_survives(instrument, bus):
    chip = bus.add_device(state=READY)
    instrument.connect(open_device(backend=bus))
    instrument.update("trigger.level", 1.0)
    record = instrument.capture().frame
    chip.unplug()
    instrument.update("device.cal_frequency_hz", 2000.0)
    assert instrument.reconnecting
    chip.plug_in()
    wait_for_return(instrument)
    time.sleep(0.3)
    assert instrument.state is T.RunState.STOPPED
    assert instrument.last.frame.seq == record.seq


def test_completed_single_is_not_repeated(instrument, bus):
    chip = bus.add_device(state=READY)
    instrument.connect(open_device(backend=bus))
    instrument.update("trigger.level", 1.0)
    instrument.run()
    assert is_delivering(instrument)
    instrument.single()
    assert wait_until(lambda: instrument.state is T.RunState.STOPPED)
    chip.unplug()
    instrument.update("device.cal_frequency_hz", 2000.0)
    chip.plug_in()
    wait_for_return(instrument)
    time.sleep(0.3)
    assert instrument.state is T.RunState.STOPPED


@pytest.mark.parametrize(
    ("before", "pressed", "after"),
    [
        ("run", ["stop"], T.RunState.STOPPED),
        ("run", ["single"], T.RunState.ARMED),
        ("run", ["force_trigger"], T.RunState.AUTO),
        ("single", ["stop"], T.RunState.STOPPED),
        ("single", ["stop", "run"], T.RunState.AUTO),
        ("single", ["force_trigger"], T.RunState.ARMED),
        ("single", ["stop", "force_trigger"], T.RunState.ARMED),
        ("stop", ["run"], T.RunState.AUTO),
        ("stop", ["run", "stop"], T.RunState.STOPPED),
    ],
)
def test_buttons_pressed_while_waiting(instrument, bus, before, pressed, after):
    chip = bus.add_device(state=READY, signal=Pulses(bus))
    instrument.connect(open_device(backend=bus))
    instrument.update("trigger.level", 1.0)
    getattr(instrument, before)()
    chip.unplug()
    instrument.update("device.cal_frequency_hz", 2000.0)
    assert wait_until(lambda: instrument.reconnecting and losses(instrument))
    for name in pressed:
        getattr(instrument, name)()
    chip.plug_in()
    wait_for_return(instrument)
    assert wait_until(lambda: instrument.state is after)
    time.sleep(0.3)
    assert instrument.state is after


def test_stop_followed_by_run_is_running(instrument, bus):
    """The report of the stop arrives after run() was called."""
    chip = bus.add_device(state=READY)
    instrument.connect(open_device(backend=bus))
    for _ in range(5):
        instrument.run()
        instrument.stop()
    instrument.run()
    assert is_delivering(instrument)
    chip.unplug()
    chip.plug_in()
    wait_for_return(instrument)
    assert is_delivering(instrument)


def test_loaded_record_is_not_replaced(instrument, bus):
    chip = bus.add_device(state=READY)
    instrument.connect(open_device(backend=bus))
    instrument.run()
    frame = instrument.wait_for_result(5).frame
    chip.unplug()
    assert wait_until(lambda: instrument.reconnecting)
    instrument.show_frame(frame)
    chip.plug_in()
    wait_for_return(instrument)
    time.sleep(0.3)
    assert instrument.state is T.RunState.STOPPED and instrument.last.frame.seq == frame.seq


def test_capture_goes_on_after_a_dropout(instrument, bus):
    pulses = Pulses(bus)
    chip = bus.add_device(state=READY, signal=pulses)
    instrument.connect(open_device(backend=bus))
    instrument.update_many({"trigger.mode": "normal", "trigger.level": 1.0, "ch1.volts_per_div": 1.0})

    def disturb():
        time.sleep(0.2)
        chip.drop_out(0.02)
        wait_for_return(instrument)
        time.sleep(0.2)
        pulses.fire()

    thread = threading.Thread(target=disturb)
    thread.start()
    result = instrument.capture(timeout=10)
    thread.join()
    assert result.frame.triggered and peak(instrument) == pytest.approx(2.0, abs=0.1)


# --------------------------------------------------------------------------------------
# Connecting fails
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "problem", [DeviceDisconnected("gone"), KeyboardInterrupt()], ids=["lost", "aborted"]
)
def test_failed_connection_releases_the_scope(instrument, backend, problem, monkeypatch):
    chip = backend.bus.add_device(state=READY)
    scope = open_device(backend=backend)
    with monkeypatch.context() as patch:

        def fail(hz):
            raise problem

        patch.setattr(scope, "set_cal_frequency", fail)
        with pytest.raises(type(problem)):
            instrument.connect(scope)
    assert not scope.connected and not backend._transports
    assert instrument.device is None and instrument.engine.device is None
    instrument.connect(open_device(find_devices(backend=backend)[0], backend=backend))
    assert instrument.device_info.serial == chip.serial


def test_unsupported_calibration_frequency_does_not_prevent_connecting(instrument, backend):
    chip = backend.bus.add_device(state=READY)
    scope = open_device(backend=backend)
    chip.fail_request(Request.CAL_FREQUENCY, UsbFault.IO, times=3)
    instrument.connect(scope)
    assert instrument.device is scope
    (error,) = errors(instrument)
    assert isinstance(error, DeviceError) and not isinstance(error, DeviceDisconnected)
    instrument.run()
    assert is_delivering(instrument)


def test_unusable_calibration_folder_does_not_prevent_connecting(instrument, bus, tmp_path, monkeypatch):
    chip = bus.add_device(state=READY)
    obstacle = tmp_path / "file"
    obstacle.write_text("")
    monkeypatch.setenv("SCOPESTUDIO_HOME", str(obstacle / "home"))
    instrument.connect(open_device(backend=bus))
    assert instrument.device.calibration.offset == chip.offsets, "that of the EEPROM"


# --------------------------------------------------------------------------------------
# Trouble while the firmware starts
# --------------------------------------------------------------------------------------


class Schedule:
    """Does things to a scope at given times after its firmware has been started."""

    def __init__(self, bus, chip, events, monkeypatch):
        self._bus, self._chip, self._events = bus, chip, list(events)
        self._began = None
        self._sleep = bus.sleep
        monkeypatch.setattr(bus, "sleep", self)

    def __call__(self, seconds):
        self._sleep(seconds)
        if self._began is None and self._chip.state is READY:
            self._began = self._bus.now()
        while self._events and self._began is not None:
            delay, action = self._events[0]
            if self._bus.now() < self._began + delay:
                break
            del self._events[0]
            action()


@pytest.mark.parametrize("kind", ["scope", "blank chip", "foreign firmware"])
def test_contact_bounces_while_the_firmware_starts(backend, monkeypatch, kind):
    """The scope has lost its firmware again and waits for the next upload."""
    bus = backend.bus
    chip = bus.add_device(
        blank=kind == "blank chip",
        state=FirmwareState.FOREIGN if kind == "foreign firmware" else FirmwareState.NONE,
    )
    Schedule(bus, chip, [(0.3, chip.unplug), (0.5, chip.plug_in)], monkeypatch)
    begin = bus.now()
    scope = Hantek6022(chip.entry(), backend=backend, blank_model=DSO_6022BE)
    scope.open()
    assert scope.connected and chip.state is READY
    assert bus.now() - begin < 6
    scope.close()


def test_upload_is_not_repeated_without_need(backend):
    chip = backend.bus.add_device()
    open_device(backend=backend).close()
    starts = [r for r in chip.requests if r == (Request.MEMORY, 0xE600, b"\x00")]
    assert len(starts) == 1


def test_waits_for_the_driver_after_a_bounce(bus, monkeypatch):
    """Windows may still be busy with the returned scope; that is no reason to give up."""
    chip = bus.add_device()

    def come_back():
        chip.plug_in()
        chip.open_fault = UsbFault.NO_DRIVER

    def bind():
        chip.open_fault = None

    Schedule(bus, chip, [(0.3, chip.unplug), (0.5, come_back), (4.0, bind)], monkeypatch)
    scope = open_device(backend=bus)
    assert scope.connected
    scope.close()


def test_firmware_that_does_not_start_at_first(backend):
    chip = backend.bus.add_device()
    chip.failed_boots = 1
    begin = backend.bus.now()
    scope = open_device(backend=backend)
    assert scope.connected and backend.bus.now() - begin < 10
    scope.close()


def test_firmware_that_never_starts(backend):
    chip = backend.bus.add_device()
    chip.failed_boots = 100
    begin = backend.bus.now()
    with pytest.raises(DeviceError, match="does not start its firmware") as error:
        open_device(backend=backend)
    assert chip.failed_boots == 97
    assert backend.bus.now() - begin < 15
    assert error.value.hint and "WinUSB" not in error.value.hint
    assert not backend._transports
