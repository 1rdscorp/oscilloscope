# SPDX-License-Identifier: GPL-3.0-or-later
"""The real 6022 driver on emulated scopes.

Everything about streaming runs twice: on the emulator's own transport and on
``LibUsbTransport`` with a stand-in for the python-libusb1 module that talks to the same
emulated device.
"""

from __future__ import annotations

import math
import sys
import threading
import time
import types
from collections import deque

import numpy as np
import pytest

from scopestudio.core.types import DeviceSettings
from scopestudio.device import hantek, transport
from scopestudio.device.base import (
    COUNTS_PER_VOLT,
    DeviceConfig,
    DeviceDisconnected,
    DeviceDriverMissing,
    DeviceError,
    DeviceNotFound,
)
from scopestudio.device.emulator import EmulatedBus, factory_eeprom
from scopestudio.device.hantek import Hantek6022, plan_transfers
from scopestudio.device.protocol import (
    DSO_2020,
    DSO_6022BE,
    DSO_6022BL,
    FirmwareState,
    Request,
    encode_calibration,
)
from scopestudio.device.transport import (
    DeviceInUse,
    LibUsbBackend,
    UsbFault,
    UsbIoError,
    UsbLibraryMissing,
    find_bundled_library,
    usb_error,
)

usb1 = pytest.importorskip("usb1")
READY = FirmwareState.READY
NONE = FirmwareState.NONE

# --------------------------------------------------------------------------------------
# A stand-in for python-libusb1
# --------------------------------------------------------------------------------------


class FakeTransfer:
    def __init__(self, handle: FakeHandle) -> None:
        self.handle = handle
        self.submitted = self.cancelled = self.closed = False
        self.status, self.length = usb1.TRANSFER_COMPLETED, 0

    def setBulk(self, endpoint, buffer, callback):
        assert endpoint == 0x86
        self.buffer, self.callback = buffer, callback

    def submit(self):
        context = self.handle.context
        with context.condition:
            assert not self.submitted and not self.closed
            if len(self.handle.queue) >= context.max_transfers:
                raise usb1.USBErrorNoMem
            self.handle._call(self.handle.scope.check_connection)
            self.submitted, self.cancelled = True, False
            self.handle.queue.append(self)
            self.handle.update_queue()
            context.condition.notify_all()

    def cancel(self):
        context = self.handle.context
        with context.condition:
            if not self.submitted or self.cancelled:
                raise usb1.USBErrorNotFound
            self.cancelled = True
            context.condition.notify_all()

    def close(self):
        assert not self.submitted, "a transfer in flight must not be freed"
        self.closed = True

    def getStatus(self):
        return self.status

    def getActualLength(self):
        return self.length

    def getBuffer(self):
        return self.buffer


class FakeHandle:
    def __init__(self, device: FakeDevice) -> None:
        self.device, self.context = device, device.context
        self.scope, self.generation = device.scope, device.scope.generation
        self.queue: deque[FakeTransfer] = deque()
        self.claimed = self.closed = False
        self.transfers: list[FakeTransfer] = []
        self.context.handles.append(self)
        self.reference = FakeDevice(self.context, self.scope)

    def _call(self, function, *args):
        assert not self.closed
        try:
            return function(self.generation, *args)
        except DeviceError as exc:
            raise as_usb1_error(exc) from None

    def claimInterface(self, number):
        if self.scope.claim_fault:
            raise usb1.USBErrorBusy
        self.claimed = True

    def releaseInterface(self, number):
        self.claimed = False

    def getSerialNumber(self):
        return self.scope.serial if self.scope.state is READY else None

    def controlWrite(self, kind, request, value, index, data, timeout):
        assert self.claimed and kind == 0x40 and index == 0 and timeout > 0
        self._call(self.scope.control_write, request, value, data)
        return len(data)

    def controlRead(self, kind, request, value, index, length, timeout):
        assert self.claimed and kind == 0xC0 and index == 0 and timeout > 0
        return bytearray(self._call(self.scope.control_read, request, value, length))

    def clearHalt(self, endpoint):
        assert endpoint == 0x86
        self._call(self.scope.clear_halt)

    def getTransfer(self):
        self.transfers.append(FakeTransfer(self))
        return self.transfers[-1]

    def update_queue(self):
        self.scope.set_queued(self.generation, sum(len(t.buffer) for t in self.queue))

    def close(self):
        assert not self.queue, "closing a handle with transfers in flight can block for ever"
        self.closed = True
        self.reference.close()


class FakeDevice:
    """A reference to a libusb_device.

    libusb on Windows keeps using the object it has for a device node, with the address of old,
    as long as somebody holds a reference to it.
    """

    def __init__(self, context: FakeContext, scope) -> None:
        self.context, self.scope = context, scope
        self.ids = scope.usb_id
        self.address = 100 * context.bus.devices.index(scope) + scope.generation + 1
        self.node = scope, self.ids
        self.closed = False
        if context.bus.hides_returns:
            known = [d for d in context.references if d.node == self.node]
            self.address = known[0].address if known else self.address
        context.references.append(self)

    def getVendorID(self):
        return self.ids[0]

    def getProductID(self):
        return self.ids[1]

    def getbcdDevice(self):
        return 0x0210 if self.scope.state is READY else 0

    def getBusNumber(self):
        return int(self.scope.location.split("-")[0])

    def getPortNumberList(self):
        return [int(p) for p in self.scope.location.split("-")[1].split(".")]

    def getDeviceAddress(self):
        return self.address

    def getDeviceSpeed(self):
        return usb1.SPEED_HIGH if self.scope.high_speed else usb1.SPEED_FULL

    def open(self):
        fault = self.scope.entry().fault
        if fault is not None:
            raise as_usb1_error(usb_error(fault, "open"), opening=True)
        return FakeHandle(self)

    def close(self):
        if not self.closed:
            self.closed = True
            self.context.references.remove(self)


class FakeContext:
    def __init__(self, bus: EmulatedBus, max_transfers: int) -> None:
        self.bus, self.max_transfers = bus, max_transfers
        self.condition = threading.Condition(threading.RLock())
        self.handles: list[FakeHandle] = []
        self.references: list[FakeDevice] = []
        self.interrupted = self.opened = False

    def open(self):
        self.opened = True

    def close(self):
        assert all(h.closed for h in self.handles)
        self.opened = False

    def getDeviceIterator(self, skip_on_error):
        assert self.opened and skip_on_error
        return iter([FakeDevice(self, scope) for scope in self.bus.devices if scope.present])

    def interruptEventHandler(self):
        with self.condition:
            self.interrupted = True
            self.condition.notify_all()

    def handleEventsTimeout(self, seconds):
        end = time.monotonic() + seconds
        with self.condition:
            while time.monotonic() < end and not self.interrupted:
                if any([self._poll(handle) for handle in self.handles]):
                    return
                self.condition.wait(0.0005 if any(h.queue for h in self.handles) else 0.05)
            self.interrupted = False

    def _poll(self, handle: FakeHandle) -> bool:
        """Complete the oldest transfer of ``handle`` if possible and run its callback."""
        cancelled = next((t for t in handle.queue if t.cancelled), None)
        transfer = cancelled or (handle.queue[0] if handle.queue else None)
        if transfer is None:
            return False
        if cancelled is not None:
            transfer.status, transfer.length = usb1.TRANSFER_CANCELLED, 0
        else:
            try:
                result = handle.scope.bulk_read(handle.generation, len(transfer.buffer))
            except DeviceError as exc:
                statuses = {UsbFault.STALL: usb1.TRANSFER_STALL, UsbFault.IO: usb1.TRANSFER_ERROR}
                fault = exc.fault if isinstance(exc, UsbIoError) else UsbFault.NO_DEVICE
                transfer.status, transfer.length = statuses.get(fault, usb1.TRANSFER_NO_DEVICE), 0
            else:
                if isinstance(result, float):
                    return False
                transfer.status, transfer.length = usb1.TRANSFER_COMPLETED, len(result[0])
                transfer.buffer[: len(result[0])] = result[0]
        handle.queue.remove(transfer)
        transfer.submitted = False
        handle.update_queue()
        self.condition.release()  # callbacks run without any lock that submit() needs
        try:
            transfer.callback(transfer)
        finally:
            self.condition.acquire()
        return True


def as_usb1_error(error: DeviceError, opening: bool = False) -> Exception:
    if isinstance(error, DeviceDriverMissing):
        return usb1.USBErrorNotSupported()
    if isinstance(error, DeviceInUse):
        return usb1.USBErrorAccess()
    if isinstance(error, UsbIoError):
        faults = {UsbFault.STALL: usb1.USBErrorPipe, UsbFault.TIMEOUT: usb1.USBErrorTimeout}
        return faults.get(error.fault, usb1.USBErrorIO)()
    return usb1.USBErrorNoDevice()


def fake_usb1(bus: EmulatedBus, max_transfers: int = 1000) -> types.SimpleNamespace:
    """The real module with its library calls replaced (it loads libusb only when needed)."""
    names = {k: v for k, v in vars(usb1).items() if k.startswith(("USBError", "TRANSFER_", "SPEED_"))}
    module = types.SimpleNamespace(**names)
    module.contexts = []

    def make_context():
        module.contexts.append(FakeContext(bus, max_transfers))
        return module.contexts[-1]

    module.USBContext = make_context
    module.getVersion = lambda: types.SimpleNamespace(major=1, minor=0, micro=30)
    return module


class LibUsbOnEmulator(LibUsbBackend):
    """The libusb backend with the emulator's clock."""

    def __init__(self, bus: EmulatedBus, **options) -> None:
        super().__init__(fake_usb1(bus, **options))
        self._bus = bus

    def now(self):
        return self._bus.now()

    def sleep(self, seconds):
        self._bus.sleep(seconds)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

PERIOD = 211  # prime, so that no loss of whole packets goes unnoticed


def index_signal(channel: str, start: int, n: int, rate: float) -> np.ndarray:
    """Volts whose ADC code at gain x1 tells the sample index: CH1 = i, CH2 = 7 i, mod 211."""
    index = (start + np.arange(n, dtype=np.int64)) * (1 if channel == "CH1" else 7)
    return (index % PERIOD - 105) / COUNTS_PER_VOLT[1]


class Collector:
    """Records what a stream delivers."""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.blocks: list[tuple[np.ndarray, bool]] = []
        self.errors: list[DeviceError] = []
        self.samples = 0

    def on_data(self, samples: np.ndarray, discontinuity: bool) -> None:
        assert samples.dtype == np.uint8 and samples.ndim == 2 and len(samples)
        with self.condition:
            self.blocks.append((samples.copy(), discontinuity))
            self.samples += len(samples)
            self.condition.notify_all()

    def on_error(self, error: DeviceError) -> None:
        with self.condition:
            self.errors.append(error)
            self.condition.notify_all()

    def wait(self, condition, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        with self.condition:
            while not condition():  # polled, since not every condition is announced here
                assert time.monotonic() < deadline, (self.samples, self.errors)
                self.condition.wait(0.01)

    def wait_samples(self, count: int) -> None:
        self.wait(lambda: self.samples >= count or self.errors)
        assert not self.errors, self.errors

    def wait_more(self, count: int = 5000) -> None:
        self.wait_samples(self.samples + count)

    @property
    def discontinuities(self) -> int:
        return sum(d for _, d in self.blocks)

    def segments(self) -> list[np.ndarray]:
        """The data cut at every discontinuity."""
        parts: list[list[np.ndarray]] = []
        for samples, discontinuity in self.blocks:
            if discontinuity:
                parts.append([])
            parts[-1].append(samples)
        return [np.concatenate(p) for p in parts]


def assert_gapless(scope: Hantek6022, samples: np.ndarray) -> None:
    """Check ``samples`` against :func:`index_signal`, using the calibration of the driver."""
    codes = []
    for column in range(samples.shape[1]):
        channel = f"CH{column + 1}"
        zero = scope.calibration.zero(channel, 1, scope.config.sample_rate)
        codes.append(np.rint(samples[:, column] - zero).astype(int) + 105)
        assert codes[-1].min() >= 0 and codes[-1].max() < PERIOD
        assert np.all(np.diff(codes[-1]) % PERIOD == (1 if column == 0 else 7))
    if len(codes) == 2:
        assert np.all((codes[0] * 7 - codes[1]) % PERIOD == 0), "channels are not in step"


@pytest.fixture(params=["emulator", "libusb"])
def make_backend(request):
    """Build a backend of either kind on an :class:`EmulatedBus`."""
    backends = []

    def make(bus: EmulatedBus):
        if request.param == "emulator":
            return bus
        backends.append(LibUsbOnEmulator(bus))
        return backends[-1]

    yield make
    for backend in backends:
        backend.close()
        assert not [t for t in threading.enumerate() if t.name == "libusb-events"]


@pytest.fixture
def bus():
    return EmulatedBus()


@pytest.fixture
def scopes():
    """Close all scopes at the end, even if the test fails."""
    opened: list[Hantek6022] = []
    yield opened
    for scope in opened:
        scope.close()


@pytest.fixture
def running(bus, make_backend, scopes):
    """An opened scope with firmware and the index signal on both inputs."""
    device = bus.add_device(state=READY, signal=index_signal)
    scope = Hantek6022(backend=make_backend(bus))
    scopes.append(scope)
    scope.open()
    device.requests.clear()
    return scope, device


@pytest.fixture
def quick_timeout(monkeypatch):
    monkeypatch.setattr(hantek, "_SILENCE_TIMEOUT", 0.2)


# --------------------------------------------------------------------------------------
# Opening and firmware
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("state", [NONE, FirmwareState.FOREIGN])
def test_open_uploads_the_firmware(bus, make_backend, scopes, state):
    device = bus.add_device(state=state)
    scope = Hantek6022(backend=make_backend(bus))
    scopes.append(scope)
    scope.open()
    assert device.state is READY
    assert (scope.info.model, scope.info.serial) == ("DSO-6022BE", device.serial)
    assert (scope.info.firmware, scope.info.location) == ("2.10", "1-1")
    assert not scope.info.is_demo and scope.connected
    memory = [(v, d) for r, v, d in device.requests if r == Request.MEMORY]
    assert memory[0] == (0xE600, b"\x01") and memory[-1] == (0xE600, b"\x00")
    assert scope.calibration.source == "eeprom"
    assert scope.calibration.offset == device.offsets


def test_open_with_running_firmware_does_not_upload(running):
    scope, device = running
    assert not [r for r in device.requests if r[0] == Request.MEMORY]
    before = len(device.requests)
    scope.open()  # already open: nothing happens
    assert len(device.requests) == before


@pytest.mark.parametrize("fault", [None, UsbFault.NO_DEVICE, UsbFault.STALL])
def test_the_last_upload_request_may_fail(bus, scopes, fault):
    device = bus.add_device()
    device.release_fault = fault
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    scope.open()
    assert scope.connected


def test_open_sends_the_whole_configuration(bus, scopes):
    device = bus.add_device(state=READY)
    device.gains = {"CH1": 10, "CH2": 10}  # left over from another program
    device.channels, device.cal_frequency, device.coupling = 1, 50.0, 0
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    scope.open()
    assert device.gains == {"CH1": 1, "CH2": 1}
    assert (device.channels, device.cal_frequency, device.coupling) == (2, 1000.0, 0x11)


def test_corrupted_upload_is_repaired(bus, scopes):
    device = bus.add_device()
    device.corrupt_writes = 2
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    scope.open()
    assert device.state is READY


@pytest.mark.parametrize("answer", ["wrong", "stall"])
def test_scope_whose_memory_cannot_be_checked_works(bus, scopes, caplog, answer):
    """Report from the first real scope: the check failed.  Only the start of the firmware may decide."""
    device = bus.add_device()
    device.memory_reads = answer
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    with caplog.at_level("WARNING"):
        scope.open()
    assert device.state is READY
    assert "although the check of the upload failed" in caplog.text


def test_upload_falls_back_to_single_packets(bus, scopes):
    device = bus.add_device()
    device.large_writes_broken = True
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    scope.open()
    assert device.state is READY


def test_permanently_corrupted_upload_is_reported(bus):
    device = bus.add_device()
    device.corrupt_writes = 100_000
    scope = Hantek6022(backend=bus)
    with pytest.raises(DeviceNotFound) as caught:
        scope.open()
    assert "blocks differ" in caught.value.hint and "sent" in caught.value.hint


def test_healthy_upload_passes_its_check(bus, scopes, caplog):
    """The chip reads its RAM from even addresses only.  The first real scope was refused because of that."""
    device = bus.add_device()
    channel = bus.open(device.entry())
    channel.control_write(Request.MEMORY, 0xE600, b"\x01")
    channel.control_write(Request.MEMORY, 0x0100, b"\x01\x02\x03\x04")
    assert channel.control_read(Request.MEMORY, 0x0101, 2) == b"\x01\x02", (
        "the emulator must behave like the chip"
    )
    channel.close()
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    with caplog.at_level("WARNING"):
        scope.open()
    assert device.state is READY and not caplog.records


def test_windows_may_take_long_to_set_up_the_running_scope(bus, scopes):
    """The first time on a PC the scope is not even listed until its driver is there."""
    bus.hides_driverless = True
    bus.add_device().driver_delay = 40.0
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    scope.open()
    assert scope.connected


@pytest.mark.parametrize("fault", [UsbFault.TIMEOUT, UsbFault.STALL, UsbFault.IO])
@pytest.mark.parametrize(
    "request_", [Request.MEMORY, Request.GAIN_CH1, Request.COUPLING, Request.CAL_FREQUENCY]
)
def test_a_passing_fault_does_not_end_the_connection(bus, scopes, request_, fault):
    device = bus.add_device()
    device.fail_request(request_, fault, times=2)
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    scope.open()
    assert scope.connected


def test_scope_that_cannot_be_opened_right_after_the_upload(bus, scopes, monkeypatch):
    device = bus.add_device()
    original, failures = bus.open, [1, 1, 1]

    def busy(entry):
        if device.state is READY and failures:
            failures.pop()
            raise usb_error(UsbFault.ACCESS, "open the scope")
        return original(entry)

    monkeypatch.setattr(bus, "open", busy)
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    scope.open()
    assert scope.connected and not failures


def test_first_start_is_repeated(bus, scopes):
    device = bus.add_device()
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    scope.open()
    device.fail_request(Request.START, UsbFault.STALL, times=4)  # more than one request is repeated
    got = threading.Event()
    scope.start(lambda *_a: got.set(), lambda error: None)
    assert got.wait(5)
    scope.stop()


def test_emulated_scope_dies_with_a_wrong_image(bus):
    """The emulator must notice a bad image, or the tests above prove nothing."""
    device = bus.add_device()
    device.reenumeration_time = 0.0
    device.release_fault = None
    channel = bus.open(device.entry())
    channel.control_write(Request.MEMORY, 0xE600, b"\x01")
    channel.control_write(Request.MEMORY, 0x0000, b"\x02\x00\xc6")
    channel.control_write(Request.MEMORY, 0xE600, b"\x00")
    assert not device.present and bus.list_devices() == []


def test_upload_survives_timeouts(bus, scopes):
    device = bus.add_device()
    device.fail_request(Request.MEMORY, UsbFault.TIMEOUT, times=3)
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    scope.open()
    assert scope.connected


def test_scope_that_does_not_come_back(bus):
    bus.add_device().reenumeration_time = 60.0
    before = bus.now()
    with pytest.raises(DeviceNotFound, match="did not come back") as error:
        Hantek6022(backend=bus).open()
    assert "04B5:6022" in error.value.hint
    assert 15 < bus.now() - before < 20


def test_waits_for_the_driver_of_the_second_id(bus, make_backend, scopes):
    bus.add_device().driver_delay = 6.0
    scope = Hantek6022(backend=make_backend(bus))
    scopes.append(scope)
    scope.open()
    assert scope.connected


def test_driver_missing_for_the_second_id_only(bus, make_backend):
    bus.add_device().running_open_fault = UsbFault.NO_DRIVER
    with pytest.raises(DeviceDriverMissing) as error:
        Hantek6022(backend=make_backend(bus)).open()
    assert error.value.hint


@pytest.mark.parametrize(
    ("fault", "expected"),
    [(UsbFault.NO_DRIVER, DeviceDriverMissing), (UsbFault.ACCESS, DeviceInUse), (UsbFault.IO, UsbIoError)],
)
@pytest.mark.parametrize("state", [NONE, READY])
def test_errors_when_opening(bus, make_backend, fault, expected, state):
    device = bus.add_device(state=state)
    device.open_fault = fault
    scope = Hantek6022(backend=make_backend(bus))
    with pytest.raises(expected):
        scope.open()
    device.open_fault = None
    scope.open()
    scope.close()


def test_claimed_by_another_program(bus, make_backend):
    device = bus.add_device(state=READY)
    device.claim_fault = UsbFault.ACCESS
    with pytest.raises(DeviceInUse) as error:
        Hantek6022(backend=make_backend(bus)).open()
    assert error.value.hint


def test_open_twice_in_one_program(running, make_backend):
    scope, _ = running
    with pytest.raises(DeviceInUse):
        Hantek6022(backend=scope.backend).open()
    assert scope.connected


def test_no_scope(bus, make_backend):
    with pytest.raises(DeviceNotFound):
        Hantek6022(backend=make_backend(bus)).open()


@pytest.mark.parametrize("model", [DSO_6022BL, DSO_2020])
def test_other_models(bus, scopes, model):
    device = bus.add_device(model=model)
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    scope.open()
    assert scope.info.model == model.name
    assert device.usb_id == model.running_id


def test_damaged_boot_record(bus, scopes):
    """A scope with an erased EEPROM works once the user has said what it is."""
    device = bus.add_device(blank=True, eeprom=b"\xff" * 256)
    with pytest.raises(DeviceNotFound):
        Hantek6022(backend=bus).open()
    scope = Hantek6022(device.entry(), backend=bus, blank_model=DSO_6022BE)
    scopes.append(scope)
    scope.open()
    assert scope.calibration.source == "default"
    assert scope.info.model == "DSO-6022BE"


def test_failed_eeprom_read_does_not_become_a_calibration(bus, scopes):
    bus.add_device(state=READY).eeprom_read_broken = True
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    scope.open()
    assert scope.calibration.source == "default"
    assert scope.calibration.zero("CH1", 1, 1e6) == 128.0


def test_scope_without_a_working_eeprom_can_be_used(bus, scopes):
    device = bus.add_device(state=READY)
    device.fail_request(Request.EEPROM, UsbFault.TIMEOUT, times=2)
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    scope.open()
    assert scope.calibration.source == "default" and scope.eeprom == b""
    scope.write_eeprom(8, b"\x85")
    assert scope.eeprom == bytes(device.eeprom)
    assert scope.calibration.offset["CH1"][10] == 5.0


def test_unplugged_while_opening(bus):
    device = bus.add_device(state=READY)
    original = device.control_read

    def vanish(*args):
        device.unplug()
        return original(*args)

    device.control_read = vanish
    scope = Hantek6022(backend=bus)
    with pytest.raises(DeviceDisconnected):
        scope.open()
    assert not scope.connected


# -- several scopes --------------------------------------------------------------------


def test_choose_by_location(bus, make_backend, scopes):
    first, second = bus.add_device(), bus.add_device(location="1-4.2")
    scope = Hantek6022(second.entry(), backend=make_backend(bus))
    scopes.append(scope)
    scope.open()
    assert scope.info.serial == second.serial
    assert first.state is NONE, "the other scope must be left alone"


def test_choose_by_serial_before_the_upload(bus, make_backend, scopes):
    """Serial numbers only exist with firmware, so the driver has to find out."""
    first, second, third = bus.add_device(), bus.add_device(), bus.add_device()
    remembered = transport.UsbDeviceEntry(0x04B5, 0x6022, serial=second.serial, location="9-9")
    scope = Hantek6022(remembered, backend=make_backend(bus))
    scopes.append(scope)
    scope.open()
    assert scope.info.serial == second.serial
    assert first.state is READY and third.state is NONE


def test_serial_that_is_not_attached(bus):
    bus.add_device(state=READY)
    bus.add_device()
    wanted = transport.UsbDeviceEntry(0x04B5, 0x6022, serial="nobody", location="1-1")
    with pytest.raises(DeviceNotFound, match="nobody"):
        Hantek6022(wanted, backend=bus).open()


def test_two_scopes_at_the_same_time(bus, make_backend, scopes):
    backend = make_backend(bus)
    collectors = []
    for _ in range(2):
        device = bus.add_device(signal=index_signal)
        scope = Hantek6022(device.entry(), backend=backend)
        scopes.append(scope)
        scope.open()
        collectors.append(Collector())
        scope.start(collectors[-1].on_data, collectors[-1].on_error)
    assert scopes[0].info.serial != scopes[1].info.serial
    for scope, collector in zip(scopes, collectors, strict=True):
        collector.wait_samples(50_000)
        scope.stop()
        assert_gapless(scope, *collector.segments())
    scopes[0].close()
    collectors[1].samples = 0
    scopes[1].start(collectors[1].on_data, collectors[1].on_error)
    collectors[1].wait_samples(10_000)


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


def test_configure_sends_the_right_codes(running):
    scope, device = running
    applied = scope.configure(DeviceConfig(sample_rate=500e3, channels=("CH1",), range_ch1=5, range_ch2=10))
    assert applied == DeviceConfig(500e3, ("CH1",), 5, 10)
    assert {(r, d[0]) for r, _, d in device.requests} == {
        (0xE4, 1), (0xE0, 5), (0xE1, 10), (0xE2, 150), (0xE5, 0x11),
    }  # fmt: skip
    assert (device.rate, device.channels, device.gains) == (500e3, 1, {"CH1": 5, "CH2": 10})


def test_configure_returns_what_the_hardware_can_do(running):
    scope, _ = running
    assert scope.configure(DeviceConfig(1.3e6)).sample_rate == 1e6
    assert scope.configure(DeviceConfig(48e6)).sample_rate == 15e6
    assert scope.configure(DeviceConfig(40e6, ("CH1",))).sample_rate == 30e6
    assert scope.configure(DeviceConfig(1.0)).sample_rate == 20e3
    assert scope.configure(DeviceConfig(1e6, ("CH2",))).channels == ("CH1", "CH2")
    assert scope.configure(DeviceConfig(1e6, ("CH2", "CH1"))).channels == ("CH1", "CH2")
    assert scope.configure(DeviceConfig(1e6, block=-5)).block == 0
    fast = scope.configure(DeviceConfig(48e6, ("CH1",), block=100_000))
    assert (fast.sample_rate, fast.block) == (48e6, 2048)
    assert scope.config == fast


@pytest.mark.parametrize(
    "config",
    [
        DeviceConfig(range_ch1=3), DeviceConfig(range_ch2=0), DeviceConfig(sample_rate=0.0),
        DeviceConfig(sample_rate=math.nan), DeviceConfig(channels=()), DeviceConfig(channels=("CH3",)),
    ],
)  # fmt: skip
def test_configure_rejects_nonsense(running, config):
    scope, device = running
    with pytest.raises(DeviceError):
        scope.configure(config)
    assert device.requests == []


def test_coupling_needs_the_modification(running):
    scope, device = running
    assert not scope.capabilities.ac_coupling
    assert not scope.configure(DeviceConfig(ac_ch1=True)).ac_ch1
    assert device.coupling == 0x11
    scope.apply_settings(DeviceSettings(has_ac_mod=True))
    assert scope.capabilities.ac_coupling
    applied = scope.configure(DeviceConfig(ac_ch1=True))
    assert applied.ac_ch1 and not applied.ac_ch2
    assert device.coupling == 0x10


def test_capabilities(running):
    caps = running[0].capabilities
    assert (max(caps.sample_rates_1ch), max(caps.sample_rates_2ch)) == (24e6, 12e6)
    assert (caps.burst_rates_1ch, caps.burst_rates_2ch) == ((30e6,), (15e6,))
    assert caps.experimental_rates_1ch == (48e6,)
    assert 640e3 not in caps.sample_rates_1ch


def test_usb_1_port_limits_the_rates(bus, make_backend, scopes):
    bus.add_device(state=READY, high_speed=False)
    scope = Hantek6022(backend=make_backend(bus))
    scopes.append(scope)
    scope.open()
    caps = scope.capabilities
    assert (max(caps.sample_rates_1ch), max(caps.sample_rates_2ch)) == (500e3, 400e3)
    assert caps.burst_rates_1ch == caps.experimental_rates_1ch == ()
    assert scope.config.sample_rate == 400e3


def test_closed_device_refuses_requests(bus):
    bus.add_device(state=READY)
    scope = Hantek6022(backend=bus)
    collector = Collector()
    for call in (
        lambda: scope.configure(DeviceConfig()),
        lambda: scope.start(collector.on_data, collector.on_error),
        lambda: scope.set_cal_frequency(1000),
        lambda: scope.read_eeprom(0, 8),
        lambda: scope.write_eeprom(100, b"x"),
    ):
        with pytest.raises(DeviceError, match="not open"):
            call()
    scope.stop()
    scope.close()
    scope.close()
    assert not scope.streaming and not scope.connected and scope.throughput == 0.0


# --------------------------------------------------------------------------------------
# Streaming
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("empty_packets", [True, False])
@pytest.mark.parametrize(
    ("rate", "channels", "samples"),
    [(24e6, ("CH1",), 2_000_000), (12e6, ("CH1", "CH2"), 1_000_000), (200e3, ("CH1", "CH2"), 10_000)],
)
def test_stream_is_gapless(running, rate, channels, samples, empty_packets):
    scope, device = running
    device.empty_packets = empty_packets
    scope.configure(DeviceConfig(rate, channels))
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    assert scope.streaming
    collector.wait_samples(samples)
    scope.stop()
    assert not scope.streaming
    assert collector.blocks[0][0].shape[1] == len(channels)
    (data,) = collector.segments()  # exactly one discontinuity, at the start
    assert_gapless(scope, data)
    assert device.reads_queued_at_start and device.starts == 1
    assert scope.statistics.restarts == scope.statistics.dropped_bytes == 0


def test_old_data_do_not_leak_into_a_new_stream(running):
    """Stopping leaves up to 2 KB in the scope, here sampled with another gain and rate."""
    scope, device = running
    device.garbage_bytes = device.startup_gap = 0
    for empty_packets in (True, False):
        device.empty_packets = empty_packets
        for rate in (4e6, 5e6):
            scope.configure(DeviceConfig(rate))
            collector = Collector()
            scope.start(collector.on_data, collector.on_error)
            collector.wait_samples(20_000)
            scope.start(collector.on_data, collector.on_error)  # start() replaces a stream
            collector.wait_more()
            scope.stop()
            first, second = collector.segments()
            assert_gapless(scope, first)
            assert_gapless(scope, second)


@pytest.mark.parametrize(
    ("rate", "channels", "block"),
    [(30e6, ("CH1",), 20_000), (15e6, ("CH1", "CH2"), 1001), (1e6, ("CH1",), 1), (24e6, ("CH1",), 300_000)],
)
def test_block_mode(running, rate, channels, block):
    scope, device = running
    assert scope.configure(DeviceConfig(rate, channels, block=block)).block == block
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(4 * block)
    scope.stop()
    segments = collector.segments()
    assert [len(s) for s in segments[:4]] == [block] * 4
    for segment in segments:
        assert_gapless(scope, segment)
    assert device.starts >= len(segments)
    assert scope.statistics.blocks >= 4


def test_48_msps_snapshots(running):
    """Nothing but the 2048 bytes in the FIFO is contiguous at this rate."""
    scope, device = running
    device.garbage_bytes = 0
    scope.configure(DeviceConfig(48e6, ("CH1",)))
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(3 * 2048)
    scope.stop()
    assert {len(s) for s in collector.segments()} == {2048}
    for segment in collector.segments():
        assert_gapless(scope, segment)
    assert not device.reads_queued_at_start


def test_signal_amplitude_through_the_calibration(bus, scopes):
    gain_errors = {ch: {1: 1.02, 2: 0.95, 5: 1.0, 10: 1.0} for ch in ("CH1", "CH2")}
    device = bus.add_device(state=READY, gain_errors=gain_errors, noise_counts=0.5)
    scope = Hantek6022(backend=bus)
    scopes.append(scope)
    scope.open()
    assert scope.set_cal_frequency(5000) == 5000.0  # both probes are on the calibration output
    for gain in (1, 2):
        scope.configure(DeviceConfig(1e6, range_ch1=gain, range_ch2=gain))
        collector = Collector()
        scope.start(collector.on_data, collector.on_error)
        collector.wait_samples(20_000)
        scope.stop()
        (data,) = collector.segments()
        for column, channel in enumerate(("CH1", "CH2")):
            scale = scope.calibration.volts_per_count(channel, gain)
            volts = (data[:, column] - scope.calibration.zero(channel, gain, 1e6)) * scale
            high = np.median(volts[volts > 1])
            assert high == pytest.approx(2.0 * gain_errors[channel][gain], abs=1.5 * scale)
            assert np.median(volts[volts < 1]) == pytest.approx(0.0, abs=1.5 * scale)
        periods = np.count_nonzero(np.diff((data[:, 0] > 150).astype(int)) == 1)
        assert periods == pytest.approx(len(data) * 5000 / 1e6, abs=1)
    assert device.cal_frequency == 5000.0


def test_ac_modification_removes_the_dc_part(bus, scopes):
    def offset_sine(channel, start, n, rate):
        return 1.5 + 0.5 * np.sin(2 * np.pi * 1000 * (start + np.arange(n)) / rate)

    bus.speed = 10
    bus.add_device(state=READY, signal=offset_sine, ac_mod=True)
    scope = Hantek6022(backend=bus, settings=DeviceSettings(has_ac_mod=True))
    scopes.append(scope)
    scope.open()
    scope.configure(DeviceConfig(100e3, ac_ch1=True))
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(120_000)  # 1.2 s = 12 time constants
    scope.stop()
    tail = collector.segments()[0][-10_000:].mean(axis=0)
    zero = [scope.calibration.zero(ch, 1, 1e5) for ch in ("CH1", "CH2")]
    assert tail[0] - zero[0] == pytest.approx(0.0, abs=0.3)
    assert tail[1] - zero[1] == pytest.approx(1.5 * 24.75, abs=0.3)


# -- stopping --------------------------------------------------------------------------


def test_no_callback_after_stop(running):
    scope, device = running
    scope.configure(DeviceConfig(10e6))
    for _ in range(10):
        collector = Collector()
        scope.start(collector.on_data, collector.on_error)
        collector.wait_samples(1)
        scope.stop()
        count = collector.samples
        assert not device.sampling
        time.sleep(0.01)
        assert collector.samples == count and not collector.errors
    scope.stop()
    assert scope.throughput == 0.0


@pytest.mark.parametrize("block", [0, 5000])
def test_stop_and_restart_from_the_callback(running, block):
    scope, _ = running
    scope.configure(DeviceConfig(1e6, block=block))
    collector = Collector()
    calls = []

    def once(samples, discontinuity):
        calls.append(len(samples))
        scope.stop()

    scope.start(once, collector.on_error)
    deadline = time.monotonic() + 5
    while scope.streaming and time.monotonic() < deadline:
        time.sleep(0.001)
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(20_000)
    scope.stop()
    assert len(calls) == 1
    for segment in collector.segments():
        assert_gapless(scope, segment)


def test_close_while_streaming(running):
    scope, device = running
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(1)
    scope.close()
    assert not device.sampling and not scope.streaming and not collector.errors
    assert not [t for t in threading.enumerate() if t.name in ("scope-reader", "emulated-usb-events")]


def test_exception_in_the_callback_ends_the_stream(running):
    scope, _ = running
    collector = Collector()

    def broken(samples, discontinuity):
        raise ZeroDivisionError("oops")

    scope.start(broken, collector.on_error)
    collector.wait(lambda: collector.errors)
    assert "oops" in str(collector.errors[0])
    assert not scope.streaming
    scope.start(collector.on_data, collector.on_error)
    collector.wait(lambda: collector.samples > 0)


# -- requests while streaming ----------------------------------------------------------


@pytest.mark.parametrize("block", [0, 4000])
def test_requests_restart_a_running_stream(running, block):
    scope, device = running
    scope.configure(DeviceConfig(2e6, block=block))
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(5000)

    assert scope.set_cal_frequency(440) == pytest.approx(440.044, abs=0.001)
    assert device.cal_frequency == pytest.approx(440.044, abs=0.001)
    assert scope.streaming
    assert device.sampling or block  # blocks are re-armed all the time
    collector.wait_more()
    assert scope.read_eeprom(0, 8) == bytes.fromhex("C0B4042260000000")
    collector.wait_more()
    scope.write_eeprom(200, b"note")
    collector.wait_more()
    with pytest.raises(DeviceError):
        device.eeprom_write_protected = True
        scope.write_eeprom(200, b"fail")
    collector.wait_more()  # the stream goes on after a failed request, too
    scope.stop()
    assert not collector.errors
    if not block:
        assert collector.discontinuities == 5
    for segment in collector.segments():
        assert_gapless(scope, segment)


def test_configure_ends_the_stream(running):
    scope, device = running
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(1)
    scope.configure(DeviceConfig(2e6))
    assert not scope.streaming and not device.sampling


# --------------------------------------------------------------------------------------
# Faults
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("block", [0, 5000])
def test_unplug_while_streaming(running, block):
    scope, device = running
    scope.set_cal_frequency(20e3)
    config = scope.configure(DeviceConfig(2e6, ("CH1",), range_ch1=2, block=block))
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(5000)
    device.unplug()
    collector.wait(lambda: collector.errors)
    assert isinstance(collector.errors[0], DeviceDisconnected) and collector.errors[0].hint
    assert not scope.streaming and not scope.connected
    with pytest.raises(DeviceDisconnected):
        scope.set_cal_frequency(1000)
    with pytest.raises(DeviceDisconnected):
        scope.start(collector.on_data, collector.on_error)
    scope.stop()
    with pytest.raises(DeviceNotFound):
        scope.open()  # close() is not needed before

    # Reconnected at another port it is found by its serial number and set up as before.
    device.plug_in("2-3.1")
    scope.open()
    assert scope.info.location == "2-3.1"
    assert scope.config == config
    assert (device.rate, device.channels, device.gains["CH1"]) == (2e6, 1, 2)
    assert device.cal_frequency == 20e3
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(5000)
    assert len(collector.errors) == 0


def test_only_one_error_is_reported(running):
    scope, device = running
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(1)
    device.unplug()
    collector.wait(lambda: collector.errors)
    time.sleep(0.05)
    assert len(collector.errors) == 1


def test_unplug_reported_as_a_general_failure(running):
    """WinUSB often says "general failure" first; the driver must check the bus."""
    scope, device = running
    device.fail_request(Request.CHANNELS, UsbFault.IO, times=hantek._COMMAND_ATTEMPTS)
    with pytest.raises(UsbIoError):
        scope.configure(DeviceConfig())
    original = device.control_write

    def vanish(*args):
        device.unplug()
        raise usb_error(UsbFault.IO, "send")

    device.control_write = vanish
    with pytest.raises(DeviceDisconnected):
        scope.configure(DeviceConfig())
    device.control_write = original


@pytest.mark.parametrize("block", [0, 5000])
@pytest.mark.parametrize("fault", ["stall", "short", "odd", "empty"])
def test_interrupted_streams_are_restarted(running, quick_timeout, fault, block):
    scope, device = running
    scope.configure(DeviceConfig(4e6, block=block))
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(10_000)
    before = collector.discontinuities
    match fault:
        case "stall":
            device.stall_bulk()
        case "short":
            device.short_transfer(300)
        case "odd":
            device.short_transfer(301)
        case "empty":
            device.short_transfer(0)
    collector.wait(lambda: scope.statistics.restarts >= 1 or collector.errors)
    collector.wait_more(20_000)
    scope.stop()
    assert not collector.errors
    restarts = scope.statistics.restarts
    assert 1 <= restarts <= 3  # more than one only if this computer is very busy
    if not block:
        assert before < collector.discontinuities <= before + restarts
    for segment in collector.segments():
        assert_gapless(scope, segment)


def test_dead_stream_is_reported(running, quick_timeout):
    scope, device = running
    device.stuck = True
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait(lambda: collector.errors)
    assert "stopped sending" in str(collector.errors[0])
    assert not isinstance(collector.errors[0], DeviceDisconnected)
    assert scope.statistics.restarts == 4 and device.starts == 4
    assert not scope.streaming


def test_silent_stream_recovers(running, quick_timeout):
    scope, device = running
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(1)
    device.stuck = True
    collector.wait(lambda: scope.statistics.restarts >= 1)
    device.stuck = False
    collector.wait_more(20_000)
    assert not collector.errors


def test_failing_restart_is_repeated(running):
    scope, device = running
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(1)
    device.fail_request(Request.START, UsbFault.IO, times=2 * hantek._COMMAND_ATTEMPTS)
    device.stall_bulk()
    collector.wait(lambda: scope.statistics.restarts >= 3 or collector.errors)
    collector.wait_more(10_000)
    assert not collector.errors


def test_requests_are_repeated_after_a_timeout(running):
    scope, device = running
    device.fail_request(Request.SAMPLE_RATE, UsbFault.TIMEOUT, times=2)
    scope.configure(DeviceConfig(2e6))
    assert device.rate == 2e6
    device.fail_request(Request.SAMPLE_RATE, UsbFault.TIMEOUT, times=3)
    with pytest.raises(UsbIoError) as error:
        scope.configure(DeviceConfig(3e6))
    assert error.value.fault is UsbFault.TIMEOUT
    assert scope.config.sample_rate == 2e6


def test_half_applied_configuration_is_repaired(running):
    """The scope already samples one channel when setting the rate fails."""
    scope, device = running
    device.fail_request(Request.SAMPLE_RATE, UsbFault.STALL, times=hantek._COMMAND_ATTEMPTS)
    with pytest.raises(UsbIoError):
        scope.configure(DeviceConfig(2e6, ("CH1",)))
    assert device.channels == 1 and scope.config.channels == ("CH1", "CH2")
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(10_000)
    scope.stop()
    assert device.channels == 2
    assert_gapless(scope, *collector.segments())


def test_start_failure_is_raised_and_leaves_nothing_behind(running):
    scope, device = running
    collector = Collector()
    device.fail_request(Request.START, UsbFault.STALL, times=hantek._COMMAND_ATTEMPTS * hantek._MAX_RESTARTS)
    with pytest.raises(UsbIoError):
        scope.start(collector.on_data, collector.on_error)
    assert not scope.streaming
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(1000)


# -- lost samples ----------------------------------------------------------------------


def test_throughput(running):
    scope, device = running
    scope.configure(DeviceConfig(2e6))
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    assert scope.throughput == 0.0  # unknown
    collector.wait(lambda: scope.throughput > 0.9)
    # Lose as much as one second would deliver: the ratio must drop soon.
    device.drop_packets(int(4e6 / 512))
    collector.wait(lambda: 0 < scope.throughput < 0.8, timeout=2.0)
    assert not collector.errors


def test_throughput_meter_with_known_times():
    meter = hantek._ThroughputMeter(1e6, 0.01)
    assert meter.ratio(0.0) == 0.0
    for i in range(100):
        meter.add(10 + i * 0.01, 9_000)
    assert meter.ratio(10.99) == pytest.approx(0.9)
    # A pause for re-arming does not count, and old values leave the window.
    meter.interrupt()
    for i in range(100):
        meter.add(20 + i * 0.01, 10_000)
    assert meter.ratio(20.99) == pytest.approx(1.0)
    # Silence does: 0.99 s of data, then 1 s without any beyond the tolerated 0.07 s.
    assert meter.ratio(20.99 + 1.07) == pytest.approx(0.99 / 1.99)
    assert meter.ratio(1000.0) < 0.01
    # Jitter of short blocks must not show more than 100 %.
    meter.interrupt()
    for i in range(100):
        meter.add(2000 + i * 0.01, 10_100)
    assert meter.ratio(2000.99) == 1.0


def test_slow_consumer_loses_data_with_a_mark(running, monkeypatch):
    monkeypatch.setattr(hantek, "_BACKLOG_LIMIT", 300_000)
    scope, _ = running
    scope.configure(DeviceConfig(10e6))
    collector = Collector()
    slow = [True]

    def on_data(samples, discontinuity):
        collector.on_data(samples, discontinuity)
        if slow[0]:
            time.sleep(0.15)

    scope.start(on_data, collector.on_error)
    collector.wait(lambda: scope.statistics.dropped_bytes > 0 and len(collector.blocks) > 2)
    slow[0] = False
    collector.wait(lambda: collector.discontinuities >= 2)
    collector.wait_more(100_000)
    scope.stop()
    assert not collector.errors and scope.statistics.restarts == 0
    for segment in collector.segments():
        assert_gapless(scope, segment)


def test_strict_bus_loses_samples_when_no_read_is_queued(make_backend):
    """The hardware trap itself: 2 KB survive, then there is a silent gap."""
    bus = EmulatedBus(strict=True)
    device = bus.add_device(state=READY, signal=index_signal)
    device.garbage_bytes = device.startup_gap = 0
    device.offsets = {ch: {1: 0.0, 2: 0.0, 5: 0.0, 10: 0.0} for ch in ("CH1", "CH2")}
    channel = make_backend(bus).open(device.entry())
    channel.control_write(Request.CHANNELS, 0, b"\x01")
    channel.control_write(Request.START, 0, b"\x01")
    bus.sleep(0.02)
    received, done = bytearray(), threading.Event()

    def on_data(data, short):
        received.extend(data)
        if len(received) >= 8192:
            done.set()

    channel.start_bulk(4096, 4, on_data, lambda error: done.set())
    assert done.wait(5)
    channel.stop_bulk()
    channel.close()
    codes = np.frombuffer(received, np.uint8).astype(int)
    jumps = np.flatnonzero(np.diff(codes) % PERIOD != 1) + 1
    assert list(jumps[:1]) == [2048]
    assert device.overflow_bytes >= 17_000


# --------------------------------------------------------------------------------------
# EEPROM
# --------------------------------------------------------------------------------------


def test_eeprom_read(running):
    scope, device = running
    assert scope.eeprom == bytes(device.eeprom) == factory_eeprom(DSO_6022BE)
    assert scope.read_eeprom(0, 256) == bytes(device.eeprom)
    assert scope.read_eeprom(8, 3) == bytes(device.eeprom[8:11])
    assert scope.read_eeprom(256, 0) == b""


@pytest.mark.parametrize(("offset", "length"), [(-1, 4), (250, 7), (0, 257), (10, -1)])
def test_eeprom_range(running, offset, length):
    scope, _ = running
    with pytest.raises(DeviceError):
        scope.read_eeprom(offset, length)
    if length > 0:
        with pytest.raises(DeviceError):
            scope.write_eeprom(offset, bytes(length))


@pytest.mark.parametrize("offset", [0, 7])
def test_boot_record_is_protected(running, offset):
    scope, device = running
    with pytest.raises(DeviceError, match="write-protected"):
        scope.write_eeprom(offset, b"\x00\x00")
    assert not [r for r in device.requests if r[0] == Request.EEPROM]


def test_eeprom_write_only_changed_bytes_in_short_runs(running):
    scope, device = running
    expected = bytearray(device.eeprom)
    data = bytearray(device.eeprom[100:180])
    data[3:5] = b"\x01\x02"
    data[20:60] = bytes(range(40))
    expected[100:180] = data
    scope.write_eeprom(100, bytes(data))
    assert bytes(device.eeprom) == bytes(expected) == scope.eeprom
    writes = [(v, d) for r, v, d in device.requests if r == Request.EEPROM]
    assert [(v, len(d)) for v, d in writes] == [(103, 2), (120, 16), (136, 16), (152, 8)]
    device.requests.clear()
    scope.write_eeprom(100, bytes(data))
    scope.write_eeprom(100, b"")
    assert device.requests == []


def test_calibration_written_to_the_eeprom_is_used(running):
    scope, _ = running
    calibration = scope.calibration
    calibration.offset["CH1"][1] = 2.4
    calibration.gain["CH2"][5] = 1.02
    image = encode_calibration(calibration, scope.eeprom)
    scope.write_eeprom(8, image[8:88])
    assert scope.calibration.source == "eeprom"
    assert scope.calibration.zero("CH1", 1, 1e6) == pytest.approx(130.4)
    assert scope.calibration.gain["CH2"][5] == pytest.approx(1.02)


def test_user_calibration_is_kept_when_the_eeprom_is_written(running):
    scope, _ = running
    scope.calibration.source = "user"
    mine = scope.calibration
    scope.write_eeprom(8, b"\x90")
    assert scope.calibration is mine


def test_worn_eeprom_is_noticed(running):
    scope, device = running
    device.worn_eeprom_bytes = {130}
    with pytest.raises(DeviceError, match="did not store"):
        scope.write_eeprom(128, b"\x01\x02\x03\x04")
    assert scope.eeprom == bytes(device.eeprom)
    assert device.eeprom[128:132] == b"\x01\x02\xff\x04"


# --------------------------------------------------------------------------------------
# Transfer planning
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("serialised", [False, True])
@pytest.mark.parametrize("rate", [20e3, 40e3, 1e6, 24e6, 30e6])
@pytest.mark.parametrize("total", [0, 6144, 26_144, 40_000_000])
def test_plan_transfers_limits(rate, total, serialised):
    size, count = plan_transfers(rate, total, serialised=serialised)
    assert size % 512 == 0 and 512 <= size <= 4 * 1024 * 1024
    assert 1 <= count <= 32 and size * count <= 64 * 1024 * 1024
    if not total:
        assert size * count / rate >= 0.24, "too little buffering for a busy PC"
        assert size / rate <= 0.055, "the display would stutter"
    else:
        assert size * count >= min(total, 8 * 1024 * 1024)
        assert size * (count - 1) < total, "more reads than the block needs"


def test_plan_transfers_overrides():
    assert plan_transfers(24e6, size=2000, count=64) == (2048, 64)
    assert plan_transfers(24e6, size=1, count=1) == (512, 2)
    assert plan_transfers(40e3, size=10**9, count=10**9) == (20480, 128)
    assert plan_transfers(24e6, size=10**9, max_transfer=100_000)[0] == 99_840
    assert plan_transfers(30e6, 26_144, serialised=True) == (26_624, 1)


def test_transfer_settings_are_used(running):
    scope, _ = running
    scope.apply_settings(DeviceSettings(transfer_size=4096, transfer_count=5))
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(20_000)
    scope.stop()
    assert max(len(b) for b, _ in collector.blocks) == 2048
    assert_gapless(scope, *collector.segments())


# --------------------------------------------------------------------------------------
# libusb specifics
# --------------------------------------------------------------------------------------


def test_fewer_transfers_when_memory_is_short(bus, scopes):
    device = bus.add_device(state=READY, signal=index_signal)
    backend = LibUsbOnEmulator(bus, max_transfers=3)
    scope = Hantek6022(backend=backend)
    scopes.append(scope)
    scope.open()
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(50_000)
    scope.stop()
    assert_gapless(scope, *collector.segments())
    assert device.starts == 1


def test_listing_does_not_disturb_an_open_scope(running):
    scope, device = running
    collector = Collector()
    scope.start(collector.on_data, collector.on_error)
    collector.wait_samples(1)
    device.open_fault = UsbFault.ACCESS  # what Windows answers to a second open()
    if isinstance(scope.backend, LibUsbBackend):
        (entry,) = scope.backend.list_devices()
        assert entry.accessible and entry.serial == device.serial
    assert scope.connected and device.starts == 1
    device.open_fault = None


def test_scope_unplugged_while_listing_is_not_listed(bus):
    bus.add_device().open_fault = UsbFault.NO_DEVICE
    backend = LibUsbOnEmulator(bus)
    assert backend.list_devices() == []
    backend.close()


def test_all_transfers_are_freed(bus):
    bus.add_device(state=READY)
    backend = LibUsbOnEmulator(bus)
    scope = Hantek6022(backend=backend)
    scope.open()
    collector = Collector()
    for config in (DeviceConfig(1e6), DeviceConfig(10e6), DeviceConfig(10e6, block=5000)):
        scope.configure(config)
        scope.start(collector.on_data, collector.on_error)
        collector.wait_more(100)
    scope.close()
    (context,) = backend._usb1.contexts
    transfers = [t for h in context.handles for t in h.transfers]
    assert transfers and all(t.closed for t in transfers)
    assert all(h.closed and not h.claimed for h in context.handles)
    backend.close()
    assert not context.opened


def test_transfers_that_never_return_do_not_block(bus, monkeypatch):
    """A driver bug seen on some hosts: the cancelled transfer is lost."""
    monkeypatch.setattr(transport, "_CANCEL_TIMEOUT", 0.05)
    device = bus.add_device(state=READY)
    backend = LibUsbOnEmulator(bus)
    channel = backend.open(device.entry())
    channel.start_bulk(512, 4, lambda data, short: None, lambda error: None)
    monkeypatch.setattr(FakeTransfer, "cancel", lambda self: None)
    channel.stop_bulk()
    for size in (512, 1024):
        with pytest.raises(DeviceError):
            channel.start_bulk(size, 4, lambda data, short: None, lambda error: None)
    channel.close()
    (context,) = backend._usb1.contexts
    assert not context.handles[-1].closed, "libusb still owns the transfers of this handle"


def test_stop_from_a_transfer_callback(bus, make_backend):
    """Not something the driver does, but it must not deadlock."""
    device = bus.add_device(state=READY)
    channel = make_backend(bus).open(device.entry())
    calls = []

    def on_data(data, short):
        calls.append(len(data))
        channel.stop_bulk()

    channel.start_bulk(512, 4, on_data, lambda error: None)
    channel.control_write(Request.START, 0, b"\x01")
    deadline = time.monotonic() + 5
    while not calls and time.monotonic() < deadline:
        time.sleep(0.001)
    done = threading.Event()
    channel.start_bulk(512, 4, lambda data, short: done.set(), lambda error: None)
    channel.control_write(Request.START, 0, b"\x01")
    assert done.wait(5)
    channel.close()
    assert len(calls) == 1


def test_backend_can_be_reopened(bus, scopes):
    bus.add_device(state=READY)
    backend = LibUsbOnEmulator(bus)
    assert backend.version == "1.0.30"
    scope = Hantek6022(backend=backend)
    scopes.append(scope)
    scope.open()
    backend.close()  # closes the scope as well
    assert not scope.connected
    scope.close()
    scope.open()
    assert scope.connected and len(backend._usb1.contexts) == 2


class FakeRawIoLibrary:
    """The three functions that libusb 1.0.30 added."""

    def __init__(self, supported=1, limit=1_000_000, status=0) -> None:
        self.calls: list[tuple[int, int]] = []

        def enable(handle, endpoint, on):
            self.calls.append((endpoint, on))
            return status

        self.libusb_endpoint_supports_raw_io = lambda handle, endpoint: supported
        self.libusb_get_max_raw_io_transfer_size = lambda handle, endpoint: limit
        self.libusb_endpoint_set_raw_io = enable


@pytest.mark.parametrize(
    ("library", "enabled"),
    [
        (FakeRawIoLibrary(), True),
        (FakeRawIoLibrary(supported=0), False),
        (FakeRawIoLibrary(supported=-12), False),
        (FakeRawIoLibrary(limit=-12), False),
        (FakeRawIoLibrary(status=-1), False),
        (types.SimpleNamespace(), False),
    ],
)
@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_raw_io(bus, monkeypatch, library, enabled, platform):
    device = bus.add_device(state=READY)
    backend = LibUsbOnEmulator(bus)
    backend._usb1.libusb1 = types.SimpleNamespace(libusb=library)
    monkeypatch.setattr(FakeHandle, "_USBDeviceHandle__handle", 1234, raising=False)
    monkeypatch.setattr(transport.sys, "platform", platform)
    channel = backend.open(device.entry())
    assert channel.raw_io is enabled
    assert channel.serialised_reads is (platform == "win32" and not enabled)
    if enabled:
        assert library.calls[-1] == (0x86, 1)
        assert channel.max_transfer == 1_000_000 // 512 * 512
    channel.close()
    backend.close()


def test_libusb_missing(monkeypatch):
    class Broken:
        USBError = usb1.USBError

        def open(self):
            raise OSError("cannot find a suitable libusb-1.0")

        USBContext = property(lambda self: lambda: self)

    backend = LibUsbBackend(Broken())
    with pytest.raises(UsbLibraryMissing) as error:
        backend.list_devices()
    assert error.value.hint
    assert backend.version == ""


def test_bundled_library_is_found(tmp_path, monkeypatch):
    assert find_bundled_library("linux") is None
    assert find_bundled_library("win32") is None
    dll = tmp_path / "libusb-1.0.dll"
    dll.write_bytes(b"MZ")
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert find_bundled_library("win32") == dll
    monkeypatch.delattr(sys, "_MEIPASS")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "ScopeStudio.exe"))
    assert find_bundled_library("win32") == dll


def test_error_texts_name_the_remedy():
    missing = usb_error(UsbFault.NO_DRIVER, "open", "win32")
    assert isinstance(missing, DeviceDriverMissing)
    assert "WinUSB" in str(missing) and "04B4:6022" in missing.hint and "04B5:6022" in missing.hint
    busy = usb_error(UsbFault.ACCESS, "open", "win32")
    assert "another program" in str(busy) and "Close" in busy.hint
    assert "udev" in usb_error(UsbFault.ACCESS, "open", "linux").hint
    assert "Zadig" not in usb_error(UsbFault.NO_DRIVER, "open", "linux").hint
    for fault in UsbFault:
        error = usb_error(fault, "read samples", "win32")
        assert isinstance(error, DeviceError) and str(error).endswith(".")
