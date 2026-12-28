# SPDX-License-Identifier: GPL-3.0-or-later
"""USB access: an abstract transport and its implementation on python-libusb1.

The driver (:mod:`.hantek`) only knows :class:`UsbBackend` and :class:`UsbTransport`, so the
same driver code runs on libusb and on the emulator.  All libusb state lives in
:class:`LibUsbBackend`: one context, and one event thread while any device is open.
"""

from __future__ import annotations

import abc
import atexit
import contextlib
import ctypes
import enum
import logging
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from scopestudio.device.base import (
    DeviceDisconnected,
    DeviceDriverMissing,
    DeviceError,
    DeviceNotFound,
)
from scopestudio.device.protocol import BLANK_FX2_ID, BULK_ENDPOINT, SCOPE_IDS, VENDOR_IN, VENDOR_OUT

logger = logging.getLogger(__name__)

WINDOWS_DRIVER_HINT = (
    "The scope needs Microsoft's WinUSB driver for both of its USB IDs: 04B4:6022 (after plugging in) and "
    "04B5:6022 (when its firmware is loaded). Run the driver setup of this program, or assign WinUSB to "
    "both IDs with Zadig."
)
WINDOWS_IN_USE_HINT = (
    "Windows lets only one program at a time use the scope. Close other oscilloscope programs (OpenHantek, "
    "PulseView, the Hantek software) and other windows of this program, then try again."
)
LINUX_ACCESS_HINT = (
    "Either another program is using the scope, or your user account has no permission. Install a udev rule "
    "for the USB vendor IDs 04b4 and 04b5, then unplug the scope and plug it in again."
)
UNPLUGGED_HINT = (
    "Check the USB cable, then reconnect the scope. Use a port on the computer, not an unpowered hub."
)


class UsbFault(enum.StrEnum):
    """Reasons for a failed USB operation, independent of the USB library."""

    NO_LIBRARY = "no_library"
    NO_DEVICE = "no_device"
    NO_DRIVER = "no_driver"
    ACCESS = "access"  # in use by another program or no permission
    STALL = "stall"  # request rejected / endpoint halted
    TIMEOUT = "timeout"
    IO = "io"


class UsbLibraryMissing(DeviceError):
    """libusb could not be loaded, no USB device can be used at all."""


class DeviceInUse(DeviceError):
    """Another program has opened the device (or the user lacks the permission)."""


class UsbIoError(DeviceError):
    """A transfer failed; ``fault`` says how."""

    def __init__(self, message: str, hint: str = "", fault: UsbFault = UsbFault.IO) -> None:
        super().__init__(message, hint)
        self.fault = fault


def usb_error(fault: UsbFault, action: str, platform: str = sys.platform) -> DeviceError:
    """The exception for ``fault``; ``action`` completes the sentence "Could not ..."."""
    windows = platform == "win32"
    match fault:
        case UsbFault.NO_LIBRARY:
            return UsbLibraryMissing(
                "The USB library libusb-1.0 could not be loaded.",
                "Reinstall this program; libusb-1.0.dll belongs to it."
                if windows
                else "Install the package libusb-1.0-0 (or libusb1) of your distribution.",
            )
        case UsbFault.NO_DEVICE:
            return DeviceDisconnected("The scope was disconnected.", UNPLUGGED_HINT)
        case UsbFault.NO_DRIVER:
            return DeviceDriverMissing(
                "The scope is plugged in, but Windows has no WinUSB driver for it."
                if windows
                else "The scope is plugged in, but the system does not allow direct access to it.",
                WINDOWS_DRIVER_HINT if windows else LINUX_ACCESS_HINT,
            )
        case UsbFault.ACCESS:
            return DeviceInUse(
                "The scope is in use by another program." if windows else "The scope cannot be opened.",
                WINDOWS_IN_USE_HINT if windows else LINUX_ACCESS_HINT,
            )
        case UsbFault.STALL:
            return UsbIoError(f"Could not {action}: the scope rejected the request.", "", fault)
        case UsbFault.TIMEOUT:
            return UsbIoError(f"Could not {action}: the scope does not answer.", UNPLUGGED_HINT, fault)
        case _:
            return UsbIoError(f"Could not {action}: USB transfer error.", UNPLUGGED_HINT, fault)


@dataclass(frozen=True)
class UsbDeviceEntry:
    """One attached USB device, as far as it can be described without disturbing it."""

    vid: int
    pid: int
    bcd: int = 0  # bcdDevice, tells our firmware from the stock one
    serial: str = ""  # "" before the firmware upload or if the device cannot be opened
    location: str = ""  # "bus-port.port", stays the same when the device re-enumerates
    accessible: bool = True
    error: str = ""  # why it is not accessible, can be shown to the user
    fault: UsbFault | None = None

    @property
    def usb_id(self) -> tuple[int, int]:
        return self.vid, self.pid


#: ``on_data(data, short)``: ``data`` is only valid during the call, ``short`` means that the
#: device ended the transfer early, i.e. it stopped sampling.
DataCallback = Callable[[memoryview, bool], None]
EndCallback = Callable[[DeviceError], None]


class UsbTransport(abc.ABC):
    """An opened device with interface 0 claimed.  Failures raise DeviceError subclasses."""

    entry: UsbDeviceEntry
    high_speed: bool = True
    raw_io: bool = False  # WinUSB passes queued reads to the USB stack without serialising them
    serialised_reads: bool = False  # the endpoint idles between two queued reads (WinUSB default)
    max_transfer: int = 4 * 1024 * 1024  # bytes per bulk transfer
    #: The connection has ended for good, even if the device is listed (again): after it has left
    #: the bus for a moment only a new transport reaches it.  Also set by the driver.
    lost: bool = False

    def _noted(self, error: DeviceError) -> DeviceError:
        """``error``, after drawing the conclusion from it."""
        if isinstance(error, DeviceDisconnected):
            self.lost = True
        return error

    @abc.abstractmethod
    def control_write(self, request: int, value: int, data: bytes, timeout_ms: int = 500) -> None:
        """Vendor request to the device with a data stage."""

    @abc.abstractmethod
    def control_read(self, request: int, value: int, length: int, timeout_ms: int = 500) -> bytes:
        """Vendor request from the device; may return fewer bytes than asked for."""

    @abc.abstractmethod
    def start_bulk(
        self, size: int, count: int, on_data: DataCallback, on_end: EndCallback, total: int = 0
    ) -> None:
        """Keep ``count`` reads of ``size`` bytes (a multiple of 512) queued on endpoint 0x86.

        Returns when they are queued.  Callbacks run on the event thread and must not call
        the transport.  ``on_end`` is called once if the reads end by themselves, i.e. on an
        error.  With ``total`` > 0 only as many reads are queued as are needed to receive
        ``total`` bytes, counted anew after every short read.
        """

    @abc.abstractmethod
    def stop_bulk(self) -> None:
        """Cancel all reads.  No callback runs after this returns.  Safe to call when idle."""

    @abc.abstractmethod
    def clear_halt(self) -> None:
        """Clear a stall of the bulk endpoint."""

    @abc.abstractmethod
    def is_present(self) -> bool:
        """Whether the device is still on the bus with the identity it was opened with.

        The bus cannot always tell a device that has come back from one that never left, so
        True does not prove that this transport still works.  False if it is :attr:`lost`.
        """

    @abc.abstractmethod
    def close(self) -> None:
        """Cancel transfers and release the device.  Safe to call twice."""


class UsbBackend(abc.ABC):
    """Finds and opens devices, and owns the clock (the emulator's time is virtual)."""

    #: A device is not listed at all until the system has given it a driver.  So it is with libusb on Windows.
    hides_driverless = False

    @abc.abstractmethod
    def list_devices(self, ids: Collection[tuple[int, int]] = SCOPE_IDS) -> list[UsbDeviceEntry]:
        """Attached devices whose (VID, PID) is in ``ids``.  Each one is opened briefly to
        find out whether it can be used, unless this process has it open already."""

    @abc.abstractmethod
    def open(self, entry: UsbDeviceEntry) -> UsbTransport:
        """Open the device at ``entry.location`` and claim its interface."""

    def now(self) -> float:
        """Monotonic time in seconds."""
        return time.perf_counter()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


# --------------------------------------------------------------------------------------
# libusb
# --------------------------------------------------------------------------------------

_CANCEL_TIMEOUT = 5.0  # s; a cancelled transfer normally returns within a few ms
_LIBRARY_NAME = "libusb-1.0.dll"


def find_bundled_library(platform: str = sys.platform) -> Path | None:
    """The libusb DLL shipped with this program, if any.

    It is preferred to the DLL inside the ``libusb1`` wheel because RAW_IO, without which
    WinUSB loses samples between reads, needs libusb 1.0.30 or later.
    """
    if platform != "win32":
        return None
    package = Path(__file__).resolve().parent
    folders = [package, package.parent]
    if getattr(sys, "frozen", False):
        folders.insert(0, Path(sys.executable).resolve().parent)
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        folders.insert(0, Path(bundle))
    return next((f / _LIBRARY_NAME for f in folders if (f / _LIBRARY_NAME).is_file()), None)


class LibUsbBackend(UsbBackend):
    """Process-wide libusb context, device list and event thread."""

    def __init__(self, usb1: Any = None) -> None:
        """``usb1`` replaces the python-libusb1 module in tests."""
        self._usb1 = usb1
        self.hides_driverless = sys.platform == "win32"
        self._lock = threading.RLock()
        self._context: Any = None
        self._transports: list[LibUsbTransport] = []
        self._thread: threading.Thread | None = None
        self._thread_stop = threading.Event()

    # -- context -----------------------------------------------------------------------

    def _open_context(self) -> Any:
        with self._lock:
            if self._context is None:
                if self._usb1 is None:
                    self._usb1 = self._import_usb1()
                context = self._usb1.USBContext()
                try:
                    context.open()
                except (OSError, AttributeError, self._usb1.USBError) as exc:
                    # AttributeError: a libusb too old for the wrapper lacks functions.
                    logger.error("libusb cannot be initialised: %s", exc)
                    raise usb_error(UsbFault.NO_LIBRARY, "start libusb") from exc
                self._context = context
                atexit.register(self.close)
                logger.info("libusb %s", self.version)
            return self._context

    @staticmethod
    def _import_usb1() -> Any:
        try:
            import usb1
        except (ImportError, OSError) as exc:
            raise usb_error(UsbFault.NO_LIBRARY, "load python-libusb1") from exc
        path = find_bundled_library()
        if path is not None:
            try:
                library = ctypes.WinDLL(str(path), use_errno=True, use_last_error=True)  # type: ignore[attr-defined]
                if not usb1.loadLibrary(library):
                    logger.warning("another libusb was loaded before %s", path)
            except (OSError, AttributeError) as exc:
                logger.warning("cannot use %s: %s", path, exc)
        return usb1

    @property
    def version(self) -> str:
        """Version of the loaded libusb, e.g. "1.0.30"; "" if it cannot be loaded."""
        try:
            self._open_context()
        except DeviceError:
            return ""
        v = self._usb1.getVersion()
        return f"{v.major}.{v.minor}.{v.micro}"

    def close(self) -> None:
        """Close all devices and the context.  It is opened again on the next use."""
        with self._lock:
            transports = list(self._transports)
        for transport in transports:
            transport.close()
        with self._lock:
            context, self._context = self._context, None
        if context is not None:
            atexit.unregister(self.close)
            context.close()

    # -- event thread ------------------------------------------------------------------

    def _attach(self, transport: LibUsbTransport) -> None:
        with self._lock:
            self._transports.append(transport)
            if self._thread is None:
                self._thread_stop = threading.Event()
                self._thread = threading.Thread(
                    target=self._event_loop,
                    args=(self._context, self._thread_stop),
                    name="libusb-events",
                    daemon=True,
                )
                self._thread.start()

    def _detach(self, transport: LibUsbTransport) -> None:
        with self._lock:
            if transport in self._transports:
                self._transports.remove(transport)
            if self._transports or self._thread is None:
                return
            thread, self._thread = self._thread, None
            self._thread_stop.set()
            self._context.interruptEventHandler()
        if thread is not threading.current_thread():
            thread.join(_CANCEL_TIMEOUT)

    def _event_loop(self, context: Any, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                context.handleEventsTimeout(0.5)
            except self._usb1.USBErrorInterrupted:
                continue
            except self._usb1.USBError as exc:
                logger.warning("libusb event handling failed: %s", exc)
                stop.wait(0.05)

    # -- devices -----------------------------------------------------------------------

    def list_devices(self, ids: Collection[tuple[int, int]] = SCOPE_IDS) -> list[UsbDeviceEntry]:
        context = self._open_context()
        entries = []
        with self._lock:
            for device in self._devices(context):
                try:
                    if (device.getVendorID(), device.getProductID()) in ids:
                        entry = self._describe(device)
                        if entry.fault is not UsbFault.NO_DEVICE:  # just unplugged
                            entries.append(entry)
                finally:
                    device.close()
        return entries

    def _devices(self, context: Any) -> list[Any]:
        try:
            return list(context.getDeviceIterator(skip_on_error=True))
        except self._usb1.USBError as exc:
            raise self._translate(exc, "list the USB devices") from exc

    def _describe(self, device: Any) -> UsbDeviceEntry:
        for transport in self._transports:
            if transport.is_device(device):
                return transport.entry
        entry = UsbDeviceEntry(
            device.getVendorID(), device.getProductID(), device.getbcdDevice(), "", self._location(device)
        )
        try:
            handle = device.open()
        except self._usb1.USBError as exc:
            error = self._translate(exc, "open the scope", opening=True)
            return _with_error(entry, error)
        try:
            return replace(entry, serial=self._serial(handle))
        finally:
            handle.close()

    def _serial(self, handle: Any) -> str:
        try:
            return handle.getSerialNumber() or ""
        except (self._usb1.USBError, UnicodeDecodeError, ValueError) as exc:
            logger.debug("cannot read the serial number: %s", exc)
            return ""

    def _location(self, device: Any) -> str:
        try:
            ports = device.getPortNumberList()
        except self._usb1.USBError:
            ports = []
        if not ports:
            return f"{device.getBusNumber()}-@{device.getDeviceAddress()}"
        return f"{device.getBusNumber()}-{'.'.join(map(str, ports))}"

    def open(self, entry: UsbDeviceEntry) -> LibUsbTransport:
        context = self._open_context()
        self._close_lost()
        with self._lock:
            chosen = None
            for device in self._devices(context):
                same_id = (device.getVendorID(), device.getProductID()) == entry.usb_id
                if chosen is None and same_id and self._location(device) == entry.location:
                    chosen = device
                else:
                    device.close()
            if chosen is None:
                raise DeviceNotFound("The scope is no longer connected.", UNPLUGGED_HINT)
            if any(t.is_device(chosen) for t in self._transports):
                chosen.close()
                raise DeviceInUse("The scope is already open in this program.")
            try:
                return self._claim(chosen, entry)
            except BaseException:
                chosen.close()
                raise

    def _close_lost(self) -> None:
        """Close what is left of earlier connections.

        libusb on Windows does not look at a returned device again while an old handle exists.
        """
        with self._lock:
            lost = [t for t in self._transports if t.lost]
        for transport in lost:
            transport.close()

    def _claim(self, device: Any, entry: UsbDeviceEntry) -> LibUsbTransport:
        try:
            handle = device.open()
        except self._usb1.USBError as exc:
            raise self._translate(exc, "open the scope", opening=True) from exc
        try:
            handle.claimInterface(0)
        except self._usb1.USBError as exc:
            handle.close()
            raise self._translate(exc, "claim the scope", opening=True) from exc
        entry = replace(
            entry, serial=entry.serial or self._serial(handle), accessible=True, error="", fault=None
        )
        transport = LibUsbTransport(self, self._usb1, device, handle, entry)
        self._attach(transport)
        return transport

    def _translate(self, exc: Exception, action: str, opening: bool = False) -> DeviceError:
        """Map a python-libusb1 exception to ours."""
        usb1 = self._usb1
        if isinstance(exc, usb1.USBErrorNoDevice):
            fault = UsbFault.NO_DEVICE
        elif isinstance(exc, (usb1.USBErrorAccess, usb1.USBErrorBusy)):
            fault = UsbFault.ACCESS
        elif opening and isinstance(exc, (usb1.USBErrorNotSupported, usb1.USBErrorNotFound)):
            # Windows: no driver, or a driver other than WinUSB, is bound to the device.
            fault = UsbFault.NO_DRIVER
        elif isinstance(exc, usb1.USBErrorPipe):
            fault = UsbFault.STALL
        elif isinstance(exc, usb1.USBErrorTimeout):
            fault = UsbFault.TIMEOUT
        else:
            fault = UsbFault.IO
        logger.debug("could not %s: %s", action, exc)
        return usb_error(fault, action)

    def _is_attached(self, transport: LibUsbTransport) -> bool:
        with self._lock:
            if self._context is None:
                return False
            present = False
            for device in self._devices(self._context):
                present = present or transport.is_device(device)
                device.close()
            return present


def _with_error(entry: UsbDeviceEntry, error: DeviceError) -> UsbDeviceEntry:
    match error:
        case DeviceDriverMissing():
            fault = UsbFault.NO_DRIVER
        case DeviceInUse():
            fault = UsbFault.ACCESS
        case DeviceDisconnected():
            fault = UsbFault.NO_DEVICE
        case UsbIoError():
            fault = error.fault
        case _:
            fault = UsbFault.IO
    return replace(entry, accessible=False, error=str(error), fault=fault)


class LibUsbTransport(UsbTransport):
    """One opened device.  Created by :meth:`LibUsbBackend.open`."""

    def __init__(
        self, backend: LibUsbBackend, usb1: Any, device: Any, handle: Any, entry: UsbDeviceEntry
    ) -> None:
        self.entry = entry
        self._backend = backend
        self._usb1 = usb1
        self._device = device
        self._handle = handle
        self._address = (device.getBusNumber(), device.getDeviceAddress(), *entry.usb_id)
        self._reader: _BulkReader | None = None
        self._closed = False
        self.high_speed = device.getDeviceSpeed() not in (usb1.SPEED_LOW, usb1.SPEED_FULL)
        limit = self._enable_raw_io()
        self.raw_io = limit > 0
        self.serialised_reads = sys.platform == "win32" and not self.raw_io
        if self.raw_io:
            self.max_transfer = min(self.max_transfer, limit)

    def is_device(self, device: Any) -> bool:
        return not self.lost and self._address == (
            device.getBusNumber(), device.getDeviceAddress(), device.getVendorID(), device.getProductID()
        )  # fmt: skip

    def _failure(self, exc: Exception, action: str) -> DeviceError:
        """The error to raise for ``exc``."""
        return self._noted(self._backend._translate(exc, action))

    def _enable_raw_io(self) -> int:
        """Switch on WinUSB's RAW_IO policy; returns the largest transfer it allows, 0 = off.

        python-libusb1 has no binding for these functions of libusb 1.0.30, so they are
        looked up in the loaded library.  Everything missing just means "no RAW_IO".
        """
        try:
            library = self._usb1.libusb1.libusb
            handle = self._handle._USBDeviceHandle__handle
            supports = library.libusb_endpoint_supports_raw_io
            enable = library.libusb_endpoint_set_raw_io
            get_limit = library.libusb_get_max_raw_io_transfer_size
        except AttributeError:
            return 0
        for function in (supports, get_limit):
            function.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
            function.restype = ctypes.c_int
        enable.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_int]
        enable.restype = ctypes.c_int
        if supports(handle, BULK_ENDPOINT) != 1:
            return 0
        limit = get_limit(handle, BULK_ENDPOINT) // 512 * 512
        if limit <= 0:
            return 0
        status = enable(handle, BULK_ENDPOINT, 1)
        if status != 0:
            logger.warning("RAW_IO could not be enabled (%d)", status)
            return 0
        logger.info("RAW_IO enabled, up to %d bytes per transfer", limit)
        return limit

    # -- control -----------------------------------------------------------------------

    def _check_open(self) -> None:
        if self._closed:
            raise usb_error(UsbFault.NO_DEVICE, "use a closed device")

    def control_write(self, request: int, value: int, data: bytes, timeout_ms: int = 500) -> None:
        self._check_open()
        action = f"send request 0x{request:02X}"
        try:
            sent = self._handle.controlWrite(VENDOR_OUT, request, value, 0, data, timeout_ms)
        except self._usb1.USBError as exc:
            raise self._failure(exc, action) from exc
        if sent != len(data):
            raise usb_error(UsbFault.IO, action)

    def control_read(self, request: int, value: int, length: int, timeout_ms: int = 500) -> bytes:
        self._check_open()
        try:
            return bytes(self._handle.controlRead(VENDOR_IN, request, value, 0, length, timeout_ms))
        except self._usb1.USBError as exc:
            raise self._failure(exc, f"read request 0x{request:02X}") from exc

    # -- bulk --------------------------------------------------------------------------

    def start_bulk(
        self, size: int, count: int, on_data: DataCallback, on_end: EndCallback, total: int = 0
    ) -> None:
        self._check_open()
        reader = self._reader
        if reader is not None and (reader.size, reader.count) != (size, count):
            if not reader.close():
                raise usb_error(UsbFault.TIMEOUT, "end the previous USB transfers")
            reader = None
        if reader is None:
            reader = self._reader = _BulkReader(self._usb1, self._handle, size, count)
        try:
            reader.start(on_data, lambda error: on_end(self._noted(error)), total)
        except self._usb1.USBError as exc:
            raise self._failure(exc, "queue USB transfers") from exc

    def stop_bulk(self) -> None:
        if self._reader is not None:
            self._reader.stop()

    def clear_halt(self) -> None:
        self._check_open()
        try:
            self._handle.clearHalt(BULK_ENDPOINT)
        except self._usb1.USBError as exc:
            raise self._failure(exc, "reset the data endpoint") from exc

    def is_present(self) -> bool:
        return not self._closed and not self.lost and self._backend._is_attached(self)

    def close(self) -> None:
        with self._backend._lock:
            if self._closed:
                return
            self._closed = True
        if self._reader is None or self._reader.close():
            with contextlib.suppress(self._usb1.USBError):
                self._handle.releaseInterface(0)
            self._handle.close()
            self._device.close()
        else:
            # Closing the handle would wait for the lost transfers, possibly for ever.
            logger.error("USB transfers did not return; the device handle is abandoned")
        self._backend._detach(self)


class _BulkReader:
    """A fixed set of bulk IN transfers that are resubmitted from their callback."""

    def __init__(self, usb1: Any, handle: Any, size: int, count: int) -> None:
        self.size = size
        self.count = count
        self._usb1 = usb1
        self._lock = threading.Lock()
        self._idle = threading.Event()  # nothing submitted and no callback running
        self._idle.set()
        self._active = False
        self._outstanding = 0
        self._received = 0
        self._total = 0
        self._callback_thread = 0
        self._on_data: DataCallback | None = None
        self._on_end: EndCallback | None = None
        self._transfers = []
        for _ in range(count):
            transfer = handle.getTransfer()
            transfer.setBulk(BULK_ENDPOINT, bytearray(size), callback=self._completed)
            self._transfers.append(transfer)
        self._spare = deque(self._transfers)

    def start(self, on_data: DataCallback, on_end: EndCallback, total: int) -> None:
        if not self.stop():
            raise self._usb1.USBErrorBusy
        with self._lock:
            self._on_data, self._on_end, self._total = on_data, on_end, total
            self._received = 0
            self._active = True
            error: Exception | None = None
            try:
                self._refill()
            except self._usb1.USBError as exc:
                self._active = False
                error = exc
            if self._outstanding:
                self._idle.clear()
        if error is not None:
            self.stop()
            raise error

    def _refill(self) -> None:
        """Submit spare transfers as needed.  Called with the lock held."""
        while self._spare and (
            not self._total or self._received + self._outstanding * self.size < self._total
        ):
            transfer = self._spare[0]
            try:
                transfer.submit()
            except self._usb1.USBErrorNoMem:
                # Linux limits the memory of all USB transfers; fewer of them still work.
                if self._outstanding < 2:
                    raise
                logger.warning("only %d of %d USB transfers could be queued", self._outstanding, self.count)
                self._transfers.remove(transfer)
                self._spare.popleft()
                transfer.close()
                continue
            self._spare.popleft()
            self._outstanding += 1

    def _completed(self, transfer: Any) -> None:
        """Transfer callback on the event thread.  Must not raise: ctypes would swallow it."""
        self._callback_thread = threading.get_ident()
        error: DeviceError | None = None
        try:
            if self._active:
                error = self._deliver(transfer)
        except Exception:
            logger.exception("USB data callback failed")
            error = usb_error(UsbFault.IO, "process the received data")
        with self._lock:
            self._outstanding -= 1
            self._spare.append(transfer)
            if self._active and error is None:
                try:
                    self._refill()
                except self._usb1.USBError as exc:
                    logger.debug("cannot queue a transfer: %s", exc)
                    lost = isinstance(exc, self._usb1.USBErrorNoDevice)
                    error = usb_error(UsbFault.NO_DEVICE if lost else UsbFault.IO, "queue a USB transfer")
            on_end = self._on_end if self._active and error is not None else None
            if on_end is not None:
                self._active = False
        if on_end is not None and error is not None:
            self._cancel()
            try:
                on_end(error)
            except Exception:
                logger.exception("USB end callback failed")
        with self._lock:
            self._callback_thread = 0
            if not self._outstanding:
                self._idle.set()

    def _deliver(self, transfer: Any) -> DeviceError | None:
        usb1 = self._usb1
        status = transfer.getStatus()
        if status != usb1.TRANSFER_COMPLETED:
            fault = {
                usb1.TRANSFER_STALL: UsbFault.STALL,
                usb1.TRANSFER_NO_DEVICE: UsbFault.NO_DEVICE,
                usb1.TRANSFER_TIMED_OUT: UsbFault.TIMEOUT,
            }.get(status, UsbFault.IO)
            return usb_error(fault, "read samples")
        length = transfer.getActualLength()
        short = length < self.size
        self._received = 0 if short else self._received + length
        assert self._on_data is not None
        self._on_data(memoryview(transfer.getBuffer())[:length], short)
        return None

    def _cancel(self) -> None:
        for transfer in list(self._transfers):
            # Raises if the transfer has just completed or was never submitted.
            with contextlib.suppress(self._usb1.USBError):
                transfer.cancel()

    def stop(self) -> bool:
        """Cancel and wait for the callbacks; False if a transfer did not come back."""
        with self._lock:
            self._active = False  # from here on no callback submits a transfer
        if self._idle.is_set():
            return True
        self._cancel()
        if self._callback_thread == threading.get_ident():
            return False  # called from a callback, which cannot wait for itself
        if self._idle.wait(_CANCEL_TIMEOUT):
            return True
        logger.error("%d USB transfers were not cancelled in time", self._outstanding)
        return False

    def close(self) -> bool:
        """Free the transfers; False if some are still in the hands of libusb."""
        if not self.stop():
            return False
        for transfer in self._transfers:
            transfer.close()
        self._transfers.clear()
        self._spare.clear()
        return True


# --------------------------------------------------------------------------------------
# Default backend
# --------------------------------------------------------------------------------------

_default_lock = threading.Lock()
_default: LibUsbBackend | None = None


def default_backend() -> LibUsbBackend:
    """The libusb backend shared by the whole process."""
    global _default
    with _default_lock:
        if _default is None:
            _default = LibUsbBackend()
        return _default


def list_usb(ids: Collection[tuple[int, int]] = SCOPE_IDS | {BLANK_FX2_ID}) -> list[UsbDeviceEntry]:
    """Attached scopes in any state (and bare FX2 chips), see :meth:`UsbBackend.list_devices`."""
    return default_backend().list_devices(ids)
