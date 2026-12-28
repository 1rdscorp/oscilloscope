# SPDX-License-Identifier: GPL-3.0-or-later
"""Finding scopes and explaining why one cannot be used.

libusb sees a scope only as far as its driver allows.  On Windows a scope without any
driver may be missing from its list, so the Plug and Play manager is asked as well.
"""

from __future__ import annotations

import enum
import logging
import re
import sys
from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import Any, Protocol

from scopestudio.device.base import DeviceError, ScopeDevice
from scopestudio.device.hantek import Hantek6022
from scopestudio.device.protocol import (
    BLANK_FX2_ID,
    DSO_6022BE,
    SCOPE_IDS,
    FirmwareState,
    ScopeModel,
    identify,
)
from scopestudio.device.transport import (
    LINUX_ACCESS_HINT,
    WINDOWS_DRIVER_HINT,
    WINDOWS_IN_USE_HINT,
    UsbBackend,
    UsbDeviceEntry,
    UsbFault,
    UsbLibraryMissing,
    default_backend,
)

logger = logging.getLogger(__name__)


class DeviceState(enum.StrEnum):
    """What stands between the user and a working scope, most helpful to report first."""

    READY = "ready"
    NO_FIRMWARE = "no_firmware"  # normal after plugging in, opening it uploads the firmware
    FOREIGN_FIRMWARE = "foreign_firmware"  # will be replaced when opening it
    IN_USE = "in_use"
    NO_DRIVER = "no_driver"
    BLANK_EEPROM = "blank_eeprom"  # a bare FX2 chip, may be a scope with a damaged EEPROM
    FAULTY = "faulty"  # attached, but USB transfers fail
    NOT_ATTACHED = "not_attached"
    LIBUSB_MISSING = "libusb_missing"

    @property
    def usable(self) -> bool:
        """Whether :func:`open_device` can be expected to work."""
        return self in (DeviceState.READY, DeviceState.NO_FIRMWARE, DeviceState.FOREIGN_FIRMWARE)


@dataclass(frozen=True)
class FoundDevice:
    """One entry of the device selection list."""

    model: str
    serial: str = ""  # "" before the first firmware upload after power-up
    location: str = ""
    state: DeviceState = DeviceState.READY
    message: str = ""  # why it cannot be used, "" if it can
    entry: UsbDeviceEntry | None = None  # None for the demo device
    is_demo: bool = False

    @property
    def label(self) -> str:
        """Text for the selection list, e.g. "DSO-6022BE 5E1A6022A001"."""
        if self.is_demo:
            return self.model
        return f"{self.model} {self.serial}" if self.serial else f"{self.model} (USB {self.location})"


@dataclass(frozen=True)
class DeviceDiagnosis:
    """State of one attached device with texts for the user."""

    state: DeviceState
    model: str
    title: str
    hint: str = ""
    usb_id: tuple[int, int] = (0, 0)
    location: str = ""
    driver: str = ""  # Windows driver service, "" = none or unknown


@dataclass(frozen=True)
class Diagnosis:
    """Overall result: the state of the most usable device, or the reason why there is none."""

    state: DeviceState
    title: str
    hint: str = ""
    devices: tuple[DeviceDiagnosis, ...] = ()
    libusb_version: str = ""


# --------------------------------------------------------------------------------------
# Windows Plug and Play
# --------------------------------------------------------------------------------------

_CM_DRP_HARDWAREID = 0x02
_CM_DRP_SERVICE = 0x05
_CM_GETIDLIST_FILTER_ENUMERATOR = 0x001
_CM_GETIDLIST_FILTER_PRESENT = 0x100
_CR_SUCCESS = 0
_CR_BUFFER_SMALL = 0x1A
_CM_PROB_DISABLED = 22
_REVISION = re.compile(r"&REV_([0-9A-F]{4})", re.IGNORECASE)


@dataclass(frozen=True)
class PnpDevice:
    """A present USB device as Windows sees it."""

    vid: int
    pid: int
    instance_id: str
    service: str = ""  # driver service, e.g. "WinUSB"; "" if no driver is installed
    problem: int = 0  # Device Manager error code, 0 = none, 28 = no driver
    bcd: int = 0

    @property
    def has_winusb(self) -> bool:
        return self.service.lower() == "winusb" and self.problem == 0


class PnpManager(Protocol):
    """The few functions of the Windows configuration manager that are needed here."""

    def device_ids(self, enumerator: str) -> list[str]:
        """Instance IDs of present devices below e.g. ``USB\\VID_04B4&PID_6022``."""

    def text_property(self, instance_id: str, prop: int) -> str:
        """First string of a registry property (CM_DRP_*), "" if it is not set."""

    def problem(self, instance_id: str) -> int:
        """Problem code (CM_PROB_*), 0 if the device works."""


class CfgMgr32:
    """:class:`PnpManager` on cfgmgr32.dll.  Windows only."""

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        self._ulong = wintypes.ULONG
        dll: Any = ctypes.WinDLL("cfgmgr32")  # type: ignore[attr-defined]
        ulong_p = ctypes.POINTER(wintypes.ULONG)
        signatures = {
            "CM_Get_Device_ID_List_SizeW": [ulong_p, wintypes.LPCWSTR, wintypes.ULONG],
            "CM_Get_Device_ID_ListW": [
                wintypes.LPCWSTR, ctypes.c_void_p, wintypes.ULONG, wintypes.ULONG
            ],
            "CM_Locate_DevNodeW": [ulong_p, wintypes.LPCWSTR, wintypes.ULONG],
            "CM_Get_DevNode_Registry_PropertyW": [
                wintypes.ULONG, wintypes.ULONG, ulong_p, ctypes.c_void_p, ulong_p, wintypes.ULONG
            ],
            "CM_Get_DevNode_Status": [ulong_p, ulong_p, wintypes.ULONG, wintypes.ULONG],
        }  # fmt: skip
        for name, argtypes in signatures.items():
            function = getattr(dll, name)
            function.argtypes = argtypes
            function.restype = wintypes.ULONG
        self._dll = dll

    def device_ids(self, enumerator: str) -> list[str]:
        flags = _CM_GETIDLIST_FILTER_ENUMERATOR | _CM_GETIDLIST_FILTER_PRESENT
        for _ in range(3):  # the list may grow between the two calls
            size = self._ulong(0)
            if self._dll.CM_Get_Device_ID_List_SizeW(self._ctypes.byref(size), enumerator, flags):
                return []
            if size.value == 0:
                return []
            buffer = self._ctypes.create_unicode_buffer(size.value)
            status = self._dll.CM_Get_Device_ID_ListW(enumerator, buffer, size.value, flags)
            if status == _CR_SUCCESS:
                return [i for i in buffer[: size.value].split("\0") if i]
            if status != _CR_BUFFER_SMALL:
                return []
        return []

    def _node(self, instance_id: str) -> Any:
        node = self._ulong(0)
        status = self._dll.CM_Locate_DevNodeW(self._ctypes.byref(node), instance_id, 0)
        return node if status == _CR_SUCCESS else None

    def text_property(self, instance_id: str, prop: int) -> str:
        node = self._node(instance_id)
        if node is None:
            return ""
        buffer = self._ctypes.create_unicode_buffer(1024)
        size = self._ulong(self._ctypes.sizeof(buffer))
        status = self._dll.CM_Get_DevNode_Registry_PropertyW(
            node, prop, None, buffer, self._ctypes.byref(size), 0
        )
        return buffer.value if status == _CR_SUCCESS else ""

    def problem(self, instance_id: str) -> int:
        node = self._node(instance_id)
        if node is None:
            return 0
        flags, code = self._ulong(0), self._ulong(0)
        status = self._dll.CM_Get_DevNode_Status(self._ctypes.byref(flags), self._ctypes.byref(code), node, 0)
        return int(code.value) if status == _CR_SUCCESS else 0


def windows_devices(
    ids: Collection[tuple[int, int]] = SCOPE_IDS, manager: PnpManager | None = None
) -> list[PnpDevice]:
    """Present devices with one of the USB ``ids`` according to Windows, [] elsewhere."""
    if manager is None:
        if sys.platform != "win32":
            return []
        try:
            manager = CfgMgr32()
        except (OSError, AttributeError) as exc:
            logger.warning("the Windows device list is not available: %s", exc)
            return []
    devices = []
    for vid, pid in sorted(ids):
        for instance_id in manager.device_ids(f"USB\\VID_{vid:04X}&PID_{pid:04X}"):
            revision = _REVISION.search(manager.text_property(instance_id, _CM_DRP_HARDWAREID))
            devices.append(
                PnpDevice(
                    vid,
                    pid,
                    instance_id,
                    service=manager.text_property(instance_id, _CM_DRP_SERVICE),
                    problem=manager.problem(instance_id),
                    bcd=int(revision.group(1), 16) if revision else 0,
                )
            )
    return devices


# --------------------------------------------------------------------------------------
# Finding and opening
# --------------------------------------------------------------------------------------


def _state_of(entry: UsbDeviceEntry) -> tuple[ScopeModel, DeviceState]:
    found = identify(entry.vid, entry.pid, entry.bcd)
    model, firmware = found or (DSO_6022BE, FirmwareState.NONE)
    if entry.fault is UsbFault.NO_DRIVER:
        return model, DeviceState.NO_DRIVER
    if entry.fault is UsbFault.ACCESS:
        return model, DeviceState.IN_USE
    if entry.fault is not None or not entry.accessible:
        return model, DeviceState.FAULTY
    if found is None:
        return model, DeviceState.BLANK_EEPROM
    return model, {
        FirmwareState.NONE: DeviceState.NO_FIRMWARE,
        FirmwareState.FOREIGN: DeviceState.FOREIGN_FIRMWARE,
        FirmwareState.READY: DeviceState.READY,
    }[firmware]


def find_devices(
    include_demo: bool = False, *, include_blank: bool = False, backend: UsbBackend | None = None
) -> list[FoundDevice]:
    """Attached scopes, usable ones first; safe to poll, also while a scope is streaming.

    ``include_blank`` also lists bare FX2 chips (04B4:8613), which a scope with an erased
    EEPROM turns into but which may as well be an unrelated board.  If libusb is missing the
    list is empty (or only has the demo device); :func:`diagnose` tells the reason.
    """
    ids = SCOPE_IDS | {BLANK_FX2_ID} if include_blank else SCOPE_IDS
    try:
        entries = (backend or default_backend()).list_devices(ids)
    except DeviceError as exc:
        logger.warning("cannot search for scopes: %s", exc)
        entries = []
    found = []
    for entry in entries:
        model, state = _state_of(entry)
        name = "FX2 chip without ID" if state is DeviceState.BLANK_EEPROM else model.name
        found.append(FoundDevice(name, entry.serial, entry.location, state, entry.error, entry))
    order = list(DeviceState)
    found.sort(key=lambda d: (order.index(d.state), d.serial, d.location))
    if include_demo:
        found.append(FoundDevice("Demo device", is_demo=True))
    return found


def open_device(
    found: FoundDevice | None = None,
    *,
    backend: UsbBackend | None = None,
    blank_model: ScopeModel = DSO_6022BE,
) -> ScopeDevice:
    """Open ``found`` (None: the first scope) and return it ready to be configured.

    This takes about two seconds if the firmware has to be uploaded, so it should not be
    called from the GUI thread.  Errors are DeviceError subclasses with a hint for the user.
    ``blank_model`` is what a bare FX2 chip is to be used as; it only matters if the user has
    chosen such a chip.
    """
    device: ScopeDevice
    if found is not None and found.is_demo:
        from scopestudio.device.demo import DemoDevice

        device = DemoDevice()
    else:
        entry = found.entry if found is not None else None
        blank = blank_model if entry is not None and entry.usb_id == BLANK_FX2_ID else None
        device = Hantek6022(entry, backend=backend, blank_model=blank)
    device.open()
    return device


# --------------------------------------------------------------------------------------
# Diagnosis
# --------------------------------------------------------------------------------------


def _describe(state: DeviceState, model: str, platform: str) -> tuple[str, str]:
    """Title and hint for the user."""
    windows = platform == "win32"
    match state:
        case DeviceState.READY:
            return f"The {model} is ready.", ""
        case DeviceState.NO_FIRMWARE:
            return (
                f"The {model} is connected and waits for its firmware.",
                "This is normal after plugging it in. The firmware is loaded when you connect, which takes "
                "about two seconds.",
            )
        case DeviceState.FOREIGN_FIRMWARE:
            return (
                f"The {model} runs the firmware of another program.",
                "It is replaced when you connect. This does not change the scope permanently: every program "
                "loads its own firmware after the scope was plugged in.",
            )
        case DeviceState.IN_USE:
            return (
                f"The {model} is in use by another program."
                if windows
                else f"The {model} cannot be opened: no permission, or in use by another program.",
                WINDOWS_IN_USE_HINT if windows else LINUX_ACCESS_HINT,
            )
        case DeviceState.NO_DRIVER:
            return (
                f"The {model} is connected, but Windows has no WinUSB driver for it."
                if windows
                else f"The {model} is connected, but the system does not allow direct access to it.",
                WINDOWS_DRIVER_HINT if windows else LINUX_ACCESS_HINT,
            )
        case DeviceState.BLANK_EEPROM:
            return (
                "A USB chip of the type used in the scope is connected, but it does not say what it is.",
                "If this is your scope, its EEPROM has lost the USB identity. The tools of the "
                "Hantek6022API project (github.com/Ho-Ro/Hantek6022API) can write it again.",
            )
        case DeviceState.FAULTY:
            return (
                f"The {model} is connected but does not respond correctly.",
                "Unplug it, wait a few seconds and plug it in again. Try another USB port or cable.",
            )
        case DeviceState.LIBUSB_MISSING:
            return (
                "The USB library libusb-1.0 could not be loaded.",
                "Reinstall this program; libusb-1.0.dll belongs to it."
                if windows
                else "Install the package libusb-1.0-0 (or libusb1) of your distribution.",
            )
        case _:
            return (
                "No oscilloscope is connected.",
                "Connect the scope to a USB 2.0 or 3.0 port with the original cable. The red LED of the "
                "scope blinks when its firmware is loaded. The scope is not recognised if its cable only "
                "carries power.",
            )


def _pnp_diagnosis(device: PnpDevice, platform: str) -> DeviceDiagnosis:
    """For a device that Windows reports but libusb does not."""
    model = _state_of(UsbDeviceEntry(device.vid, device.pid, device.bcd))[0].name
    if device.problem == _CM_PROB_DISABLED:
        title = f"The {model} is disabled in the Windows Device Manager."
        hint = "Open the Device Manager, right-click the device and choose Enable device."
        state = DeviceState.FAULTY
    elif device.service and device.problem:
        title = f"The driver of the {model} reports an error (code {device.problem})."
        hint = "Unplug the scope and plug it in again. If that does not help, run the driver setup again."
        state = DeviceState.FAULTY
    elif device.has_winusb:
        state = DeviceState.FAULTY
        title, hint = _describe(state, model, platform)
    else:
        state = DeviceState.NO_DRIVER
        title, hint = _describe(state, model, platform)
        if device.service:
            title = f"The {model} is connected, but uses the driver {device.service!r} instead of WinUSB."
    return DeviceDiagnosis(
        state, model, title, hint, (device.vid, device.pid), device.instance_id, device.service
    )


def _take_pnp_device(entry: UsbDeviceEntry, pool: list[PnpDevice]) -> PnpDevice | None:
    """Remove the Windows device that ``entry`` most likely is from ``pool`` and return it.

    The two lists have no common key except the USB ID; of several devices with the same
    ID the one whose driver explains what libusb found is chosen.
    """
    same_id = [d for d in pool if (d.vid, d.pid) == entry.usb_id]
    if not same_id:
        return None
    wants_winusb = entry.fault is not UsbFault.NO_DRIVER
    device = next((d for d in same_id if d.has_winusb == wants_winusb), same_id[0])
    pool.remove(device)
    return device


def diagnose(
    *,
    backend: UsbBackend | None = None,
    pnp: PnpManager | None = None,
    platform: str = sys.platform,
) -> Diagnosis:
    """Find out in which state the scope is and what the user can do about it.

    Never raises.  ``pnp`` and ``platform`` replace the Windows device list and the
    operating system in tests.
    """
    backend = backend or default_backend()
    entries: list[UsbDeviceEntry] = []
    library_missing = False
    try:
        entries = backend.list_devices(SCOPE_IDS | {BLANK_FX2_ID})
    except UsbLibraryMissing:
        library_missing = True
    except DeviceError as exc:
        logger.warning("cannot list the USB devices: %s", exc)
    windows = windows_devices(manager=pnp) if platform == "win32" else []

    devices = []
    for entry in entries:
        model, state = _state_of(entry)
        title, hint = _describe(state, model.name, platform)
        known = _take_pnp_device(entry, windows)
        diagnosis = DeviceDiagnosis(
            state, model.name, title, hint, entry.usb_id, entry.location, known.service if known else ""
        )
        if state is DeviceState.FAULTY and entry.error:
            diagnosis = replace(diagnosis, title=f"{title} ({entry.error})")
        devices.append(diagnosis)
    if not library_missing:
        devices.extend(_pnp_diagnosis(d, platform) for d in windows)
    order = list(DeviceState)
    devices.sort(key=lambda d: order.index(d.state))

    version = str(getattr(backend, "version", ""))
    if library_missing or not devices:
        state = DeviceState.LIBUSB_MISSING if library_missing else DeviceState.NOT_ATTACHED
        title, hint = _describe(state, "", platform)
        return Diagnosis(state, title, hint, (), version)
    best = devices[0]
    return Diagnosis(best.state, best.title, best.hint, tuple(devices), version)


def driver_missing_for(diagnosis: Diagnosis) -> tuple[tuple[int, int], ...]:
    """USB IDs of attached devices that need the WinUSB driver, for the driver setup."""
    return tuple(dict.fromkeys(d.usb_id for d in diagnosis.devices if d.state is DeviceState.NO_DRIVER))
