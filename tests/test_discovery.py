# SPDX-License-Identifier: GPL-3.0-or-later
"""Finding, opening and diagnosing scopes on the emulated bus and a made-up Windows device list."""

from __future__ import annotations

import sys

import pytest

from scopestudio.device import discovery
from scopestudio.device.base import DeviceDriverMissing, DeviceNotFound
from scopestudio.device.discovery import (
    DeviceState,
    PnpDevice,
    diagnose,
    driver_missing_for,
    find_devices,
    open_device,
    windows_devices,
)
from scopestudio.device.emulator import EmulatedBus
from scopestudio.device.protocol import DSO_6022BL, FirmwareState
from scopestudio.device.transport import UsbBackend, UsbFault, usb_error


class FakePnp:
    """Windows device list: instance ID -> (hardware ID, service, problem code)."""

    def __init__(self, *devices: tuple[str, str, str, int]) -> None:
        self.devices = {i: (h, s, p) for i, h, s, p in devices}
        self.asked: list[str] = []

    def device_ids(self, enumerator):
        self.asked.append(enumerator)
        return [i for i in self.devices if i.startswith(enumerator)]

    def text_property(self, instance_id, prop):
        return self.devices[instance_id][{0x02: 0, 0x05: 1}[prop]]

    def problem(self, instance_id):
        return self.devices[instance_id][2]


def pnp_scope(vid=0x04B4, rev=0x0000, service="", problem=28, port="6&1&0&2", pid=0x6022):
    prefix = f"USB\\VID_{vid:04X}&PID_{pid:04X}"
    return rf"{prefix}\{port}", f"{prefix}&REV_{rev:04X}", service, problem


class NoLibrary(UsbBackend):
    version = ""

    def list_devices(self, ids=()):
        raise usb_error(UsbFault.NO_LIBRARY, "load libusb")

    def open(self, entry):
        raise usb_error(UsbFault.NO_LIBRARY, "load libusb")


@pytest.fixture
def bus():
    return EmulatedBus()


# -- find_devices ----------------------------------------------------------------------


def test_find_nothing(bus):
    assert find_devices(backend=bus) == []
    (demo,) = find_devices(include_demo=True, backend=bus)
    assert demo.is_demo and demo.entry is None and demo.state.usable


def test_find_devices_puts_usable_ones_first(bus):
    blocked = bus.add_device()
    blocked.open_fault = UsbFault.NO_DRIVER
    fresh = bus.add_device(model=DSO_6022BL)
    ready = bus.add_device(state=FirmwareState.READY)
    busy = bus.add_device(state=FirmwareState.READY)
    busy.open_fault = UsbFault.ACCESS
    stock = bus.add_device(state=FirmwareState.FOREIGN)
    found = find_devices(backend=bus)
    assert [d.location for d in found] == [d.location for d in (ready, fresh, stock, busy, blocked)]
    assert [d.state for d in found] == ["ready", "no_firmware", "foreign_firmware", "in_use", "no_driver"]
    assert [d.state.usable for d in found] == [True, True, True, False, False]
    assert found[0].serial == ready.serial and found[0].label == f"DSO-6022BE {ready.serial}"
    assert found[1].label == "DSO-6022BL (USB 1-2)"
    assert found[0].message == "" and found[3].message and found[4].message


def test_blank_chips_are_only_listed_on_request(bus):
    bus.add_device(blank=True)
    assert find_devices(backend=bus) == []
    (found,) = find_devices(include_blank=True, backend=bus)
    assert found.state is DeviceState.BLANK_EEPROM and not found.state.usable
    device = open_device(found, backend=bus)
    assert device.info.model == "DSO-6022BE"
    device.close()


def test_find_devices_without_libusb():
    assert find_devices(backend=NoLibrary()) == []
    assert [d.is_demo for d in find_devices(include_demo=True, backend=NoLibrary())] == [True]


# -- open_device -----------------------------------------------------------------------


def test_open_device_returns_an_open_scope(bus):
    bus.add_device()
    second = bus.add_device()
    found = find_devices(backend=bus)
    device = open_device(found[1], backend=bus)
    assert device.info.serial == second.serial and device.info.location == "1-2"
    device.open()  # harmless
    assert find_devices(backend=bus)[0].serial == second.serial
    device.close()


def test_open_first_device(bus):
    with pytest.raises(DeviceNotFound):
        open_device(backend=bus)
    device_model = bus.add_device(state=FirmwareState.READY)
    device = open_device(backend=bus)
    assert device.info.serial == device_model.serial
    device.close()


def test_open_failure_has_a_hint(bus):
    bus.add_device().open_fault = UsbFault.NO_DRIVER
    (found,) = find_devices(backend=bus)
    with pytest.raises(DeviceDriverMissing) as error:
        open_device(found, backend=bus)
    assert error.value.hint


def test_open_demo_device(bus):
    pytest.importorskip("scopestudio.device.demo")
    (demo,) = find_devices(include_demo=True, backend=bus)
    device = open_device(demo)
    assert device.info.is_demo
    device.close()


# -- Windows device list ---------------------------------------------------------------


def test_windows_devices_parses_the_registry_data():
    pnp = FakePnp(
        pnp_scope(),
        pnp_scope(0x04B5, rev=0x0210, service="WinUSB", problem=0),
        pnp_scope(0x04B5, service="HantekUsb", problem=0, pid=0x602A),
    )
    devices = windows_devices(manager=pnp)
    assert PnpDevice(0x04B4, 0x6022, "USB\\VID_04B4&PID_6022\\6&1&0&2", "", 28, 0) in devices
    ready = next(d for d in devices if d.bcd == 0x0210)
    assert ready.has_winusb and (ready.vid, ready.pid) == (0x04B5, 0x6022)
    assert not next(d for d in devices if d.pid == 0x602A).has_winusb
    assert len(devices) == 3
    assert "USB\\VID_04B4&PID_2020" in pnp.asked


def test_windows_devices_elsewhere():
    if sys.platform != "win32":
        assert windows_devices() == []


@pytest.mark.skipif(sys.platform != "win32", reason="calls cfgmgr32.dll")
def test_real_windows_configuration_manager():
    manager = discovery.CfgMgr32()
    ids = manager.device_ids("USB") + manager.device_ids("PCI") + manager.device_ids("ROOT")
    assert ids and all("\\" in i for i in ids)
    texts = [manager.text_property(i, 0x02) for i in ids[:20]]
    assert any(texts)
    assert all(manager.problem(i) >= 0 for i in ids[:20])
    assert manager.device_ids("USB\\VID_FFFF&PID_FFFE") == []
    assert manager.text_property("USB\\NOTHING", 0x05) == "" and manager.problem("USB\\NOTHING") == 0
    assert isinstance(windows_devices(), list)


# -- diagnose --------------------------------------------------------------------------


@pytest.mark.parametrize("platform", ["win32", "linux"])
@pytest.mark.parametrize(
    ("firmware", "fault", "state"),
    [
        (FirmwareState.READY, None, DeviceState.READY),
        (FirmwareState.NONE, None, DeviceState.NO_FIRMWARE),
        (FirmwareState.FOREIGN, None, DeviceState.FOREIGN_FIRMWARE),
        (FirmwareState.READY, UsbFault.ACCESS, DeviceState.IN_USE),
        (FirmwareState.NONE, UsbFault.NO_DRIVER, DeviceState.NO_DRIVER),
        (FirmwareState.READY, UsbFault.IO, DeviceState.FAULTY),
    ],
)
def test_diagnose_one_scope(bus, firmware, fault, state, platform):
    bus.add_device(state=firmware).open_fault = fault
    result = diagnose(backend=bus, pnp=FakePnp(), platform=platform)
    assert result.state is state
    (device,) = result.devices
    assert (device.state, device.location, device.model) == (state, "1-1", "DSO-6022BE")
    assert "DSO-6022BE" in result.title
    assert result.hint or state is DeviceState.READY
    if state is DeviceState.NO_DRIVER:
        assert ("WinUSB" in result.hint) == (platform == "win32")
        assert driver_missing_for(result) == ((0x04B4, 0x6022),)
    else:
        assert driver_missing_for(result) == ()


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_diagnose_nothing(bus, platform):
    result = diagnose(backend=bus, pnp=FakePnp(), platform=platform)
    assert result.state is DeviceState.NOT_ATTACHED and result.devices == ()
    assert result.title and "USB" in result.hint


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_diagnose_without_libusb(platform):
    result = diagnose(backend=NoLibrary(), pnp=FakePnp(pnp_scope()), platform=platform)
    assert result.state is DeviceState.LIBUSB_MISSING and result.hint


def test_diagnose_blank_chip(bus):
    bus.add_device(blank=True)
    result = diagnose(backend=bus)
    assert result.state is DeviceState.BLANK_EEPROM and "EEPROM" in result.hint


def test_the_best_device_decides(bus):
    bus.add_device().open_fault = UsbFault.NO_DRIVER
    bus.add_device(state=FirmwareState.READY)
    result = diagnose(backend=bus, pnp=FakePnp(), platform="win32")
    assert result.state is DeviceState.READY
    assert [d.state for d in result.devices] == [DeviceState.READY, DeviceState.NO_DRIVER]
    assert driver_missing_for(result) == ((0x04B4, 0x6022),)


@pytest.mark.parametrize(
    ("device", "state", "words"),
    [
        (pnp_scope(), DeviceState.NO_DRIVER, "no WinUSB driver"),
        (pnp_scope(service="HantekDrv", problem=0), DeviceState.NO_DRIVER, "HantekDrv"),
        (pnp_scope(service="WinUSB", problem=22), DeviceState.FAULTY, "disabled"),
        (pnp_scope(service="WinUSB", problem=10), DeviceState.FAULTY, "code 10"),
        (pnp_scope(service="WinUSB", problem=0), DeviceState.FAULTY, "does not respond"),
    ],
)
def test_windows_knows_a_scope_that_libusb_does_not_list(bus, device, state, words):
    result = diagnose(backend=bus, pnp=FakePnp(device), platform="win32")
    assert result.state is state
    assert words in result.title and result.hint
    assert result.devices[0].usb_id == (0x04B4, 0x6022)
    # Other systems must not consult the Windows list.
    assert diagnose(backend=bus, pnp=FakePnp(device), platform="linux").state is DeviceState.NOT_ATTACHED


def test_scopes_seen_by_both_are_not_counted_twice(bus):
    bus.add_device()
    bus.add_device(state=FirmwareState.READY)
    pnp = FakePnp(
        pnp_scope(service="WinUSB", problem=0),
        pnp_scope(port="6&1&0&3"),  # a second one without driver
        pnp_scope(0x04B5, rev=0x0210, service="WinUSB", problem=0),
    )
    result = diagnose(backend=bus, pnp=pnp, platform="win32")
    assert [d.state for d in result.devices] == ["ready", "no_firmware", "no_driver"]
    assert [d.driver for d in result.devices] == ["WinUSB", "WinUSB", ""]
    assert result.devices[2].location.endswith("6&1&0&3")


def test_every_state_has_a_text():
    for state in DeviceState:
        for platform in ("win32", "linux"):
            title, hint = discovery._describe(state, "DSO-6022BE", platform)
            assert title.endswith(".")
            assert hint or state is DeviceState.READY
