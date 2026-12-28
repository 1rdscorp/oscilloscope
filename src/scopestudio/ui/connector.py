# SPDX-License-Identifier: GPL-3.0-or-later
"""The way to a connected scope: one object that searches, connects, waits and releases.

The main window owns a :class:`Connector`; its banner, the welcome window and the device window all follow it.
So there is never more than one attempt to open the scope, and everybody tells the user the same.
"""

from __future__ import annotations

import enum
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from scopestudio.device import discovery
from scopestudio.device.base import DeviceDisconnected, DeviceInfo, ScopeDevice
from scopestudio.device.discovery import DeviceState, Diagnosis, FoundDevice
from scopestudio.device.transport import UsbBackend
from scopestudio.instrument import Instrument
from scopestudio.ui.borrow import keeper_of
from scopestudio.ui.state import AppState

DEMO_DEVICE = FoundDevice("Demo device", is_demo=True)
_BUSY = "Please wait until the present connection is ready."
_DRIVER_BUSY = "Please wait until the driver setup is ready."


class Phase(enum.Enum):
    IDLE = enum.auto()  # connected, or nobody asked for a scope yet
    SEARCHING = enum.auto()
    CONNECTING = enum.auto()
    ABSENT = enum.auto()
    CHOOSE = enum.auto()  # several usable scopes
    RELEASED = enum.auto()  # the user has disconnected it, other programs may use it
    FAILED = enum.auto()


def is_connected(instrument: Instrument, found: FoundDevice) -> bool:
    """Whether ``found`` is the device in use."""
    info = instrument.device_info
    if info is None:
        return False
    if found.is_demo or info.is_demo:
        return found.is_demo == info.is_demo
    return info.serial == found.serial if found.serial else info.location == found.location


def _identity(found: FoundDevice) -> str:
    """The serial number, or the USB port of a scope that has not told it yet."""
    return found.serial or found.location


@dataclass
class _Attempt:
    """A scope that is being opened on a worker thread."""

    found: FoundDevice
    abandoned: bool = False  # something else is wanted by now: close the scope as soon as it is open
    slow: bool = False

    def concerns(self, found: FoundDevice) -> bool:
        # The scope tells its serial number only when its firmware runs, but it stays at its port.
        return found.location == self.found.location or bool(
            found.serial and found.serial == self.found.serial
        )


class Connector(QObject):
    """Finds and connects a scope in the background and notices when one is plugged in.

    ``backend`` and ``platform`` replace the USB library and the operating system in tests.
    """

    changed = Signal()  # busy, phase, or its texts
    listed = Signal()  # devices, after refresh_list()

    INTERVAL_MS = 2000
    #: After this time, connecting is waiting for Windows, which sets up the second identity of the scope.
    SLOW_MS = 5000
    #: QSettings key: serial number of the scope that was used last.
    LAST_DEVICE = "device/last"

    def __init__(
        self,
        state: AppState,
        parent: QObject | None = None,
        *,
        backend: UsbBackend | None = None,
        platform: str = "",
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._instrument = state.instrument
        self._keeper = keeper_of(state)
        self._usb: dict[str, Any] = {} if backend is None else {"backend": backend}
        self._system: dict[str, Any] = {"platform": platform} if platform else {}
        self.phase = Phase.IDLE
        self.title = ""
        self.hint = ""
        self.obstacle = DeviceState.NOT_ATTACHED  # why there is no usable scope, for Phase.ABSENT
        self.failure: Exception | None = None  # for Phase.FAILED
        self.devices: list[FoundDevice] = []
        self._looking = False  # a search is under way
        self._attempt: _Attempt | None = None
        self._starting_demo = False
        self._lent = False  # see release_for()
        self._in_use = threading.Lock()  # held while a worker gives the instrument another device
        self._ignored: set[str] = set()  # failed, not connected by itself until it is plugged in again
        self._timer = QTimer(self)
        self._timer.setInterval(self.INTERVAL_MS)
        self._timer.timeout.connect(self._poll)
        self._slow = QTimer(self)
        self._slow.setSingleShot(True)
        self._slow.setInterval(self.SLOW_MS)
        self._slow.timeout.connect(self._explain_delay)
        state.device_changed.connect(self._device_changed)

    @property
    def busy(self) -> bool:
        """A device is being connected."""
        return self._starting_demo or (self._attempt is not None and not self._attempt.abandoned)

    @property
    def slow(self) -> bool:
        """Connecting takes so long that the user may want to do something else meanwhile."""
        return self._attempt is not None and self._attempt.slow and not self._attempt.abandoned

    def start(self) -> None:
        """Look for a scope now and from time to time while none is connected."""
        self.search()

    def stop(self) -> None:
        """Connect nothing any more: the program ends."""
        self._timer.stop()
        if self._attempt is not None:
            self._attempt.abandoned = True

    def _set(self, phase: Phase, title: str = "", hint: str = "", failure: Exception | None = None) -> None:
        before = self.phase, self.title, self.hint, self.failure
        self.phase, self.title, self.hint, self.failure = phase, title, hint, failure
        if before != (phase, title, hint, failure):
            self.changed.emit()

    # -- searching -----------------------------------------------------------------------

    def search(self) -> None:
        """Look for scopes because the user wants one: earlier failures and a release are forgotten."""
        if self._lent:
            self._state.message.emit(_DRIVER_BUSY, 5000)
            return
        self._timer.start()
        self._ignored.clear()
        if not self.busy and self._instrument.device is None:
            self._set(Phase.SEARCHING, "Looking for an oscilloscope…")
            if not self._looking:
                self._look()

    def refresh_list(self) -> None:
        """Update :attr:`devices` for a menu, whatever is connected."""
        find = partial(discovery.find_devices, **self._usb)
        self._state.run_in_background(find, self._list_ready, lambda _: None, owner=self)

    def _list_ready(self, devices: list[FoundDevice]) -> None:
        self.devices = devices
        self.listed.emit()

    def _poll(self) -> None:
        waiting = self._instrument.device is None and not self._instrument.reconnecting
        if waiting and not self.busy and not self._looking:
            self._look()

    def _look(self) -> None:
        self._looking = True
        usb, system = self._usb, self._system

        def work() -> tuple[list[FoundDevice], Diagnosis | None]:
            devices = discovery.find_devices(**usb)
            usable = any(d.state.usable for d in devices)
            return devices, None if usable else discovery.diagnose(**usb, **system)

        self._state.run_in_background(work, self._looked, self._search_failed, owner=self)

    def _search_failed(self, error: Exception) -> None:
        self._looking = False
        if not self.busy and self._timer.isActive():
            self._set(Phase.FAILED, "The search for oscilloscopes failed.", str(error), error)

    def _looked(self, outcome: tuple[list[FoundDevice], Diagnosis | None]) -> None:
        self._looking = False
        self.devices, diagnosis = outcome
        usable = [d for d in self.devices if d.state.usable]
        self._ignored &= {_identity(d) for d in usable}  # unplugged ones may come back
        if self.busy or self._instrument.device is not None or not self._timer.isActive():
            return  # the user was faster: he has chosen one, or the demo mode, or has released the scope
        wanted = [d for d in usable if _identity(d) not in self._ignored]
        last = self._state.preference(self.LAST_DEVICE, "")
        if len(wanted) == 1:
            self.connect(wanted[0])
        elif wanted:
            known = next((d for d in wanted if d.serial and d.serial == last), None)
            if known is not None:
                self.connect(known)
            else:
                self._set(
                    Phase.CHOOSE, f"{len(wanted)} oscilloscopes are connected.", "Choose the one to use."
                )
        elif diagnosis is not None:  # else the reason why the usable ones are ignored stays on the screen
            self.obstacle = diagnosis.state
            self._set(Phase.ABSENT, diagnosis.title, diagnosis.hint)
            if diagnosis.state is DeviceState.LIBUSB_MISSING:
                self._timer.stop()  # it will not appear by itself

    # -- connecting ----------------------------------------------------------------------

    def connect(self, found: FoundDevice) -> bool:
        """Use ``found`` from now on and start acquiring; False if another one is being connected.

        :attr:`changed` tells the progress, and :attr:`failure` why it failed.  The device in use stays if the new
        one cannot be opened; if it is the same one, it is opened anew.
        """
        if found.is_demo:
            self.connect_demo()
            return True
        attempt = self._attempt
        if self._lent or self._starting_demo or (attempt is not None and not attempt.concerns(found)):
            self._state.message.emit(_DRIVER_BUSY if self._lent else _BUSY, 5000)
            return False
        # Whoever looks for a scope wants to have it back when it was lost.
        self._timer.start()
        first = found.state is not DeviceState.READY
        title = f"Connecting to the {found.model}…"
        hint = "Its firmware is loaded, which takes about two seconds." if first else ""
        if attempt is not None:  # it is being opened already, perhaps after a change of mind
            attempt.abandoned = False
            if self.phase is not Phase.CONNECTING:
                self._set(Phase.CONNECTING, title, hint)
            return True
        attempt = self._attempt = _Attempt(found)
        self._slow.start()
        self._set(Phase.CONNECTING, title, hint)
        self._state.run_in_background(
            partial(self._open, attempt),
            partial(self._connected, attempt),
            partial(self._connect_failed, attempt),
            owner=self,
        )
        return True

    def _open(self, attempt: _Attempt) -> DeviceInfo | None:
        """Worker thread.  None if nobody wants the scope any more."""
        instrument = self._instrument
        if is_connected(instrument, attempt.found):
            instrument.disconnect()
        device = discovery.open_device(attempt.found, **self._usb)
        with self._in_use:
            if attempt.abandoned:
                device.close()
                return None
            return self._use(device)

    def _use(self, device: ScopeDevice) -> DeviceInfo:
        try:
            info = self._instrument.connect(device)
        except Exception:
            device.close()
            raise
        self._keeper.back_to_live()
        self._instrument.run()
        if self._instrument.device_info is None:
            raise DeviceDisconnected("The scope was disconnected.", "Check the USB cable and try again.")
        return info

    def _explain_delay(self) -> None:
        attempt = self._attempt
        if attempt is None or attempt.abandoned or attempt.found.state is DeviceState.READY:
            return
        attempt.slow = True
        if self.phase is Phase.CONNECTING:
            system = "Windows" if (self._system.get("platform") or sys.platform) == "win32" else "The system"
            self._set(
                Phase.CONNECTING,
                self.title,
                f"{system} is setting up the scope. This can take a minute the first time. Leave it plugged in.",
            )

    def _ended(self, attempt: _Attempt) -> bool:
        """The worker is done; False if its result does not matter any more."""
        self._attempt = None
        self._slow.stop()
        if attempt.abandoned:
            self.changed.emit()
        return not attempt.abandoned

    def _connected(self, attempt: _Attempt, info: DeviceInfo | None) -> None:
        if not self._ended(attempt):
            return
        if info is None:  # it was wanted again in the very moment in which it was given up
            self.connect(attempt.found)
            return
        self._state.preferences.setValue(self.LAST_DEVICE, info.serial)
        self._set(Phase.IDLE)
        self._state.message.emit(f"Connected to the {info.model} {info.serial}".rstrip() + ".", 6000)

    def _connect_failed(self, attempt: _Attempt, error: Exception) -> None:
        self._ignored.add(_identity(attempt.found))
        if self._ended(attempt):
            self._set(Phase.FAILED, str(error) or type(error).__name__, getattr(error, "hint", ""), error)

    def connect_demo(self, scenario: str = "", done: Callable[[], None] | None = None) -> None:
        """Use the demo device (if it is not in use yet) with the signals of ``scenario``, "" = its usual ones.

        This choice counts more than a scope that is just being connected: that one is released again.
        """
        if self._starting_demo:
            self._state.message.emit(_BUSY, 5000)
            return
        if self._attempt is not None:
            self._attempt.abandoned = True
        self._starting_demo = True
        self._set(Phase.CONNECTING, "Starting the demo device…")
        instrument = self._instrument

        def work() -> None:
            with self._in_use:
                info = instrument.device_info
                if info is None or not info.is_demo:
                    instrument.connect(discovery.open_device(DEMO_DEVICE))
                if scenario:
                    instrument.load_scenario(scenario)
                else:
                    instrument.run()

        def finished(_: None) -> None:
            self._starting_demo = False
            self._set(Phase.IDLE)
            if done is not None:
                done()

        def failed(error: Exception) -> None:
            self._starting_demo = False
            self._set(Phase.FAILED, "The demo device cannot be used.", str(error), error)

        self._state.run_in_background(work, finished, failed, owner=self)

    # -- releasing -----------------------------------------------------------------------

    def disconnect(self) -> None:
        """Release the scope, or stop waiting for one that was unplugged.

        From then on nothing here touches the USB port until the user asks for a scope again: even looking for one
        opens it for a moment, which can be the moment in which another program wants to have it.
        """
        info, waiting = self._instrument.device_info, self._instrument.reconnecting
        demo = info is not None and info.is_demo
        if demo:
            self._ignored.clear()
        else:
            self._timer.stop()
        if self._attempt is not None:
            self._attempt.abandoned = True

        def after(_: object) -> None:
            if demo or (info is None and not waiting):
                self._set(
                    Phase.ABSENT, "No oscilloscope is connected.", "The last waveform stays on the screen."
                )
                if self._timer.isActive():
                    self._poll()
            elif waiting:
                self._set(
                    Phase.RELEASED,
                    "No oscilloscope is connected.",
                    "The last waveform stays on the screen. Press Connect when the scope is plugged in again.",
                )
            else:
                self._set(
                    Phase.RELEASED,
                    f"The {info.model} is not in use.",
                    "Other programs can use it now. Press Connect to go on measuring.",
                )

        self._state.run_in_background(self._instrument.disconnect, after, after, owner=self)

    def release_for(
        self, work: Callable[[], Any], done: Callable[[Any], None], failed: Callable[[Exception], None]
    ) -> None:
        """Run ``work`` in the background while nothing in this program uses a scope.

        If one was in use or looked for, the search goes on afterwards.
        """
        instrument, info = self._instrument, self._instrument.device_info
        scope = (info is not None and not info.is_demo) or instrument.reconnecting
        wanted = scope or self._attempt is not None or self._timer.isActive()
        if self._attempt is not None:
            self._attempt.abandoned = True
        self._timer.stop()
        self._lent = True
        if wanted and (info is None or scope):
            self._set(
                Phase.CONNECTING, "The USB driver is being set up…", "The scope is connected again then."
            )

        def released() -> Any:
            if scope:
                instrument.disconnect()
            return work()

        def ended(tell: Callable[[Any], None], outcome: Any) -> None:
            self._lent = False
            if wanted:
                self.search()
            tell(outcome)

        self._state.run_in_background(released, partial(ended, done), partial(ended, failed), owner=self)

    def _device_changed(self, info: DeviceInfo | None) -> None:
        if info is not None and self.phase is not Phase.CONNECTING:
            self._set(Phase.IDLE)
        self.changed.emit()
