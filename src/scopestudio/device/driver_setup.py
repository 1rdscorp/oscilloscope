# SPDX-License-Identifier: GPL-3.0-or-later
"""Binding Microsoft's WinUSB driver to the scope from inside the program.

The work is done by ``scope-driver.ps1``, the same script the installer runs.  It needs
administrator rights, so it is started with ``ShellExecuteExW`` and the verb ``runas``, which
makes Windows ask the user.  This module finds the script, runs it, waits for it and turns its
exit code into texts for the user.  Reading the state needs no rights and no prompt.

Everything that touches Windows is passed in through :class:`Runner`, so the logic can be
tested on any system.
"""

from __future__ import annotations

import enum
import json
import logging
import os
import subprocess
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger(__name__)

SCRIPT = "scope-driver.ps1"
LOG_FILE = "driver-setup.log"
#: Services that libusb can talk to; Zadig may have installed any of them.
USABLE_SERVICES = ("winusb", "libusbk", "libusb0")

ERROR_CANCELLED = 1223  # the user answered "No" to the User Account Control prompt
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NOT_ELEVATED = 2
EXIT_32_BIT = 3
EXIT_REFUSED = 4
EXIT_RESTART = 3010
#: PowerShell's own code when it cannot read the script, e.g. from a mapped network drive that
#: exists for the user but not for the administrator.
EXIT_SCRIPT_UNREADABLE = 0xFFFD0000

_INSTALL_TIMEOUT = 300.0  # s; Windows may make a restore point or search for drivers
_STATUS_TIMEOUT = 60.0  # s; Get-PnpDevice is slow on the first call
#: Held while the script changes something.  Two of them at once would remove each other's certificate.
_changing = threading.Lock()


class DriverSetupError(Exception):
    """The driver setup could not be started; the message and hint are for the user."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.hint = hint


class LaunchError(OSError):
    """``ShellExecuteExW`` failed.  ``winerror`` holds the Windows error code."""

    def __init__(self, code: int) -> None:
        super().__init__(f"ShellExecuteEx failed with error {code}")
        self.code = code


class Runner(Protocol):
    """Starts PowerShell."""

    def elevated(self, program: str, arguments: Sequence[str], window: int, timeout: float) -> int:
        """Run with administrator rights and return the exit code.

        Raises LaunchError if it did not start and TimeoutError if it is still running.
        """

    def output(self, program: str, arguments: Sequence[str], timeout: float) -> str:
        """Run as the current user, without a window, and return the standard output."""


# --------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------


class Action(enum.StrEnum):
    INSTALL = "Install"
    UNINSTALL = "Uninstall"


class Outcome(enum.StrEnum):
    DONE = "done"
    RESTART = "restart"  # done, but Windows has to be restarted
    CANCELLED = "cancelled"  # by the user; not an error
    FAILED = "failed"


@dataclass(frozen=True)
class DriverResult:
    """What happened, in words for the user."""

    action: Action
    outcome: Outcome
    code: int
    title: str
    hint: str = ""

    @property
    def ok(self) -> bool:
        return self.outcome in (Outcome.DONE, Outcome.RESTART)


@dataclass(frozen=True)
class DriverDevice:
    """A scope as Windows sees it."""

    hardware_id: str  # USB\VID_04B4&PID_6022
    name: str = ""
    service: str = ""  # "" = no driver
    inf: str = ""
    problem: int = 0

    @property
    def usable(self) -> bool:
        return self.service.lower() in USABLE_SERVICES and self.problem == 0

    @property
    def usb_id(self) -> str:
        """``04B4:6022``"""
        parts = dict(p.split("_", 1) for p in self.hardware_id.split("\\")[-1].split("&") if "_" in p)
        return f"{parts.get('VID', '?')}:{parts.get('PID', '?')}".upper()


@dataclass(frozen=True)
class DriverStatus:
    architecture: str = ""  # AMD64 | ARM64
    own_packages: tuple[str, ...] = ()  # installed by this program, e.g. ("oem42.inf",)
    other_packages: tuple[str, ...] = ()  # of Hantek, Zadig, OpenHantek ...
    devices: tuple[DriverDevice, ...] = field(default=())

    @property
    def is_arm(self) -> bool:
        """Windows on ARM accepts only catalogs that are signed by Microsoft."""
        return self.architecture.upper() == "ARM64"

    @property
    def summary(self) -> str:
        """One sentence for the user."""
        waiting = [d for d in self.devices if not d.usable]
        if waiting:
            driver = f"uses the driver {waiting[0].service!r}" if waiting[0].service else "has no driver"
            return f"The connected scope ({waiting[0].usb_id}) {driver}. Set up the USB driver to use it."
        if self.devices:
            return "The connected scope has a suitable driver."
        if self.own_packages:
            return "The driver is installed. Connect the scope to use it."
        return "The driver of this program is not installed, and no scope is connected."


_DONE = {
    Action.INSTALL: (
        "The USB driver is installed.",
        "If the scope is connected, it is ready to use now. The first connection takes a little longer, because "
        "Windows sets up the scope a second time after its firmware was loaded.",
    ),
    Action.UNINSTALL: (
        "The USB driver was removed.",
        "The certificate of the driver was removed too. Unplug the scope and plug it in again: Windows then "
        "uses another matching driver, for example the one from Hantek, if it is installed.",
    ),
}
_FAILURES = {
    EXIT_NOT_ELEVATED: (
        "The driver setup did not get administrator rights.",
        "Sign in with an administrator account, or ask the person who manages this PC.",
    ),
    EXIT_32_BIT: (
        "The driver setup was started by a 32-bit program on 64-bit Windows.",
        "Use the 64-bit version of this program.",
    ),
    EXIT_REFUSED: (
        "Windows refused the signature of the driver package.",
        "This happens on Windows for ARM, in S mode and on PCs with a company policy. Assign the driver by hand "
        "instead; the ways to do that are described below.",
    ),
    EXIT_SCRIPT_UNREADABLE: (
        "The administrator account cannot read the driver files.",
        "The program probably runs from a network drive. Copy its folder to a local drive, or install the "
        "program, and try again.",
    ),
}


def explain(action: Action, code: int) -> DriverResult:
    """Text for an exit code of the script, or for ``ERROR_CANCELLED``."""
    done = "installed" if action is Action.INSTALL else "removed"
    if code == EXIT_OK:
        outcome, (title, hint) = Outcome.DONE, _DONE[action]
    elif code == EXIT_RESTART:
        outcome = Outcome.RESTART
        title = f"The USB driver was {done}. Windows has to be restarted."
        hint = "Save your work and restart the PC before you use the scope."
    elif code == ERROR_CANCELLED:
        outcome, title = Outcome.CANCELLED, "Nothing was changed."
        hint = (
            "Windows asked for permission and the answer was No. The driver can only be "
            f"{done} with administrator rights."
        )
    else:
        outcome = Outcome.FAILED
        title, hint = _FAILURES.get(
            code,
            (
                f"The USB driver could not be {done} (code {code}).",
                "Unplug the scope, restart the PC and try again, or assign the driver by hand as described "
                "below. The log shows what went wrong.",
            ),
        )
    return DriverResult(action, outcome, code, title, hint)


# --------------------------------------------------------------------------------------
# The setup itself
# --------------------------------------------------------------------------------------


def find_driver_folder() -> Path | None:
    """Folder with the script: ``driver`` next to the packaged program, or in the source tree."""
    if getattr(sys, "frozen", False):
        candidates = [Path(sys.executable).resolve().parent / "driver"]
    else:
        candidates = [Path(__file__).resolve().parents[3] / "packaging" / "windows" / "driver"]
    return next((folder for folder in candidates if (folder / SCRIPT).is_file()), None)


def powershell_path() -> str:
    """Windows PowerShell 5.1, which every Windows has at the same place.

    A full path, so that the elevated prompt can never start another ``powershell.exe``.
    """
    root = os.environ.get("SystemRoot", r"C:\Windows")
    return "\\".join((root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"))


class DriverSetup:
    """Installs, removes and inspects the driver package.  All methods block."""

    def __init__(
        self,
        folder: Path | None = None,
        *,
        platform: str = sys.platform,
        runner: Runner | None = None,
    ) -> None:
        self.folder = folder if folder is not None else find_driver_folder()
        self.platform = platform
        self._runner = runner

    @property
    def problem(self) -> str:
        """Why the driver cannot be set up here, "" if it can."""
        if self.platform != "win32":
            return "Only Windows needs this driver."
        if self.folder is None:
            return "The folder 'driver' of this program is missing. Install the program again."
        return ""

    @property
    def running(self) -> bool:
        """The driver is being installed or removed, by this object or any other of this program."""
        return _changing.locked()

    @property
    def log_path(self) -> Path | None:
        if self.folder is None:
            return None
        # Where the script writes if its own folder is read-only.  It deletes this file at every start.
        spare = (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Logs" / "ScopeStudio6022-driver-setup.log"
        )
        return spare if self.platform == "win32" and spare.is_file() else self.folder / LOG_FILE

    def log_tail(self, lines: int = 200) -> str:
        """The end of the log of the last runs, "" if there is none."""
        if self.log_path is None:
            return ""
        try:
            text = self.log_path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    def install(self, window: int = 0) -> DriverResult:
        """Install the package and bind connected scopes.  Shows the Windows permission prompt.

        ``window`` is the native handle of the window the prompt belongs to.  Raises
        DriverSetupError if the script cannot be run at all.
        """
        return self._change(Action.INSTALL, window)

    def uninstall(self, window: int = 0) -> DriverResult:
        """Remove the package and its certificate.  Otherwise like :meth:`install`."""
        return self._change(Action.UNINSTALL, window)

    def status(self) -> DriverStatus:
        """What Windows knows about the driver and connected scopes.  Needs no rights.

        Raises DriverSetupError.
        """
        runner = self._ready_runner()
        try:
            text = runner.output(powershell_path(), self._arguments("Status"), _STATUS_TIMEOUT)
            return parse_status(text)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            log.warning("cannot read the driver state: %s", error)
            raise DriverSetupError(
                "The state of the driver could not be read.",
                "Windows PowerShell may be blocked on this PC. The Device Manager shows the driver as well.",
            ) from error

    def _change(self, action: Action, window: int) -> DriverResult:
        runner = self._ready_runner()
        if not _changing.acquire(blocking=False):
            raise DriverSetupError(
                "The driver setup is already running.",
                "Look for a question from Windows behind other windows, and answer it.",
            )
        try:
            return self._run_script(runner, action, window)
        finally:
            _changing.release()

    def _run_script(self, runner: Runner, action: Action, window: int) -> DriverResult:
        try:
            code = runner.elevated(powershell_path(), self._arguments(action), window, _INSTALL_TIMEOUT)
        except LaunchError as error:
            if error.code != ERROR_CANCELLED:
                raise DriverSetupError(
                    f"Windows did not start the driver setup (error {error.code}).",
                    "Windows PowerShell may be blocked on this PC. Assign the driver by hand as described below.",
                ) from error
            code = ERROR_CANCELLED
        except TimeoutError:
            return DriverResult(
                action,
                Outcome.FAILED,
                -1,
                "The driver setup is still running.",
                "Look for a question from Windows behind other windows, then search for the scope again.",
            )
        result = explain(action, code)
        log.info("driver setup %s: %d (%s)", action.value, code, result.outcome.value)
        return result

    def _ready_runner(self) -> Runner:
        if self.problem:
            raise DriverSetupError(self.problem)
        if self._runner is None:
            self._runner = WindowsRunner()
        return self._runner

    def _arguments(self, action: str) -> list[str]:
        assert self.folder is not None
        # "Bypass" is valid for this process only; without it the default policy refuses all scripts.
        return [
            "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(self.folder / SCRIPT), "-Action", str(action),
        ]  # fmt: skip


def parse_status(text: str) -> DriverStatus:
    """Read the JSON of ``-Action Status``.  Raises ValueError if it is something else."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object")
    data = json.loads(text[start:])
    devices = []
    for entry in _as_list(data.get("Devices")):
        if isinstance(entry, dict):
            devices.append(
                DriverDevice(
                    hardware_id=str(entry.get("HardwareId") or ""),
                    name=str(entry.get("Name") or ""),
                    service=str(entry.get("Service") or ""),
                    inf=str(entry.get("Inf") or ""),
                    problem=int(entry.get("Problem") or 0),
                )
            )
    return DriverStatus(
        architecture=str(data.get("NativeArchitecture") or ""),
        own_packages=tuple(str(p) for p in _as_list(data.get("OurPackages"))),
        other_packages=tuple(str(p) for p in _as_list(data.get("OtherPackages"))),
        devices=tuple(devices),
    )


def _as_list(value: Any) -> list[Any]:
    """PowerShell 5.1 writes some one-element lists bare and others as ``{"value": [...], "Count": 1}``."""
    if isinstance(value, dict) and "value" in value and "Count" in value:
        value = value["value"]
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


# --------------------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------------------

_SEE_MASK_NOCLOSEPROCESS = 0x00000040
_SEE_MASK_NOASYNC = 0x00000100
_SEE_MASK_FLAG_NO_UI = 0x00000400
_SW_HIDE = 0
_WAIT_TIMEOUT = 0x102
_COINIT = 0x2 | 0x4  # apartment threaded, no DDE: what Microsoft recommends for ShellExecuteEx
_CREATE_NO_WINDOW = 0x08000000


class WindowsRunner:
    """:class:`Runner` on shell32 and kernel32."""

    def elevated(self, program: str, arguments: Sequence[str], window: int, timeout: float) -> int:
        import ctypes
        from ctypes import wintypes

        class ShellExecuteInfo(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("fMask", wintypes.ULONG),
                ("hwnd", wintypes.HWND),
                ("lpVerb", wintypes.LPCWSTR),
                ("lpFile", wintypes.LPCWSTR),
                ("lpParameters", wintypes.LPCWSTR),
                ("lpDirectory", wintypes.LPCWSTR),
                ("nShow", ctypes.c_int),
                ("hInstApp", wintypes.HINSTANCE),
                ("lpIDList", ctypes.c_void_p),
                ("lpClass", wintypes.LPCWSTR),
                ("hkeyClass", wintypes.HKEY),
                ("dwHotKey", wintypes.DWORD),
                ("hIconOrMonitor", wintypes.HANDLE),
                ("hProcess", wintypes.HANDLE),
            ]

        shell32 = ctypes.WinDLL("shell32", use_last_error=True)  # type: ignore[attr-defined]
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        ole32 = ctypes.WinDLL("ole32")  # type: ignore[attr-defined]
        shell32.ShellExecuteExW.argtypes = [ctypes.POINTER(ShellExecuteInfo)]
        shell32.ShellExecuteExW.restype = wintypes.BOOL
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]

        info = ShellExecuteInfo()
        info.cbSize = ctypes.sizeof(info)
        info.fMask = _SEE_MASK_NOCLOSEPROCESS | _SEE_MASK_NOASYNC | _SEE_MASK_FLAG_NO_UI
        info.hwnd = window or None
        info.lpVerb = "runas"
        info.lpFile = program
        info.lpParameters = subprocess.list2cmdline(arguments)
        info.nShow = _SW_HIDE
        initialised = ole32.CoInitializeEx(None, _COINIT) >= 0
        try:
            if not shell32.ShellExecuteExW(ctypes.byref(info)):
                raise LaunchError(ctypes.get_last_error())  # type: ignore[attr-defined]
        finally:
            if initialised:
                ole32.CoUninitialize()
        try:
            if kernel32.WaitForSingleObject(info.hProcess, int(timeout * 1000)) == _WAIT_TIMEOUT:
                raise TimeoutError("the driver setup is still running")
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code)):
                raise LaunchError(ctypes.get_last_error())  # type: ignore[attr-defined]
            return int(code.value)
        finally:
            kernel32.CloseHandle(info.hProcess)

    def output(self, program: str, arguments: Sequence[str], timeout: float) -> str:
        completed = subprocess.run(
            [program, *arguments],
            capture_output=True,
            timeout=timeout,
            check=True,
            creationflags=_CREATE_NO_WINDOW,
        )
        # The console code page only matters for device names, which are not evaluated.
        return completed.stdout.decode("utf-8", errors="replace")
