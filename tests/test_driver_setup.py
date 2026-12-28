# SPDX-License-Identifier: GPL-3.0-or-later
"""Driver setup with a fake PowerShell; the real one is exercised by the Windows CI job."""

import json
import re
import subprocess
from pathlib import Path

import pytest

from scopestudio.device import driver_setup as ds
from scopestudio.device.driver_setup import (
    Action,
    DriverDevice,
    DriverSetup,
    DriverSetupError,
    DriverStatus,
    LaunchError,
    Outcome,
    explain,
    parse_status,
)

SCRIPT = Path(__file__).parents[1] / "packaging" / "windows" / "driver" / ds.SCRIPT


class FakeRunner:
    """Records what would have been started."""

    def __init__(self, code=0, output="{}", error=None):
        self.code, self.text, self.error = code, output, error
        self.calls = []

    def elevated(self, program, arguments, window, timeout):
        self.calls.append(("elevated", program, list(arguments), window))
        if self.error is not None:
            raise self.error
        return self.code

    def output(self, program, arguments, timeout):
        self.calls.append(("output", program, list(arguments)))
        if self.error is not None:
            raise self.error
        return self.text


@pytest.fixture
def folder(tmp_path):
    (tmp_path / ds.SCRIPT).write_text("# script")
    return tmp_path


def setup(folder, runner):
    return DriverSetup(folder, platform="win32", runner=runner)


def test_script_of_the_source_tree_is_found():
    assert ds.find_driver_folder() == SCRIPT.parent


def test_script_next_to_the_packaged_program_is_found(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.frozen", True, raising=False)
    monkeypatch.setattr("sys.executable", str(tmp_path / "ScopeStudio6022.exe"))
    assert ds.find_driver_folder() is None
    (tmp_path / "driver").mkdir()
    (tmp_path / "driver" / ds.SCRIPT).write_text("")
    assert ds.find_driver_folder() == tmp_path / "driver"


def test_install_asks_for_rights_and_runs_the_script(folder, monkeypatch):
    monkeypatch.setenv("SystemRoot", r"D:\Windows")
    runner = FakeRunner()
    result = setup(folder, runner).install(window=42)
    assert result.ok and result.outcome is Outcome.DONE and result.code == 0
    ((how, program, arguments, window),) = runner.calls
    assert how == "elevated" and window == 42
    assert program == r"D:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
    assert arguments[-4:] == ["-File", str(folder / ds.SCRIPT), "-Action", "Install"]
    assert "Bypass" in arguments and "-NonInteractive" in arguments


def test_uninstall_uses_the_other_action(folder):
    runner = FakeRunner()
    result = setup(folder, runner).uninstall()
    assert result.ok and result.action is Action.UNINSTALL and "removed" in result.title
    assert runner.calls[0][2][-1] == "Uninstall"


@pytest.mark.parametrize("action", list(Action))
@pytest.mark.parametrize(
    ("code", "outcome"),
    [
        (0, Outcome.DONE),
        (3010, Outcome.RESTART),
        (1223, Outcome.CANCELLED),
        (2, Outcome.FAILED),
        (3, Outcome.FAILED),
        (4, Outcome.FAILED),
        (1, Outcome.FAILED),
        (0xFFFD0000, Outcome.FAILED),
        (77, Outcome.FAILED),
    ],
)
def test_every_exit_code_has_a_text(action, code, outcome):
    result = explain(action, code)
    assert result.outcome is outcome and result.code == code
    assert result.title.endswith(".") and result.hint.endswith(".")
    assert result.ok == (outcome in (Outcome.DONE, Outcome.RESTART))


def test_exit_codes_match_the_script():
    header = SCRIPT.read_text(encoding="ascii").split("#>")[0]
    documented = {int(n) for n in re.findall(r"\b(0|1|2|3|4|3010) (?:ok|not|32-bit|Windows|any)", header)}
    known = {
        ds.EXIT_OK,
        ds.EXIT_FAILED,
        ds.EXIT_NOT_ELEVATED,
        ds.EXIT_32_BIT,
        ds.EXIT_REFUSED,
        ds.EXIT_RESTART,
    }
    assert documented == known


def test_no_at_the_permission_prompt_is_not_an_error(folder):
    result = setup(folder, FakeRunner(error=LaunchError(1223))).install()
    assert result.outcome is Outcome.CANCELLED and "No" in result.hint


def test_other_launch_errors_are_not_mistaken_for_exit_codes(folder):
    # Windows error 2 is "file not found", exit code 2 of the script "not elevated".
    with pytest.raises(DriverSetupError, match="error 2") as caught:
        setup(folder, FakeRunner(error=LaunchError(2))).install()
    assert caught.value.hint


def test_a_setup_that_takes_too_long_is_reported(folder):
    result = setup(folder, FakeRunner(error=TimeoutError())).install()
    assert result.outcome is Outcome.FAILED and "still running" in result.title


def test_nothing_runs_where_it_cannot_work(tmp_path, monkeypatch):
    runner = FakeRunner()
    linux = DriverSetup(tmp_path, platform="linux", runner=runner)
    assert linux.problem
    with pytest.raises(DriverSetupError):
        linux.install()
    monkeypatch.setattr(ds, "find_driver_folder", lambda: None)
    missing = DriverSetup(platform="win32", runner=runner)
    assert "driver" in missing.problem and missing.log_path is None and missing.log_tail() == ""
    with pytest.raises(DriverSetupError):
        missing.status()
    assert not runner.calls


STATUS = {
    "NativeArchitecture": "AMD64",
    "OurPackages": ["oem42.inf"],
    "OtherPackages": [],
    "Devices": [
        {
            "InstanceId": r"USB\VID_04B4&PID_6022\5&1",
            "HardwareId": r"USB\VID_04B4&PID_6022",
            "Name": "Hantek",
            "Service": "WinUSB",
            "Inf": "oem42.inf",
            "Problem": 0,
            "Ready": True,
        }
    ],
}


def test_status_is_read_without_rights(folder):
    runner = FakeRunner(output="noise\r\n" + json.dumps(STATUS))
    status = setup(folder, runner).status()
    assert runner.calls[0][0] == "output" and runner.calls[0][2][-1] == "Status"
    assert status.own_packages == ("oem42.inf",) and not status.other_packages and not status.is_arm
    (device,) = status.devices
    assert device.usable and device.usb_id == "04B4:6022" and device.name == "Hantek"
    assert "suitable" in status.summary


def test_lists_of_powershell_5_are_understood():
    data = {
        "NativeArchitecture": "ARM64",
        "OurPackages": "oem1.inf",
        "OtherPackages": {"value": ["oem2.inf", "oem3.inf"], "Count": 2},
        "Devices": {"HardwareId": r"USB\VID_04B5&PID_6022", "Service": None, "Problem": None},
    }
    status = parse_status(json.dumps(data))
    assert status.is_arm and status.own_packages == ("oem1.inf",)
    assert status.other_packages == ("oem2.inf", "oem3.inf")
    assert status.devices[0].usb_id == "04B5:6022" and not status.devices[0].usable


def test_summary_names_the_next_step():
    assert "not installed" in DriverStatus().summary
    assert "Connect the scope" in DriverStatus(own_packages=("oem1.inf",)).summary
    bare = DriverDevice(r"USB\VID_04B4&PID_6022")
    assert "has no driver" in DriverStatus(devices=(bare,)).summary
    foreign = DriverDevice(r"USB\VID_04B4&PID_6022", service="CyUsb")
    assert "'CyUsb'" in DriverStatus(devices=(foreign,)).summary
    assert DriverDevice("x", service="libusbK").usable
    assert not DriverDevice("x", service="WinUSB", problem=10).usable


@pytest.mark.parametrize(
    "runner",
    [
        FakeRunner(output="Access denied"),
        FakeRunner(output='{"Devices": '),
        FakeRunner(error=OSError("blocked")),
        FakeRunner(error=subprocess.TimeoutExpired("powershell", 60)),
        FakeRunner(error=subprocess.CalledProcessError(1, "powershell")),
    ],
)
def test_unreadable_status_becomes_one_kind_of_error(folder, runner):
    with pytest.raises(DriverSetupError) as caught:
        setup(folder, runner).status()
    assert caught.value.hint


def test_log_tail_is_the_end_of_the_file(folder):
    driver = setup(folder, FakeRunner())
    assert driver.log_tail() == ""
    driver.log_path.write_text("\ufeff" + "\n".join(f"line {i}" for i in range(50)), encoding="utf-8")
    assert driver.log_tail(2) == "line 48\nline 49"


# -- WindowsRunner on a pretended Windows ----------------------------------------------


class _Function:
    """A DLL function that accepts ``argtypes`` and ``restype`` like the real one."""

    def __init__(self, function):
        self._function = function

    def __call__(self, *args):
        return self._function(*args)


class FakeWindows:
    """shell32, kernel32 and ole32 as far as WindowsRunner needs them."""

    def __init__(self, started=True, wait=0, exit_code=0):
        self.started, self.wait, self.exit_code = started, wait, exit_code
        self.info = None
        self.closed = []
        self.com = 0
        self.ShellExecuteExW = _Function(self._shell_execute)
        self.WaitForSingleObject = _Function(lambda handle, ms: self.wait)
        self.GetExitCodeProcess = _Function(self._exit_code)
        self.CloseHandle = _Function(self.closed.append)
        self.CoInitializeEx = _Function(self._initialise)
        self.CoUninitialize = _Function(self._uninitialise)

    def _shell_execute(self, pointer):
        self.info = pointer._obj
        self.info.hProcess = 1234
        return self.started

    def _exit_code(self, handle, pointer):
        assert handle == 1234
        pointer._obj.value = self.exit_code
        return 1

    def _initialise(self, reserved, flags):
        self.com += 1
        return 0

    def _uninitialise(self):
        self.com -= 1


@pytest.fixture
def windows(monkeypatch):
    import ctypes

    def install(last_error=0, **options):
        fake = FakeWindows(**options)
        monkeypatch.setattr(ctypes, "WinDLL", lambda name, **_: fake, raising=False)
        monkeypatch.setattr(ctypes, "get_last_error", lambda: last_error, raising=False)
        return fake

    return install


def test_shell_execute_gets_the_right_request(windows):
    fake = windows(exit_code=3010)
    arguments = ["-File", r"C:\Program Files\Scope Studio 6022\driver\scope-driver.ps1", "-Action", "Install"]
    assert ds.WindowsRunner().elevated("powershell.exe", arguments, 77, 5.0) == 3010
    info = fake.info
    assert info.lpVerb == "runas" and info.lpFile == "powershell.exe" and info.hwnd == 77
    assert info.lpParameters == (
        r'-File "C:\Program Files\Scope Studio 6022\driver\scope-driver.ps1" -Action Install'
    )
    assert info.fMask & 0x40, "the process handle is needed for the exit code"
    assert info.nShow == 0 and fake.closed == [1234] and fake.com == 0


def test_a_refused_prompt_and_a_hanging_process_are_told_apart(windows):
    fake = windows(last_error=1223, started=False)
    with pytest.raises(LaunchError) as caught:
        ds.WindowsRunner().elevated("powershell.exe", [], 0, 5.0)
    assert caught.value.code == 1223 and fake.com == 0
    fake = windows(wait=0x102)
    with pytest.raises(TimeoutError):
        ds.WindowsRunner().elevated("powershell.exe", [], 0, 0.01)
    assert fake.closed == [1234]
