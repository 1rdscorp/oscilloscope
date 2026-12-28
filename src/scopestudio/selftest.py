# SPDX-License-Identifier: GPL-3.0-or-later
"""Self-test of an installation: is everything there, and does it work together?

CI runs it on the installed program, and users run it when something is odd.  It needs no scope, touches no
file of the user and never opens a scope that is connected.  The report is JSON; a picture of the main window
is saved beside it.

No check can hang the test: those without a window run on threads that are abandoned after a time limit, and a
watchdog ends the process with a complete report if a window blocks.
"""

from __future__ import annotations

import contextlib
import datetime
import faulthandler
import importlib
import importlib.metadata
import json
import logging
import math
import os
import pkgutil
import platform
import socket
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np

import scopestudio
from scopestudio import APP_NAME, __version__
from scopestudio.core import types as T
from scopestudio.instrument import Instrument
from scopestudio.io import paths

log = logging.getLogger(__name__)

#: Seconds for everything.  Beyond that the watchdog writes the report and ends the process.
TIME_LIMIT = 55.0
#: Seconds for one check without a window.
CHECK_LIMIT = 15.0
#: The slowest checks are the decoders, which wait for signals in real time.
WORKERS = 6

LIBRARIES = ("numpy", "scipy", "PySide6-Essentials", "pyqtgraph", "libusb1", "reportlab", "sounddevice")
#: libusb version from which WinUSB can stream without gaps.
RAW_IO_VERSION = (1, 0, 30)


class CheckFailed(Exception):
    """A result is not what it should be."""


@dataclass
class Outcome:
    name: str
    ok: bool
    seconds: float
    detail: str = ""  # what was found
    error: str = ""  # why it failed, with a traceback for unexpected errors


Check = tuple[str, Callable[[], str]]


def expect(condition: bool, text: str) -> None:
    if not condition:
        raise CheckFailed(text)


def close_to(value: float, wanted: float, tolerance: float, what: str) -> None:
    """``tolerance`` is relative."""
    if not abs(value - wanted) <= tolerance * abs(wanted):
        raise CheckFailed(f"{what} is {value:.6g}, expected {wanted:.6g}")


# --------------------------------------------------------------------------------------
# Installation
# --------------------------------------------------------------------------------------


def check_imports() -> str:
    """Every module of the program and what it needs.  Packaged programs lack modules nobody listed."""
    names = [m.name for m in pkgutil.walk_packages(scopestudio.__path__, "scopestudio.")]
    names = [n for n in names if not n.endswith("__main__") and ".ui" not in n]
    names += ["scipy.signal", "scipy.fft", "scipy.ndimage", "usb1", "reportlab.pdfgen.canvas"]
    for name in names:
        importlib.import_module(name)
    try:
        importlib.import_module("sounddevice")
    except Exception as error:
        # PortAudio refuses to start on a computer without sound, which is no fault of the installation.
        if sys.platform == "win32" and isinstance(error, ImportError | OSError):
            raise
        return f"{len(names)} modules; no sound output for Bode plots: {error}"
    return f"{len(names)} modules"


def check_usb_library() -> str:
    from scopestudio.device.transport import default_backend

    version = default_backend().version
    expect(bool(version), "libusb-1.0 cannot be loaded, so no scope can be used")
    import usb1

    raw_io = hasattr(usb1.libusb1.libusb, "libusb_endpoint_set_raw_io")
    new_enough = tuple(int(part) for part in version.split(".")) >= RAW_IO_VERSION
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        expect(raw_io and new_enough, f"libusb {version} has no RAW_IO, streaming would have gaps")
    return f"libusb {version}, RAW_IO {'available' if raw_io else 'not available (only matters on Windows)'}"


def check_firmware() -> str:
    from scopestudio.device.protocol import MODELS, load_firmware

    sizes = {model.firmware: sum(len(data) for _, data in load_firmware(model)) for model in MODELS}
    return ", ".join(f"{name} {size} bytes" for name, size in sizes.items())


# --------------------------------------------------------------------------------------
# Instrument
# --------------------------------------------------------------------------------------


@contextlib.contextmanager
def demo_scope(signal: str = "sine", **parameters: Any) -> Iterator[Instrument]:
    from scopestudio.device.demo import DemoDevice

    instrument = Instrument()
    try:
        device = DemoDevice()
        device.set_signal("CH1", signal, **parameters)
        instrument.connect(device)
        yield instrument
    finally:
        instrument.close()


def wait_for(condition: Callable[[], Any], what: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        expect(time.monotonic() < deadline, f"{what} did not happen within {timeout:g} s")
        time.sleep(0.01)


def check_capture() -> str:
    with demo_scope("sine", frequency=1000.0, amplitude=2.0) as scope:
        scope.update_many({"ch1.volts_per_div": 0.5, "timebase.seconds_per_div": 5e-4})
        result = scope.capture(10)
        expect(result.frame.triggered, "the record has no trigger")
        frequency, amplitude = scope.measure("freq"), scope.measure("vpp")
        close_to(frequency, 1000, 1e-3, "the frequency")
        close_to(amplitude, 2, 0.05, "the amplitude")
        y = result.frame["CH1"]
        before, after = y.slice(-1e-4, -2e-5).y.mean(), y.slice(2e-5, 1e-4).y.mean()
        expect(before < 0 < after, "the trigger is not on the rising edge")
    return f"{frequency:.3f} Hz, {amplitude:.3f} V peak-peak"


def check_emulated_scope() -> str:
    """The real USB driver on a simulated scope that still needs its firmware."""
    from scopestudio.device.discovery import open_device
    from scopestudio.device.emulator import EmulatedBus
    from scopestudio.device.protocol import FirmwareState

    bus = EmulatedBus()
    chip = bus.add_device(state=FirmwareState.NONE)  # without a signal it sees its calibration output
    instrument = Instrument()
    try:
        info = instrument.connect(open_device(backend=bus))
        instrument.update_many({"ch1.volts_per_div": 0.5, "trigger.level": 1.0})
        instrument.capture(10)
        frequency = instrument.measure("freq")
        close_to(frequency, 1000, 1e-3, "the frequency of the calibration output")
    finally:
        instrument.close()
        del chip
    return f"{info.model}, firmware {info.firmware or 'loaded'}, {frequency:.2f} Hz"


def _scenario_result(scope: Instrument, name: str, ready: Callable[[Any], bool]) -> Any:
    scope.load_scenario(name)
    found: list[Any] = []

    def look() -> bool:
        result = scope.last
        if result is not None and ready(result):
            found.append(result)
        return bool(found)

    wait_for(look, f"the scenario {name!r}")
    return found[0]


def check_triggers() -> str:
    names = ("Rare glitch", "Runt pulses", "Missing pulse", "Slow edge", "PAL video")
    with demo_scope() as scope:
        for name in names:
            _scenario_result(scope, name, lambda result: result.frame.triggered)
    return ", ".join(names)


def _decoder_check(name: str) -> Check:
    def check() -> str:
        with demo_scope() as scope:
            result = _scenario_result(scope, name, lambda r: any(r.annotations))
            found = [a for row in result.annotations for a in row]
            expect(not result.errors, f"analysis failed: {result.errors}")
            mistakes = [a.text for a in found if a.error]
            expect("error" in name or not mistakes, f"decoded with errors: {mistakes[:3]}")
        return f"{len(found)} items"

    return f"Decoder: {name}", check


def decoder_checks() -> list[Check]:
    from scopestudio.device.demo import SCENARIOS

    return [_decoder_check(name) for name, s in SCENARIOS.items() if s.group == "Serial buses"]


def check_spectrum() -> str:
    from scopestudio.dsp.spectrum import trace_quality

    with demo_scope() as scope:
        result = _scenario_result(scope, "Distorted sine", lambda r: "CH1" in r.spectra)
        thd = trace_quality(result.frame["CH1"]).thd_percent
        close_to(thd, 1.14, 0.1, "the distortion")
        close_to(result.quality["CH1"].fundamental_hz, 1000, 1e-3, "the fundamental")
    return f"THD {thd:.3f} %"


def check_math() -> str:
    from scopestudio.dsp.math_channels import evaluate

    t = np.arange(20_000) * 1e-6
    traces = {
        "CH1": T.Trace("CH1", np.sin(2 * np.pi * 1000 * t), 1e-6),
        "CH2": T.Trace("CH2", np.full(len(t), 2.0), 1e-6),
    }
    product = evaluate("CH1 * CH2 + 1", traces)
    close_to(float(product.y.max()), 3.0, 1e-3, "the maximum of CH1 * CH2 + 1")
    slope = evaluate("diff(CH1)", traces)
    close_to(float(np.max(slope.y[10:-10])), 2 * math.pi * 1000, 0.01, "the largest slope")
    return "product and derivative"


# --------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------


def _test_frame() -> T.Frame:
    t = np.arange(4000) * 1e-6 - 1e-3
    traces = {
        "CH1": T.Trace("CH1", np.sin(2 * np.pi * 1000 * t).astype(np.float32), 1e-6, -1e-3, lsb=0.01),
        "CH2": T.Trace(
            "CH2", np.where(np.sin(2 * np.pi * 500 * t) > 0, 3.3, 0).astype(np.float32), 1e-6, -1e-3
        ),
    }
    return T.Frame(1, traces, 1e6, triggered=True, settings=T.ScopeSettings())


#: Formats that only go out: logic levels and worksheets.
_WRITE_ONLY = ("vcd", "xlsx")


def check_formats() -> str:
    from scopestudio.io.exporters import EXPORTERS, export
    from scopestudio.io.importers import import_file

    frame = _test_frame()
    with tempfile.TemporaryDirectory() as folder:
        for key, exporter in EXPORTERS.items():
            path = export(Path(folder) / f"test{exporter.suffix}", frame, key).path
            expect(path.stat().st_size > 100, f"the {key} file is empty")
            if key in _WRITE_ONLY:
                continue
            back = import_file(path).frame.traces["CH1"]
            close_to(len(back.y), 4000, 0, f"the number of samples from the {key} file")
            close_to(back.dt, 1e-6, 1e-3, f"the sample interval from the {key} file")
            # WAV files are normalised to 16 bits, therefore the shape is compared.
            likeness = float(np.corrcoef(back.y, frame["CH1"].y)[0, 1])
            expect(likeness > 0.9999, f"the samples from the {key} file differ")
    return ", ".join(EXPORTERS)


def check_report() -> str:
    from scopestudio.io.report import ReportData, create_report

    with tempfile.TemporaryDirectory() as folder:
        path = create_report(Path(folder) / "report.pdf", ReportData(_test_frame(), title="Self-test µ Ω °"))
        data = path.read_bytes()
    expect(data.startswith(b"%PDF") and b"%%EOF" in data[-64:], "the file is no PDF")
    return f"{len(data)} bytes"


def check_session() -> str:
    from scopestudio.io.session import Session, load_session, save_session

    settings = T.ScopeSettings()
    settings.ch1.probe, settings.ch1.label = 10.0, "Clock µ"
    settings.decoders.append(T.DecoderSettings(protocol="uart", options={"baud": 9600}))
    frame = _test_frame()
    with tempfile.TemporaryDirectory() as folder:
        saved = Session(settings, frame, [frame], {"REF1": frame["CH1"]}, notes="note")
        path = save_session(Path(folder) / "test", saved)
        loaded = load_session(path)
    expect(not loaded.warnings, "; ".join(loaded.warnings))
    expect(loaded.settings == settings, "the settings changed")
    expect(np.array_equal(loaded.frame["CH1"].y, frame["CH1"].y), "the samples changed")
    expect(len(loaded.history) == 1 and "REF1" in loaded.references, "history or references are missing")
    return "settings, waveforms, history and references"


def check_recording() -> str:
    from scopestudio.automation.script import record_stream
    from scopestudio.io.recorder import RecordingReader

    with demo_scope("sine", frequency=1000.0) as scope, tempfile.TemporaryDirectory() as folder:
        scope.update("timebase.sample_rate", 1e6)
        path = Path(folder) / "test.s6rec"
        status = record_stream(scope, path, 0.3)
        expect(status.state == "finished", status.reason)
        with RecordingReader(path) as reader:
            close_to(reader.samples, 300_000, 0.01, "the number of recorded samples")
            expect(reader.gap_count == 0, "the recording has gaps")
    return f"{status.samples} samples"


def check_presets() -> str:
    from scopestudio.acquisition.planner import DEFAULT_CAPABILITIES, plan
    from scopestudio.io.presets import BUILTIN

    for preset in BUILTIN:
        plan(preset.apply(T.ScopeSettings()), DEFAULT_CAPABILITIES)
    return f"{len(BUILTIN)} presets"


# --------------------------------------------------------------------------------------
# Automation
# --------------------------------------------------------------------------------------


def check_scpi() -> str:
    from scopestudio.automation.scpi import ScpiServer

    with demo_scope("sine", frequency=2000.0, amplitude=2.0) as scope:
        server = ScpiServer(scope, port=0)
        address = server.start()
        try:
            with socket.create_connection(address, timeout=10) as connection:
                stream = connection.makefile("rwb")

                def ask(text: str) -> str:
                    stream.write(text.encode() + b"\n")
                    stream.flush()
                    return stream.readline().decode().strip()

                expect(ask("*IDN?").startswith(APP_NAME), "wrong identity")
                expect(ask(":CHAN1:SCAL 0.5;:TIM:SCAL 200us;:SING;*OPC?") == "1", "no acquisition")
                close_to(float(ask(":MEAS:FREQ? CH1")), 2000, 1e-3, "the frequency")
                stream.write(b":WAV:FORM WORD;POIN 500;DATA?\n")
                stream.flush()
                expect(stream.read(2) == b"#9", "no block of samples")
                size = int(stream.read(9))
                expect(len(stream.read(size + 1)) == size + 1, "the block is incomplete")
                expect(ask(":SYST:ERR?").startswith("0,"), "the error queue is not empty")
        finally:
            server.stop()
    return f"port {address[1]}, {size} bytes of samples"


def check_script() -> str:
    from scopestudio.automation.script import ScriptRunner

    source = "scope.capture()\nprint(f\"{scope.measure('freq'):.0f}\")\n"
    lines: list[str] = []
    with demo_scope("sine", frequency=1000.0) as scope:
        outcome = ScriptRunner(scope, lines.append).run(source)
    expect(outcome.ok, outcome.message)
    expect("".join(lines).strip() == "1000", f"the script printed {''.join(lines)!r}")
    return "a script measured 1000 Hz"


# --------------------------------------------------------------------------------------
# Window
# --------------------------------------------------------------------------------------


class WindowTest:
    """The checks that need the graphical program.  They run one after the other on the main thread."""

    def __init__(self, picture: Path | None) -> None:
        self._picture = picture
        self._app: Any = None
        self._instrument: Instrument | None = None
        self._state: Any = None
        self._window: Any = None
        self._errors: list[str] = []
        self._hooks = sys.excepthook, threading.excepthook
        self._qt_handler: Any = None

    def checks(self) -> Iterator[Check]:
        """The later checks depend on the window, so they are only listed if there is one."""
        sys.excepthook = self._error
        threading.excepthook = lambda a: self._error(a.exc_type, a.exc_value, a.exc_traceback)
        yield "Window: application", self._guarded(self._create_application)
        if self._app is None:
            return
        yield "Window: versions", self._check_versions
        yield "Window: main window", self._guarded(self._create_window)
        if self._window is None:
            return
        yield "Window: display", self._guarded(self._check_display)
        yield "Window: themes", self._guarded(self._check_themes)
        for key in self._window.docks:
            yield f"Window: panel {key}", self._guarded(lambda key=key: self._check_dock(key))
        from scopestudio.ui.main_window import DIALOGS

        for name in DIALOGS:
            yield f"Window: dialog {name}", self._guarded(lambda name=name: self._check_dialog(name))
        yield "Window: picture", self._guarded(self._take_picture)

    def _error(self, kind: type[BaseException], error: BaseException | None, trace: Any) -> None:
        self._errors.append("".join(traceback.format_exception(kind, error, trace)))

    def _qt_message(self, kind: Any, _context: Any, message: str) -> None:
        if kind.name in ("QtCriticalMsg", "QtFatalMsg"):
            self._errors.append(message)
        log.debug("Qt: %s", message)

    def _guarded(self, check: Callable[[], str]) -> Callable[[], str]:
        """Qt does not pass on exceptions from event handlers; they count as failures here."""

        def run() -> str:
            self._errors.clear()
            detail = check()
            if self._errors:
                raise CheckFailed("error in an event handler\n" + self._errors[0])
            return detail

        return run

    def pump(self, seconds: float = 0.05, until: Callable[[], bool] = lambda: False) -> bool:
        """Let the program handle its events for a while."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self._app.processEvents()
            if until():
                return True
            time.sleep(0.002)
        return until()

    def _create_application(self) -> str:
        if sys.platform.startswith("linux") and not os.environ.get(
            "DISPLAY", os.environ.get("WAYLAND_DISPLAY")
        ):
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import qInstallMessageHandler, qVersion

        from scopestudio.ui.app import create_application

        self._qt_handler = qInstallMessageHandler(self._qt_message)
        self._app = create_application(["self-test"])
        return f"Qt {qVersion()}, platform {self._app.platformName()}"

    def _check_versions(self) -> str:
        """Help > About and bug reports name every library, which a package can lose."""
        from scopestudio.ui.dialogs.about import UNKNOWN, component_versions

        versions = component_versions()
        nameless = [name for name, version in versions.items() if version in (UNKNOWN, "missing")]
        # PortAudio does not start on a computer without sound.
        expect(not nameless or nameless == ["sounddevice"], f"no version of {', '.join(nameless)}")
        return f"{len(versions)} libraries"

    def _create_window(self) -> str:
        from PySide6.QtCore import QSettings

        from scopestudio.device.demo import DemoDevice
        from scopestudio.ui.main_window import MainWindow
        from scopestudio.ui.state import AppState

        self._instrument = Instrument()
        self._instrument.connect(DemoDevice())
        preferences = QSettings(str(paths.config_dir() / "self-test.ini"), QSettings.Format.IniFormat)
        self._state = AppState(self._instrument, preferences)
        window = MainWindow(self._state, safe_mode=True)
        window.resize(1280, 720)
        window.show()
        self._window = window
        self._instrument.load_scenario("I2C sensor")
        shown = self.pump(10, lambda: self._state.latest is not None)
        expect(shown, "no waveform reached the window")
        self.pump(0.2)
        return f"{window.width()} x {window.height()} pixels"

    def _check_display(self) -> str:
        from scopestudio.ui.docks.registry import Placeholder

        area = self._window.scope_area
        if isinstance(area, Placeholder):
            raise CheckFailed(f"the waveform display was not built\n{area.details}")
        image = area.render_image(800, 500)
        expect(not image.isNull(), "the waveform cannot be drawn")
        return type(area).__name__

    def _check_dock(self, key: str) -> str:
        widget = self._window.show_dock(key)
        dock = self._window.docks[key]
        try:
            if dock.panel is None:
                raise CheckFailed(f"the panel was not built\n{getattr(widget, 'details', '')}")
            self.pump(0.15)
            expect(not widget.grab().isNull(), "the panel cannot be drawn")
        finally:
            dock.close()
            self.pump(0.01)
        return type(widget).__name__

    def _check_dialog(self, name: str) -> str:
        known = set(self._app.topLevelWidgets())
        dialog = self._window.open_dialog(name)
        self.pump(0.15)
        if dialog is None:
            reasons = [w.detailedText() for w in self._app.topLevelWidgets() if w not in known and hasattr(w, "detailedText")]  # fmt: skip
            raise CheckFailed("the dialog was not built\n" + "\n".join(reasons))
        title = dialog.windowTitle()
        expect(dialog.isVisible(), "the dialog is not visible")
        dialog.close()
        self.pump(0.01)
        return title

    def _check_themes(self) -> str:
        from scopestudio.ui import theme

        before = self._instrument.get("display.theme")
        for name in (*theme.THEMES, before):
            self._state.set("display.theme", name)
            self.pump(0.1)
        return ", ".join(theme.THEMES)

    def _take_picture(self) -> str:
        self._window.show_dock("decoder")
        self._window.show_dock("measurements")
        self.pump(0.5)
        image = self._window.grab().toImage()
        colors = {
            image.pixel(x, y) for x in range(0, image.width(), 16) for y in range(0, image.height(), 16)
        }
        expect(len(colors) > 8, "the window is empty")
        if self._picture is None:
            return "looked at, not saved"
        expect(image.save(str(self._picture)), f"{self._picture} cannot be written")
        return str(self._picture)

    def close(self) -> None:
        sys.excepthook, threading.excepthook = self._hooks
        with contextlib.suppress(RuntimeError):
            if self._window is not None:
                self._window.close()
                self.pump(0.05)
                self._window.deleteLater()
            if self._state is not None:
                self._state.close()
        if self._instrument is not None:
            self._instrument.close()
        if self._app is not None:
            from PySide6.QtCore import qInstallMessageHandler

            self.pump(0.02)
            qInstallMessageHandler(self._qt_handler)


# --------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------


def headless_checks() -> list[Check]:
    return [
        ("Modules", check_imports),
        ("USB library", check_usb_library),
        ("Firmware files", check_firmware),
        ("USB driver on a simulated scope", check_emulated_scope),
        ("Capture and measurement", check_capture),
        ("Triggers", check_triggers),
        *decoder_checks(),
        ("Spectrum", check_spectrum),
        ("Math", check_math),
        ("Export and import", check_formats),
        ("PDF report", check_report),
        ("Session file", check_session),
        ("Recording", check_recording),
        ("Presets", check_presets),
        ("SCPI server", check_scpi),
        ("Script", check_script),
    ]


def execute(name: str, check: Callable[[], str]) -> Outcome:
    started = time.perf_counter()
    detail = error = ""
    try:
        detail = check()
    except (CheckFailed, paths.FileError, TimeoutError) as problem:
        error = str(problem)
    except BaseException as problem:
        error = f"{type(problem).__name__}: {problem}\n{traceback.format_exc()}"
    return Outcome(name, not error, round(time.perf_counter() - started, 3), detail, error)


class SelfTest:
    """Runs the checks and keeps the report up to date, so that it is complete at any time."""

    def __init__(self, path: Path | None, *, window: bool = True) -> None:
        self.path = path
        self.window = window
        self._stacks: TextIO | None = None
        self.outcomes: list[Outcome] = []
        self._lock = threading.Lock()
        self._current: dict[str, float] = {}  # running checks and when they began
        self._begin = time.monotonic()
        self._finished = threading.Event()

    # -- report ------------------------------------------------------------------------

    @property
    def passed(self) -> bool:
        return bool(self.outcomes) and all(outcome.ok for outcome in self.outcomes)

    def report(self) -> dict[str, Any]:
        return {
            "program": APP_NAME,
            "version": __version__,
            "passed": self.passed,
            "failures": [outcome.name for outcome in self.outcomes if not outcome.ok],
            "seconds": round(time.monotonic() - self._begin, 2),
            "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "system": platform.platform(),
            "processor": platform.machine(),
            "python": platform.python_version(),
            "packaged": bool(getattr(sys, "frozen", False)),
            "libraries": {name: _library_version(name) for name in LIBRARIES},
            "checks": [asdict(outcome) for outcome in self.outcomes],
        }

    def write(self) -> None:
        if self.path is not None:
            self.path.write_text(json.dumps(self.report(), indent=2, ensure_ascii=False), encoding="utf-8")

    def _add(self, outcome: Outcome) -> None:
        with self._lock:
            self._current.pop(outcome.name, None)
            self.outcomes.append(outcome)
        summary = (outcome.detail or outcome.error or "done").splitlines()[0]
        _tell(f"{'ok  ' if outcome.ok else 'FAIL'}  {outcome.seconds:6.2f} s  {outcome.name}: {summary}")

    # -- execution ---------------------------------------------------------------------

    def run(self) -> int:
        self._arm_last_resort()
        threading.Thread(target=self._watch, name="self-test watchdog", daemon=True).start()
        try:
            self._run_headless(headless_checks())
            if self.window:
                self._run_window()
        finally:
            self._finished.set()
            self._disarm_last_resort()
        failures = [outcome for outcome in self.outcomes if not outcome.ok]
        for outcome in failures:
            _tell(f"\n{outcome.name}\n{outcome.error}")
        seconds = time.monotonic() - self._begin
        _tell(
            f"\n{len(self.outcomes) - len(failures)} of {len(self.outcomes)} checks passed in {seconds:.1f} s"
        )
        try:
            self.write()
        except OSError as error:
            _tell(f"The report cannot be written: {error}")
            return 1
        return 0 if self.passed else 1

    def _run_headless(self, checks: list[Check]) -> None:
        """Several at a time; a check that exceeds its limit is reported and left behind."""
        waiting = iter(checks)
        running: dict[str, tuple[threading.Thread, list[Outcome]]] = {}
        exhausted = False
        while running or not exhausted:
            while len(running) < WORKERS and not exhausted:
                try:
                    name, check = next(waiting)
                except StopIteration:
                    exhausted = True
                    break
                results: list[Outcome] = []
                with self._lock:
                    self._current[name] = time.monotonic()
                thread = threading.Thread(
                    target=lambda n=name, c=check, r=results: r.append(execute(n, c)), name=name, daemon=True
                )
                running[name] = (thread, results)
                thread.start()
            for name, (thread, results) in list(running.items()):
                if results:
                    self._add(results[0])
                    del running[name]
                elif time.monotonic() - self._current[name] > CHECK_LIMIT:
                    self._add(Outcome(name, False, CHECK_LIMIT, error=f"no end within {CHECK_LIMIT:g} s\n{_stack(thread)}"))  # fmt: skip
                    del running[name]
            time.sleep(0.005)

    def _run_window(self) -> None:
        test = WindowTest(self.path.with_suffix(".png") if self.path is not None else None)
        try:
            for name, check in test.checks():
                with self._lock:
                    self._current[name] = time.monotonic()
                self._add(execute(name, check))
        finally:
            test.close()

    def _arm_last_resort(self) -> None:
        """End the process even if a hanging thread holds the interpreter, so that :meth:`_watch` cannot run."""
        folder = self.path.parent if self.path is not None else Path(tempfile.gettempdir())
        # Stays open: the traceback is written by a thread that knows nothing of Python objects.
        with contextlib.suppress(OSError):
            self._stacks = open(folder / "self-test-hang.txt", "w", encoding="utf-8")
            faulthandler.dump_traceback_later(TIME_LIMIT + 10, exit=True, file=self._stacks)

    def _disarm_last_resort(self) -> None:
        faulthandler.cancel_dump_traceback_later()
        if self._stacks is not None:
            self._stacks.close()
            with contextlib.suppress(OSError):
                os.unlink(self._stacks.name)

    def _watch(self) -> None:
        """Ends the test if the main thread hangs, for example in a message box nobody answers."""
        if self._finished.wait(TIME_LIMIT):
            return
        with self._lock:
            hanging = ", ".join(self._current) or "the end of the test"
        with tempfile.TemporaryFile("w+", encoding="utf-8") as file:
            faulthandler.dump_traceback(file, all_threads=True)
            file.seek(0)
            stacks = file.read()
        self._add(Outcome(hanging, False, TIME_LIMIT, error=f"no end within {TIME_LIMIT:g} s\n{stacks}"))
        with contextlib.suppress(OSError):
            self.write()
        os._exit(1)


def _stack(thread: threading.Thread) -> str:
    frame = sys._current_frames().get(thread.ident or 0)
    return "".join(traceback.format_stack(frame)) if frame is not None else ""


def _library_version(name: str) -> str:
    with contextlib.suppress(importlib.metadata.PackageNotFoundError):
        return importlib.metadata.version(name)
    module = sys.modules.get({"libusb1": "usb1", "PySide6-Essentials": "PySide6"}.get(name, name))
    return str(getattr(module, "__version__", "present" if module else "missing"))


def _tell(text: str) -> None:
    if sys.stdout is not None:  # the packaged program has no console
        with contextlib.suppress(OSError, UnicodeError):
            print(text, flush=True)


@contextlib.contextmanager
def _private_files() -> Iterator[None]:
    """Settings, calibration and presets of the user stay out of the test, and the other way round."""
    previous = os.environ.get(paths.ENV_HOME)
    with tempfile.TemporaryDirectory(prefix="scopestudio-test-", ignore_cleanup_errors=True) as folder:
        os.environ[paths.ENV_HOME] = folder
        try:
            yield
        finally:
            if previous is None:
                del os.environ[paths.ENV_HOME]
            else:
                os.environ[paths.ENV_HOME] = previous


def run(path: str | os.PathLike[str] | None = None, *, window: bool = True) -> int:
    """Check everything, write the report to ``path`` and return 0 if all is well, else 1."""
    target = Path(path).absolute() if path else None
    if target is not None:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            _tell(f"The folder of the report cannot be created: {error}")
            return 1
    with _private_files():
        return SelfTest(target, window=window).run()
