# SPDX-License-Identifier: GPL-3.0-or-later
"""Python scripts that control the instrument.

:class:`ScopeApi` is the object ``scope`` that scripts see: a small, forgiving layer over
:class:`~scopestudio.instrument.Instrument` whose errors are texts for people.  :class:`ScriptRunner`
executes a script on its own thread, sends what it prints to a console and can stop it at any time.

A script is an ordinary Python program with all rights of the user: it can read, change and delete files.
Therefore nothing in this program starts a script by itself.  Session files and presets cannot contain
one, only the person at the keyboard runs them.

Programs that run without the window use the same object::

    from scopestudio.automation.script import open_scope

    with open_scope(demo=True) as scope:
        scope.capture()
        print(scope.measure("freq"))
"""

from __future__ import annotations

import builtins
import contextlib
import ctypes
import dataclasses
import functools
import inspect
import linecache
import logging
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from scopestudio.automation.scpi import (
    ANALYSIS_TIMEOUT,
    Completion,
    coerce_setting,
    decoder_options,
    screen_part,
    screen_range,
    spectrum_of,
)
from scopestudio.core import types as T
from scopestudio.decoders import check_decoder, run_decoder
from scopestudio.decoders.base import Annotation
from scopestudio.device.base import DeviceError, DeviceInfo, DeviceNotFound
from scopestudio.dsp.measurements import REGISTRY as MEASUREMENTS
from scopestudio.dsp.spectrum import SpectralQuality, Spectrum, compute_spectrum, trace_quality
from scopestudio.instrument import AnalysisResult, Instrument
from scopestudio.io import paths
from scopestudio.io.exporters import EXPORTERS, ExportOptions, export, measurement_rows
from scopestudio.io.importers import ImportOptions, import_file
from scopestudio.io.paths import FileError
from scopestudio.io.presets import PresetStore
from scopestudio.io.recorder import RecorderStatus, StreamRecorder
from scopestudio.io.session import Session, save_session

log = logging.getLogger(__name__)


class ScopeError(Exception):
    """Something the script asked for is not possible; the text says why."""


class ScriptStopped(BaseException):
    """Raised inside a script when the user presses Stop.  Not an Exception, so that it is not caught."""


def _friendly(function: Callable) -> Callable:
    """Turn the exceptions of the instrument into ScopeError, and notice the Stop button."""

    @functools.wraps(function)
    def wrapper(self: ScopeApi, *args: Any, **kwargs: Any) -> Any:
        self._checkpoint()
        try:
            return function(self, *args, **kwargs)
        except (DeviceError, FileError) as error:
            raise ScopeError(f"{error} {error.hint}".strip()) from error
        except KeyError as error:
            raise ScopeError(str(error.args[0]) if error.args else "Unknown name.") from error
        except (ValueError, TimeoutError) as error:
            raise ScopeError(str(error)) from error

    return wrapper


# --------------------------------------------------------------------------------------
# Connecting and recording, also used by the command line
# --------------------------------------------------------------------------------------


def connect(instrument: Instrument, serial: str = "", *, demo: bool = False) -> DeviceInfo:
    """Connect the first usable scope, the one with ``serial``, or the demo device.  Raises DeviceError."""
    from scopestudio.device.discovery import diagnose, find_devices, open_device

    if demo:
        found = find_devices(include_demo=True)[-1]
    else:
        devices = find_devices()
        wanted = [d for d in devices if not serial or d.serial.lower() == serial.lower()]
        if serial and not wanted and any(not d.serial for d in devices):
            # The serial number is only known after the firmware upload.
            wanted = [d for d in devices if not d.serial]
        found = next((d for d in wanted if d.state.usable), None)
        if found is None:
            diagnosis = diagnose()
            if wanted or not devices:
                raise DeviceNotFound(diagnosis.title, diagnosis.hint)
            raise DeviceNotFound(f"There is no oscilloscope with the serial number {serial}.")
    info = instrument.connect(open_device(found))
    if serial and info.serial.lower() != serial.lower():
        instrument.disconnect()
        raise DeviceNotFound(f"There is no oscilloscope with the serial number {serial}.")
    return info


def record_stream(
    instrument: Instrument,
    path: Path,
    seconds: float,
    *,
    note: str = "",
    progress: Callable[[RecorderStatus], None] | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> RecorderStatus:
    """Write every sample of the next ``seconds`` to ``path`` and return the final status."""
    if instrument.device is None:
        raise DeviceNotFound("No oscilloscope is connected.", "Connect one or choose the demo device.")
    finished = threading.Event()
    recorder = StreamRecorder(
        path,
        calibration=instrument.device.calibration,
        settings=instrument.settings,
        device=instrument.device_info,
        note=note,
        max_seconds=seconds,
        on_finished=lambda status: finished.set(),
    )
    remove = instrument.engine.add_stream_tap(recorder.tap)
    try:
        instrument.run()
        stalled_after = time.monotonic() + seconds + 30
        while not finished.wait(0.1) and not cancelled():
            if progress is not None:
                progress(recorder.status)
            if instrument.device is None or time.monotonic() > stalled_after:
                break  # unplugged, or the scope delivers much less than it should
    finally:
        remove()
        status = recorder.close()
    return status


# --------------------------------------------------------------------------------------
# The object ``scope``
# --------------------------------------------------------------------------------------


class ScopeApi:
    """What a script can do with the oscilloscope."""

    def __init__(
        self,
        instrument: Instrument,
        *,
        write: Callable[[str], None] | None = None,
        cancelled: Callable[[], bool] = lambda: False,
        folder: Path | None = None,
        screenshot: Callable[[], bytes] | None = None,
    ) -> None:
        self.instrument = instrument
        self._completion = Completion(instrument)
        self._write = write or (lambda text: print(text, end=""))
        self._cancelled = cancelled
        self._folder = folder
        self._screenshot = screenshot
        self._loaded: T.Frame | None = None  # the last frame that came from a file

    def _checkpoint(self) -> None:
        if self._cancelled():
            raise ScriptStopped

    def _close(self) -> None:
        self._completion.close()

    # -- run control -------------------------------------------------------------------

    @_friendly
    def run(self) -> None:
        """Acquire continuously."""
        self.instrument.run()

    @_friendly
    def stop(self) -> None:
        """Stop. The last record stays and can be measured, saved and decoded."""
        self._completion.stop()

    @_friendly
    def single(self) -> None:
        """Arm for one acquisition and return at once. Usually `capture()` is what you want."""
        self._completion.single()

    @_friendly
    def force(self) -> None:
        """Take a record now, without a trigger."""
        self.instrument.force_trigger()

    @_friendly
    def capture(self, timeout: float = 5.0) -> T.Frame:
        """Wait for a trigger and return the new record. ScopeError if none comes within `timeout` seconds.

        In the trigger mode *auto* you get a record without a trigger after a moment; then `frame.triggered` is
        False.
        """
        try:
            return self._completion.capture(timeout, self._cancelled).frame
        except TimeoutError:
            self._checkpoint()
            raise

    @_friendly
    def wait(self, timeout: float = 5.0) -> T.Frame:
        """Wait for the next record while the scope runs and return it."""
        before, deadline = self.instrument.last, time.monotonic() + timeout
        while self.instrument.last is before or self.instrument.last is None:
            if time.monotonic() > deadline:
                raise TimeoutError(f"There was no new record within {timeout:g} s.")
            self.sleep(0.005)
        return self.instrument.last.frame

    @_friendly
    def autoset(self) -> bool:
        """Find a set-up for the connected signals. False if there is no signal."""
        return self.instrument.autoset()

    @property
    def running(self) -> bool:
        """Is the scope acquiring?"""
        self._checkpoint()
        return self.instrument.running

    @property
    def state(self) -> str:
        """stopped, armed (waiting for a trigger), triggered, auto, roll, disconnected or error."""
        return self.instrument.state.value

    # -- settings ----------------------------------------------------------------------

    @_friendly
    def set(self, path: str | Mapping[str, Any], value: Any = None) -> None:
        """Change a setting: `set("ch1.volts_per_div", 0.5)`. Text with units works too: `"500m"`, `"200 us"`.

        A dictionary changes several settings in one step: `set({"ch1.probe": 10, "trigger.level": 1.5})`.
        """
        changes = dict(path) if isinstance(path, Mapping) else {path: value}
        self.instrument.update_many(
            {name: coerce_setting(self.instrument, name, new) for name, new in changes.items()}
        )

    @_friendly
    def get(self, path: str) -> Any:
        """Value of a setting, e.g. `get("timebase.seconds_per_div")`."""
        return self.instrument.get(path)

    @_friendly
    def preset(self, name: str) -> None:
        """Apply a preset by its name."""
        try:
            preset = PresetStore().get(name)
        except KeyError:
            raise ValueError(f"There is no preset {name!r}.") from None
        self.instrument.apply_settings(preset.apply(self.instrument.settings))

    @_friendly
    def reset(self) -> None:
        """Factory settings for everything but the display and the device."""
        old = self.instrument.settings
        self.instrument.apply_settings(
            dataclasses.replace(T.ScopeSettings(), display=old.display, device=old.device)
        )

    # -- data --------------------------------------------------------------------------

    def _result(self) -> AnalysisResult:
        """The newest result, computed with the present settings."""
        self._completion.settle(self._cancelled)
        self._checkpoint()
        if self.instrument.last is None:
            raise ValueError("There is no record yet. Use capture() first.")
        return self.instrument.last

    def _trace(self, source: str) -> T.Trace:
        """The whole record of a source."""
        trace = self._result().frame.traces.get(source.upper())
        if trace is None:
            raise ValueError(f"There is no waveform of {source}. Switch it on and capture again.")
        return trace

    def _is_file(self, frame: T.Frame) -> bool:
        """Was this frame loaded from a file?  Then the time base of the scope has no meaning for it."""
        return self._loaded is not None and frame.wall_time == self._loaded.wall_time

    @_friendly
    def trace(self, source: str = "CH1", everything: bool = False) -> T.Trace:
        """A waveform with the fields `t` (seconds), `y` (values), `dt`, `sample_rate` and `unit`.

        Sources are CH1, CH2, MATH1 to MATH4 and REF1 to REF4. The trigger is at t = 0. You get what the screen
        shows. `everything=True` returns the whole record: after a capture that is all that was in the memory
        before and after the trigger, so its length varies. A waveform from a file is always complete.
        """
        trace, result = self._trace(source), self.instrument.last
        if everything or self._is_file(result.frame):
            return trace
        return screen_part(trace, result.settings)

    @_friendly
    def arrays(self, source: str = "CH1", everything: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Times and values as NumPy arrays: `t, y = scope.arrays("CH1")`. See `trace` for `everything`."""
        trace = self.trace(source, everything)
        return trace.t, trace.y.copy()

    @_friendly
    def measure(self, kind: str, source: str = "CH1", source2: str = "") -> float:
        """Measure the newest record, e.g. `measure("freq")` or `measure("phase_rr", "CH1", "CH2")`.

        The result is NaN if the value cannot be measured.
        """
        if kind not in MEASUREMENTS:
            raise ValueError(f"There is no measurement {kind!r}. Known: {', '.join(MEASUREMENTS)}.")
        self._result()
        return self.instrument.measure(kind, source.upper(), source2.upper())

    @_friendly
    def measure_all(self, source: str = "CH1") -> dict[str, float]:
        """All one-channel measurements of a source as a dictionary."""
        self._trace(source)
        kinds = [kind for kind, definition in MEASUREMENTS.items() if not definition.two_channel]
        return {kind: self.instrument.measure(kind, source.upper()) for kind in kinds}

    @_friendly
    def spectrum(self, source: str = "CH1", **settings: Any) -> Spectrum:
        """Spectrum of the newest record: `s.freq` in Hz and `s.values()` in the unit of the settings.

        Settings of the FFT can be changed for this call: `spectrum("CH1", window="flattop", units="dBV")`.
        """
        result = self._result()
        if not settings:
            return spectrum_of(result, source.upper())
        base = dataclasses.replace(
            self.instrument.settings.spectrum,
            **{k: coerce_setting(self.instrument, f"spectrum.{k}", v) for k, v in settings.items()},
        )
        return compute_spectrum(self._trace(source), base, remove_mean=base.remove_dc)

    @_friendly
    def quality(self, source: str = "CH1") -> SpectralQuality:
        """Distortion and noise: `thd_percent`, `snr_db`, `sinad_db`, `sfdr_db`, `enob` and more."""
        return trace_quality(self._trace(source))

    @_friendly
    def decode(
        self, protocol: str = "", lines: Mapping[str, str] | None = None, **options: Any
    ) -> list[Annotation]:
        """Decode the newest record: `decode("uart", {"tx": "CH1"}, baud=9600)`.

        Every entry has `t_start`, `t_stop`, `kind`, `text`, `value` and `error`. Without arguments you get
        the data of the decoders that are set up in the program.
        """
        result = self._result()
        if not protocol:
            return [a for found in result.annotations for a in found]
        sources = {line: source.upper() for line, source in (lines or {}).items()}
        settings = T.DecoderSettings(
            protocol=protocol, options=decoder_options(protocol, options), sources=sources
        )
        problem = check_decoder(settings, result.frame.traces)
        if problem:
            raise ValueError(problem)
        return run_decoder(settings, result.frame.traces)

    @_friendly
    def math(self, number: int, expression: str, unit: str = "") -> None:
        """Switch on math channel 1 to 4: `math(1, "CH1 * CH2", "W")`."""
        from scopestudio.dsp.math_channels import validate

        problem = validate(expression)
        if problem:
            raise ValueError(problem)
        path = f"math.{number - 1}"
        self.instrument.update_many(
            {f"{path}.expression": expression, f"{path}.unit": unit, f"{path}.enabled": True}
        )

    @_friendly
    def reference(self, number: int, source: str = "CH1") -> None:
        """Keep a copy of a trace as REF1 to REF4."""
        if number not in (1, 2, 3, 4):
            raise ValueError("There are the references 1 to 4.")
        trace = self._trace(source)
        self.instrument.store_reference(f"REF{number}", trace)

    # -- demo signals ------------------------------------------------------------------

    @_friendly
    def scenario(self, name: str) -> None:
        """Load signals and a matching set-up on the demo device, e.g. `scenario("I2C sensor")`."""
        self.instrument.load_scenario(name)

    @_friendly
    def scenarios(self) -> list[str]:
        """Names of all demo scenarios."""
        from scopestudio.device.demo import SCENARIOS

        return list(SCENARIOS)

    def _demo(self) -> Any:
        if not hasattr(self.instrument.device, "set_signal"):
            raise ValueError("Demo signals need the demo device.")
        return self.instrument.device

    @_friendly
    def signal(self, channel: str, name: str, **parameters: Any) -> None:
        """Connect a signal to a channel of the demo device: `signal("CH1", "sine", frequency=2e3)`."""
        self._demo().set_signal(channel.upper(), name, **parameters)

    @_friendly
    def signal_pair(self, name: str, **parameters: Any) -> None:
        """Connect a pair of signals to both channels of the demo device: `signal_pair("filter")`."""
        self._demo().set_pair(name, **parameters)

    # -- files -------------------------------------------------------------------------

    @property
    def folder(self) -> Path:
        """Folder for files without a full path: *Documents/Scope Studio 6022* unless set otherwise."""
        return self._folder or paths.export_dir()

    def _path(self, path: str | Path) -> Path:
        return self.folder / Path(path).expanduser()

    @_friendly
    def save(self, path: str | Path, everything: bool = False, **options: Any) -> Path:
        """Save the newest record. The ending chooses the format and the full path is returned.

        .csv .tsv .xlsx .json .npz .mat .wav .vcd .sr = data that the screen shows, .s6022 = session, .pdf =
        report, .png = picture of the screen. `everything=True` saves the whole record, see `trace`; sessions
        always hold it. Options for data: `traces=["CH1"]`, `t_start=0`, `t_stop=1e-3`, `decimal=","`,
        `separator=";"`, `notes="..."`.
        """
        target = self._path(path)
        if target.suffix.lower() == ".png":
            return self._save_screenshot(target)
        result = self._result()
        if target.suffix.lower() == ".pdf":
            return save_report(target, result, self.instrument, **options)
        if target.suffix.lower() == EXPORTERS["s6022"].suffix and not options:
            return save_as_session(target, result, self.instrument)
        known = {field.name for field in dataclasses.fields(ExportOptions)}
        if unknown := set(options) - known:
            raise ValueError(f"There is no option {sorted(unknown)[0]!r}. Known: {', '.join(sorted(known))}.")
        details = export_details(result, self.instrument)
        if not (everything or self._is_file(result.frame) or {"t_start", "t_stop"} & set(options)):
            details["t_start"], details["t_stop"] = screen_range(result.settings)
        return export(target, result.frame, **{**details, **options}).path

    def _save_screenshot(self, target: Path) -> Path:
        if self._screenshot is None:
            raise ValueError("Pictures of the screen need the program window.")
        data = self._screenshot()
        with paths.atomic_path(target) as temporary:
            temporary.write_bytes(data)
        return target

    @_friendly
    def load(self, path: str | Path, sample_rate: float = 0.0, settings: bool = False) -> T.Frame:
        """Show the waveforms of a file. `settings=True` also takes over the settings stored in it.

        `sample_rate` is only needed for files without a time column.
        """
        imported = import_file(self._path(path), ImportOptions(sample_rate=sample_rate))
        if settings and imported.settings is not None:
            self._completion.stop()
            self.instrument.apply_settings(imported.settings)
        self._loaded = imported.frame
        self._completion.show(imported.frame)
        self._completion.wait(ANALYSIS_TIMEOUT, self._cancelled)
        return imported.frame

    @_friendly
    def record(self, path: str | Path, seconds: float) -> RecorderStatus:
        """Write every sample of the next `seconds` to a recording (.s6rec).

        The status has `samples`, `seconds`, `gaps` and `bytes_written`. Set the sample rate first with
        `set("timebase.sample_rate", "1M")`; gaps appear when USB or the disk are too slow for it.
        """
        status = record_stream(self.instrument, self._path(path), seconds, cancelled=self._cancelled)
        self._checkpoint()
        if status.state == "error":
            raise ValueError(status.reason)
        return status

    # -- script ------------------------------------------------------------------------

    def log(self, *values: Any) -> None:
        """Print with the time in front."""
        self._write(f"{time.strftime('%H:%M:%S')}  {' '.join(map(str, values))}\n")

    def sleep(self, seconds: float) -> None:
        """Pause. Unlike `time.sleep` it ends at once when Stop is pressed."""
        deadline = time.monotonic() + seconds
        while (left := deadline - time.monotonic()) > 0:
            self._checkpoint()
            time.sleep(min(left, 0.05))
        self._checkpoint()

    @property
    def device(self) -> DeviceInfo | None:
        """Model and serial number of the connected scope, None without one."""
        return self.instrument.device_info


#: What the manual and the help panel list, in this order.
API_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Run control", ("capture", "run", "stop", "single", "force", "wait", "autoset", "running", "state")),
    ("Settings", ("set", "get", "preset", "reset")),
    ("Data", ("measure", "measure_all", "arrays", "trace", "spectrum", "quality", "decode", "math", "reference")),
    ("Files", ("save", "load", "record", "folder")),
    ("Demo device", ("scenario", "scenarios", "signal", "signal_pair")),
    ("Script", ("sleep", "log", "device")),
)  # fmt: skip


@dataclass(frozen=True)
class ApiEntry:
    signature: str  # "scope.measure(kind, source='CH1', source2='')"
    text: str  # first paragraph of the docstring and the rest, in Markdown


def api_reference() -> list[tuple[str, list[ApiEntry]]]:
    """The documentation of :class:`ScopeApi` by group."""
    return [(title, [_describe(name) for name in names]) for title, names in API_GROUPS]


def _describe(name: str) -> ApiEntry:
    member = inspect.getattr_static(ScopeApi, name)
    if isinstance(member, property):
        return ApiEntry(f"scope.{name}", inspect.getdoc(member.fget) or "")
    parameters = []
    for p in list(inspect.signature(member).parameters.values())[1:]:
        mark = "**" if p.kind is p.VAR_KEYWORD else "*" if p.kind is p.VAR_POSITIONAL else ""
        default = "" if p.default is p.empty else f"={p.default!r}"
        parameters.append(f"{mark}{p.name}{default}")
    return ApiEntry(f"scope.{name}({', '.join(parameters)})", inspect.getdoc(member) or "")


# --------------------------------------------------------------------------------------
# Saving with everything that belongs to a result
# --------------------------------------------------------------------------------------


def device_text(instrument: Instrument) -> str:
    info = instrument.device_info
    return f"{info.model} {info.serial}".strip() if info else ""


def export_details(result: AnalysisResult, instrument: Instrument) -> dict[str, Any]:
    """Measurements, decoded data and device for the options of an exporter."""
    return {
        "measurements": measurement_rows(result.measurements, result.frame),
        "annotations": [a for found in result.annotations for a in found],
        "device": device_text(instrument),
    }


def save_as_session(path: Path, result: AnalysisResult, instrument: Instrument) -> Path:
    return save_session(
        path,
        Session(
            settings=instrument.settings,
            frame=result.frame,
            references=dict(instrument.references),
            annotations=result.annotations,
            device=device_text(instrument),
        ),
    )


def save_report(path: Path, result: AnalysisResult, instrument: Instrument, **options: Any) -> Path:
    """PDF report; ``options`` are fields of ReportData such as title, author and notes."""
    from scopestudio.io.report import ReportData, create_report  # ReportLab is slow to load

    names = [
        f"{d.label or d.protocol} ({number})" for number, d in enumerate(instrument.settings.decoders, 1)
    ]
    known = {field.name for field in dataclasses.fields(ReportData)} - {"frame"}
    if unknown := set(options) - known:
        raise ValueError(f"A report has no option {sorted(unknown)[0]!r}. Known: {', '.join(sorted(known))}.")
    details = {
        "device": device_text(instrument),
        "settings": result.settings,
        "measurements": measurement_rows(result.measurements, result.frame),
        "spectra": result.spectra,
        "quality": result.quality,
        "annotations": dict(zip(names, result.annotations, strict=False)),
    }
    return create_report(path, ReportData(frame=result.frame, **{**details, **options}))


@contextlib.contextmanager
def open_scope(serial: str = "", *, demo: bool = False) -> Iterator[ScopeApi]:
    """Connect a scope for a program of your own and release it at the end."""
    instrument = Instrument()
    api = ScopeApi(instrument, folder=Path.cwd())
    try:
        connect(instrument, serial, demo=demo)
        yield api
    finally:
        api._close()
        instrument.close()


# --------------------------------------------------------------------------------------
# Running scripts
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScriptOutcome:
    status: str  # finished | stopped | failed
    seconds: float
    message: str = ""  # the error in one line
    line: int = 0  # of the script, where the error happened; 0 = unknown

    @property
    def ok(self) -> bool:
        return self.status == "finished"


class ScriptRunner:
    """Executes one script at a time.

    ``write(text)`` receives everything the script prints, ``finished(outcome)`` the result.  Both are called
    on worker threads.
    """

    def __init__(
        self,
        instrument: Instrument,
        write: Callable[[str], None],
        finished: Callable[[ScriptOutcome], None] | None = None,
        *,
        folder: Path | None = None,
        screenshot: Callable[[], bytes] | None = None,
    ) -> None:
        self._instrument = instrument
        self._write = write
        self._finished = finished
        self._folder = folder
        self._screenshot = screenshot
        self._stopping = threading.Event()
        self._script_thread: threading.Thread | None = None
        self._supervisor: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._supervisor is not None and self._supervisor.is_alive()

    def start(self, source: str, name: str = "script.py", arguments: Sequence[str] = ()) -> None:
        """Run ``source`` in the background.  RuntimeError if a script is running."""
        if self.running:
            raise RuntimeError("A script is already running.")

        def supervise() -> None:
            outcome = self._run(source, name, arguments)
            if self._finished is not None:
                self._finished(outcome)

        self._stopping.clear()
        self._supervisor = threading.Thread(target=supervise, name="script supervisor", daemon=True)
        self._supervisor.start()

    def run(self, source: str, name: str = "script.py", arguments: Sequence[str] = ()) -> ScriptOutcome:
        """Run ``source`` and wait for its end; Ctrl+C stops it."""
        self._stopping.clear()
        return self._run(source, name, arguments)

    def stop(self) -> None:
        """End the script.  It stops at its next Python instruction, but not within ``time.sleep``."""
        self._stopping.set()
        thread = self._script_thread
        if thread is not None and thread.ident is not None and thread.is_alive():
            ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(thread.ident), ctypes.py_object(ScriptStopped)
            )

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the end of a script; False if it is still running after ``timeout`` seconds."""
        if self._supervisor is not None:
            self._supervisor.join(timeout)
        return not self.running

    def _run(self, source: str, name: str, arguments: Sequence[str]) -> ScriptOutcome:
        started = time.monotonic()
        try:
            code = compile(source, name, "exec", dont_inherit=True)
        except (SyntaxError, ValueError) as error:  # ValueError: null characters
            self._write("".join(traceback.format_exception_only(error)))
            return ScriptOutcome("failed", 0.0, str(error), getattr(error, "lineno", 0) or 0)
        failures: list[BaseException] = []
        completed: list[bool] = []
        api = ScopeApi(
            self._instrument,
            write=self._write,
            cancelled=self._stopping.is_set,
            folder=self._folder,
            screenshot=self._screenshot,
        )

        def body() -> None:
            # The exception of stop() may arrive a little late, anywhere in this function.
            try:
                exec(code, self._namespace(api, name, arguments))
                completed.append(True)
            except ScriptStopped:
                pass
            except SystemExit as error:
                failures.extend([error] if error.code not in (None, 0) else [])
                completed.append(True)
            except BaseException as error:
                failures.append(error)

        lines = source.splitlines(keepends=True)
        linecache.cache[name] = (len(source), None, lines, name)  # for the text of tracebacks
        thread = threading.Thread(target=body, name="script", daemon=True)
        self._script_thread = thread
        thread.start()
        try:
            while thread.is_alive():
                try:
                    thread.join(0.2)
                except KeyboardInterrupt:
                    self.stop()
            seconds = time.monotonic() - started
            if failures and not self._stopping.is_set():
                return self._report(failures[0], name, seconds)
            return ScriptOutcome("finished" if completed else "stopped", seconds)
        finally:
            linecache.cache.pop(name, None)
            self._script_thread = None
            api._close()

    def _namespace(self, api: ScopeApi, name: str, arguments: Sequence[str]) -> dict[str, Any]:
        def script_print(*values: Any, sep: str | None = " ", end: str | None = "\n", file: Any = None, flush: bool = False) -> None:  # fmt: skip
            if file is not None:
                builtins.print(*values, sep=sep, end=end, file=file, flush=flush)
                return
            separator, ending = " " if sep is None else sep, "\n" if end is None else end
            self._write(separator.join(map(str, values)) + ending)

        def no_input(prompt: str = "") -> str:
            raise ScopeError("A script cannot ask questions. Put the values at its top instead.")

        return {
            "__name__": "__main__",
            "__file__": name,
            "scope": api,
            "np": np,
            "args": list(arguments),
            "print": script_print,
            "input": no_input,
            "sleep": api.sleep,
            "ScopeError": ScopeError,
        }

    def _report(self, error: BaseException, name: str, seconds: float) -> ScriptOutcome:
        """Print a traceback that only shows the lines of the script."""
        log.debug("a script failed", exc_info=error)
        frames = [f for f in traceback.extract_tb(error.__traceback__) if f.filename == name]
        text = "".join(traceback.format_exception_only(error))
        if isinstance(error, ScopeError):
            text = f"Error: {error}\n"
        elif isinstance(error, SystemExit):
            text = f"The script ended with: {error.code}\n"
        if frames:
            text = "Traceback:\n" + "".join(traceback.format_list(frames)) + text
        self._write(text)
        message = str(error) or type(error).__name__
        return ScriptOutcome("failed", seconds, message, (frames[-1].lineno or 0) if frames else 0)


# --------------------------------------------------------------------------------------
# Examples for the menu of the script panel
# --------------------------------------------------------------------------------------

EXAMPLES: dict[str, str] = {
    "Capture and measure": '''\
# Take one record and print a few values.
scope.autoset()
frame = scope.capture(timeout=5)
print("Triggered:", frame.triggered, "at", f"{frame.sample_rate / 1e6:g} MS/s")
for kind in ("freq", "vpp", "vrms", "duty_pos", "rise_time"):
    print(f"{kind:10} {scope.measure(kind, 'CH1'):.6g}")
''',
    "Save records as CSV": '''\
# Save every new record in a file of its own.
count = 5

for number in range(1, count + 1):
    scope.capture(timeout=10)
    path = scope.save(f"capture_{number:03}.csv", traces=["CH1"])
    print("Saved", path)
''',
    "Log a measurement": '''\
# Write a line per interval to a CSV file, for as long as you like.
interval, duration = 1.0, 60.0  # seconds
path = scope.folder / "log.csv"

scope.run()
with open(path, "w", encoding="utf-8") as file:
    file.write("time_s,frequency_hz,vpp_v\\n")
    for number in range(int(duration / interval)):
        scope.wait()
        row = f"{number * interval:g},{scope.measure('freq'):.8g},{scope.measure('vpp'):.5g}"
        file.write(row + "\\n")
        file.flush()
        scope.log(row)
        scope.sleep(interval)
print("Saved", path)
''',
    "Read text from a UART": '''\
# Decode a serial line on channel 1. The baud rate is found by itself; set baud=9600 to fix it.
records = 5

for number in range(records):
    scope.capture(timeout=10)
    data = [a.value for a in scope.decode("uart", {"tx": "CH1"}) if a.kind == "data"]
    print(bytes(v & 0xFF for v in data).decode("ascii", "replace"))
''',
    "Frequency response of the demo filter": '''\
# Gain and phase of an RC low pass, measured with the signals of the demo device.
# With real hardware set your generator here instead of calling scope.signal_pair().
from scopestudio.dsp.bode import measure_point

scope.set({"ch1.enabled": True, "ch2.enabled": True, "ch1.volts_per_div": 1, "ch2.volts_per_div": 1})
print("frequency      gain     phase")
for frequency in np.geomspace(100, 10_000, 9):
    scope.signal_pair("filter", frequency=float(frequency), corner=1000.0)
    scope.set("timebase.seconds_per_div", 1 / frequency)
    scope.capture()
    point = measure_point(scope.trace("CH1"), scope.trace("CH2"), float(frequency))
    print(f"{frequency:8.0f} Hz {point.magnitude_db:6.2f} dB {point.phase_deg:7.1f} deg")
''',
    "Pass or fail test": '''\
# Compare measurements with limits.
limits = {  # kind: (lowest, highest)
    "freq": (900, 1100),
    "vpp": (0.5, 5.0),
    "duty_pos": (45, 55),
}

scope.capture()
failed = 0
for kind, (low, high) in limits.items():
    value = scope.measure(kind, "CH1")
    passed = low <= value <= high
    failed += not passed
    print(f"{'pass' if passed else 'FAIL'}  {kind:10} {value:.5g}  ({low} to {high})")
print("All tests passed." if not failed else f"{failed} of {len(limits)} tests failed.")
''',
    "Strongest spectral lines": '''\
# Spectrum with a flat-top window, which shows the right level of each line.
from scopestudio.dsp.spectrum import find_peaks

scope.set("timebase.seconds_per_div", "5 ms")
scope.capture()
spectrum = scope.spectrum("CH1", window="flattop", units="dBV")
for peak in find_peaks(spectrum, count=5):
    print(f"{peak.frequency:12.1f} Hz  {peak.level:7.2f} dBV")
quality = scope.quality("CH1")
print(f"THD {quality.thd_percent:.3f} %, SNR {quality.snr_db:.1f} dB")
''',
}  # fmt: skip


# --------------------------------------------------------------------------------------
# Documentation
# --------------------------------------------------------------------------------------

REFERENCE_HEADING = "## Reference\n"


def reference_markdown() -> str:
    """The generated last chapter of ``docs/SCRIPTING.md``."""
    lines = [REFERENCE_HEADING]
    for title, entries in api_reference():
        lines.append(f"### {title}\n")
        for entry in entries:
            lines.append(f"**`{entry.signature}`**\n\n{entry.text}\n")
    return "\n".join(lines)


def update_documentation(path: Path) -> None:
    """Replace the reference in ``path``, everything behind its heading."""
    text = path.read_text(encoding="utf-8")
    head, _, _ = text.partition(REFERENCE_HEADING)
    paths.write_text(path, head + reference_markdown())


if __name__ == "__main__":
    update_documentation(Path(sys.argv[1]))
