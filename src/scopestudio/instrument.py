# SPDX-License-Identifier: GPL-3.0-or-later
"""The oscilloscope as one object, without any user interface.

``Instrument`` owns the device, the acquisition engine, the analysis worker and the settings.  The GUI,
the SCPI server, the command line and user scripts all use it, so they can never disagree about the state.

    scope = Instrument()
    scope.connect(open_device(find_devices(include_demo=True)[0]))      # or DemoDevice()
    scope.update("ch1.volts_per_div", 0.5)
    result = scope.capture(timeout=2.0)
    print(scope.measure("freq", "CH1"))

Events (see :meth:`Instrument.subscribe`) are delivered on worker threads.
"""

from __future__ import annotations

import enum
import logging
import re
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from scopestudio.acquisition.autoset import run_autoset
from scopestudio.acquisition.engine import AcquisitionEngine
from scopestudio.core import types as T
from scopestudio.decoders import check_decoder, run_decoder
from scopestudio.decoders.base import Annotation
from scopestudio.device.base import DeviceDisconnected, DeviceError, DeviceInfo, ScopeDevice
from scopestudio.device.calibration import CalibrationStore
from scopestudio.dsp import math_channels
from scopestudio.dsp.mask import Mask, MaskResult, mask_from_trace
from scopestudio.dsp.measurements import REGISTRY, measure_many
from scopestudio.dsp.spectrum import (
    SpectralQuality,
    Spectrum,
    SpectrumAverager,
    compute_spectrum,
    trace_quality,
)
from scopestudio.dsp.statistics import RunningStats
from scopestudio.io import paths

log = logging.getLogger(__name__)

EVENTS = ("result", "state", "settings", "error", "device", "references", "mask", "mask_fail")
#: Changing one of these makes averaged spectra start again; a changed frequency grid does so by itself.
_SPECTRUM_AVERAGE_SETTINGS = tuple(
    f"spectrum.{name}" for name in ("average", "average_count", "window", "fft_size", "sources", "remove_dc")
)
_LONG_TRANSFORM = 0.03  # s; slower spectra are computed beside the live display
_DEAD = (T.RunState.DISCONNECTED, T.RunState.ERROR)
_RUNNING = (T.RunState.ARMED, T.RunState.TRIGGERED, T.RunState.AUTO, T.RunState.ROLL)


@dataclass
class MeasurementValue:
    request: T.MeasurementRequest
    value: float
    stats: RunningStats


@dataclass
class MaskCounters:
    passed: int = 0
    failed: int = 0

    @property
    def total(self) -> int:
        return self.passed + self.failed


@dataclass
class AnalysisResult:
    """A frame with everything that was computed from it.

    ``frame.traces`` includes the MATH and REF traces.  It may also hold a channel that is switched off
    but used by math, a decoder or a measurement: views must check ``settings.channel(key).enabled``.
    """

    frame: T.Frame
    settings: T.ScopeSettings
    measurements: list[MeasurementValue] = field(default_factory=list)
    spectra: dict[str, Spectrum] = field(default_factory=dict)
    quality: dict[str, SpectralQuality] = field(default_factory=dict)
    annotations: list[list[Annotation]] = field(default_factory=list)  # one list per DecoderSettings
    mask: MaskResult | None = None
    errors: dict[str, str] = field(default_factory=dict)  # "MATH1" -> message, "decoder0" -> message
    duration_s: float = 0.0


class Instrument:
    RECONNECT_INTERVAL = 1.0  # s

    def __init__(self, settings: T.ScopeSettings | None = None) -> None:
        self._settings = settings.copy() if settings else T.ScopeSettings()
        self._lock = threading.RLock()
        self._subscribers: dict[str, list[Callable[[Any], None]]] = {name: [] for name in EVENTS}
        self.device: ScopeDevice | None = None
        self.references: dict[str, T.Trace] = {}
        self.last: AnalysisResult | None = None
        self.mask: Mask | None = None
        self.mask_counters = MaskCounters()
        self._remove_mask_tap: Callable[[], None] | None = None
        self._stats: dict[tuple[str, str, str], RunningStats] = {}
        self._averagers: dict[str, SpectrumAverager] = {}
        self._averaged: dict[str, Spectrum] = {}
        self._restart_averages = False
        self._averaged_seq = -1
        self._counted_seq = -1
        self._shown: T.Frame | None = None  # a frame that did not come from the device is on display
        self._mailbox: T.Frame | None = None
        self._recompute = False  # the mailbox asks for the stopped record with the present settings
        self._posted = 0  # number of the frame or request that was put into the mailbox last
        self._wake = threading.Condition()
        self._closing = False
        self._result_count = 0
        self._analysed = 0  # number of the frame that ``last`` was computed from
        self._result_ready = threading.Condition()
        self._acquisition = 0
        self._newest: tuple[int, int] | None = None  # seq and number of the newest frame of that acquisition
        self._completed: tuple[int, int, int] = (0, 0, 0)  # acquisition, and its last frame as above
        self._device_lock = threading.RLock()  # held while a device is put into use or released
        self._reconnecting: threading.Event | None = None  # set it to give up
        self._awaited: tuple[ScopeDevice, threading.Thread] | None = None  # by the last reconnection
        # What the user wants to be going on, whether there is a device or not.
        self._start = "run"  # how the acquisition was started last, "run" or "single"
        self._wanted = False  # it has neither been stopped nor come to its end
        self._seen = T.RunState.DISCONNECTED  # state that was reported last
        self.engine = AcquisitionEngine(self._on_acquired, self._on_state, self._on_error)
        self.engine.update_settings(self._settings)
        self._worker = threading.Thread(target=self._analysis_loop, name="analysis", daemon=True)
        self._worker.start()
        # Long transforms must not hold up the traces, so they get a thread of their own.
        self._spectrum_lock = threading.Lock()
        self._spectra: tuple[dict[str, Spectrum], dict[str, SpectralQuality]] = ({}, {})
        self._spectrum_seconds = 0.0
        self._spectrum_request: AnalysisResult | None = None
        self._spectrum_wake = threading.Condition()
        self._spectrum_worker = threading.Thread(target=self._spectrum_loop, name="spectrum", daemon=True)
        self._spectrum_worker.start()

    # -- observers -------------------------------------------------------------------------

    def subscribe(self, event: str, callback: Callable[[Any], None]) -> Callable[[], None]:
        """Call ``callback(payload)`` on every ``event``; returns a function that unsubscribes.

        Payloads: ``result`` AnalysisResult, ``state`` RunState, ``settings`` set of changed paths,
        ``error`` Exception, ``device`` DeviceInfo or None, ``references`` key, ``mask`` MaskCounters,
        ``mask_fail`` the Frame that failed.
        """
        callbacks = self._subscribers[event]
        callbacks.append(callback)

        def unsubscribe() -> None:
            if callback in callbacks:
                callbacks.remove(callback)

        return unsubscribe

    def _emit(self, event: str, payload: Any) -> None:
        for callback in tuple(self._subscribers[event]):
            try:
                callback(payload)
            except Exception:
                log.exception("observer of %r failed", event)

    # -- device ----------------------------------------------------------------------------

    def connect(self, device: ScopeDevice) -> DeviceInfo:
        """Open ``device`` (if it is not open yet) and make it the signal source.  Raises DeviceError.

        If this fails, ``device`` is closed, so that the scope can be opened again.
        """
        self.disconnect()
        if self._awaited is not None and self._awaited[0] is device:
            self._join_reconnection()  # it may be opening this very device
        try:
            self._open(device)
            with self._device_lock:
                self.disconnect()  # what another thread may have connected meanwhile
                self._attach(device)
        except BaseException:
            self._close(device)
            raise
        return device.info

    def _open(self, device: ScopeDevice) -> None:
        device.apply_settings(self._settings.device)
        device.open()

    def _attach(self, device: ScopeDevice) -> None:
        """Make an open device the signal source.  What can fail comes first."""
        info, wanted = device.info, self._settings.device
        try:
            stored = CalibrationStore(paths.calibration_dir()).load(info.serial)
        except paths.FileError as error:
            log.warning("the calibration of the scope itself is used: %s", error)
            stored = None
        if stored is not None:
            device.calibration = stored
        problem: DeviceError | None = None
        if device.capabilities.cal_output:
            try:
                device.set_cal_frequency(wanted.cal_frequency_hz)
            except DeviceDisconnected:
                raise
            except DeviceError as error:
                problem = error  # only the probe adjustment needs this output
        self.engine.set_device(device)
        self.engine.update_settings(self._settings)
        with self._lock:
            self.device, self._reconnecting = device, None
        self._emit("device", info)
        if problem is not None:
            self._on_error(problem)

    def _close(self, device: ScopeDevice) -> None:
        """Take ``device`` out of use, if it is in use, and close it."""
        with self._device_lock:
            with self._lock:
                if self.device is device:
                    self.device = None
            if self.engine.device is device:
                self.engine.set_device(None)
        try:
            device.close()
        except Exception:
            log.exception("closing the device failed")

    def disconnect(self) -> None:
        """Release the device, or give up waiting for one that was unplugged."""
        with self._lock:
            give_up, self._reconnecting = self._reconnecting, None
            self._wanted = False
        if give_up is not None:
            give_up.set()
        with self._device_lock:
            with self._lock:
                device, self.device = self.device, None
            if device is None:
                return
            self.engine.stop()
            self._close(device)
            self._emit("device", None)

    @property
    def device_info(self) -> DeviceInfo | None:
        return self.device.info if self.device else None

    @property
    def reconnecting(self) -> bool:
        """The device was unplugged and is awaited."""
        return self._reconnecting is not None

    def _device_lost(self) -> None:
        with self._lock:
            device, self.device = self.device, None
            if device is None:
                return
            give_up = self._reconnecting = threading.Event()
            thread = threading.Thread(
                target=self._reconnect, args=(device, give_up), name="reconnect", daemon=True
            )
            self._awaited = device, thread
            thread.start()

    def _reconnect(self, device: ScopeDevice, give_up: threading.Event) -> None:
        """Wait until the scope is back and carry on where it stopped."""
        # The connection is dead even if the scope is on the bus again, or if only one request has
        # failed.  Windows does not find the returned scope as long as the old handle is open.
        self._close(device)
        self._emit("device", None)
        while not give_up.wait(self.RECONNECT_INTERVAL):
            try:
                self._open(device)
                with self._device_lock:
                    if give_up.is_set():
                        break
                    self._attach(device)
            except Exception as error:  # whatever it is, the next attempt may succeed
                log.debug("still waiting for the device: %s", error)
                self._close(device)
                continue
            with self._lock:
                if self._wanted and self.device is device:
                    self._launch()
            return
        if self.device is not device:
            self._close(device)

    def _join_reconnection(self, timeout: float | None = None) -> None:
        """Wait for the end of a reconnection that has been given up."""
        thread = self._awaited[1] if self._awaited is not None else None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def calibration_changed(self) -> None:
        """Use a changed ``device.calibration`` from now on and remember it for this scope."""
        device = self.device
        if device is None:
            return
        CalibrationStore(paths.calibration_dir()).save(device.info.serial, device.calibration)
        self.engine.update_settings(self._settings)
        if not self.running:
            self.reprocess()

    def load_scenario(self, name: str) -> None:
        """Connect the signals of a demo scenario and set the scope up for them (demo device only)."""
        load = getattr(self.device, "load_scenario", None)
        if load is None:
            raise ValueError("Demo signals need the demo device.")
        self.apply_settings(load(name, self._settings))
        self.run()

    # -- run control -----------------------------------------------------------------------
    #
    # While the scope is awaited after a disconnect, these methods decide what happens when it is
    # back.  An acquisition that was going on is started again unless something else was asked for.

    @property
    def state(self) -> T.RunState:
        return self.engine.state

    @property
    def running(self) -> bool:
        return self.state in _RUNNING

    def run(self) -> None:
        self._begin("run")

    def single(self) -> None:
        self._begin("single")

    def _begin(self, start: str) -> None:
        self._shown = None
        self._await_report_of_stop()
        with self._lock:
            self._start, self._wanted = start, True
            waiting = self._reconnecting is not None
        if not waiting:
            self._launch()

    def _await_report_of_stop(self) -> None:
        """Let a stop that has just happened be reported first; its report would cancel the new start."""
        if self.engine.in_callback:
            return
        with self._result_ready:
            self._result_ready.wait_for(lambda: self.engine.running or self._seen not in _RUNNING, 2.0)

    def _launch(self) -> None:
        if self._start == "single":
            self.engine.single()
        else:
            self.engine.run()

    def stop(self) -> None:
        with self._lock:
            self._wanted = False
        self.engine.stop()
        with self._lock:
            if not self.running:
                self._wanted = False  # a state from before the stop may have been reported meanwhile

    def force_trigger(self) -> None:
        self._shown = None
        with self._lock:
            waiting = self._reconnecting is not None
            if not (self._wanted if waiting else self.running):
                self._start, self._wanted = "single", True  # this is what the engine makes of it
        if not waiting:
            self.engine.force_trigger()

    def capture(self, timeout: float = 5.0) -> AnalysisResult:
        """Acquire one fresh record and return it analysed.  Raises TimeoutError.

        An acquisition that is running is ended first, so all samples were taken after the call.
        An average or an envelope is complete when it is returned, ``timeout`` has to allow for
        that; of a set of segments it is the last one.
        """
        self.engine.stop()
        before = self.acquisition
        self.single()
        with self._result_ready:
            if self._result_ready.wait_for(lambda: self.completed_since(before) is not None, timeout):
                return self.last
        self.stop()
        raise TimeoutError(f"no trigger within {timeout:g} s")

    @property
    def acquisition(self) -> int:
        """Number of the present (or last) acquisition; every start from the stopped state counts.

        After ``engine.stop()`` it is valid for everything that was started before.
        """
        return self._acquisition

    def completed_since(self, number: int) -> AnalysisResult | None:
        """The final result of an acquisition with a number above ``number``, None if there is none (yet).

        Final means that the acquisition has stopped and that its last frame has been analysed.
        Times are no way to find that out: the clock of the scope is not that of the computer, and
        a record may begin long before its trigger.
        """
        acquisition, seq, posted = self._completed
        last = self.last
        if acquisition > number and self._analysed >= posted and last is not None and last.frame.seq == seq:
            return last
        return None

    # -- settings --------------------------------------------------------------------------

    @property
    def settings(self) -> T.ScopeSettings:
        """The live settings.  Read them freely, change them only through ``update``."""
        return self._settings

    def get(self, path: str) -> Any:
        """Value of a dotted path, e.g. ``"ch1.filter.high_hz"`` or ``"math.0.expression"``."""
        target: Any = self._settings
        for part in path.split("."):
            target = _descend(target, part)
        return target

    def update(self, path: str, value: Any) -> None:
        self.update_many({path: value})

    def update_many(self, changes: dict[str, Any]) -> None:
        """Change several settings as one step.  Raises KeyError for unknown paths, ValueError for bad values."""
        with self._lock:
            new = self._settings.copy()
            changed = set()
            for path, value in changes.items():
                if _assign(new, path, value):
                    changed.add(path)
            if not changed:
                return
            self._settings = new
        self._settings_changed(changed)

    def apply_settings(self, settings: T.ScopeSettings) -> None:
        """Replace everything, e.g. from a preset or a session."""
        with self._lock:
            self._settings = settings.copy()
        self._settings_changed({"*"})

    def _settings_changed(self, paths: set[str]) -> None:
        prefixes = {p.split(".")[0] for p in paths}
        if prefixes & {"*", "ch1", "ch2", "timebase", "math", "analysis", "acquisition"}:
            self.reset_statistics()
        if paths & {"*", *_SPECTRUM_AVERAGE_SETTINGS}:
            self._restart_averages = True
        if prefixes & {"*", "device"}:
            self._apply_device_settings(paths)
        self.engine.update_settings(self._settings)
        self._watch_mask()
        self._emit("settings", paths)
        if not self.running and prefixes - {"display", "cursors"}:
            self.reprocess()

    def _apply_device_settings(self, paths_changed: set[str]) -> None:
        device, wanted = self.device, self._settings.device
        if device is None:
            return
        try:
            if paths_changed & {"*", "device.has_ac_mod", "device.transfer_size", "device.transfer_count"}:
                self.engine.call_device(lambda device: device.apply_settings(wanted))
            if paths_changed & {"*", "device.cal_frequency_hz"} and device.capabilities.cal_output:
                self.engine.call_device(lambda device: device.set_cal_frequency(wanted.cal_frequency_hz))
        except Exception as error:
            self._on_error(error)

    def reprocess(self) -> None:
        """Compute what is on display again with the current settings.  Returns at once.

        This happens on the analysis thread, where many changes in a row, as from a turned knob, become one.
        """
        if self._shown is not None:
            self._on_frame(self._shown)
            return
        with self._wake:
            self._recompute = True
            self._posted += 1
            self._wake.notify()

    def show_frame(self, frame: T.Frame) -> None:
        """Analyse and publish a frame that did not come from the device: history, session, import.

        It stays on display, whatever settings change, until the next acquisition.  Its REF traces
        become references.
        """
        self._shown = frame
        self.stop()
        for key, trace in frame.traces.items():
            if key.startswith("REF"):
                self.references[key] = trace
                self._emit("references", key)
        self._on_frame(frame)

    def show_session(self, settings: T.ScopeSettings, frame: T.Frame | None, references: dict[str, T.Trace],
                     history: Iterable[T.Frame] = ()) -> None:  # fmt: skip
        """Put the content of a session file on display."""
        self.stop()
        for key in set(self.references) | set(references):
            if key in references:
                self.references[key] = references[key]
            else:
                del self.references[key]
            self._emit("references", key)
        self.apply_settings(settings)
        past = list(history)
        if past:
            self.engine.history.clear()
            for old in past:
                self.engine.history.add(old)
        if frame is not None:
            self.show_frame(frame)

    def autoset(self) -> bool:
        """Find a useful setup for the connected signals and run.  False if no signal was found."""
        self._shown = None
        outcome = run_autoset(self.engine, self._settings)
        self.apply_settings(outcome.settings)
        self.run()
        return outcome.signal_found

    # -- references and mask ---------------------------------------------------------------

    def store_reference(self, key: str, trace: T.Trace) -> None:
        self.references[key] = replace(
            trace,
            name=key,
            label=trace.label or trace.name,
            y=trace.y.copy(),
            y_min=None if trace.y_min is None else trace.y_min.copy(),
            y_max=None if trace.y_max is None else trace.y_max.copy(),
        )
        self._emit("references", key)
        self._refresh()

    def clear_reference(self, key: str) -> None:
        if self.references.pop(key, None) is not None:
            self._emit("references", key)
            self._refresh()

    def set_mask(self, mask: Mask | None) -> None:
        self.mask = mask
        self.reset_mask_counters()
        self._watch_mask()
        self._refresh()

    def _watch_mask(self) -> None:
        """Test every trigger, not only the frames that reach the screen."""
        wanted = self._settings.mask.enabled and self.mask is not None
        if wanted and self._remove_mask_tap is None:
            self._remove_mask_tap = self.engine.add_frame_tap(self._count_mask)
        elif not wanted and self._remove_mask_tap is not None:
            self._remove_mask_tap()
            self._remove_mask_tap = None

    def _count_mask(self, frame: T.Frame) -> None:
        mask, s = self.mask, self._settings
        if mask is None:
            return
        source = s.mask.source
        try:
            trace = frame.traces.get(source)
            if trace is None and source.startswith("MATH"):
                trace = math_channels.evaluate_all(s.math, frame.traces).traces.get(source)
            outcome = mask.test(trace) if trace is not None else None
        except Exception:  # the engine would drop this tap, and the counters would stop without a word
            log.exception("mask test failed")
            return
        if outcome is None or not outcome.valid:
            return
        if outcome.passed:
            self.mask_counters.passed += 1
        else:
            self.mask_counters.failed += 1
            if s.mask.stop_on_fail:
                self.engine.stop()
            self._emit("mask_fail", frame)
        self._emit("mask", self.mask_counters)

    def mask_from_current(self) -> None:
        """Build a mask around the newest trace with the tolerances from the settings."""
        if self.last is None:
            raise ValueError("There is no waveform to build a mask from.")
        s = self._settings
        trace = self.last.frame.traces.get(s.mask.source)
        if trace is None:
            raise ValueError(f"{s.mask.source} is not displayed.")
        self.set_mask(
            mask_from_trace(
                trace,
                s.mask.x_div,
                s.mask.y_div,
                units_per_div=self.units_per_div(s.mask.source),
                seconds_per_div=s.timebase.seconds_per_div,
            )
        )

    def reset_mask_counters(self) -> None:
        self.mask_counters = MaskCounters()
        self._emit("mask", self.mask_counters)

    def units_per_div(self, key: str) -> float:
        s = self._settings
        if key in T.CHANNELS:
            return s.channel(key).units_per_div
        index = int(key[-1]) - 1
        if key.startswith("MATH"):
            return s.math[index].units_per_div
        own = s.references[index].units_per_div
        if own:
            return own
        reference = self.references.get(key)
        peak = 0.0
        if reference is not None and len(reference.y):
            with np.errstate(invalid="ignore"):
                magnitude = np.abs(reference.y)
            peak = float(np.max(magnitude, where=np.isfinite(magnitude), initial=0.0))
        return peak / 3 or 1.0

    def _refresh(self) -> None:
        if not self.running and self.last is not None:
            self._on_frame(self.last.frame)

    # -- analysis --------------------------------------------------------------------------

    def measure(self, kind: str, source: str = "CH1", source2: str = "") -> float:
        """One measurement on the newest frame; NaN if it cannot be measured."""
        if kind not in REGISTRY:
            raise KeyError(f"unknown measurement {kind!r}")
        if self.last is None:
            return float("nan")
        traces = self.gated_traces(self.last.frame)
        return measure_many(
            [T.MeasurementRequest(kind, source, source2)], traces, thresholds=self._thresholds()
        )[0]

    def reset_statistics(self) -> None:
        self._stats.clear()

    def reset_spectrum_averages(self) -> None:
        """Start averages and peak hold of the spectrum again."""
        self._restart_averages = True
        if not self.running:
            self.reprocess()

    def analyze(self, frame: T.Frame) -> AnalysisResult:
        """Compute everything the settings ask for.  Runs on the caller's thread."""
        started = time.perf_counter()
        s = self._settings
        traces = {k: v for k, v in frame.traces.items() if k in T.CHANNELS}
        errors: dict[str, str] = {}
        for key, trace in self.references.items():
            setting = s.references[int(key[-1]) - 1]
            if setting.visible:
                traces[key] = replace(trace, t0=trace.t0 + setting.time_offset_s)
        if any(m.enabled for m in s.math):
            computed = math_channels.evaluate_all(s.math, traces)
            traces.update(computed.traces)
            errors.update(computed.errors)
        result = AnalysisResult(frame=replace(frame, traces=traces, settings=s), settings=s, errors=errors)
        self._run_step(errors, "measurements", self._measure, result)
        if s.spectrum.enabled:
            self._run_step(errors, "spectrum", self._transform, result)
        for index, decoder in enumerate(s.decoders):
            result.annotations.append([])
            if decoder.enabled:
                self._run_step(errors, f"decoder{index}", self._decode, result, index, decoder)
        if s.mask.enabled and self.mask is not None and s.mask.source in traces:
            self._run_step(errors, "mask", self._test_mask, result)
        result.duration_s = time.perf_counter() - started
        return result

    @staticmethod
    def _run_step(errors: dict[str, str], name: str, step: Callable, *args: Any) -> None:
        try:
            step(*args)
        except Exception as error:
            log.debug("%s failed", name, exc_info=True)
            errors[name] = str(error) or type(error).__name__

    def _thresholds(self) -> tuple[float, float, float]:
        a = self._settings.analysis
        return a.threshold_low, a.threshold_mid, a.threshold_high

    def gated_traces(self, frame: T.Frame, settings: T.ScopeSettings | None = None) -> dict[str, T.Trace]:
        """The part of every trace that measurements look at."""
        s = settings or self._settings
        gate = s.analysis.gate
        if gate == "record":
            return frame.traces
        if gate == "cursors":
            window = sorted((s.cursors.t1, s.cursors.t2))
        elif gate == "zoom" and s.timebase.zoom_enabled:
            half = s.timebase.zoom_seconds_per_div * T.H_DIVS / 2
            window = [s.timebase.zoom_center - half, s.timebase.zoom_center + half]
        else:
            span = s.timebase.seconds_per_div * T.H_DIVS
            window = [-span * s.trigger.position, span * (1 - s.trigger.position)]
            if frame.roll:
                return frame.traces
        gated = {key: trace.slice(*window) for key, trace in frame.traces.items()}
        # A frame from a file or another timebase may lie completely outside the window.
        return {key: part if len(part.y) else frame.traces[key] for key, part in gated.items()}

    def _measure(self, result: AnalysisResult) -> None:
        s = result.settings
        requests = [r for r in s.measurements if r.enabled and r.kind in REGISTRY]
        # The same frame comes again after a stop and after every change of a display setting.
        fresh = result.frame.seq != self._counted_seq
        values = measure_many(requests, self.gated_traces(result.frame, s), thresholds=self._thresholds())
        for request, value in zip(requests, values, strict=True):
            stats = self._stats.setdefault((request.kind, request.source, request.source2), RunningStats())
            if s.analysis.statistics and fresh:
                stats.add(value)
            result.measurements.append(MeasurementValue(request, value, stats))
        self._counted_seq = result.frame.seq

    def _transform(self, result: AnalysisResult) -> None:
        """Spectra of the frame; while running and if they take long, the latest finished ones."""
        if self.running and self._start == "run" and self._spectrum_seconds > _LONG_TRANSFORM:
            with self._spectrum_wake:
                self._spectrum_request = result
                self._spectrum_wake.notify()
            wanted = result.settings.spectrum.sources
            spectra, qualities = self._spectra
            result.spectra = {key: spectra[key] for key in wanted if key in spectra}
            result.quality = {key: qualities[key] for key in wanted if key in qualities}
        else:
            self._compute_spectra(result)

    def _compute_spectra(self, result: AnalysisResult) -> None:
        started = time.perf_counter()
        s = result.settings.spectrum
        spectra: dict[str, Spectrum] = {}
        qualities: dict[str, SpectralQuality] = {}
        with self._spectrum_lock:
            if self._restart_averages:
                self._restart_averages = False
                self._averagers.clear()
            fresh = result.frame.seq != self._averaged_seq
            for key in s.sources:
                trace = result.frame.traces.get(key)
                if trace is None or len(trace.y) < 16:
                    continue
                spectrum = compute_spectrum(trace, s, remove_mean=s.remove_dc)
                if s.average != "off":
                    averager = self._averagers.get(key)
                    if averager is None:
                        averager = self._averagers[key] = SpectrumAverager(s.average, s.average_count)
                        fresh = True
                    if fresh:
                        self._averaged[key] = averager.add(spectrum)
                    spectrum = self._averaged[key]
                spectra[key] = spectrum
                qualities[key] = trace_quality(trace)
            self._averaged_seq = result.frame.seq
            self._spectra = spectra, qualities
            self._spectrum_seconds = time.perf_counter() - started
        result.spectra, result.quality = spectra, qualities

    def _spectrum_loop(self) -> None:
        while True:
            with self._spectrum_wake:
                self._spectrum_wake.wait_for(lambda: self._spectrum_request is not None or self._closing)
                if self._closing:
                    return
                result, self._spectrum_request = self._spectrum_request, None
            self._run_step(result.errors, "spectrum", self._compute_spectra, result)
            if self.last is result:  # nothing newer has come, so nobody else would show this spectrum
                self._emit("result", result)

    @staticmethod
    def _decode(result: AnalysisResult, index: int, decoder: T.DecoderSettings) -> None:
        problem = check_decoder(decoder, result.frame.traces)
        if problem:
            raise ValueError(problem)
        result.annotations[index] = run_decoder(decoder, result.frame.traces)

    def _test_mask(self, result: AnalysisResult) -> None:
        """For the display only; counting happens in :meth:`_count_mask`."""
        result.mask = self.mask.test(result.frame.traces[result.settings.mask.source])

    # -- worker ----------------------------------------------------------------------------

    def _on_frame(self, frame: T.Frame) -> int:
        """Have ``frame`` analysed and published; returns its number."""
        with self._wake:
            self._mailbox = frame
            self._posted += 1
            self._wake.notify()
            return self._posted

    def _on_acquired(self, frame: T.Frame) -> None:
        """A frame from the engine.  It reports frames and states in order, on one thread."""
        if self._shown is not None:
            return  # the last record of the acquisition that show_frame() has ended
        self._newest = frame.seq, self._on_frame(frame)

    def _on_state(self, state: T.RunState) -> None:
        with self._lock:
            before, self._seen = self._seen in _RUNNING, state
            # A device that is taken away also ends in the state STOPPED for a moment.
            complete = before and state is T.RunState.STOPPED and self._reconnecting is None
            if state in _RUNNING:
                self._wanted = True
                if not before:
                    self._acquisition += 1
                    self._newest = None
            elif complete:
                self._wanted = False
        if complete and self._newest is not None:
            with self._result_ready:
                self._completed = self._acquisition, *self._newest
        with self._result_ready:
            self._result_ready.notify_all()
        self._emit("state", state)

    def _on_error(self, error: Exception) -> None:
        lost = isinstance(error, DeviceDisconnected)
        if lost and self._reconnecting is not None:
            log.debug("reported already: %s", error)
            return
        log.warning("%s", error)
        self._emit("error", error)
        if lost:
            self._device_lost()

    def _analysis_loop(self) -> None:
        while True:
            with self._wake:
                self._wake.wait_for(lambda: self._mailbox is not None or self._recompute or self._closing)
                if self._closing:
                    return
                frame, self._mailbox = self._mailbox, None
                recompute, self._recompute = self._recompute, False
                number = self._posted
            try:
                if recompute and self._shown is None:
                    frame = self.engine.reprocess() or frame or (self.last.frame if self.last else None)
                if frame is None:
                    self._nothing_to_do(number)
                    continue
                result = self.analyze(frame)
            except Exception as error:
                log.exception("analysis failed")
                self._nothing_to_do(number)
                self._emit("error", error)
                continue
            with self._result_ready:
                self.last, self._analysed = result, number
                self._result_count += 1
                self._result_ready.notify_all()
            self._emit("result", result)

    def _nothing_to_do(self, number: int) -> None:
        with self._result_ready:
            self._analysed = number
            self._result_ready.notify_all()

    @property
    def pending(self) -> bool:
        """Something that comes to an end by itself has not done so yet.

        That is a single acquisition, the last record after a stop, or the analysis of a stopped record.
        It is False during a continuous run and when there is no device to finish the acquisition.
        """
        with self._lock:
            if self._wanted and self._start == "run":
                return False
            alive = self._reconnecting is not None or self.state not in _DEAD
            acquiring = alive and (self._wanted or self._seen in _RUNNING)
        return acquiring or self._analysed < self._posted

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Wait until everything that was asked for so far has been analysed; False if that takes longer."""
        with self._wake:
            number = self._posted
        with self._result_ready:
            return self._result_ready.wait_for(lambda: self._analysed >= number, timeout)

    def wait_for_result(self, timeout: float = 5.0) -> AnalysisResult | None:
        """Block until the next analysed frame."""
        with self._result_ready:
            before = self._result_count
            self._result_ready.wait_for(lambda: self._result_count > before, timeout)
            return self.last if self._result_count > before else None

    def close(self) -> None:
        self.disconnect()
        with self._wake:
            self._closing = True
            self._wake.notify_all()
        with self._spectrum_wake:
            self._spectrum_wake.notify_all()
        self._worker.join(timeout=5)
        self._spectrum_worker.join(timeout=5)
        self._join_reconnection(timeout=5)
        self.engine.close()


# --------------------------------------------------------------------------------------
# Dotted paths
# --------------------------------------------------------------------------------------

_INDEX = re.compile(r"^\d+$")


def _descend(target: Any, part: str) -> Any:
    if isinstance(target, list):
        if not _INDEX.match(part) or int(part) >= len(target):
            raise KeyError(f"no entry {part!r}")
        return target[int(part)]
    if isinstance(target, dict):
        return target[part]
    if part.startswith("_") or part not in getattr(target, "__dataclass_fields__", {}):
        raise KeyError(f"unknown setting {part!r}")
    return getattr(target, part)


def _assign(settings: T.ScopeSettings, path: str, value: Any) -> bool:
    """Set ``path`` and return whether the value changed.  Converts strings to enums and ints to floats."""
    *parents, name = path.split(".")
    target: Any = settings
    for part in parents:
        target = _descend(target, part)
    if isinstance(target, dict):
        changed = target.get(name) != value
        target[name] = value
        return changed
    old = _descend(target, name)
    if isinstance(old, enum.Enum):
        value = type(old)(value)
    elif isinstance(old, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{path} must be true or false")
    elif isinstance(old, float):
        value = float(value)
        if value != value:
            raise ValueError(f"{path} must be a number")
    elif isinstance(old, int):
        value = int(value)
    elif isinstance(old, str):
        value = str(value)
    elif isinstance(old, Iterable) and not isinstance(value, type(old)):
        raise ValueError(f"{path} must be a {type(old).__name__}")
    if isinstance(target, list):
        target[int(name)] = value
    else:
        setattr(target, name, value)
    return old != value
