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
        self._counted_seq = -1
        self._mailbox: T.Frame | None = None
        self._wake = threading.Condition()
        self._closing = False
        self._result_count = 0
        self._result_ready = threading.Condition()
        self._reconnecting: threading.Event | None = None  # set it to give up
        self.engine = AcquisitionEngine(self._on_frame, self._on_state, self._on_error)
        self.engine.update_settings(self._settings)
        self._worker = threading.Thread(target=self._analysis_loop, name="analysis", daemon=True)
        self._worker.start()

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
        """Open ``device`` (if it is not open yet) and make it the signal source.  Raises DeviceError."""
        self.disconnect()
        device.apply_settings(self._settings.device)
        device.open()
        self._attach(device)
        return device.info

    def _attach(self, device: ScopeDevice) -> None:
        stored = CalibrationStore(paths.calibration_dir()).load(device.info.serial)
        if stored is not None:
            device.calibration = stored
        if device.capabilities.cal_output:
            device.set_cal_frequency(self._settings.device.cal_frequency_hz)
        self.device = device
        self.engine.set_device(device)
        self.engine.update_settings(self._settings)
        self._emit("device", device.info)

    def disconnect(self) -> None:
        """Release the device, or give up waiting for one that was unplugged."""
        if self._reconnecting is not None:
            self._reconnecting.set()
            self._reconnecting = None
        device, self.device = self.device, None
        if device is None:
            return
        self.engine.stop()
        self.engine.set_device(None)
        try:
            device.close()
        except Exception:
            log.exception("closing the device failed")
        self._emit("device", None)

    @property
    def device_info(self) -> DeviceInfo | None:
        return self.device.info if self.device else None

    @property
    def reconnecting(self) -> bool:
        """The device was unplugged and is awaited."""
        return self._reconnecting is not None

    def _device_lost(self) -> None:
        device, self.device = self.device, None
        if device is None:
            return
        give_up = self._reconnecting = threading.Event()
        threading.Thread(
            target=self._reconnect, args=(device, give_up), name="reconnect", daemon=True
        ).start()

    def _reconnect(self, device: ScopeDevice, give_up: threading.Event) -> None:
        """Wait until the scope is plugged in again and carry on where it stopped."""
        self.engine.set_device(None)
        self._emit("device", None)
        while not give_up.wait(self.RECONNECT_INTERVAL):
            try:
                device.open()
            except DeviceError as error:
                log.debug("still waiting for the device: %s", error)
                continue
            if give_up.is_set():
                break
            self._reconnecting = None
            try:
                self._attach(device)
                self.run()
            except DeviceError as error:
                self._on_error(error)
            return
        device.close()

    def calibration_changed(self) -> None:
        """Use a changed ``device.calibration`` from now on and remember it for this scope."""
        if self.device is None:
            return
        CalibrationStore(paths.calibration_dir()).save(self.device.info.serial, self.device.calibration)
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

    @property
    def state(self) -> T.RunState:
        return self.engine.state

    @property
    def running(self) -> bool:
        return self.state in (T.RunState.ARMED, T.RunState.TRIGGERED, T.RunState.AUTO, T.RunState.ROLL)

    def run(self) -> None:
        self.engine.run()

    def stop(self) -> None:
        self.engine.stop()

    def single(self) -> None:
        self.engine.single()

    def force_trigger(self) -> None:
        self.engine.force_trigger()

    def capture(self, timeout: float = 5.0) -> AnalysisResult:
        """Acquire one fresh record and return it analysed.  Raises TimeoutError."""
        with self._result_ready:
            before = self._result_count
        started = time.time()
        self.single()
        deadline = time.monotonic() + timeout
        with self._result_ready:
            while True:
                fresh = self.last is not None and self._result_count > before
                if fresh and self.last.frame.wall_time >= started - 0.001:
                    return self.last
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._result_ready.wait(remaining)
        self.stop()
        raise TimeoutError(f"no trigger within {timeout:g} s")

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
        if prefixes & {"*", "spectrum", "timebase"}:
            self._averagers.clear()
        if prefixes & {"*", "device"} and self.device is not None:
            self._apply_device_settings(paths)
        self.engine.update_settings(self._settings)
        self._watch_mask()
        self._emit("settings", paths)
        if not self.running and prefixes - {"display", "cursors"}:
            self.reprocess()

    def _apply_device_settings(self, paths_changed: set[str]) -> None:
        wanted = self._settings.device
        try:
            if paths_changed & {"*", "device.has_ac_mod", "device.transfer_size", "device.transfer_count"}:
                self.engine.call_device(lambda device: device.apply_settings(wanted))
            if paths_changed & {"*", "device.cal_frequency_hz"} and self.device.capabilities.cal_output:
                self.engine.call_device(lambda device: device.set_cal_frequency(wanted.cal_frequency_hz))
        except Exception as error:
            self._on_error(error)

    def reprocess(self) -> None:
        """Compute the stopped record again with the current settings."""
        frame = self.engine.reprocess()
        if frame is None and self.last is not None:
            frame = self.last.frame
        if frame is not None:
            self._on_frame(frame)

    def show_frame(self, frame: T.Frame) -> None:
        """Analyse and publish a frame that did not come from the device: history, session, import.

        Its REF traces become references.
        """
        self.engine.stop()
        for key, trace in frame.traces.items():
            if key.startswith("REF"):
                self.references[key] = trace
                self._emit("references", key)
        self._on_frame(frame)

    def autoset(self) -> bool:
        """Find a useful setup for the connected signals and run.  False if no signal was found."""
        outcome = run_autoset(self.engine, self._settings)
        self.apply_settings(outcome.settings)
        self.run()
        return outcome.signal_found

    # -- references and mask ---------------------------------------------------------------

    def store_reference(self, key: str, trace: T.Trace) -> None:
        self.references[key] = replace(trace, name=key, y=trace.y.copy(), label=trace.label or trace.name)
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
        trace = frame.traces.get(source)
        if trace is None and source.startswith("MATH"):
            trace = math_channels.evaluate_all(s.math, frame.traces).traces.get(source)
        outcome = mask.test(trace) if trace is not None else None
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
        reference = self.references.get(key)
        own = s.references[index].units_per_div
        return (
            own
            or (float(abs(reference.y).max()) / 3 if reference is not None and len(reference.y) else 1.0)
            or 1.0
        )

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
        traces = self._gated(self.last.frame, self._settings)
        return measure_many(
            [T.MeasurementRequest(kind, source, source2)], traces, thresholds=self._thresholds()
        )[0]

    def reset_statistics(self) -> None:
        self._stats.clear()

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

    def _gated(self, frame: T.Frame, s: T.ScopeSettings) -> dict[str, T.Trace]:
        """The part of every trace that measurements look at."""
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
        values = measure_many(requests, self._gated(result.frame, s), thresholds=self._thresholds())
        for request, value in zip(requests, values, strict=True):
            stats = self._stats.setdefault((request.kind, request.source, request.source2), RunningStats())
            if s.analysis.statistics and fresh:
                stats.add(value)
            result.measurements.append(MeasurementValue(request, value, stats))
        self._counted_seq = result.frame.seq

    def _transform(self, result: AnalysisResult) -> None:
        s = result.settings.spectrum
        for key in s.sources:
            trace = result.frame.traces.get(key)
            if trace is None or len(trace.y) < 16:
                continue
            spectrum = compute_spectrum(trace, s, remove_mean=s.remove_dc)
            if s.average != "off":
                averager = self._averagers.setdefault(key, SpectrumAverager(s.average, s.average_count))
                spectrum = averager.add(spectrum)
            result.spectra[key] = spectrum
            result.quality[key] = trace_quality(trace)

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

    def _on_frame(self, frame: T.Frame) -> None:
        with self._wake:
            self._mailbox = frame
            self._wake.notify()

    def _on_state(self, state: T.RunState) -> None:
        self._emit("state", state)

    def _on_error(self, error: Exception) -> None:
        log.warning("%s", error)
        self._emit("error", error)
        if isinstance(error, DeviceDisconnected):
            self._device_lost()

    def _analysis_loop(self) -> None:
        while True:
            with self._wake:
                while self._mailbox is None and not self._closing:
                    self._wake.wait()
                if self._closing:
                    return
                frame, self._mailbox = self._mailbox, None
            try:
                result = self.analyze(frame)
            except Exception as error:
                log.exception("analysis failed")
                self._emit("error", error)
                continue
            self.last = result
            with self._result_ready:
                self._result_count += 1
                self._result_ready.notify_all()
            self._emit("result", result)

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
        self._worker.join(timeout=5)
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
