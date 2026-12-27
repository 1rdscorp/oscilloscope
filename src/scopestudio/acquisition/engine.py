# SPDX-License-Identifier: GPL-3.0-or-later
"""The acquisition engine: turns the endless sample stream into triggered frames.

Four parts work together:

* :class:`_Store` receives the samples on the device's reader thread, reduces them for slow
  timebases, and keeps them in a :class:`~.ring.RingBuffer` together with their time.
* :class:`TriggerSearch` runs over every sample exactly once and yields trigger positions.
* :class:`_Acquisition` applies the trigger mode, hold-off and delay to these positions and
  decides which records become frames.  It is replaced whenever the settings change.
* :class:`AcquisitionEngine` owns the worker thread and the device.

The scope has no hardware trigger; it only streams.  The good side of this is that there is no
dead time as long as the stream has no gaps: a record may start before the previous one has
ended, and the samples before a trigger always exist.  Only burst mode pauses between blocks.

All callbacks run on the engine thread, in order, after the engine has finished its own
work and without any lock held.  They may call any method of the engine.
"""

from __future__ import annotations

import bisect
import copy
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from operator import itemgetter
from typing import Any, Protocol, TypeVar

import numpy as np

from ..core.types import (
    AcqMode,
    Coupling,
    FilterKind,
    FilterSettings,
    Frame,
    RunState,
    ScopeSettings,
    TimeCondition,
    Trace,
    TriggerCoupling,
    TriggerMode,
    TriggerSettings,
    TriggerType,
    to_dict,
)
from ..device.base import (
    Calibration,
    Capabilities,
    DeviceConfig,
    DeviceDisconnected,
    DeviceError,
    DeviceNotFound,
    ScopeDevice,
)
from ..dsp.math_channels import evaluate
from ..trigger.engine import TriggerInput, find_triggers
from . import planner
from .history import FrameHistory
from .planner import AcquisitionPlan
from .processing import (
    AC_CORNER_HZ,
    SHIFT_TAPS,
    Averager,
    ChannelScale,
    DcTracker,
    EnvelopeAccumulator,
    EtsAccumulator,
    StreamDecimator,
    apply_channel,
    raw_to_trace,
    refine_crossing,
    shift_samples,
    to_volts,
)
from .ring import DataLost, RingBuffer

log = logging.getLogger(__name__)

T = TypeVar("T")
StreamTap = Callable[[np.ndarray, bool, AcquisitionPlan], None]
#: ``finder(signals, dt, units_per_div, trigger, start, stop, max_hits)`` returns ascending
#: sample positions in ``[start, stop)``; see :func:`scopestudio.trigger.engine.find_triggers`.
TriggerFinder = Callable[
    [dict[str, np.ndarray], float, dict[str, float], TriggerSettings, int, int, int | None], np.ndarray
]
#: ``evaluator(expression, traces) -> Trace``
MathEvaluator = Callable[[str, Mapping[str, Trace]], Trace]

_ACCUMULATING = (AcqMode.AVERAGE, AcqMode.ENVELOPE, AcqMode.ETS)
#: Equal steps of a screen in which roll mode advances at most.
_ROLL_STEPS = 2000
#: Below this many samples per screen the trigger instant is refined by sinc interpolation.
_REFINE_LIMIT = 5000
#: More trigger events than this in one search are pointless for a display.
_DENSE_HITS = 2000


def _find_triggers(
    signals: dict[str, np.ndarray],
    dt: float,
    units_per_div: dict[str, float],
    trigger: TriggerSettings,
    start: int,
    stop: int,
    max_hits: int | None,
) -> np.ndarray:
    data = TriggerInput(signals=signals, dt=dt, volts_per_div=units_per_div)
    return find_triggers(data, trigger, start=start, stop=stop, max_hits=max_hits)


def spaced(hits: np.ndarray, gap: float, not_before: float = -math.inf) -> np.ndarray:
    """The hits that remain if after each accepted one everything within ``gap`` is ignored.

    This is how a hold-off works; the choice is a chain in which every link depends on the
    one before, hence the loop over the *accepted* hits.
    """
    hits = hits[np.searchsorted(hits, not_before) :]
    if gap <= 0 or len(hits) < 2 or np.min(np.diff(hits)) >= gap:
        return hits
    following = np.searchsorted(hits, hits + gap).tolist()
    chosen, i = [], 0
    while i < len(following):
        chosen.append(i)
        i = following[i]
    return hits[chosen]


# --------------------------------------------------------------------------------------
# Raw data
# --------------------------------------------------------------------------------------


class SampleReader(Protocol):
    """What :class:`TriggerSearch` reads from: a ring buffer or a frozen record."""

    def read(self, channel_index: int, start: int, stop: int) -> np.ndarray: ...


@dataclass
class RawRecord:
    """Raw samples around one trigger, enough to compute a frame again later."""

    data: np.ndarray  # shape (columns, samples)
    start: int  # absolute index of the first sample
    plan: AcquisitionPlan
    trigger: float  # absolute position of the trigger event
    zero: float  # absolute position of t = 0
    triggered: bool
    stream_time: float  # of ``zero``
    wall_time: float
    overrun: bool = False
    dc: dict[str, float] = field(default_factory=dict)  # mean volts, for AC coupling in software
    seq: int = 0  # of the frame that was made from it

    @property
    def end(self) -> int:
        return self.start + self.data.shape[1]

    def read(self, channel_index: int, start: int, stop: int) -> np.ndarray:
        if start < self.start or stop > self.end:
            raise DataLost(f"samples {start}..{stop} are outside the record {self.start}..{self.end}")
        return self.data[channel_index, start - self.start : stop - self.start]


class _Store:
    """Receives the stream: decimation, ring buffer, and the time of every sample."""

    def __init__(self, plan: AcquisitionPlan, *, begin: float = 0.0) -> None:
        n = len(plan.channels)
        self.plan = plan
        self.decimator = StreamDecimator(n, plan.stream_decimation) if plan.stream_decimation > 1 else None
        if self.decimator:
            self.ring = RingBuffer(n * StreamDecimator.COLUMNS, plan.capacity, dtype=np.uint16)
        else:
            self.ring = RingBuffer(n, plan.capacity)
        self.gaps = 0
        self._begin = begin  # stream time of sample 0
        self._raw = 0
        self._started = 0.0  # perf_counter and Unix time at stream time ``begin``
        self._wall = 0.0
        #: (sample index, seconds missing before it); replaced or appended to, never edited,
        #: because the engine thread reads it at the same time.
        self._breaks: list[tuple[int, float]] = []

    def append(self, samples: np.ndarray, discontinuity: bool) -> None:
        now, n = time.perf_counter(), len(samples)
        if n == 0:
            return
        rate = self.plan.sample_rate
        if self._raw == 0:
            self._started, self._wall = now - n / rate, time.time() - n / rate
        elif discontinuity:
            # How long the gap was is only known from the clock, within some milliseconds.
            missing = self._breaks[-1][1] if self._breaks else 0.0
            if self.decimator:
                missing += self.decimator.pending / rate
                self.decimator.reset()
            late = now - self._started - (self._raw + n) / rate
            self.gaps += self.plan.block == 0
            self._breaks.append((self.ring.end, max(missing, late)))
            if len(self._breaks) > 8192:
                self._breaks = self._breaks[4096:]
        self._raw += n
        self.ring.append(self.decimator.push(samples) if self.decimator else samples, discontinuity)

    def time_of(self, index: float) -> float:
        """Seconds since the stream started; exact between gaps."""
        breaks = self._breaks
        i = bisect.bisect_right(breaks, index, key=itemgetter(0)) - 1
        return self._begin + index / self.plan.storage_rate + (breaks[i][1] if i >= 0 else 0.0)

    def wall_time_of(self, index: float) -> float:
        return self._wall + self.time_of(index) - self._begin

    def lost_before(self, run_start: int, first: int, span: int) -> bool:
        """Did a loss end less than ``span`` samples before sample ``first``?"""
        if self.plan.block or first - run_start > span:
            return False
        return run_start > 0 and bool(self.ring.discontinuities(run_start, run_start + 1))


def _column(plan: AcquisitionPlan, channel: str) -> int:
    """Row of the (mean) samples of ``channel`` in the raw data of ``plan``."""
    step = StreamDecimator.COLUMNS if plan.stream_decimation > 1 else 1
    return plan.channels.index(channel) * step


def _ac_triggered(settings: ScopeSettings, plan: AcquisitionPlan) -> tuple[str, ...]:
    """Channels whose DC component the trigger has to ignore although the trace shows it.

    AC trigger coupling is applied by the engine with its slowly tracked mean.  A filter over
    the few milliseconds of one search would see part of the signal itself as DC.
    """
    sources = planner.trigger_sources(settings)
    if settings.trigger.coupling is not TriggerCoupling.AC or not set(sources) <= set(plan.channels):
        return ()
    return tuple(c for c in sources if settings.channel(c).coupling is Coupling.DC)


def _software_ac(settings: ScopeSettings, plan: AcquisitionPlan, channel: str) -> bool:
    return settings.channel(channel).coupling is Coupling.AC and not plan.hardware_ac(channel)


# --------------------------------------------------------------------------------------
# Trigger search
# --------------------------------------------------------------------------------------


class TriggerSearch:
    """Incremental trigger search over a growing run of samples.

    The source signals are kept in channel units in linear buffers that reach back far
    enough for the trigger to see how a pulse, a pause or a message began.  Each call of
    :meth:`advance` asks the finder only for the part that is new and *settled*: a crossing
    near the end of the data may still turn out to be noise within the hysteresis band, so
    the search stops at the last sample that lies clearly on one side of the trigger level
    and continues there next time.  This way no event is lost or reported twice.
    """

    def __init__(
        self,
        plan: AcquisitionPlan,
        settings: ScopeSettings,
        calibration: Calibration,
        *,
        finder: TriggerFinder = _find_triggers,
        evaluator: MathEvaluator = evaluate,
        dc: Mapping[str, float] | None = None,
    ) -> None:
        self.plan, self.settings = plan, settings
        self.trigger = settings.trigger
        self._without_dc = _ac_triggered(settings, plan)
        if self.trigger.coupling is TriggerCoupling.AC and (
            set(planner.trigger_sources(settings)) <= set(plan.channels)
        ):
            self.trigger = replace(self.trigger, coupling=TriggerCoupling.DC)
        self._finder, self._evaluator = finder, evaluator
        self.dc = dc if dc is not None else {}
        sources = planner.trigger_sources(settings)
        needed = planner.referenced_channels(sources, settings)
        self._channels = tuple(c for c in plan.channels if c in needed)
        self._math = tuple(s for s in sources if s.startswith("MATH"))
        self._scales = {
            c: ChannelScale.of(calibration, c, plan.range_of(c), plan.sample_rate) for c in self._channels
        }
        self.units_per_div = {c: settings.channel(c).units_per_div for c in self._channels}
        for name in self._math:
            index = int(name[4:]) - 1
            if index < len(settings.math):
                self.units_per_div[name] = settings.math[index].units_per_div
        self._spans(plan.storage_rate)
        self._levels = self._trigger_levels()
        self._bands = self._hysteresis_bands()
        self._size = 2 * self.context + 2 * self.piece
        # Reading older context again after a jump must not race with the ring's writer.
        self._look_back = min(self.context, plan.capacity // 3)
        self._buffers = {n: np.empty(self._size, np.float32) for n in (*self._channels, *self._math)}
        self.reset(0, 0)

    def _spans(self, rate: float) -> None:
        """Choose, in samples, how far the search looks back and how much it does at a time."""
        t, screen = self.trigger, self.plan.screen_seconds
        extent = min(max(0.05, screen) * rate, 1e6)
        hop, tail = 0.008 * rate, 0.0
        timed = max(
            t.time_min, t.time_max if t.condition in (TimeCondition.INSIDE, TimeCondition.OUTSIDE) else 0
        )
        if t.type in (TriggerType.EDGE, TriggerType.WINDOW):
            timed = 0.0
        if t.type is TriggerType.VIDEO:
            # Lines are counted from a vertical sync, which may be a field away on either side.
            extent, tail = 0.045 * rate, (0.0225 if t.video_line > 0 else 0.0015) * rate
            hop = 0.01 * rate
        elif t.type is TriggerType.SERIAL:
            # A frame cut in half looks like an error, so the end is left for the next time.
            extent = min(min(max(0.02, 2 * screen), 0.5) * rate, 2e6)
            tail = hop = extent / 4
        else:
            extent += min(1.1 * timed * rate, 1.2 * planner.TRIGGER_SAMPLES)
            hop = max(hop, timed * rate / 4)
        if t.coupling in (TriggerCoupling.AC, TriggerCoupling.LF_REJECT, TriggerCoupling.HF_REJECT):
            tail = max(tail, 40e-6 * rate, min(2e-3, screen / 20) * rate)
        if self._math:
            self.overlap = int(min(max(0.002 * rate, 64), 4096))
            tail = max(tail, self.overlap // 4)
        self.context = int(max(extent, 4096))
        self.piece = max(1 << 18, self.context // 2)
        self.tail = min(math.ceil(tail), self.context // 2)
        self.hop = max(1, min(math.ceil(hop), self.piece))
        #: How far back the search for a settled sample goes; at least the time in which a
        #: slow signal crosses the hysteresis band.
        self.guard = self.tail + int(min(max(0.02, screen / 4) * rate, self.context / 2, 1 << 19)) + 16

    def _trigger_levels(self) -> dict[str, list[float]]:
        """The levels at which the samples themselves are compared, per source.

        Empty if the signal is filtered first or the trigger is not about levels.
        """
        t = self.trigger
        if t.coupling not in (TriggerCoupling.DC, TriggerCoupling.NOISE_REJECT):
            return {}
        if t.type in (TriggerType.VIDEO, TriggerType.SERIAL):
            return {}
        if t.type is TriggerType.PATTERN:
            levels = {"CH1": [t.level_ch1], "CH2": [t.level_ch2]}
            return {name: levels[name] for name in planner.trigger_sources(self.settings)}
        two = t.type in (TriggerType.WINDOW, TriggerType.RUNT, TriggerType.SLOPE)
        return {t.source: [t.level, t.level2] if two else [t.level]}

    def _hysteresis_bands(self) -> dict[str, list[tuple[float, float]]]:
        """The ranges in which a sample does not yet decide about a crossing."""
        divisions = abs(self.trigger.hysteresis_div)
        if self.trigger.coupling is TriggerCoupling.NOISE_REJECT:
            divisions = max(2 * divisions, 0.6)
        bands = {}
        for name, levels in self._levels.items():
            half = 0.51 * divisions * self.units_per_div.get(name, 0.0)
            bands[name] = [(v - half, v + half) for v in levels]
        return bands

    def _no_edge(self, begin: int, stop: int) -> bool:
        """Is it certain without a search that the signals cross no level in a part of the data?

        Saves most of the work while the input is quiet.
        """
        if not self._levels or self.trigger.type is TriggerType.TIMEOUT:
            return False
        for name, levels in self._levels.items():
            y = self._buffers[name][max(0, begin - 1) : stop]
            low, high = float(y.min()), float(y.max())
            if low < high and not all(high < np.float32(v) or low > np.float32(v) for v in levels):
                return False
            if math.isnan(low):
                return False
        return True

    # -- position ----------------------------------------------------------------------

    def reset(self, at: int, run_start: int) -> None:
        """Continue the search at sample ``at`` of the gap-free run that begins at ``run_start``."""
        self.position = at  # everything before has been searched
        self.run_start = run_start
        self._base = self.end = max(run_start, at - self._look_back)  # samples held in the buffers
        self._last_hit = -math.inf

    @property
    def reached(self) -> int:
        """End of the samples that have been taken in.

        After a reset the buffers first take in older samples once more, as context.
        """
        return max(self.end, self.position)

    def ignore_until(self, position: float) -> None:
        """Do not report the event at ``position`` (again) or any before it."""
        self._last_hit = max(self._last_hit, position)

    @property
    def available(self) -> bool:
        """False if the trigger cannot fire at all: its source is grounded or not sampled."""
        missing = set(planner.trigger_sources(self.settings)) - self._buffers.keys()
        if not self._buffers or (missing and self.trigger.type is not TriggerType.SERIAL):
            return False
        return any(self.settings.channel(c).coupling is not Coupling.GND for c in self._channels)

    def advance(
        self, reader: SampleReader, stop: int, *, final: bool = False, max_hits: int | None = None
    ) -> np.ndarray:
        """Take in samples up to ``stop`` (at most :attr:`piece` new ones) and return new hits.

        ``final`` tells that the run ends at ``stop``, so that nothing has to be held back.
        With ``max_hits`` the rest of a region with more hits is skipped.
        """
        target = min(stop, self.reached + self.piece)
        final = final and target == stop
        if target - self.position < self.hop + self.tail and not final:
            return np.empty(0)
        self._load(reader, target)
        n = self.end - self._base
        begin = self.position - self._base
        settled = n if final else max(begin, self._settled(n))
        if settled <= begin:
            return np.empty(0)
        self.position = self._base + settled
        if self._no_edge(begin, n):
            return np.empty(0)
        skip = max(0, begin - self.context)
        hits = self._finder(
            {name: buffer[skip:n] for name, buffer in self._buffers.items()},
            1.0 / self.plan.storage_rate,
            self.units_per_div,
            self.trigger,
            begin - skip,
            settled - skip,
            max_hits,
        )
        hits = np.asarray(hits, dtype=np.float64) + (self._base + skip)
        # Filtered signals change minutely with the amount of data; do not count that twice.
        hits = hits[hits > self._last_hit + 0.5]
        if len(hits):
            self._last_hit = float(hits[-1])
        return hits

    def _load(self, reader: SampleReader, stop: int) -> None:
        if stop - self._base > self._size:
            keep = max(self._base, min(self.position - self.context, self.end))
            shift, held = keep - self._base, self.end - keep
            for buffer in self._buffers.values():
                buffer[:held] = buffer[shift : shift + held]
            self._base = keep
        previous = self.end - self._base
        for name in self._channels:
            raw = reader.read(_column(self.plan, name), self.end, stop)
            volts = to_volts(raw, self._scales[name])
            y = apply_channel(
                volts,
                1.0 / self.plan.storage_rate,
                self.settings.channel(name),
                hardware_ac=self.plan.hardware_ac(name),
                dc=self.dc.get(name),
                filtered=False,
            )
            if name in self._without_dc:
                hidden = self.dc.get(name)
                hidden = float(volts.mean()) if hidden is None else hidden
                y -= np.float32(hidden * self.settings.channel(name).scale)
            self._buffers[name][previous : previous + len(y)] = y
        self.end = stop
        if self._math:
            self._load_math(previous)

    def _load_math(self, previous: int) -> None:
        """Math on the new samples, with some overlap because functions act at their borders."""
        begin = max(0, previous - self.overlap)
        keep = max(0, previous - self.overlap // 2) if begin else 0
        n, dt = self.end - self._base - begin, 1.0 / self.plan.storage_rate
        traces = {
            c: Trace(c, self._buffers[c][begin : begin + n], dt, unit=self.settings.channel(c).unit)
            for c in self._channels
        }
        for name in self._math:
            result = self._math_trace(name, traces, ())
            y = result.y
            if len(y) != n or not math.isclose(result.dt, dt, rel_tol=1e-9):
                y = np.interp(np.arange(n) * dt, result.t, y) if len(y) else np.full(n, math.nan)
            self._buffers[name][keep : begin + n] = y[keep - begin :]

    def _math_trace(self, name: str, traces: dict[str, Trace], path: tuple[str, ...]) -> Trace:
        if name in path:
            raise ValueError(f"{name} refers to itself and cannot be used as trigger source.")
        index = int(name[4:]) - 1
        if index >= len(self.settings.math):
            raise ValueError(f"There is no {name} to trigger on.")
        expression = self.settings.math[index].expression
        inputs = dict(traces)
        for other in {f"MATH{i + 1}" for i in range(len(self.settings.math)) if f"MATH{i + 1}" in expression}:
            inputs[other] = self._math_trace(other, traces, (*path, name))
        return self._evaluator(expression, inputs)

    def _settled(self, n: int) -> int:
        """Buffer index up to which no later sample can change the result."""
        settled = n - self.tail
        floor = max(0, n - self.guard, self.position - self._base)
        for name, bands in self._bands.items():
            y, stop, size = self._buffers.get(name), settled, 4096
            if y is None:
                continue
            settled = floor
            while stop > floor:
                begin = max(floor, stop - size)
                part = y[begin:stop]
                decided = np.ones(len(part), bool)
                for low, high in bands:
                    decided &= (part < low) | (part > high)
                index = np.flatnonzero(decided)
                if len(index):
                    settled = begin + int(index[-1])
                    break
                stop, size = begin, size * 4
        return settled


# --------------------------------------------------------------------------------------
# Records to traces
# --------------------------------------------------------------------------------------


def _settling_time(f: FilterSettings) -> float:
    """Seconds after which the transient of a channel filter has died out."""
    if f.kind is FilterKind.NONE:
        return 0.0
    corner = f.high_hz if f.kind is FilterKind.LOWPASS else f.low_hz
    if f.kind in (FilterKind.BANDPASS, FilterKind.BANDSTOP):
        corner = min(corner, abs(f.high_hz - f.low_hz) or corner)
    return (1 + 0.5 * f.order) / max(corner, 1e-6)


def _padding(settings: ScopeSettings, plan: AcquisitionPlan, roll: bool) -> int:
    """Samples to read before (and after) a record so that filters have settled inside it."""
    seconds = max((_settling_time(settings.channel(c).filter) for c in plan.outputs), default=0.0)
    if roll and any(_software_ac(settings, plan, c) for c in plan.outputs):
        seconds = max(seconds, 5 / (2 * math.pi * AC_CORNER_HZ))
    return min(math.ceil(seconds * plan.storage_rate), plan.stored_record, 200_000)


def build_traces(
    record: RawRecord,
    first: int,
    last: int,
    settings: ScopeSettings,
    plan: AcquisitionPlan,
    calibration: Calibration,
    *,
    roll: bool = False,
) -> dict[str, Trace]:
    """Traces of the samples ``first <= i < last`` of ``record``.

    ``plan`` supplies the reduction and the list of traces; range and rate are those with
    which the record was taken.  Other samples of the record only help the filters settle.
    """
    source, n = record.plan, plan.frame_decimation
    last = first + (last - first) // n * n
    padding = _padding(settings, plan, roll)
    front = min(padding, first - record.start) // n * n
    back = min(padding, record.end - last) // n * n
    dt = 1.0 / source.storage_rate
    traces = {}
    for name in plan.outputs:
        if name not in source.channels:
            continue
        column = _column(source, name)
        reduced = source.stream_decimation > 1
        raw, low, high = (
            record.read(column + k, first - front, last + back) if k == 0 or reduced else None
            for k in range(StreamDecimator.COLUMNS)
        )
        traces[name] = raw_to_trace(
            raw,
            name,
            settings.channel(name),
            ChannelScale.of(calibration, name, source.range_of(name), source.sample_rate),
            dt=dt,
            t0=(first - front - record.zero) * dt,
            low=low,
            high=high,
            reduce=n,
            peak=plan.mode is AcqMode.PEAK,
            hardware_ac=source.hardware_ac(name),
            dc=record.dc.get(name),
            roll=roll,
            bits_gained=plan.bits_gained,
            pad=(front, back),
        )
    return traces


def _refine(
    reader: SampleReader,
    first: int,
    last: int,
    trigger: float,
    settings: ScopeSettings,
    plan: AcquisitionPlan,
    calibration: Calibration,
    dc: Mapping[str, float],
) -> float:
    """Trigger instant by sin(x)/x interpolation, where a sample is wide on the screen.

    ``reader`` must hold the samples ``first .. last - 1`` around ``trigger``.
    """
    t, rate = settings.trigger, plan.storage_rate
    if (
        t.type is not TriggerType.EDGE
        or t.coupling not in (TriggerCoupling.DC, TriggerCoupling.NOISE_REJECT)
        or t.source not in plan.channels
        or plan.stream_decimation > 1
        or plan.screen_seconds * rate > _REFINE_LIMIT
    ):
        return trigger
    raw = reader.read(_column(plan, t.source), first, last)
    y = apply_channel(
        to_volts(raw, ChannelScale.of(calibration, t.source, plan.range_of(t.source), plan.sample_rate)),
        1.0 / rate,
        settings.channel(t.source),
        hardware_ac=plan.hardware_ac(t.source),
        dc=dc.get(t.source),
        filtered=False,
    )
    return first + refine_crossing(y, trigger - first, t.level)


class _Accumulator:
    """Average, envelope or equivalent-time sampling of all channels of a frame."""

    def __init__(self, settings: ScopeSettings, plan: AcquisitionPlan) -> None:
        a = settings.acquisition
        self.mode, self.plan, self.count = plan.mode, plan, 0
        self._target = {AcqMode.ENVELOPE: a.envelope_count}.get(plan.mode, a.average_count)
        self._parts: dict[str, Averager | EnvelopeAccumulator | EtsAccumulator] = {}
        self._latest: dict[str, Trace] = {}

    @property
    def complete(self) -> bool:
        """Enough records for a single acquisition?"""
        if self.mode is AcqMode.ETS:
            full = all(p.coverage > 0.995 for p in self._parts.values() if isinstance(p, EtsAccumulator))
            return self.count >= max(1, self._target) and (full or self.count >= 100 * self.plan.ets_factor)
        return self.count >= max(1, self._target or 16)

    def _part(self, name: str) -> Averager | EnvelopeAccumulator | EtsAccumulator:
        if name not in self._parts:
            if self.mode is AcqMode.AVERAGE:
                self._parts[name] = Averager(self._target)
            elif self.mode is AcqMode.ENVELOPE:
                self._parts[name] = EnvelopeAccumulator(self._target)
            else:
                self._parts[name] = EtsAccumulator(self.plan.ets_factor, self._target)
        return self._parts[name]

    def add(self, traces: dict[str, Trace], fraction: float) -> None:
        """Add one record; ``fraction`` is the phase (0..1) of t = 0 within a sample interval.

        For the average every trace has :data:`SHIFT_TAPS` extra samples at both ends.
        """
        self.count += 1
        for name, trace in traces.items():
            part = self._part(name)
            if isinstance(part, Averager):
                part.add(shift_samples(trace.y, fraction))
            elif isinstance(part, EnvelopeAccumulator):
                part.add(
                    trace.y if trace.y_min is None else trace.y_min,
                    trace.y if trace.y_max is None else trace.y_max,
                )
            else:
                part.add(trace.y, fraction)
            before = self._latest.get(name)
            if before is not None:
                trace.clipped_low |= before.clipped_low
                trace.clipped_high |= before.clipped_high
            self._latest[name] = trace

    def output(self, settings: ScopeSettings) -> dict[str, Trace]:
        """The accumulated traces, on a time grid with a sample exactly at t = 0."""
        plan, traces = self.plan, {}
        for name, latest in self._latest.items():
            part = self._parts[name]
            channel = settings.channel(name)
            common: dict[str, Any] = {
                "t0": -plan.pre_samples * plan.dt + channel.deskew_s,
                "label": channel.label,
            }
            if isinstance(part, Averager):
                gained = latest.enob_gain + part.bits_gained
                trace = replace(latest, y=part.result, y_min=None, y_max=None, enob_gain=gained, **common)
            elif isinstance(part, EnvelopeAccumulator):
                low, high = part.result
                trace = replace(latest, y_min=low, y_max=high, **common)
            else:
                trace = replace(
                    latest,
                    y=part.result,
                    y_min=None,
                    y_max=None,
                    dt=plan.dt / part.factor,
                    enob_gain=part.bits_gained,
                    **common,
                )
            traces[name] = trace
        return traces


# --------------------------------------------------------------------------------------
# Trigger mode logic
# --------------------------------------------------------------------------------------


class _Acquisition:
    """Selects the records that become frames, for one set of settings and one store."""

    def __init__(
        self,
        engine: AcquisitionEngine,
        store: _Store,
        settings: ScopeSettings,
        plan: AcquisitionPlan,
        single: bool,
    ) -> None:
        self.engine, self.store, self.settings, self.plan = engine, store, settings, plan
        self.single = single
        self.mode = settings.trigger.mode
        if single and self.mode is not TriggerMode.FREE:
            self.mode = TriggerMode.SINGLE
        self.rate = plan.storage_rate
        self.segments = 1 if plan.roll else max(1, settings.acquisition.segments)
        self.segment = 0
        self.accumulator: _Accumulator | None = None
        if plan.mode in _ACCUMULATING and self.segments == 1 and not plan.roll:
            self.accumulator = _Accumulator(settings, plan)
        pad = SHIFT_TAPS if self.accumulator and plan.mode is AcqMode.AVERAGE else 0
        self.pad = pad
        self.before = plan.stored_pre + pad
        self.after = plan.stored_record - plan.stored_pre + pad
        self.delay = plan.delay_s * self.rate
        self.timeout = max(0.0, settings.trigger.auto_timeout_s) + plan.screen_seconds
        tracked = [c for c in plan.channels if _software_ac(settings, plan, c)]
        self.dc = {
            c: DcTracker(max(0.3, 2 * plan.screen_seconds))
            for c in (*tracked, *_ac_triggered(settings, plan))
        }
        self._dc_values = _TrackerValues(self.dc)
        self.pending: deque[float] = deque()  # accepted triggers whose record is not complete
        self.candidate: float | None = None  # complete record waiting for its turn on the screen
        self.force = False
        self.shown: RawRecord | None = None  # what the last frame was made of
        self.hold_until = -math.inf  # stream time
        self.last_event: float | None = None  # stream time at which the last triggered record ended
        self.due = 0.0  # when the next frame may go to the consumer (perf_counter)
        self.cost = 0.0  # smoothed seconds of processing per record
        self.roll_end = 0
        self._processed = time.perf_counter()
        self._unshown: RawRecord | None = None  # newest record that only the accumulator knows
        self._dc_end = 0
        self._segment_end = 0
        self._random = np.random.default_rng(6022)
        self.search: TriggerSearch | None = None
        if self.mode is not TriggerMode.FREE and not plan.roll:
            search = TriggerSearch(
                plan,
                settings,
                engine.calibration,
                finder=engine.trigger_finder,
                evaluator=engine.math_evaluator,
                dc=self._dc_values,
            )
            self.search = search if search.available else None
        #: New samples worth waking up for.
        self.quantum = self.search.hop if self.search else max(1, round(0.008 * self.rate))
        self.key, self.signal_key = _relevant(settings, plan, engine.calibration)

    # -- starting point ----------------------------------------------------------------

    def start_at(self, index: int) -> None:
        """Look only at triggers from sample ``index`` on; older samples serve as pre-trigger."""
        ring = self.store.ring
        index = max(ring.first, min(index, ring.end))
        self._dc_end = max(ring.first, index - round(self.rate))
        if self.search:
            self.search.reset(index, ring.contiguous_start(index))

    def continue_from(self, other: _Acquisition) -> None:
        """Take over where ``other`` stood when only settings changed, not the data."""
        position = other.search.position if other.search else self.store.ring.end
        self.hold_until, self.last_event = other.hold_until, other.last_event
        waiting = other.pending[0] if other.candidate is None and other.pending else other.candidate
        if waiting is not None:
            # An accepted trigger has not been shown yet: find it again under the new settings.
            position = min(position, math.floor(waiting))
            self.hold_until = min(self.hold_until, self.store.time_of(waiting - 0.5))
        self.start_at(position)
        self.shown, self.due, self.cost = other.shown, other.due, other.cost
        self.force = other.force
        if self.search and self.shown is not None and self.shown.triggered:
            self.search.ignore_until(self.shown.trigger)
        for channel, tracker in self.dc.items():
            if channel in other.dc:
                tracker.adopt(other.dc[channel])
                self._dc_end = other._dc_end

    # -- one round ---------------------------------------------------------------------

    def step(self) -> bool:
        """Handle the data that have arrived; True if there is more to do at once."""
        now = time.perf_counter()
        ring = self.store.ring
        if self.plan.roll:
            self._roll(now)
            return False
        self._track_dc(ring.end)
        more = self._find() if self.search else False
        self._collect(now)
        if self.engine.acquisition is self:
            self._free_run(now)
        return more

    @property
    def wait_seconds(self) -> float:
        """How long the engine may sleep unless new data arrive."""
        if self.candidate is None and self._unshown is None:
            return 0.02
        return min(0.02, max(0.0, self.due - time.perf_counter()))

    @property
    def every_trigger(self) -> bool:
        return self.accumulator is not None or self.segments > 1 or self.engine.has_frame_taps

    def _track_dc(self, end: int) -> None:
        """Feed the DC trackers of the channels that need them."""
        begin = max(self._dc_end, self.store.ring.first, end - round(self.rate))
        if not self.dc or end <= begin:
            return
        step = 1 + (end - begin) // 2_000_003
        for channel, tracker in self.dc.items():
            raw = self.store.ring.read(_column(self.plan, channel), begin, end)[::step]
            scale = self.engine.scale(channel, self.plan)
            code = float(raw.mean()) / (256 if raw.dtype == np.uint16 else 1)
            tracker.update((code - scale.zero) * scale.volts_per_count, (end - begin) / self.rate)
        self._dc_end = end

    # -- finding triggers --------------------------------------------------------------

    def _find(self) -> bool:
        """Search the new samples; True if some are left for the next round."""
        ring, search, engine = self.store.ring, self.search, self.engine
        assert search is not None
        started = time.perf_counter()
        while time.perf_counter() - started < 0.02:
            backlog = ring.end - search.reached
            # A display had better skip data than show ever older frames.
            tolerable = max(0.15 * self.rate, 4 * search.hop, 1.5 * (self.before + self.after))
            behind = not self.every_trigger and backlog > tolerable
            overwritten = search.reached <= ring.first and search.run_start < ring.first
            if behind or overwritten or backlog > 0.6 * ring.capacity:
                self._fall_back()
            run_end = ring.contiguous_from(max(search.run_start, ring.first))
            final = run_end < ring.end
            if final and self.plan.block and not self.every_trigger and not self._chained:
                later = ring.discontinuities(search.position + 1)
                if len(later) > 16:  # cannot keep up: go on with the last complete block
                    search.reset(later[-2], later[-2])
                    run_end = later[-1]
            position = search.position
            dense = None if self._chained else _DENSE_HITS
            try:
                hits = search.advance(ring, run_end, final=final, max_hits=dense)
            except DataLost:
                self._fall_back()
                continue
            except Exception as exc:
                log.exception("trigger search failed")
                engine.report(exc)
                self.search = None  # until the settings change
                return False
            seconds = (search.position - position) / self.rate
            complete = dense is None or len(hits) < dense
            self._accept(hits, seconds, seconds if complete else (hits[-1] - position) / self.rate)
            if final and search.position >= run_end:
                search.reset(run_end, run_end)
            elif search.position == position:
                return False
        return True

    @property
    def _chained(self) -> bool:
        """Does it matter for later triggers that every single one is seen?"""
        return self.segments > 1 or self.settings.trigger.holdoff_s > 0

    def _fall_back(self) -> None:
        """The search cannot keep up with the data: go on with recent ones."""
        ring, search = self.store.ring, self.search
        assert search is not None
        recent = min(ring.capacity // 4, round(0.05 * self.rate) + search.hop + search.tail)
        target = max(search.position, ring.end - recent)
        self.engine.count_skipped((target - search.position) / self.rate)
        search.reset(target, ring.contiguous_start(target))

    def _accept(self, hits: np.ndarray, seconds: float, searched: float) -> None:
        """Apply pre-trigger, hold-off and the limit on the number of records.

        The hits are from ``seconds`` of signal, of which only the first ``searched`` seconds
        were really looked at if there were too many of them.
        """
        engine, search = self.engine, self.search
        assert search is not None
        hits = hits[np.floor(hits + self.delay) - self.before >= search.run_start]
        if len(hits):
            # Hold-off counts in stream time, which goes on during a gap.
            offset = self.store.time_of(float(hits[0])) - hits[0] / self.rate
            # The tolerance is for rounding, when the hold-off is a multiple of the period.
            gap = max(0.0, self.settings.trigger.holdoff_s * self.rate - 1e-4)
            if self.segments > 1:
                gap = max(gap, self.delay + self.after)  # segments do not overlap
            hits = spaced(hits, gap, (self.hold_until - offset) * self.rate)
            if len(hits):
                self.hold_until = (hits[-1] + gap) / self.rate + offset
        engine.count_triggers(len(hits), searched)
        if not len(hits):
            return
        if self.segments == 1:
            limit = engine.max_triggers_per_second if self.every_trigger else 4 * engine.max_fps
            count = max(1, round(seconds * limit))
            if len(hits) > count and self.plan.mode is AcqMode.ETS:
                # Equal steps through a periodic signal could hit the same few sample phases
                # again and again and leave most of the time bins empty.
                hits = np.sort(self._random.choice(hits, count, replace=False))
            elif len(hits) > count:
                hits = hits[np.linspace(0, len(hits) - 1, count).round().astype(int)]
        self.pending.extend(hits.tolist())

    # -- records -----------------------------------------------------------------------

    def _bounds(self, zero: float) -> tuple[int, int]:
        """First and last (exclusive) sample of the record with t = 0 at ``zero``."""
        base = round(zero) if self.plan.mode is AcqMode.ENVELOPE else math.floor(zero)
        return base - self.before, base + self.after

    def _collect(self, now: float) -> None:
        """Make frames of the accepted triggers whose record is complete."""
        ring, ready = self.store.ring, []
        while self.pending:
            trigger = self.pending[0]
            stop = self._bounds(trigger + self.delay)[1]
            run_end = ring.contiguous_from(max(ring.first, math.floor(trigger)))
            if stop > run_end:
                if run_end == ring.end:
                    break  # not complete yet
                self.pending.popleft()  # a gap follows, it never will be
                continue
            ready.append(self.pending.popleft())
        if ready:
            self.last_event = self.store.time_of(self._bounds(ready[-1] + self.delay)[1])
        if self.every_trigger:
            self._process_all(ready)
            if self._unshown and self.accumulator and self.engine.acquisition is self and now >= self.due:
                traces = self.accumulator.output(self.settings)
                self._show(self._unshown, traces, averages=self.accumulator.count)
        elif ready:
            self.candidate = ready[0] if self.single else ready[-1]
        if self.candidate is not None and (self.single or now >= self.due):
            trigger, self.candidate = self.candidate, None
            record = self._shoot(trigger, True)
            if record is None:
                return
            begun = time.perf_counter()
            traces = self._traces(record)
            self._note_cost(begun)
            self._show(record, traces, to_consumer=not self.single)
            if self.single:
                self.engine.finish()

    def _process_all(self, ready: list[float]) -> None:
        """Every trigger counts: segments, accumulating modes and mask statistics."""
        now = time.perf_counter()
        budget = min(0.05, max(0.002, 0.4 * (now - self._processed)))
        self._processed = now
        if self.segments == 1 and self.cost * len(ready) > budget:
            # Too many for real time; an even selection keeps slow changes unbiased, and what
            # is left of the time goes to the search and to the rest of the program.
            count = max(1, int(budget / self.cost))
            ready = [ready[i] for i in np.linspace(0, len(ready) - 1, count).round().astype(int)]
        for trigger in ready:
            record = self._shoot(trigger, True)
            if record is None:
                continue
            begun = time.perf_counter()
            traces = self._traces(record)
            averages = 1
            if self.accumulator:
                self.accumulator.add(traces, record.zero - math.floor(record.zero))
                averages = self.accumulator.count
            self._note_cost(begun)
            last = self._is_last()
            show = last or time.perf_counter() >= self.due
            self._unshown = None if show else record
            if show or self.segments > 1 or self.engine.has_frame_taps:
                if self.accumulator:
                    traces = self.accumulator.output(self.settings)
                self._show(record, traces, averages=averages, to_consumer=show)
            if last:
                self.engine.finish()
                return

    def _is_last(self) -> bool:
        """Is the acquisition over with the record that is about to be shown?"""
        if self.segments > 1:
            return self.segment + 1 >= self.segments
        return self.single and (self.accumulator is None or self.accumulator.complete)

    def _shoot(self, trigger: float, triggered: bool) -> RawRecord | None:
        """Copy the raw samples of one record out of the ring."""
        ring = self.store.ring
        try:
            if triggered:
                trigger = self._refined(trigger)
            zero = trigger + self.delay if triggered else trigger
            first, last = self._bounds(zero)
            run_start = ring.contiguous_start(max(first, ring.first))
            run_end = ring.contiguous_from(max(first, ring.first))
            if first < run_start or last > run_end:
                return None
            padding = _padding(self.settings, self.plan, False)
            begin, end = max(run_start, first - padding), min(run_end, last + padding)
            data = ring.read_all(begin, end)
        except DataLost:
            return None
        return RawRecord(
            data,
            begin,
            self.plan,
            zero - self.delay,
            zero,
            triggered,
            self.store.time_of(zero),
            self.store.wall_time_of(zero),
            self.store.lost_before(run_start, first, last - first),
            {c: t.value for c, t in self.dc.items() if t.value is not None},
        )

    def _refined(self, trigger: float) -> float:
        ring, at = self.store.ring, math.floor(trigger)
        first, last = max(at - 20, ring.contiguous_start(at)), min(at + 22, ring.contiguous_from(at))
        calibration = self.engine.calibration
        better = _refine(ring, first, last, trigger, self.settings, self.plan, calibration, self._dc_values)
        # The record must still fit into the data that are known to exist.
        return better if self._bounds(better + self.delay)[1] <= ring.contiguous_from(at) else trigger

    def _traces(self, record: RawRecord) -> dict[str, Trace]:
        first, last = self._bounds(record.zero)
        return build_traces(record, first, last, self.settings, self.plan, self.engine.calibration)

    def _note_cost(self, begun: float) -> None:
        elapsed = time.perf_counter() - begun
        self.cost = elapsed if self.cost == 0 else 0.5 * (self.cost + elapsed)

    def _show(
        self, record: RawRecord, traces: dict[str, Trace], *, averages: int = 1, to_consumer: bool = True
    ) -> None:
        """Deliver a frame and, if the consumer gets it, schedule the next one."""
        engine = self.engine
        self.shown = record
        if to_consumer:
            self._unshown = None
        frame = engine.new_frame(record, traces, self.settings, averages=averages)
        frame.segment, frame.segments = self.segment, self.segments
        self.segment += self.segments > 1
        engine.deliver(
            frame, record, to_consumer=to_consumer, keep=to_consumer or self.segments > 1 or self.single
        )
        if to_consumer:
            # Never spend more than half of the time on drawing one long record after another.
            self.due = time.perf_counter() + max(1.0 / engine.max_fps, 2.0 * self.cost)
        engine.set_state(RunState.TRIGGERED if record.triggered else RunState.AUTO)
        engine.check_overload(self, traces)

    # -- frames without a trigger ------------------------------------------------------

    def _free_run(self, now: float) -> None:
        ring = self.store.ring
        waiting = self.single and self.mode is not TriggerMode.FREE
        wants = self.force or (
            not waiting
            and (
                self.mode is TriggerMode.FREE
                or (self.mode is TriggerMode.AUTO and self.segments == 1 and self._timed_out())
            )
        )
        if not wants:
            if self.mode is not TriggerMode.FREE and self._timed_out(0.4):
                self.engine.set_state(RunState.ARMED)
            return
        if now < self.due and not self.force and self.segments == 1:
            return
        span = self.before + self.after
        began = time.perf_counter()
        while time.perf_counter() - began < 0.05:
            end = ring.end
            start = ring.contiguous_start(end - 1) if end else 0
            if end - start < span and start > ring.first:
                start, end = ring.contiguous_start(start - 1), start  # the previous burst block
            if self.segments > 1 and self.segment and not self.force:
                # Free-running segments follow each other without a gap.
                begin = max(start, self._segment_end)
            else:
                begin = end - span
            if begin < start or begin + span > end or begin + span == self._segment_end:
                return  # not enough data, or none that have not been shown yet
            record = self._shoot(float(begin + self.before), False)
            if record is None:
                return
            self._segment_end = begin + span
            begun = time.perf_counter()
            traces = self._traces(record)
            self._note_cost(begun)
            if self.pad:
                cut = slice(self.pad, -self.pad)
                traces = {
                    n: replace(tr, y=tr.y[cut], t0=tr.t0 + self.pad * tr.dt) for n, tr in traces.items()
                }
            self.force = False
            last = self.single or (self.segments > 1 and self._is_last())
            self._show(record, traces, to_consumer=not self.single)
            if last:
                self.engine.finish()
            if last or self.segments == 1:
                return

    def _timed_out(self, at_least: float = 0.0) -> bool:
        """Has no trigger come for so long that the display would look frozen?"""
        if self.pending or self.candidate is not None:
            return False
        ring = self.store.ring
        now = self.store.time_of(ring.end)
        if self.last_event is None:
            # The search can only begin once the pre-trigger part is filled.
            self.last_event = (
                self.store.time_of(ring.first) + self.before / self.rate - self.plan.screen_seconds
            )
        return now - self.last_event >= max(self.timeout, at_least)

    # -- roll mode ---------------------------------------------------------------------

    def _roll(self, now: float) -> None:
        """Show the newest samples, right-aligned; the trace grows until the screen is full."""
        ring, plan, engine = self.store.ring, self.plan, self.engine
        end = ring.end
        width = math.ceil(plan.screen_seconds * self.rate - 1e-6)
        advanced = end - self.roll_end
        # Half a pixel is not worth a new frame, but a frozen display looks broken.
        step = min(width / _ROLL_STEPS, self.rate)
        if now < self.due or advanced < max(1.0, step) or end == ring.first:
            return
        start = ring.contiguous_start(end - 1)
        first = max(start, end - width - planner.MARGIN * plan.frame_decimation)
        first += (end - first) % plan.frame_decimation
        if first >= end:
            return
        begin = max(start, first - _padding(self.settings, plan, True))
        zero = end - (1.0 - plan.position) * plan.screen_seconds * self.rate
        try:
            data = ring.read_all(begin, end)
        except DataLost:
            return
        record = RawRecord(
            data,
            begin,
            plan,
            zero - self.delay,
            zero,
            False,
            self.store.time_of(zero),
            self.store.wall_time_of(zero),
            self.store.lost_before(start, first, end - first),
        )
        traces = build_traces(record, first, end, self.settings, plan, engine.calibration, roll=True)
        self.roll_end, self.shown = end, record
        frame = engine.new_frame(record, traces, self.settings, averages=1, roll=True)
        engine.deliver(frame, record, to_consumer=True, keep=False)
        self.due = now + max(1.0 / engine.roll_fps, 2.0 * (time.perf_counter() - now))
        engine.set_state(RunState.ROLL)
        engine.check_overload(self, traces)
        if self.single and end - first >= width:
            engine.finish()


class _TrackerValues(Mapping[str, float]):
    """Live view of the present DC values, without channels that have none yet."""

    def __init__(self, trackers: dict[str, DcTracker]) -> None:
        self._trackers = trackers

    def __getitem__(self, key: str) -> float:
        value = self._trackers[key].value
        if value is None:
            raise KeyError(key)
        return value

    def __iter__(self):
        return (k for k, t in self._trackers.items() if t.value is not None)

    def __len__(self) -> int:
        return sum(1 for _ in self)


# --------------------------------------------------------------------------------------
# The engine
# --------------------------------------------------------------------------------------


@dataclass
class EngineStatistics:
    """A snapshot for the status bar."""

    fps: float = 0.0  # frames per second given to the consumer
    triggers_per_second: float = 0.0  # trigger events per second of signal, after hold-off
    link_quality: float = 0.0  # received / nominal samples, 0 = unknown
    buffer_fill: float = 0.0  # share of the ring that holds data, 0..1
    backlog_s: float = 0.0  # seconds of signal that still have to be searched
    frames: int = 0  # since the last start
    triggers: int = 0
    gaps: int = 0  # losses reported by the device
    skipped_s: float = 0.0  # seconds of signal not searched because the PC was too slow
    averages: int = 0  # records in the average, envelope or equivalent-time trace
    segment: int = 0  # segments filled so far


@dataclass
class _Output:
    """One item of the queue of callbacks."""

    call: Callable[[], None]
    record: RawRecord | None = None  # set for frames: what the frame was made of


@dataclass
class _Command:
    action: Callable[[], Any]
    done: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False
    result: Any = None
    error: BaseException | None = None


def _relevant(settings: ScopeSettings, plan: AcquisitionPlan, calibration: Calibration) -> tuple[Any, Any]:
    """What a running acquisition depends on, and the part that spoils accumulated data.

    Everything else (colours, zoom, cursors, ...) may change without any effect.
    """
    channels = []
    for name in plan.channels:
        channel = to_dict(settings.channel(name))
        for key in ("color", "label", "enabled"):
            del channel[key]
        channels.append(channel)
    acquisition = to_dict(settings.acquisition)
    del acquisition["history_depth"]
    trigger = to_dict(settings.trigger)
    math_settings = to_dict(settings.math) if "MATH" in trigger["source"] else None
    signal = [{k: v for k, v in c.items() if k not in ("volts_per_div", "position_div")} for c in channels]
    scales = [ChannelScale.of(calibration, c, plan.range_of(c), plan.sample_rate) for c in plan.channels]
    everything = (channels, acquisition, trigger, math_settings, plan, scales)
    return everything, (signal, acquisition, trigger, math_settings, plan, scales)


def _trigger_key(settings: ScopeSettings, plan: AcquisitionPlan) -> tuple[Any, ...]:
    """Everything that decides at which instants of given data the trigger fires."""
    trigger = to_dict(settings.trigger)
    for key in ("position", "delay_s", "mode", "holdoff_s", "auto_timeout_s"):
        del trigger[key]
    channels = [to_dict(settings.channel(c)) for c in plan.channels]
    for channel in channels:
        for key in ("color", "label", "filter", "enabled", "deskew_s", "hw_range"):
            del channel[key]
    math_settings = to_dict(settings.math) if "MATH" in trigger["source"] else None
    return trigger, channels, math_settings, settings.trigger.mode is TriggerMode.FREE


def _plain(mode: AcqMode) -> AcqMode:
    return AcqMode.SAMPLE if mode in _ACCUMULATING else mode


def _vertical(settings: ScopeSettings, name: str) -> tuple[Any, ...]:
    """What decides about the input range of a channel."""
    c = settings.channel(name)
    return c.volts_per_div, c.position_div, c.coupling, c.probe, c.unit_per_volt, c.unit_offset, c.hw_range


def _as_applied(plan: AcquisitionPlan, applied: DeviceConfig | AcquisitionPlan) -> AcquisitionPlan:
    """``plan`` with the values that the device really uses."""
    return replace(
        plan,
        sample_rate=applied.sample_rate,
        range_ch1=applied.range_ch1,
        range_ch2=applied.range_ch2,
        block=applied.block,
    )


def _adapted(target: AcquisitionPlan, taken: AcquisitionPlan) -> AcquisitionPlan:
    """``target`` as far as it can be carried out on data taken with the plan ``taken``."""
    n = 1
    if target.mode in (AcqMode.HIRES, AcqMode.PEAK):
        n = max(1, round(taken.storage_rate / target.effective_rate))
    rate = taken.storage_rate / n
    ratio = rate / target.effective_rate
    return replace(
        target,
        sample_rate=taken.sample_rate,
        channels=taken.channels,
        range_ch1=taken.range_ch1,
        range_ch2=taken.range_ch2,
        ac_ch1=taken.ac_ch1,
        ac_ch2=taken.ac_ch2,
        block=taken.block,
        stream_decimation=taken.stream_decimation,
        frame_decimation=n,
        record_samples=max(16, math.ceil(target.record_samples * ratio)),
        pre_samples=math.ceil(target.pre_samples * ratio),
        capacity=taken.capacity,
        roll=taken.roll,
    )


class AcquisitionEngine:
    """Runs a :class:`ScopeDevice` and turns its samples into frames.

    The device must be open; opening and closing it is the business of its owner.  While
    the engine has it, all access must go through the engine: see :meth:`call_device`.
    """

    def __init__(
        self,
        on_frame: Callable[[Frame], None],
        on_state: Callable[[RunState], None],
        on_error: Callable[[Exception], None],
        *,
        trigger_finder: TriggerFinder = _find_triggers,
        math_evaluator: MathEvaluator = evaluate,
        history_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self._on_frame, self._on_state, self._on_error = on_frame, on_state, on_error
        self.trigger_finder, self.math_evaluator = trigger_finder, math_evaluator
        self.max_fps = 60.0  # frames per second for the consumer
        self.roll_fps = 25.0
        #: Records per second that averaging, envelope, equivalent time and frame taps use.
        self.max_triggers_per_second = 2000.0
        #: Samples per channel of a frame made from the stopped record.
        self.frozen_limit = 4 * 1024 * 1024
        self.history = FrameHistory(max_bytes=history_bytes)
        self.acquisition: _Acquisition | None = None  # engine thread only

        self._lock = threading.Lock()  # guards the fields down to the blank line
        self._settings = ScopeSettings()
        self._device: ScopeDevice | None = None
        self._single = False
        self._gain_limit: dict[str, int] = {}
        self._dirty = False
        self._state = RunState.DISCONNECTED
        self._plan = planner.plan(self._settings, planner.DEFAULT_CAPABILITIES)
        self._commands: deque[_Command] = deque()
        self._fault: tuple[int, DeviceError] | None = None

        self._store: _Store | None = None
        self._generation = 0  # distinguishes late callbacks of an earlier stream
        self._requested = None  # the DeviceConfig the running stream was asked for
        self._restarted = 0.0
        self._frozen: RawRecord | None = None
        self._frozen_source: tuple[ScopeDevice | None, Calibration] = (None, Calibration())
        self._relocated: tuple[Any, float, bool] | None = None
        self._outputs: deque[_Output] = deque()
        self._delivering: RawRecord | None = None
        self._stream_taps: tuple[StreamTap, ...] = ()
        self._frame_taps: tuple[Callable[[Frame], None], ...] = ()
        self._seq = 0
        self._reset_statistics()

        self._closing = False
        self._reader = threading.local()
        self._wakeup = threading.Event()
        self._thread = threading.Thread(target=self._main, name="acquisition", daemon=True)
        self._thread.start()

    # -- public: state -----------------------------------------------------------------

    @property
    def state(self) -> RunState:
        return self._state

    @property
    def running(self) -> bool:
        return self._state in (RunState.ARMED, RunState.TRIGGERED, RunState.AUTO, RunState.ROLL)

    @property
    def plan(self) -> AcquisitionPlan:
        """What the present settings lead to; updated at once by :meth:`update_settings`."""
        return self._plan

    @property
    def settings(self) -> ScopeSettings:
        """A copy of the settings given last."""
        return copy.deepcopy(self._settings)

    @property
    def device(self) -> ScopeDevice | None:
        return self._device

    @property
    def calibration(self) -> Calibration:
        return self._device.calibration if self._device else Calibration()

    @property
    def statistics(self) -> EngineStatistics:
        now = time.perf_counter()
        store, acquisition, device = self._store, self.acquisition, self._device
        shown = [t for t in tuple(self._shown_times) if t > now - 1.0]
        fps = len(shown) / max(min(1.0, now - self._statistics_since), 0.05)
        searched = [(h, d) for t, h, d in tuple(self._searched) if t > now - 1.0]
        seconds = sum(d for _, d in searched)
        result = EngineStatistics(
            fps=fps if self.running else 0.0,
            triggers_per_second=sum(h for h, _ in searched) / seconds if seconds > 0 else 0.0,
            link_quality=device.throughput if device and self.running else 0.0,
            frames=self._frames,
            triggers=self._triggers,
            skipped_s=self._skipped,
        )
        if store:
            result.gaps = store.gaps
            result.buffer_fill = len(store.ring) / store.ring.capacity
        if acquisition:
            result.averages = acquisition.accumulator.count if acquisition.accumulator else 0
            result.segment = acquisition.segment
            if acquisition.search and store:
                result.backlog_s = max(0, store.ring.end - acquisition.search.reached) / acquisition.rate
        return result

    # -- public: control ---------------------------------------------------------------

    def set_device(self, device: ScopeDevice | None) -> None:
        """Use ``device`` from now on.  Afterwards the previous one is stopped and unused.

        The data of a stopped acquisition are kept, so that they can still be examined.
        """
        self._post(lambda: self._change_device(device), wait=10.0)

    def update_settings(self, settings: ScopeSettings) -> None:
        """Take over new settings.  Cheap; only the last one of a quick series is applied.

        The stream is restarted only if range, rate, channels, hardware coupling or block
        size change.  While stopped nothing happens until :meth:`reprocess` or :meth:`run`.
        """
        snapshot = copy.deepcopy(settings)
        with self._lock:
            for name in list(self._gain_limit):
                if _vertical(self._settings, name) != _vertical(snapshot, name):
                    del self._gain_limit[name]
            self._settings = snapshot
            self._replan()
        self.history.depth = max(snapshot.acquisition.history_depth, snapshot.acquisition.segments)
        self._wake()

    def run(self) -> None:
        """Start or continue acquiring.  Returns at once; failures go to ``on_error``."""
        self._begin(single=False)

    def single(self) -> None:
        """Arm for one acquisition (a full average, envelope or set of segments if selected)."""
        self._begin(single=True)

    def stop(self) -> None:
        """Stop and freeze the record.  When this returns, :meth:`reprocess` can be used.

        Called from a callback of the engine or of the device it takes effect as soon as
        the callback has returned.
        """
        self._post(self._stop_now, wait=5.0)

    def force_trigger(self) -> None:
        """Take a record now, as if there had been a trigger.  Starts a single if stopped."""
        if not self.running:
            self._begin(single=True)
        self._post(self._force, wait=None)

    def clear(self) -> None:
        """Start averaging, envelope and equivalent-time sampling again and empty the history."""
        self.history.clear()
        self._post(self._clear_accumulator, wait=None)

    def call_device(self, function: Callable[[ScopeDevice], T], timeout: float = 30.0) -> T:
        """Run ``function(device)`` with exclusive access and return its result.

        Every request to the scope stops its sampling, so a running stream is paused before
        and started again afterwards.  Must not be called from a stream tap.
        """
        if getattr(self._reader, "active", False):
            raise RuntimeError("call_device() must not be used in a stream tap")
        command = self._post(lambda: self._with_device(function), wait=timeout)
        if not command.done.is_set():
            command.cancelled = True
            raise DeviceError("The oscilloscope is busy.", "Try again in a moment.")
        if command.error is not None:
            raise command.error
        return command.result

    def add_stream_tap(self, tap: StreamTap) -> Callable[[], None]:
        """Call ``tap(samples, discontinuity, plan)`` for all raw samples, e.g. to record them.

        It runs on the device's reader thread and has to be quick; ``samples`` is only valid
        during the call.  A tap that raises is removed.  Returns a function that removes it.
        """
        self._stream_taps = (*self._stream_taps, tap)
        return lambda: self._remove_stream_tap(tap)

    def add_frame_tap(self, tap: Callable[[Frame], None]) -> Callable[[], None]:
        """Call ``tap(frame)`` for every trigger, not only for the frames that are displayed.

        For mask tests and statistics; limited by :attr:`max_triggers_per_second` and the
        speed of the PC.  Runs on the engine thread.  A tap that raises is removed.  Returns a
        function that removes it.
        """
        self._frame_taps = (*self._frame_taps, tap)
        return lambda: self._remove_frame_tap(tap)

    def close(self) -> None:
        """Stop everything and end the worker thread.  The device stays open."""
        self._closing = True
        self._wake()
        if threading.current_thread() is not self._thread and not getattr(self._reader, "active", False):
            self._thread.join(10.0)

    def reprocess(self) -> Frame | None:
        """The stopped record with the present settings, or None while running or without data.

        Covers everything the buffer held around the trigger (:attr:`frozen_limit` samples).
        If the trigger settings changed, t = 0 moves to the nearest event that satisfies them;
        if there is none it stays where it was and ``Frame.triggered`` is False.  In average,
        envelope and equivalent-time mode the records in the buffer are accumulated again (up to
        1000 of them, for a quarter of a second at most).
        The frame repeats the ``seq`` of the one it replaces.  Call it from any thread.
        """
        with self._lock:
            record, settings, target = self._frozen, self._settings, self._plan
        if record is None or self.running:
            return None
        return self._frozen_frame(record, settings, target)

    # -- used by the acquisition, on the engine thread ---------------------------------

    @property
    def has_frame_taps(self) -> bool:
        return bool(self._frame_taps)

    def scale(self, channel: str, plan: AcquisitionPlan) -> ChannelScale:
        return ChannelScale.of(self.calibration, channel, plan.range_of(channel), plan.sample_rate)

    def set_state(self, state: RunState) -> None:
        with self._lock:
            if state is self._state:
                return
            self._state = state
            self._outputs.append(_Output(lambda: self._on_state(state)))

    def report(self, error: Exception) -> None:
        """Tell the user about ``error``."""
        self._queue(lambda: self._on_error(error))

    def _queue(self, call: Callable[[], None], record: RawRecord | None = None) -> None:
        with self._lock:
            self._outputs.append(_Output(call, record))

    def new_frame(
        self,
        record: RawRecord,
        traces: dict[str, Trace],
        settings: ScopeSettings,
        *,
        averages: int = 1,
        roll: bool = False,
        repeat: bool = False,
    ) -> Frame:
        """``repeat`` keeps the number of the frame made from ``record`` before."""
        if not repeat:
            self._seq += 1
            record.seq = self._seq
        return Frame(
            seq=record.seq,
            traces=traces,
            sample_rate=record.plan.effective_rate,
            triggered=record.triggered,
            wall_time=record.wall_time,
            stream_time=record.stream_time,
            roll=roll,
            averages=averages,
            overrun=record.overrun,
            settings=settings,
        )

    def deliver(self, frame: Frame, record: RawRecord, *, to_consumer: bool, keep: bool) -> None:
        """Queue ``frame`` for the taps, the history (``keep``) and the consumer."""

        def output() -> None:
            for tap in self._frame_taps:
                try:
                    tap(frame)
                except Exception:
                    log.exception("a frame tap failed and is removed")
                    self._remove_frame_tap(tap)
            if keep:
                self.history.add(frame)
            if to_consumer:
                self._frames += 1
                self._shown_times.append(time.perf_counter())
                self._on_frame(frame)

        self._queue(output, record)

    def finish(self) -> None:
        """A single or segmented acquisition is complete."""
        self._halt(RunState.STOPPED)

    def check_overload(self, acquisition: _Acquisition, traces: dict[str, Trace]) -> None:
        """Choose a larger input range if a hidden DC component overloads the present one."""
        plan = acquisition.plan
        for name, trace in traces.items():
            if not (trace.clipped_low or trace.clipped_high) or not _software_ac(self._settings, plan, name):
                continue
            code = planner.next_lower_gain(plan.range_of(name))
            if code == plan.range_of(name) or self._settings.channel(name).hw_range:
                continue
            with self._lock:
                self._gain_limit[name] = code
                self._replan()

    def count_triggers(self, hits: int, seconds: float) -> None:
        self._triggers += hits
        self._searched.append((time.perf_counter(), hits, seconds))

    def count_skipped(self, seconds: float) -> None:
        self._skipped += max(0.0, seconds)

    # -- commands ----------------------------------------------------------------------

    def _post(self, action: Callable[[], Any], *, wait: float | None) -> _Command:
        """Run ``action`` on the engine thread; wait up to ``wait`` seconds for it."""
        command = _Command(action)
        if threading.current_thread() is self._thread:
            self._execute(command)
            return command
        with self._lock:
            self._commands.append(command)
        self._wake()
        # The device waits for its reader thread when it stops, so that one must not wait.
        if wait is not None and not getattr(self._reader, "active", False) and self._thread.is_alive():
            if not command.done.wait(wait):
                log.warning("the acquisition engine did not respond within %.0f s", wait)
        return command

    @staticmethod
    def _execute(command: _Command) -> None:
        if command.cancelled:
            return
        try:
            command.result = command.action()
        except Exception as exc:
            command.error = exc
            log.debug("a command of the acquisition engine failed", exc_info=True)
        finally:
            command.done.set()

    def _wake(self) -> None:
        self._wakeup.set()
        store = self._store
        if store:
            store.ring.wake()

    def _begin(self, *, single: bool) -> None:
        if self._closing:
            raise RuntimeError("the acquisition engine is closed")
        if self._device is None:
            raise DeviceNotFound("No oscilloscope is connected.", "Connect one or choose the demo device.")
        if not self.running:
            self.set_state(RunState.ROLL if self._plan.roll and not single else RunState.ARMED)
        self._post(lambda: self._start_now(single), wait=None)

    def _start_now(self, single: bool) -> None:
        if self._device is None:
            return
        rearm = self.acquisition is not None and (single or self._single)
        with self._lock:
            self._single = single
            self._replan()
        if self.acquisition is None:
            self._reset_statistics()
            self._open_stream()
        elif rearm:
            self._apply_settings(force=True)
            if single and self.acquisition is not None and self._store is not None:
                self.acquisition.start_at(self._store.ring.end)

    def _stop_now(self) -> None:
        if self.acquisition is not None:
            if self._delivering is not None:
                # Stopped by a callback because of the frame it got: that one has to stay, and
                # nothing that came later may replace it.
                self.acquisition.shown = self._delivering
                with self._lock:
                    self._outputs = deque(o for o in self._outputs if o.record is None)
            self._halt(RunState.STOPPED)
        elif self.running:
            self.set_state(RunState.STOPPED)

    def _force(self) -> None:
        if self.acquisition is not None:
            self.acquisition.force = True

    def _clear_accumulator(self) -> None:
        acquisition = self.acquisition
        if acquisition is not None and acquisition.accumulator:
            acquisition.accumulator = _Accumulator(acquisition.settings, acquisition.plan)

    def _change_device(self, device: ScopeDevice | None) -> None:
        if self.acquisition is not None:
            self._halt(RunState.STOPPED)
        with self._lock:
            self._device = device
            self._fault = None
            self._gain_limit.clear()
            self._replan()
        self.set_state(RunState.STOPPED if device else RunState.DISCONNECTED)

    def _with_device(self, function: Callable[[ScopeDevice], T]) -> T:
        device = self._device
        if device is None:
            raise DeviceNotFound("No oscilloscope is connected.")
        if self.acquisition is None:
            return function(device)
        self._generation += 1
        try:
            device.stop()
            return function(device)
        finally:
            self._open_stream()

    def _remove_stream_tap(self, tap: StreamTap) -> None:
        self._stream_taps = tuple(t for t in self._stream_taps if t is not tap)

    def _remove_frame_tap(self, tap: Callable[[Frame], None]) -> None:
        self._frame_taps = tuple(t for t in self._frame_taps if t is not tap)

    # -- worker thread -----------------------------------------------------------------

    def _main(self) -> None:
        while not self._closing:
            self._wakeup.clear()
            store = self._store
            ticket = store.ring.wakeups if store else 0
            self._run_commands()
            self._handle_fault()
            self._apply_settings()
            more = False
            if self.acquisition is not None:
                more = self._step()
            self._flush()
            if more or self._outputs:
                continue
            acquisition = self.acquisition
            if acquisition is None:
                self._wakeup.wait(None if not self._dirty else 0.02)
            elif self._store is store and store is not None:
                store.ring.wait_for(
                    store.ring.end + acquisition.quantum, acquisition.wait_seconds, ticket=ticket
                )
        self._shut_down()

    def _shut_down(self) -> None:
        if self.acquisition is not None:
            self._generation += 1
            self._stop_device()
            self.acquisition = self._store = None
            self._state = RunState.STOPPED
        self._run_commands()

    def _run_commands(self) -> None:
        while self._commands:
            self._execute(self._commands.popleft())

    def _step(self) -> bool:
        assert self.acquisition is not None
        try:
            return self.acquisition.step()
        except DataLost:
            log.debug("data were overwritten before they could be processed")
        except Exception as exc:
            log.exception("processing failed")
            if repr(exc) != self._last_failure:  # once, not sixty times per second
                self.report(exc)
            self._last_failure = repr(exc)
            if self.acquisition is not None:
                self.acquisition.due = time.perf_counter() + 0.1
        return False

    def _flush(self) -> None:
        """Run the queued callbacks."""
        while self._outputs:
            output = self._outputs.popleft()
            self._delivering = output.record
            try:
                output.call()
            except Exception:
                log.exception("a callback of the acquisition engine failed")
            finally:
                self._delivering = None

    # -- stream ------------------------------------------------------------------------

    def _capabilities(self) -> Capabilities:
        return self._device.capabilities if self._device else planner.DEFAULT_CAPABILITIES

    def _replan(self) -> None:
        """Derive the plan from the settings.  The caller holds the lock."""
        self._plan = planner.plan(
            self._settings, self._capabilities(), single=self._single, gain_limit=self._gain_limit
        )
        self._dirty = True

    def _apply_settings(self, *, force: bool = False) -> None:
        """Bring the running acquisition in line with the settings, with the least effort."""
        if not (self._dirty or force) or self.acquisition is None or self._store is None:
            self._dirty = False
            return
        with self._lock:
            settings, plan = self._settings, self._plan
            restart = plan.device_config != self._requested
            if restart and not force and time.perf_counter() - self._restarted < 0.05:
                return  # a knob is being turned: wait for the next position
            self._dirty = False
        old = self.acquisition
        if restart:
            self._open_stream()
            return
        plan = _as_applied(plan, old.plan)
        store = self._store
        everything, signal = _relevant(settings, plan, self.calibration)
        if everything == old.key and not force:
            old.settings = settings
            return
        if plan.stream_decimation != old.plan.stream_decimation or plan.capacity > store.ring.capacity:
            self._store = _Store(plan, begin=store.time_of(store.ring.end))
            self._enter(settings, plan)
            return
        new = self._make_acquisition(settings, plan)
        new.continue_from(old)
        if signal == old.signal_key and not force:
            new.accumulator = old.accumulator
        self.acquisition = new

    def _make_acquisition(self, settings: ScopeSettings, plan: AcquisitionPlan) -> _Acquisition:
        assert self._store is not None
        single = self._single or settings.trigger.mode is TriggerMode.SINGLE
        return _Acquisition(self, self._store, settings, plan, single)

    def _enter(self, settings: ScopeSettings, plan: AcquisitionPlan) -> None:
        self.acquisition = self._make_acquisition(settings, plan)
        self.acquisition.start_at(0)
        if (self._state is RunState.ROLL) != plan.roll or not self.running:
            self.set_state(RunState.ROLL if plan.roll else RunState.ARMED)

    def _open_stream(self) -> None:
        """Configure the device for the present plan and start it."""
        device = self._device
        assert device is not None
        with self._lock:
            settings, plan = self._settings, self._plan
            self._dirty = False
        self._generation += 1
        generation = self._generation
        self._last_failure = ""
        try:
            if device.streaming:
                device.stop()
            self._requested = plan.device_config
            applied = device.configure(plan.device_config)
            plan = _as_applied(plan, applied)
            self._store = _Store(plan)
            self._enter(settings, plan)
            device.start(
                lambda samples, discontinuity: self._receive(generation, samples, discontinuity),
                lambda error: self._device_failed(generation, error),
            )
            self._frozen = None
        except Exception as exc:
            if not isinstance(exc, DeviceError):
                log.exception("the device could not be started")
                exc = DeviceError(f"The oscilloscope could not be started: {exc}")
            self._fail(exc)
        self._restarted = time.perf_counter()

    def _receive(self, generation: int, samples: np.ndarray, discontinuity: bool) -> None:
        """``on_data`` of the device, on its reader thread."""
        store = self._store
        if generation != self._generation or store is None:
            return
        self._reader.active = True
        try:
            store.append(samples, discontinuity)
            for tap in self._stream_taps:
                try:
                    tap(samples, discontinuity, store.plan)
                except Exception:
                    log.exception("a stream tap failed and is removed")
                    self._remove_stream_tap(tap)
        finally:
            self._reader.active = False

    def _device_failed(self, generation: int, error: DeviceError) -> None:
        """``on_error`` of the device; may run on any thread."""
        with self._lock:
            if generation == self._generation and self._fault is None:
                self._fault = generation, error
        self._wake()

    def _handle_fault(self) -> None:
        with self._lock:
            fault, self._fault = self._fault, None
        if fault and fault[0] == self._generation and self.acquisition is not None:
            self._fail(fault[1])

    def _fail(self, error: DeviceError) -> None:
        """End the acquisition because of ``error`` and tell the user once."""
        state = RunState.DISCONNECTED if isinstance(error, DeviceDisconnected) else RunState.ERROR
        self._halt(state)
        self.report(error)

    def _stop_device(self) -> None:
        if self._device is None:
            return
        try:
            self._device.stop()
        except Exception:
            log.exception("stopping the device failed")

    def _halt(self, state: RunState) -> None:
        """Stop the stream, keep the raw data, and show all of them if that makes sense."""
        acquisition = self.acquisition
        self._generation += 1
        self._stop_device()
        self.acquisition = None
        if acquisition is not None:
            try:
                self._keep(acquisition)
            except Exception:
                log.exception("the stopped record could not be processed")
        self._store = None
        with self._lock:
            self._single = False
            self._replan()
            self._dirty = False
        self.set_state(state)

    def _keep(self, acquisition: _Acquisition) -> None:
        """Freeze the data of an ending acquisition and show all of them, not only the screen.

        An average or a segment stays on the display as it is.
        """
        frozen = self._freeze(acquisition)
        if frozen is None:
            return
        settings, plan = acquisition.settings, acquisition.plan
        # The event on the display is the right one until the trigger settings change.
        self._relocated = _trigger_key(settings, plan), frozen.trigger, frozen.triggered
        self._frozen, self._frozen_source = frozen, (self._device, self.calibration)
        accumulated = acquisition.accumulator is not None and acquisition.accumulator.count > 0
        if acquisition.shown is not None and acquisition.segments == 1 and not accumulated:
            # Filtering a long record takes a while; stop() does not have to wait for that.
            plan = replace(plan, mode=_plain(plan.mode))
            self._queue(lambda: self._show_frozen(frozen, settings, plan), frozen)

    def _show_frozen(self, record: RawRecord, settings: ScopeSettings, plan: AcquisitionPlan) -> None:
        if self._frozen is record:  # else a new acquisition has begun in the meantime
            frame = self._frozen_frame(record, settings, plan)
            self._frames += 1
            self._on_frame(frame)

    # -- the stopped record ------------------------------------------------------------

    def _freeze(self, acquisition: _Acquisition) -> RawRecord | None:
        """Copy the data around the last frame out of the ring: as much as there is."""
        ring, shown, plan = acquisition.store.ring, acquisition.shown, acquisition.plan
        if ring.end == ring.first:
            return shown
        if shown is None:
            # No frame yet, but the data may show the user why there was no trigger.
            end = ring.end
            zero = float(max(ring.first, end - acquisition.after))
            shown = RawRecord(
                np.empty((ring.channels, 0)),
                end - 1,
                plan,
                zero - acquisition.delay,
                zero,
                False,
                acquisition.store.time_of(zero),
                acquisition.store.wall_time_of(zero),
            )
        elif shown.start < ring.first:
            return shown  # overwritten since; the copy made for the frame is all there is
        begin, end = ring.contiguous_start(shown.start), ring.contiguous_from(shown.start)
        limit = max(self.frozen_limit * plan.frame_decimation, shown.end - shown.start)
        limit = min(limit, ring.capacity)
        spare = max(0, limit - (shown.end - shown.start))
        first = max(begin, shown.start - spare // 2)
        last = min(end, first + limit)
        first = max(begin, last - limit)
        return replace(shown, data=ring.read_all(first, last), start=first)

    def _frozen_calibration(self) -> Calibration:
        """That of the device the stopped record is from, even if it has been unplugged since.

        As long as the device is there, a new calibration also corrects the stopped record.
        """
        device, calibration = self._frozen_source
        return self.calibration if device is self._device else calibration

    def _frozen_frame(self, record: RawRecord, settings: ScopeSettings, target: AcquisitionPlan) -> Frame:
        plan = _adapted(target, record.plan)
        rate, calibration = plan.storage_rate, self._frozen_calibration()
        averages = 1
        if record.plan.roll:
            zero = record.end - (1.0 - plan.position) * plan.screen_seconds * rate
            record = replace(record, zero=zero, stream_time=record.stream_time + (zero - record.zero) / rate)
            start = record.start + (record.end - record.start) % plan.frame_decimation
            traces = build_traces(record, start, record.end, settings, plan, calibration, roll=True)
        else:
            record = self._relocate(record, settings, plan)
            accumulated = None
            if plan.mode in _ACCUMULATING and settings.acquisition.segments <= 1:
                accumulated = self._accumulate_again(record, settings, plan)
            if accumulated and accumulated.count:
                traces, averages = accumulated.output(settings), accumulated.count
            else:
                n = plan.frame_decimation
                first = record.start + (math.floor(record.zero) - record.start) % n
                traces = build_traces(record, first, record.end, settings, plan, calibration)
        frame = self.new_frame(
            record, traces, settings, averages=averages, roll=record.plan.roll, repeat=True
        )
        frame.sample_rate = plan.effective_rate
        return frame

    def _search_frozen(
        self, record: RawRecord, settings: ScopeSettings, plan: AcquisitionPlan, begin: int, end: int
    ) -> np.ndarray:
        """All trigger events between two samples of a stopped record."""
        search = TriggerSearch(
            replace(plan, capacity=3 * record.data.shape[1] + 3),
            settings,
            self._frozen_calibration(),
            finder=self.trigger_finder,
            evaluator=self.math_evaluator,
            dc=self._mean_volts(record) | record.dc,
        )
        if not search.available:
            return np.empty(0)
        search.reset(max(begin, record.start), record.start)
        found, end = [np.empty(0)], min(end, record.end)
        while search.position < end:
            found.append(search.advance(record, end, final=True))
        return np.concatenate(found)

    def _mean_volts(self, record: RawRecord) -> dict[str, float]:
        """Mean of every channel over the whole record, from at most a million samples."""
        plan, step = record.plan, 1 + record.data.shape[1] // 1_000_003
        calibration = self._frozen_calibration()
        return {
            c: float(
                to_volts(
                    record.data[_column(plan, c), ::step],
                    ChannelScale.of(calibration, c, plan.range_of(c), plan.sample_rate),
                ).mean()
            )
            for c in plan.channels
            if record.data.shape[1]
        }

    def _relocate(self, record: RawRecord, settings: ScopeSettings, plan: AcquisitionPlan) -> RawRecord:
        """Move t = 0 to the event nearest to the present one that fits the trigger settings."""
        rate, key = plan.storage_rate, _trigger_key(settings, plan)
        cached = self._relocated
        if cached is None or cached[0] != key:
            trigger, triggered = record.trigger, record.triggered
            if settings.trigger.mode is not TriggerMode.FREE:
                try:
                    trigger, triggered = self._nearest_event(record, settings, plan)
                except Exception as exc:
                    log.warning("trigger search in the stopped record failed: %s", exc)
                    triggered = False
            cached = self._relocated = key, trigger, triggered
        _, trigger, triggered = cached
        zero = trigger + plan.delay_s * rate
        moved = (zero - record.zero) / rate
        return replace(
            record,
            trigger=trigger,
            zero=zero,
            triggered=triggered,
            stream_time=record.stream_time + moved,
            wall_time=record.wall_time + moved,
        )

    def _nearest_event(
        self, record: RawRecord, settings: ScopeSettings, plan: AcquisitionPlan
    ) -> tuple[float, bool]:
        old, reach = record.trigger, max(1 << 16, plan.stored_record)
        calibration = self._frozen_calibration()
        centre = min(max(round(old), record.start), record.end)
        while True:
            begin, end = centre - reach, centre + reach
            hits = self._search_frozen(record, settings, plan, begin, end)
            if len(hits):
                nearest = float(hits[np.argmin(np.abs(hits - old))])
                at = math.floor(nearest)
                first, last = max(at - 20, record.start), min(at + 22, record.end)
                return _refine(record, first, last, nearest, settings, plan, calibration, record.dc), True
            if begin <= record.start and end >= record.end:
                return old, False
            reach *= 4

    def _accumulate_again(
        self, record: RawRecord, settings: ScopeSettings, plan: AcquisitionPlan
    ) -> _Accumulator | None:
        """Average, envelope or equivalent-time sampling over the events in a stopped record."""
        if settings.trigger.mode is TriggerMode.FREE or not record.triggered:
            return None
        pad = SHIFT_TAPS if plan.mode is AcqMode.AVERAGE else 0
        before, after = plan.stored_pre + pad, plan.stored_record - plan.stored_pre + pad
        delay = plan.delay_s * plan.storage_rate
        hits = self._search_frozen(record, settings, plan, record.start, record.end)
        hits = hits[
            (np.floor(hits + delay) - before >= record.start) & (np.ceil(hits + delay) + after <= record.end)
        ]
        accumulator, calibration = _Accumulator(settings, plan), self._frozen_calibration()
        begun = time.perf_counter()
        for trigger in hits[-1000:]:
            at = math.floor(trigger)
            first, last = max(at - 20, record.start), min(at + 22, record.end)
            zero = (
                _refine(record, first, last, float(trigger), settings, plan, calibration, record.dc) + delay
            )
            base = round(zero) if plan.mode is AcqMode.ENVELOPE else math.floor(zero)
            if base - before < record.start or base + after > record.end:
                continue
            here = replace(record, zero=zero)
            traces = build_traces(here, base - before, base + after, settings, plan, calibration)
            accumulator.add(traces, zero - math.floor(zero))
            if time.perf_counter() - begun > 0.25:
                break
        return accumulator

    # -- statistics --------------------------------------------------------------------

    def _reset_statistics(self) -> None:
        self._statistics_since = time.perf_counter()
        self._shown_times: deque[float] = deque(maxlen=256)
        self._searched: deque[tuple[float, int, float]] = deque(maxlen=1024)
        self._frames = self._triggers = 0
        self._skipped = 0.0
        self._last_failure = ""
