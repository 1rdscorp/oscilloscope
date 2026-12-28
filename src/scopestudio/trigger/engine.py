# SPDX-License-Identifier: GPL-3.0-or-later
"""Software trigger: finds the instants at which a trigger condition becomes true.

When each type fires (all positions are interpolated between samples):

==========  ===========================================================================
Edge        at the crossing of ``level``
Pulse       at the edge that ends a pulse of the right width, for every condition
Runt        when the pulse returns through the level it crossed first
Window      at the boundary that is crossed on the way in or out
Slope       when the transition reaches the second level
Timeout     ``time_min`` after an edge that no other edge has followed since
Interval    at the second of two like edges
Nth edge    at the Nth edge of the chosen slope after a pause longer than ``time_min``
Pattern     at the edge that makes the pattern true; for ``pattern_entry=False`` at the
            one that ends it, if it had been true for the right time
Video       at the leading edge of a sync pulse, see :mod:`.video`
Serial      at the end of the matching protocol element, see :mod:`.serial`
==========  ===========================================================================

``<``, ``>`` and ``=`` compare with ``time_min``; "in" and "out" use ``time_min`` and
``time_max``.  ``>`` with ``time_min = 0`` therefore means "any duration", which is how the
optional time condition of runt and pattern triggers is switched off.

A pulse, interval or pattern that had begun before the record did has an unknown duration.
It fires only if the visible part alone already settles the condition.

The search is lazy and exact: its hits are those of a search through the whole record that
lie in ``[start, stop)``.  Samples before ``start`` supply the context (how long has this
pulse lasted?), samples after ``stop`` confirm crossings just before it.  Only video positions
may differ by some ten nanoseconds, because sync level and edges are measured in the vicinity.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from ..core.types import (
    Slope,
    TimeCondition,
    TriggerCoupling,
    TriggerMode,
    TriggerSettings,
    TriggerType,
)
from ..core.units import format_compact, format_si
from .conditioning import ConditionedSignal, EdgeTrack, schmitt
from .serial import serial_search
from .video import video_search

__all__ = ["TriggerInput", "describe", "find_triggers", "hysteresis_width", "level_50_percent", "schmitt"]

#: Smallest total hysteresis with noise reject, in divisions.
NOISE_REJECT_MIN_DIV = 0.6
#: Total hysteresis in ADC steps below which the noise of a quiet input would trigger.
NOISE_STEPS = 8

_TWO_LEVELS = (TriggerType.WINDOW, TriggerType.RUNT, TriggerType.SLOPE)
_FIRST_SPAN = 1 << 16
_NONE = np.empty(0)

#: ``evaluate(end)`` returns all hits before sample ``end``; hits before ``start`` may be
#: among them and may be incomplete.
_Evaluate = Callable[[int], np.ndarray]


@dataclass
class TriggerInput:
    """What the trigger looks at: conditioned traces of equal length in channel units."""

    signals: dict[str, np.ndarray]  # any subset of CH1 / CH2 / MATHn
    dt: float  # seconds
    volts_per_div: dict[str, float]  # channel units per division, for the hysteresis
    #: Reduce the hysteresis to half the peak-to-peak value of a signal that is too small for
    #: it, but not below the noise if ``lsb`` is known.  Only for complete records: of a longer
    #: signal the result would depend on how it was cut into pieces.
    adapt_hysteresis: bool = True
    #: For a signal that lies inside the hysteresis band from its first sample on: the value
    #: (after coupling) that it had outside the band last, if that is known.
    before: dict[str, float] = field(default_factory=dict)
    #: Channel units per ADC step, if known: tells what is only noise.
    lsb: dict[str, float] = field(default_factory=dict)


def find_triggers(
    inp: TriggerInput,
    s: TriggerSettings,
    *,
    start: int = 0,
    stop: int | None = None,
    max_hits: int | None = None,
) -> np.ndarray:
    """Ascending float64 sample positions ``p`` with ``start <= p < stop``.

    With ``max_hits`` the search ends as soon as that many hits are known.  A source that is
    not among the signals gives no hits, like a trigger on a channel that is switched off.
    """
    if not inp.dt > 0:
        raise ValueError(f"sample interval must be positive, not {inp.dt}")
    n = min((len(y) for y in inp.signals.values()), default=0)
    start = max(0, int(start))
    stop = n if stop is None else min(n, int(stop))
    if stop <= start or (max_hits is not None and max_hits <= 0):
        return _NONE.copy()
    search = _Search(inp, _with_enums(s), start, n)
    evaluate, span = _prepare(search)
    if evaluate is None:
        return _NONE.copy()
    while True:
        end = stop if max_hits is None else min(stop, start + span)
        hits = evaluate(end)
        hits = hits[(hits >= start) & (hits < end)]
        if end == stop or len(hits) >= max_hits:
            return hits[:max_hits].astype(np.float64)
        span *= 4


# --------------------------------------------------------------------------------------
# Shared parts
# --------------------------------------------------------------------------------------


def _with_enums(s: TriggerSettings) -> TriggerSettings:
    """Scripts may have assigned plain strings; ValueError if one of them is no valid choice."""
    return replace(
        s,
        type=TriggerType(s.type),
        mode=TriggerMode(s.mode),
        slope=Slope(s.slope),
        coupling=TriggerCoupling(s.coupling),
        condition=TimeCondition(s.condition),
    )


def hysteresis_width(s: TriggerSettings, units_per_div: float) -> float:
    """Total hysteresis in channel units that the settings ask for.

    Triggers with two levels use at most half the distance of the levels, because bands that
    overlapped would let one level's edges overtake the other's.
    """
    divisions = max(0.0, s.hysteresis_div)
    if s.coupling is TriggerCoupling.NOISE_REJECT:
        divisions = max(2.0 * divisions, NOISE_REJECT_MIN_DIV)
    width = divisions * abs(units_per_div)
    return min(width, 0.5 * abs(s.level - s.level2)) if s.type in _TWO_LEVELS else width


class _Search:
    """One call of :func:`find_triggers`: the inputs, and the signals after coupling."""

    def __init__(self, inp: TriggerInput, s: TriggerSettings, start: int, n: int) -> None:
        self.inp, self.s, self.start, self.n = inp, s, start, n
        self._signals: dict[str, ConditionedSignal] = {}

    def signal(self, key: str) -> ConditionedSignal | None:
        if key not in self.inp.signals:
            return None
        if key not in self._signals:
            y = np.asarray(self.inp.signals[key])[: self.n]
            self._signals[key] = ConditionedSignal(y, self.inp.dt, self.s.coupling)
        return self._signals[key]

    def hysteresis(self, key: str) -> float:
        """Total hysteresis in channel units; see :attr:`TriggerInput.adapt_hysteresis`."""
        wanted = hysteresis_width(self.s, self.inp.volts_per_div.get(key, 0.0))
        if not self.inp.adapt_hysteresis:
            return wanted
        signal = self.signal(key)
        assert signal is not None
        if self.s.coupling is TriggerCoupling.LF_REJECT:
            # What the filter leaves of a slow signal is noise.  Measured by that, even noise
            # would be a signal worth triggering on.
            signal = ConditionedSignal(self.inp.signals[key][: self.n], self.inp.dt)
        smallest = NOISE_STEPS * self.inp.lsb.get(key, 0.0)
        return min(wanted, max(0.5 * signal.span(2.0 * wanted, self.start), smallest))

    def track(self, key: str, level: float, hysteresis: float, look_back: float = 0.0) -> EdgeTrack:
        """Edges of a signal, known from ``look_back`` samples before the search on."""
        signal = self.signal(key)
        assert signal is not None
        origin = self.start - math.ceil(min(look_back, self.start))
        return EdgeTrack(signal, level, hysteresis, origin, self.inp.before.get(key))

    def samples(self, seconds: float) -> float:
        return max(0.0, seconds) / self.inp.dt


class _Duration:
    """The time condition of a trigger in units of samples."""

    def __init__(self, search: _Search) -> None:
        s = search.s
        self.condition = s.condition
        self.time = search.samples(s.time_min)
        self.low, self.high = sorted((self.time, search.samples(s.time_max)))

    @property
    def look_back(self) -> float:
        """Anything that has lasted this long needs no exact duration."""
        two = self.condition in (TimeCondition.INSIDE, TimeCondition.OUTSIDE)
        return 1.05 * (self.high if two else self.time) + 2.0

    def met(self, width: np.ndarray, at_least: np.ndarray | None = None) -> np.ndarray:
        """Which widths satisfy the condition; ``at_least`` marks those that are lower bounds."""
        eps = 1e-6  # keeps rounding errors of the interpolation off the inclusive limits
        if self.condition is TimeCondition.GREATER:
            return width > self.time
        if self.condition is TimeCondition.OUTSIDE:
            above = width > self.high + eps
            below = width < self.low - eps
            return above | (below if at_least is None else below & ~at_least)
        if self.condition is TimeCondition.LESS:
            ok = width < self.time
        elif self.condition is TimeCondition.EQUAL:
            ok = np.abs(width - self.time) <= max(0.05 * self.time, 1.0) + eps
        else:
            ok = (width >= self.low - eps) & (width <= self.high + eps)
        return ok if at_least is None else ok & ~at_least


def _slope_mask(track: EdgeTrack, slope: Slope) -> np.ndarray:
    """Which edges of ``track`` have the given direction."""
    mask = np.ones(len(track.positions), bool)
    if slope is not Slope.EITHER:
        mask[1 if (slope is Slope.RISING) != track.initial else 0 :: 2] = False
    return mask


def _since(positions: np.ndarray, step: int, known_from: float) -> tuple[np.ndarray, np.ndarray]:
    """Distance of every position from the one ``step`` places earlier.

    The first ``step`` have no known predecessor; they get the distance from ``known_from``
    and are marked in the second result as lower bounds.
    """
    previous = np.concatenate((np.full(min(step, len(positions)), float(known_from)), positions[:-step]))
    at_least = np.arange(len(positions)) < step
    return positions - previous, at_least


# --------------------------------------------------------------------------------------
# Trigger types with one level
# --------------------------------------------------------------------------------------


def _edge(search: _Search) -> _Evaluate:
    s = search.s
    track = search.track(s.source, s.level, search.hysteresis(s.source))

    def evaluate(end: int) -> np.ndarray:
        track.settle(end)
        return track.positions[_slope_mask(track, s.slope)]

    return evaluate


def _pulse(search: _Search) -> _Evaluate:
    s, duration = search.s, _Duration(search)
    track = search.track(s.source, s.level, search.hysteresis(s.source), duration.look_back)
    # A positive pulse ends with a falling edge.
    ending = {Slope.RISING: Slope.FALLING, Slope.FALLING: Slope.RISING}.get(s.slope, Slope.EITHER)

    def evaluate(end: int) -> np.ndarray:
        track.settle(end)
        width, at_least = _since(track.positions, 1, track.known_from)
        return track.positions[_slope_mask(track, ending) & duration.met(width, at_least)]

    return evaluate


def _interval(search: _Search) -> _Evaluate:
    s, duration = search.s, _Duration(search)
    track = search.track(s.source, s.level, search.hysteresis(s.source), duration.look_back)

    def evaluate(end: int) -> np.ndarray:
        track.settle(end)
        # Every second edge has the same direction.
        width, at_least = _since(track.positions, 2, track.known_from)
        return track.positions[_slope_mask(track, s.slope) & duration.met(width, at_least)]

    return evaluate


def _timeout(search: _Search) -> _Evaluate:
    s = search.s
    wait = search.samples(s.time_min)
    track = search.track(s.source, s.level, search.hysteresis(s.source), wait + 2.0)

    def evaluate(end: int) -> np.ndarray:
        track.settle(end)
        edges = track.positions
        fires = edges + wait
        following = np.append(edges[1:], math.inf)
        # The level is only known to have lasted up to the last sample.
        quiet = (following > fires) & (fires <= search.n - 1)
        return fires[quiet & _slope_mask(track, s.slope)]

    return evaluate


def _nth_edge(search: _Search) -> _Evaluate:
    s = search.s
    pause, nth = search.samples(s.time_min), max(1, int(s.nth))
    track = search.track(s.source, s.level, search.hysteresis(s.source), pause + 2.0)

    def burst_known() -> bool:
        """Is it settled how many edges of the current burst came before the search?"""
        before = track.positions < search.start
        gaps, _ = _since(track.positions, 1, track.known_from)
        return bool(np.any(before & (gaps > pause)) or np.sum(before & _slope_mask(track, s.slope)) >= nth)

    while not burst_known() and track.extend_back():
        pass

    def evaluate(end: int) -> np.ndarray:
        track.settle(end)
        edges = track.positions
        gaps, _ = _since(edges, 1, track.known_from)
        counted = _slope_mask(track, s.slope)
        total = np.cumsum(counted)
        first = np.flatnonzero(gaps > pause)  # first edge of each burst
        burst = np.searchsorted(first, np.arange(len(edges)), side="right") - 1
        hit = counted & (burst >= 0)
        before_burst = (total - counted)[first]
        hit[hit] = (total[hit] - before_burst[burst[hit]]) == nth
        return edges[hit]

    return evaluate


# --------------------------------------------------------------------------------------
# Trigger types with two levels
# --------------------------------------------------------------------------------------


def _two_levels(search: _Search) -> tuple[EdgeTrack, EdgeTrack]:
    s = search.s
    low, high = sorted((s.level, s.level2))
    hysteresis = search.hysteresis(s.source)
    return search.track(s.source, low, hysteresis), search.track(s.source, high, hysteresis)


def _know_origin(low: EdgeTrack, high: EdgeTrack, start: int) -> None:
    """If the signal is between the levels at ``start``, find out where it came from."""
    if high.state_at(start) or not low.state_at(start):
        return
    while not (low.has_edge_before(start) or high.has_edge_before(start)):
        if not (low.extend_back() | high.extend_back()):
            return
    last = max(t.positions[t.positions < start][-1] for t in (low, high) if t.has_edge_before(start))
    low.cover(last)
    high.cover(last)


def _runt(search: _Search) -> _Evaluate:
    s, duration = search.s, _Duration(search)
    low, high = _two_levels(search)
    _know_origin(low, high, search.start)

    def runts(track: EdgeTrack, other: EdgeTrack, back: Slope) -> np.ndarray:
        """Excursions through the level of ``track`` that never reached the other level."""
        edges = track.positions
        others_before = np.searchsorted(other.positions, edges)
        # The first edge is left out: how that excursion began is not known.
        missed = np.zeros(len(edges), bool)
        missed[1:] = others_before[1:] == others_before[:-1]
        return edges[missed & _slope_mask(track, back) & duration.met(np.diff(edges, prepend=0.0))]

    def evaluate(end: int) -> np.ndarray:
        low.settle(end)
        high.settle(end)
        found = []
        if s.slope is not Slope.FALLING:
            found.append(runts(low, high, Slope.FALLING))
        if s.slope is not Slope.RISING:
            found.append(runts(high, low, Slope.RISING))
        return np.sort(np.concatenate(found))

    return evaluate


def _slope(search: _Search) -> _Evaluate:
    s, duration = search.s, _Duration(search)
    low, high = _two_levels(search)
    _know_origin(low, high, search.start)

    def transitions(first: EdgeTrack, second: EdgeTrack, direction: Slope) -> np.ndarray:
        """Ends of complete transitions through the level of ``first``, then of ``second``."""
        if not first.positions.size:
            return _NONE
        ends = second.positions
        before = np.concatenate(([-math.inf], ends[:-1]))
        k = np.searchsorted(first.positions, ends, side="right") - 1
        begins = first.positions[np.maximum(k, 0)]
        # Without the third condition a ripple around the second level would count again.
        whole = _slope_mask(second, direction) & (k >= 0) & (before < begins)
        return ends[whole & duration.met(ends - begins)]

    def evaluate(end: int) -> np.ndarray:
        low.settle(end)
        high.settle(end)
        found = []
        if s.slope is not Slope.FALLING:
            found.append(transitions(low, high, Slope.RISING))
        if s.slope is not Slope.RISING:
            found.append(transitions(high, low, Slope.FALLING))
        return np.sort(np.concatenate(found))

    return evaluate


@dataclass
class _Condition:
    """Boolean combination of two comparator outputs as a function of time."""

    changes: np.ndarray  # positions at which it changes
    becomes: np.ndarray  # its value from there on
    known_from: int


def _combine(a: EdgeTrack, b: EdgeTrack, test: Callable[..., np.ndarray]) -> _Condition:
    known_from = max(a.known_from, b.known_from)
    times = np.union1d(a.positions, b.positions)
    times = times[times > known_from]
    value = test(a.state_at(times), b.state_at(times))
    before = np.concatenate(([bool(test(a.state_at(known_from), b.state_at(known_from)))], value[:-1]))
    changed = value != before[: len(value)]
    return _Condition(times[changed], value[changed], known_from)


def _window(search: _Search) -> _Evaluate:
    s = search.s
    low, high = _two_levels(search)

    def evaluate(end: int) -> np.ndarray:
        low.settle(end)
        high.settle(end)
        inside = _combine(low, high, lambda above_low, above_high: above_low & ~above_high)
        return inside.changes[inside.becomes == s.window_enter]

    return evaluate


# --------------------------------------------------------------------------------------
# Pattern
# --------------------------------------------------------------------------------------


def _pattern(search: _Search) -> _Evaluate | None:
    s, duration = search.s, _Duration(search)
    terms = [
        (key, term, level)
        for key, term, level in (
            ("CH1", s.pattern_ch1.strip().upper()[:1], s.level_ch1),
            ("CH2", s.pattern_ch2.strip().upper()[:1], s.level_ch2),
        )
        if term in ("H", "L", "R", "F")
    ]
    if not terms or any(key not in search.inp.signals for key, _, _ in terms):
        return None
    look_back = 0.0 if s.pattern_entry else duration.look_back
    tracks = [search.track(key, level, search.hysteresis(key), look_back) for key, _, level in terms]
    # An unused channel gets the term of the other one, which changes nothing.
    a, b = tracks[0], tracks[-1]
    first, second = terms[0][1], terms[-1][1]

    def level_pattern(end: int) -> np.ndarray:
        a.settle(end)
        b.settle(end)
        true = _combine(a, b, lambda x, y: (x == (first == "H")) & (y == (second == "H")))
        if s.pattern_entry:
            return true.changes[true.becomes]
        width, at_least = _since(true.changes, 1, true.known_from)
        return true.changes[~true.becomes & duration.met(width, at_least)]

    def edge_pattern(end: int) -> np.ndarray:
        """Edges of one channel while the other one matches, or two edges within one sample."""
        a.settle(end)
        b.settle(end)
        slopes = {"R": Slope.RISING, "F": Slope.FALLING}
        if first in slopes and second in slopes:
            x = a.positions[_slope_mask(a, slopes[first])]
            y = b.positions[_slope_mask(b, slopes[second])]
            if not (x.size and y.size):
                return _NONE
            k = np.searchsorted(y, x)
            near = [y[np.clip(i, 0, len(y) - 1)] for i in (k - 1, k)]
            return np.unique(np.concatenate([np.maximum(x, m)[np.abs(x - m) <= 1.0] for m in near]))
        clock, gate = (a, b) if first in slopes else (b, a)
        slope, wanted = (slopes[first], second) if first in slopes else (slopes[second], first)
        edges = clock.positions[_slope_mask(clock, slope)]
        return edges[gate.state_at(edges) == (wanted == "H")]

    return edge_pattern if {first, second} & {"R", "F"} else level_pattern


# --------------------------------------------------------------------------------------
# Dispatch
# --------------------------------------------------------------------------------------


def _prepare(search: _Search) -> tuple[_Evaluate | None, int]:
    """The evaluation function of the trigger type and the length of the first try, samples."""
    s = search.s
    if s.type is TriggerType.PATTERN:
        return _pattern(search), _FIRST_SPAN
    if s.type is TriggerType.SERIAL:
        signals = {key: search.signal(key) for key in search.inp.signals}
        return serial_search(signals, search.inp.dt, s, lsb=search.inp.lsb), _FIRST_SPAN
    signal = search.signal(s.source)
    if signal is None:
        return None, _FIRST_SPAN
    if s.type is TriggerType.VIDEO:
        return video_search(signal, search.inp.dt, s.video_standard, s.video_line, search.start)
    if s.type in _TWO_LEVELS and s.level == s.level2:
        return None, _FIRST_SPAN
    makers = {
        TriggerType.EDGE: _edge,
        TriggerType.PULSE: _pulse,
        TriggerType.RUNT: _runt,
        TriggerType.WINDOW: _window,
        TriggerType.SLOPE: _slope,
        TriggerType.TIMEOUT: _timeout,
        TriggerType.INTERVAL: _interval,
        TriggerType.NTH_EDGE: _nth_edge,
    }
    return makers[s.type](search), _FIRST_SPAN


# --------------------------------------------------------------------------------------
# Level finder
# --------------------------------------------------------------------------------------


def level_50_percent(y: np.ndarray) -> float:
    """Middle between the low and the high state of ``y``; NaN if there are no samples.

    The histogram is split in two by Otsu's method and the medians of both parts taken as
    the states, so ringing, a skewed duty cycle and noise hardly matter.  If there are no two
    states but rare spikes on a quiet line, the result is half-way up the spikes.
    """
    y = np.asarray(y)
    if not np.issubdtype(y.dtype, np.floating):
        y = y.astype(np.float64)
    n = len(y)
    limit = 1 << 17
    if n > limit:
        # Golden-ratio steps cover the record evenly and cannot lock on to a periodic signal.
        pick = np.modf(np.arange(limit) * 0.6180339887498949)[0]
        sample = y[(pick * n).astype(np.int64)]
    else:
        sample = y
    sample = np.sort(sample[np.isfinite(sample)].astype(np.float64))
    if not sample.size:
        return math.nan
    trim = len(sample) // 1000
    core = sample[trim : len(sample) - trim]
    split = _otsu_split(core)
    if split is not None:
        lower, upper = core[:split], core[split:]
        base, top = float(np.median(lower)), float(np.median(upper))
        scatter = math.sqrt((np.var(lower) * len(lower) + np.var(upper) * len(upper)) / len(core))
        # 4.6 for a sine, 3.5 for a triangle, but only 2.2 for plain noise.
        if top - base > 2.8 * scatter:
            return 0.5 * (base + top)
    middle = float(np.median(sample))
    with np.errstate(invalid="ignore", over="ignore"):
        clean = math.isfinite(float(np.sum(y, dtype=np.float64)))
    finite = y if clean else y[np.isfinite(y)]
    low, high = float(finite.min()), float(finite.max())
    extreme = high if high - middle >= middle - low else low
    noise = 0.5 * float(np.subtract(*np.percentile(sample, (84.13, 15.87))))
    return 0.5 * (middle + extreme) if abs(extreme - middle) > 6.0 * noise else middle


def _otsu_split(ordered: np.ndarray) -> int | None:
    """Index that splits sorted values into two groups with the largest variance between them."""
    if ordered[-1] <= ordered[0]:
        return None
    n = len(ordered)
    count = np.arange(1, n)
    total = np.cumsum(ordered - ordered[0])
    below = total[:-1] / count
    above = (total[-1] - total[:-1]) / (n - count)
    return int(np.argmax(count * (n - count) * (above - below) ** 2)) + 1


# --------------------------------------------------------------------------------------
# Status line
# --------------------------------------------------------------------------------------


def _describe_time(s: TriggerSettings) -> str:
    low, high = sorted((s.time_min, s.time_max))
    if s.condition is TimeCondition.INSIDE:
        return f"{format_compact(low, 's')} \N{HORIZONTAL ELLIPSIS} {format_compact(high, 's')}"
    if s.condition is TimeCondition.OUTSIDE:
        return f"< {format_compact(low, 's')} or > {format_compact(high, 's')}"
    return f"{s.condition.value} {format_compact(s.time_min, 's')}"


def _describe_video(s: TriggerSettings) -> str:
    lines = {0: "any line", -1: "odd field", -2: "even field"}
    return f"{s.source} {s.video_standard} {lines.get(s.video_line, f'line {s.video_line}')}"


def _describe_serial(s: TriggerSettings) -> str:
    serial = s.serial
    text = f"{serial.protocol} {serial.event}".replace("_", " ")
    text = text[: len(serial.protocol)].upper() + text[len(serial.protocol) :]
    if serial.value < 0:
        return text
    text += f" = 0x{serial.value:02X}"
    return text if serial.mask in (-1, 0xFFFFFFFF) else f"{text} & 0x{serial.mask:X}"


def describe(settings: TriggerSettings, unit: str = "V") -> str:
    """One line for the status bar, e.g. ``"Edge CH1 rising 1.20 V"`` or ``"Pulse CH2 + < 5 µs"``.

    ``unit`` is the unit of the source channel.
    """
    s = _with_enums(settings)
    if s.mode is TriggerMode.FREE:
        return "Free run"

    def volts(value: float) -> str:
        return format_si(value, unit, 3)

    low, high = sorted((s.level, s.level2))
    band = f"{volts(low)} \N{HORIZONTAL ELLIPSIS} {volts(high)}"
    sign = {Slope.RISING: "+", Slope.FALLING: "-"}.get(s.slope, "+/-")
    timed = s.condition is not TimeCondition.GREATER or s.time_min > 0
    if s.type is TriggerType.EDGE:
        text = f"Edge {s.source} {s.slope.value} {volts(s.level)}"
    elif s.type is TriggerType.PULSE:
        text = f"Pulse {s.source} {sign} {_describe_time(s)}"
    elif s.type is TriggerType.RUNT:
        text = f"Runt {s.source} {sign} {band}" + (f", {_describe_time(s)}" if timed else "")
    elif s.type is TriggerType.WINDOW:
        text = f"Window {s.source} {'enter' if s.window_enter else 'leave'} {band}"
    elif s.type is TriggerType.SLOPE:
        text = f"Slope {s.source} {s.slope.value} {_describe_time(s)}, {band}"
    elif s.type is TriggerType.TIMEOUT:
        state = {Slope.RISING: "high", Slope.FALLING: "low"}.get(s.slope, "idle")
        text = f"Timeout {s.source} {state} > {format_compact(s.time_min, 's')}"
    elif s.type is TriggerType.INTERVAL:
        text = f"Interval {s.source} {s.slope.value} {_describe_time(s)}"
    elif s.type is TriggerType.NTH_EDGE:
        text = f"Edge no. {s.nth} {s.source} {s.slope.value} after {format_compact(s.time_min, 's')} idle"
    elif s.type is TriggerType.PATTERN:
        text = f"Pattern CH1={s.pattern_ch1} CH2={s.pattern_ch2} "
        text += "entry" if s.pattern_entry else "exit" + (f" {_describe_time(s)}" if timed else "")
    elif s.type is TriggerType.VIDEO:
        text = f"Video {_describe_video(s)}"
    else:
        text = f"Serial {_describe_serial(s)}"
    return text if s.coupling is TriggerCoupling.DC else f"{text}, {s.coupling.value}"
