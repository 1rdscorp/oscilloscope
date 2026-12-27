# SPDX-License-Identifier: GPL-3.0-or-later
"""Mask (limit) testing of waveforms.

A mask consists of an upper and a lower limit line over time and of any number of keep-out
polygons.  A waveform passes when it stays between the lines and out of the polygons.
Times are seconds relative to the trigger, levels are channel units.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.ndimage

from ..core.types import Trace

_FORMAT = "scopestudio-mask"
_VERSION = 1

Points = Sequence[tuple[float, float]]


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------


def points_in_polygon(x: np.ndarray, y: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Even-odd test of many points against one polygon of shape (vertices, 2)."""
    inside = np.zeros(len(x), dtype=bool)
    if len(polygon) < 3:
        return inside
    for (x0, y0), (x1, y1) in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
        if x0 == x1:
            continue
        spans = (x >= min(x0, x1)) & (x < max(x0, x1))
        inside ^= spans & (y < y0 + (x - x0) * (y1 - y0) / (x1 - x0))
    return inside


def _segments_cross(x: np.ndarray, y: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """For each line from point ``i`` to ``i + 1``: does it cross an edge of the polygon?"""
    dx, dy = np.diff(x), np.diff(y)
    hit = np.zeros(len(dx), dtype=bool)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
        ex, ey = b - a
        side_a = dx * (a[1] - y[:-1]) - dy * (a[0] - x[:-1])
        side_b = dx * (b[1] - y[:-1]) - dy * (b[0] - x[:-1])
        along = ex * (y - a[1]) - ey * (x - a[0])
        hit |= (side_a * side_b < 0) & (along[:-1] * along[1:] < 0)
    return hit


# --------------------------------------------------------------------------------------
# Result
# --------------------------------------------------------------------------------------


@dataclass
class MaskResult:
    """Outcome for one waveform.  ``valid`` False: nothing could be compared."""

    passed: bool
    valid: bool = True
    tested: int = 0  # samples inside the time span of the mask
    failed: int = 0  # samples outside the limits
    ranges: np.ndarray = field(
        default_factory=lambda: np.empty((0, 2), dtype=np.int64)
    )  # [first, last] sample
    times: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))  # the same in seconds
    margin: float = math.nan  # smallest distance to a limit line, channel units; negative = violated
    margin_time: float = math.nan  # where that is
    coverage: float = 0.0  # part of the mask's time span that the waveform covers


@dataclass
class MaskStatistics:
    """Counters over many waveforms."""

    tested: int = 0
    passed: int = 0
    failed: int = 0
    failed_samples: int = 0
    worst_margin: float = math.nan
    pass_run: int = 0  # waveforms passed since the last failure
    longest_pass_run: int = 0

    def add(self, result: MaskResult) -> None:
        """Count a result; results that compared nothing are ignored."""
        if not result.valid:
            return
        self.tested += 1
        self.failed_samples += result.failed
        if result.passed:
            self.passed += 1
            self.pass_run += 1
            self.longest_pass_run = max(self.longest_pass_run, self.pass_run)
        else:
            self.failed += 1
            self.pass_run = 0
        self.worst_margin = float(np.fmin(self.worst_margin, result.margin))

    @property
    def fail_rate(self) -> float:
        return self.failed / self.tested if self.tested else math.nan

    def reset(self) -> None:
        self.__init__()


# --------------------------------------------------------------------------------------
# Mask
# --------------------------------------------------------------------------------------


@dataclass
class Mask:
    """Limit lines ``upper(t)`` and ``lower(t)`` through common support points.

    Infinite values mean "no limit here".  ``t`` ascends; equal neighbouring times make a
    vertical step, which counts with the wider of its two values.
    """

    t: np.ndarray = field(default_factory=lambda: np.empty(0))
    upper: np.ndarray = field(default_factory=lambda: np.empty(0))
    lower: np.ndarray = field(default_factory=lambda: np.empty(0))
    polygons: list[np.ndarray] = field(default_factory=list)  # keep-out areas, (n, 2) arrays of (t, y)
    name: str = "Mask"
    unit: str = "V"

    def __post_init__(self) -> None:
        self.t = np.asarray(self.t, dtype=np.float64)
        self.upper = np.asarray(self.upper, dtype=np.float64)
        self.lower = np.asarray(self.lower, dtype=np.float64)
        self.polygons = [np.asarray(p, dtype=np.float64) for p in self.polygons]
        if not len(self.t) == len(self.upper) == len(self.lower):
            raise ValueError("t, upper and lower must have the same length")
        if len(self.t) == 1 or np.any(np.diff(self.t) < 0) or not np.isfinite(self.t).all():
            raise ValueError("the limit lines need at least two ascending times")
        if np.any(self.upper < self.lower) or np.isnan(self.upper).any() or np.isnan(self.lower).any():
            raise ValueError("the upper limit must not be below the lower limit")
        for p in self.polygons:
            if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
                raise ValueError("a polygon needs at least three points (t, y)")

    @property
    def span(self) -> tuple[float, float]:
        """Time range in which the mask says anything."""
        times = [self.t, *(p[:, 0] for p in self.polygons)]
        times = [x for x in times if len(x)]
        if not times:
            return 0.0, 0.0
        return float(min(x.min() for x in times)), float(max(x.max() for x in times))

    def limits(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(upper, lower) at the ascending times ``t``; infinite outside the support points."""
        if len(self.t) == 0:
            return np.full(len(t), np.inf), np.full(len(t), -np.inf)
        return self._line(t, self.upper, 1.0), self._line(t, self.lower, -1.0)

    def _line(self, t: np.ndarray, level: np.ndarray, sign: float) -> np.ndarray:
        """Piecewise linear limit; ``sign`` +1 for the upper line, -1 for the lower."""
        level = sign * level
        known = np.isfinite(level)
        value = np.interp(t, self.t, np.where(known, level, 0.0))
        # Samples that belong to each support point: first at or after, first after it.
        first, after = np.searchsorted(t, self.t, side="left"), np.searchsorted(t, self.t, side="right")
        for k in np.flatnonzero(~(known[1:] & known[:-1])):
            value[first[k] : after[k + 1]] = np.inf
        for k in np.flatnonzero(self.t[1:] == self.t[:-1]):
            value[first[k] : after[k]] = max(level[k], level[k + 1])
        value[: first[0]] = np.inf
        value[after[-1] :] = np.inf
        return sign * value

    def test(self, trace: Trace) -> MaskResult:
        """Compare a waveform with the mask.

        A trace with an envelope (peak detect) is tested with its extremes.  Lines between
        samples count for polygons, so a steep edge cannot jump across a narrow area.
        Invalid samples (NaN) are skipped.
        """
        start, stop = self.span
        if stop <= start or len(trace.y) == 0 or trace.dt <= 0:
            return MaskResult(passed=False, valid=False)
        # One more sample on each side: a line may cross a polygon between two samples.
        part = trace.slice(start - trace.dt, stop + trace.dt)
        first = round((part.t0 - trace.t0) / trace.dt)
        t = part.t
        y = np.asarray(part.y, dtype=np.float64)
        high = y if part.y_max is None else np.asarray(part.y_max, dtype=np.float64)
        low = y if part.y_min is None else np.asarray(part.y_min, dtype=np.float64)
        usable = np.isfinite(high) & np.isfinite(low)
        if not usable.all():
            high, low = np.where(usable, high, 0.0), np.where(usable, low, 0.0)
        slack = 1e-6 * trace.dt
        tested = int(np.sum(usable & (t >= start - slack) & (t <= stop + slack)))
        enclosed = usable.sum() >= 2 and t[0] <= start and t[-1] >= stop
        if tested == 0 and not enclosed:
            return MaskResult(passed=False, valid=False)

        upper, lower = self.limits(t)
        distance = np.where(usable, np.minimum(upper - high, low - lower), np.inf)
        # Interpolating the limits rounds; the waveform a mask came from must pass it.
        size = max(np.abs(high[usable]).max(), np.abs(low[usable]).max())
        bad = distance < -1e-9 * size
        for polygon in self.polygons:
            bad |= _touches(t, high, polygon)
            if low is not high:
                bad |= _touches(t, low, polygon) | _spans_polygon(t, low, high, polygon)
        bad &= usable
        worst = int(np.argmin(distance))
        finite = math.isfinite(distance[worst])
        ranges = _runs(bad)
        return MaskResult(
            passed=not bad.any(),
            tested=tested,
            failed=int(bad.sum()),
            ranges=ranges + first,
            times=trace.t0 + (ranges + first) * trace.dt,
            margin=float(distance[worst]) if finite else math.nan,
            margin_time=float(t[worst]) if finite else math.nan,
            coverage=min(1.0, tested * trace.dt / (stop - start)),
        )

    def shifted(self, dt: float = 0.0, dy: float = 0.0) -> Mask:
        """A copy moved in time and level."""
        move = np.array([dt, dy])
        return Mask(
            self.t + dt,
            self.upper + dy,
            self.lower + dy,
            [p + move for p in self.polygons],
            self.name,
            self.unit,
        )

    # JSON has no infinity, so an absent limit is stored as null.
    def to_dict(self) -> dict[str, Any]:
        def plain(values: np.ndarray) -> list[float | None]:
            return [v if math.isfinite(v) else None for v in values.tolist()]

        return {
            "format": _FORMAT,
            "version": _VERSION,
            "name": self.name,
            "unit": self.unit,
            "t": self.t.tolist(),
            "upper": plain(self.upper),
            "lower": plain(self.lower),
            "polygons": [p.tolist() for p in self.polygons],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Mask:
        """Inverse of :meth:`to_dict`.  Raises ValueError if the data is no mask."""
        if not isinstance(data, dict) or data.get("format") != _FORMAT:
            raise ValueError("This is not a mask file.")
        if data.get("version", 0) > _VERSION:
            raise ValueError("The mask file was written by a newer version of the program.")
        try:
            return cls(
                t=np.array(data["t"], dtype=np.float64),
                upper=np.array([math.inf if v is None else v for v in data["upper"]], dtype=np.float64),
                lower=np.array([-math.inf if v is None else v for v in data["lower"]], dtype=np.float64),
                polygons=[np.array(p, dtype=np.float64) for p in data.get("polygons", [])],
                name=str(data.get("name", "Mask")),
                unit=str(data.get("unit", "V")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"The mask file is damaged: {exc}") from exc

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> Mask:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"The mask file is damaged: {exc}") from exc
        return cls.from_dict(data)


def _touches(t: np.ndarray, y: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Samples inside the polygon or at the start of a line that crosses it."""
    out = np.zeros(len(t), dtype=bool)
    i0 = max(int(np.searchsorted(t, polygon[:, 0].min())) - 1, 0)
    i1 = min(int(np.searchsorted(t, polygon[:, 0].max(), side="right")) + 1, len(t))
    x, v = t[i0:i1], y[i0:i1]
    out[i0:i1] = points_in_polygon(x, v, polygon)
    if len(x) > 1:
        out[i0 : i1 - 1] |= _segments_cross(x, v, polygon)
    return out


def _spans_polygon(t: np.ndarray, low: np.ndarray, high: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Does the vertical line from ``low`` to ``high`` at each time cross the polygon?"""
    crossed = np.zeros(len(t), dtype=bool)
    for (x0, y0), (x1, y1) in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
        if x0 == x1:
            continue
        spans = (t >= min(x0, x1)) & (t < max(x0, x1))
        level = y0 + (t - x0) * (y1 - y0) / (x1 - x0)
        crossed |= spans & (level > low) & (level < high)
    return crossed


def _runs(flag: np.ndarray) -> np.ndarray:
    """[first, last] index of every run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], flag, [False]]).astype(np.int8)))
    return np.stack([edges[::2], edges[1::2] - 1], axis=1).astype(np.int64)


# --------------------------------------------------------------------------------------
# Creating masks
# --------------------------------------------------------------------------------------


def mask_from_trace(
    trace: Trace,
    dx: float,
    dy: float,
    *,
    units_per_div: float = 0.0,
    seconds_per_div: float = 0.0,
    max_points: int = 4000,
    name: str = "",
) -> Mask:
    """Tolerance band around a good waveform.

    ``dx`` and ``dy`` are seconds and channel units, or divisions if ``seconds_per_div`` /
    ``units_per_div`` are given.  The band contains every curve that differs from the trace
    by at most ``dx`` in time and ``dy`` in level.  Long records are reduced to
    ``max_points`` support points; that only ever widens the band, by up to one point.
    """
    dx *= seconds_per_div or 1.0
    dy *= units_per_div or 1.0
    if not (dx >= 0 and dy >= 0):
        raise ValueError("the tolerances must not be negative")
    if len(trace.y) < 2 or trace.dt <= 0:
        raise ValueError("the trace is too short for a mask")
    high = np.asarray(trace.y if trace.y_max is None else trace.y_max, dtype=np.float64)
    low = np.asarray(trace.y if trace.y_min is None else trace.y_min, dtype=np.float64)
    # No limit where the trace is not valid.
    high = np.where(np.isfinite(high), high, np.inf)
    low = np.where(np.isfinite(low), low, -np.inf)
    reach = math.ceil(dx / trace.dt - 1e-9)
    if reach > 0:
        size = 2 * min(reach, len(high)) + 1
        high = scipy.ndimage.maximum_filter1d(high, size, mode="nearest")
        low = scipy.ndimage.minimum_filter1d(low, size, mode="nearest")
    t = trace.t
    max_points = max(max_points, 4)
    if len(t) > max_points:
        knots = np.unique(np.linspace(0, len(t) - 1, max_points).round().astype(np.int64))
        # A knot takes the extreme of the intervals on both sides, so that the straight
        # line between two knots never cuts into the band.
        top = np.append(np.maximum.reduceat(high, knots[:-1]), -np.inf)
        bottom = np.append(np.minimum.reduceat(low, knots[:-1]), np.inf)
        high = np.maximum(top, np.concatenate([[-np.inf], top[:-1]]))
        low = np.minimum(bottom, np.concatenate([[np.inf], bottom[:-1]]))
        t = t[knots]
    return Mask(
        t, high + dy, low - dy, name=name or f"{trace.label or trace.name} tolerance", unit=trace.unit
    )


def mask_from_points(upper: Points, lower: Points, *, name: str = "Mask", unit: str = "V") -> Mask:
    """Mask from two independently drawn limit lines, each a list of (t, y)."""
    up, down = (
        np.asarray(sorted(p, key=lambda q: q[0]), dtype=np.float64).reshape(-1, 2) for p in (upper, lower)
    )
    if len(up) < 2 or len(down) < 2:
        raise ValueError("each limit line needs at least two points")
    t = np.union1d(up[:, 0], down[:, 0])
    # Keep vertical steps: a repeated time in either line is repeated in the result.
    repeated = np.concatenate([line[1:, 0][np.diff(line[:, 0]) == 0] for line in (up, down)])
    t = np.sort(np.concatenate([t, np.unique(repeated)]))
    again = np.concatenate([[False], np.diff(t) == 0])

    def sample(line: np.ndarray, outside: float) -> np.ndarray:
        x, y = line[:, 0], line[:, 1]
        first = np.clip(np.searchsorted(x, t, side="left"), 0, len(x) - 1)
        last = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 1)
        value = np.interp(t, x, y)
        on_point = x[first] == t
        value[on_point] = np.where(again, y[last], y[first])[on_point]
        value[(t < x[0]) | (t > x[-1])] = outside
        return value

    return Mask(t, sample(up, math.inf), sample(down, -math.inf), name=name, unit=unit)


def sine_mask(
    frequency: float = 1000.0,
    amplitude: float = 1.0,
    offset: float = 0.0,
    tolerance_percent: float = 10.0,
    cycles: float = 2.0,
) -> Mask:
    """Sine rising through ``offset`` at t = 0, +-``tolerance_percent`` of the amplitude.

    The same percentage of a radian is allowed in time.
    """
    duration = cycles / frequency
    n = max(int(200 * cycles), 50)
    dt = duration / n
    y = offset + amplitude * np.sin(2 * np.pi * frequency * (np.arange(n + 1) * dt - duration / 2))
    share = tolerance_percent / 100
    trace = Trace("sine", y, dt, -duration / 2)
    return mask_from_trace(trace, share / (2 * np.pi * frequency), share * abs(amplitude), name="Sine")


def pulse_mask(
    width: float = 1e-3,
    amplitude: float = 1.0,
    offset: float = 0.0,
    tolerance_percent: float = 10.0,
    edge_time: float = 5e-5,
    margin: float = 0.5,
) -> Mask:
    """Positive pulse that starts at t = 0 and lasts ``width`` seconds.

    ``edge_time`` is the time allowed on either side of an ideal edge, ``margin`` the time
    before and after the pulse as a multiple of its width.  A negative ``amplitude`` gives
    a negative pulse.
    """
    before = max(margin * width, 2 * edge_time)
    if not 0 < 2 * edge_time < width:
        raise ValueError("the edge time must be less than half the pulse width")
    dy = abs(amplitude) * tolerance_percent / 100
    wide = [-before, -edge_time, -edge_time, width + edge_time, width + edge_time, width + before]
    narrow = [-before, edge_time, edge_time, width - edge_time, width - edge_time, width + before]
    shape = offset + amplitude * np.array([0, 0, 1, 1, 0, 0])
    above, below = (wide, narrow) if amplitude >= 0 else (narrow, wide)
    upper = list(zip(above, shape + dy, strict=True))
    lower = list(zip(below, shape - dy, strict=True))
    return mask_from_points(upper, lower, name="Pulse")


def square_mask(
    frequency: float = 1000.0,
    amplitude: float = 1.0,
    offset: float = 0.0,
    tolerance_percent: float = 10.0,
    edge_percent: float = 5.0,
    duty: float = 0.5,
) -> Mask:
    """Square wave between ``offset - amplitude`` and ``offset + amplitude``, rising at t = 0.

    Covers one period before and after the edge.  ``edge_percent`` is the part of the
    period allowed on either side of an ideal edge.
    """
    period = 1 / frequency
    edge = edge_percent / 100 * period
    if not (0 < duty < 1 and 0 < 2 * edge < min(duty, 1 - duty) * period):
        raise ValueError("the edge tolerance does not fit into the pulse")
    dy = abs(amplitude) * tolerance_percent / 100
    high, low = offset + abs(amplitude), offset - abs(amplitude)
    upper: list[tuple[float, float]] = [(-period, high + dy)]
    lower: list[tuple[float, float]] = [(-period, low - dy)]
    for start in (-period, 0.0):
        fall = start + duty * period
        if start == 0.0:
            upper += [(-edge, low + dy), (-edge, high + dy)]
        upper += [(fall + edge, high + dy), (fall + edge, low + dy)]
        lower += [
            (start + edge, low - dy),
            (start + edge, high - dy),
            (fall - edge, high - dy),
            (fall - edge, low - dy),
        ]
    upper += [(period - edge, low + dy), (period - edge, high + dy), (period, high + dy)]
    lower += [(period, low - dy)]
    return mask_from_points(upper, lower, name="Square")


def eye_mask(
    width: float = 0.5, height: float = 0.5, level_one: float = 1.0, level_zero: float = 0.0
) -> Mask:
    """Hexagonal keep-out area for the middle of an eye diagram, centred at 1 UI.

    ``width`` is a fraction of the unit interval, ``height`` of the amplitude.  Use its
    polygon with :meth:`EyeResult.mask_hits`; its time axis is in unit intervals.
    """
    if not (0 < width <= 1 and 0 < height <= 1):
        raise ValueError("width and height must be fractions between 0 and 1")
    mid, h = 0.5 * (level_one + level_zero), 0.5 * height * (level_one - level_zero)
    w = 0.5 * width
    corners = [(1 - w, mid), (1 - w / 2, mid + h), (1 + w / 2, mid + h), (1 + w, mid), (1 + w / 2, mid - h), (1 - w / 2, mid - h)]  # fmt: skip
    return Mask(polygons=[np.array(corners)], name="Eye")


@dataclass(frozen=True)
class MaskTemplate:
    label: str
    build: Callable[..., Mask]
    parameters: tuple[tuple[str, str, float, str], ...]  # (argument, label, default, unit)


#: Standard shapes; the UI builds a form from ``parameters`` and calls ``build(**values)``.
TEMPLATES: dict[str, MaskTemplate] = {
    "sine": MaskTemplate(
        "Sine",
        sine_mask,
        (
            ("frequency", "Frequency", 1000.0, "Hz"),
            ("amplitude", "Amplitude (peak)", 1.0, "V"),
            ("offset", "Offset", 0.0, "V"),
            ("tolerance_percent", "Tolerance", 10.0, "%"),
        ),
    ),
    "square": MaskTemplate(
        "Square wave",
        square_mask,
        (
            ("frequency", "Frequency", 1000.0, "Hz"),
            ("amplitude", "Amplitude (peak)", 1.0, "V"),
            ("offset", "Offset", 0.0, "V"),
            ("tolerance_percent", "Level tolerance", 10.0, "%"),
            ("edge_percent", "Edge tolerance", 5.0, "%"),
            ("duty", "Duty cycle", 0.5, ""),
        ),
    ),
    "pulse": MaskTemplate(
        "Single pulse",
        pulse_mask,
        (
            ("width", "Width", 1e-3, "s"),
            ("amplitude", "Height", 1.0, "V"),
            ("offset", "Base level", 0.0, "V"),
            ("tolerance_percent", "Level tolerance", 10.0, "%"),
            ("edge_time", "Edge tolerance", 5e-5, "s"),
        ),
    ),
}
