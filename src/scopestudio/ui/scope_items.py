# SPDX-License-Identifier: GPL-3.0-or-later
"""Building blocks of the oscilloscope screen: coordinates, fast trace drawing, graticule, phosphor.

Why traces are not simply drawn with ``QPainter.drawPolyline`` and a 1.5 px pen: Qt's software renderer
sends every line wider than one pixel through its general path filler.  That takes 7 ms for a clean sine
and *seconds* for full-screen noise.  Lines of exactly one pixel use a separate algorithm that is a hundred
times faster, so :class:`Canvas` builds wide lines from a few one-pixel strokes side by side, and fills the
columns of dense min/max data with NumPy.  A trace then costs one to two milliseconds whatever its shape.
"""

from __future__ import annotations

import math
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
import shiboken6
from PySide6.QtCore import QObject, QPoint, QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QApplication

from scopestudio.core.types import (
    CHANNELS,
    H_DIVS,
    V_DIVS,
    ChannelSettings,
    Coupling,
    DisplaySettings,
    Interpolation,
    ScopeSettings,
    Trace,
)
from scopestudio.core.units import format_si
from scopestudio.device.base import COUNTS_PER_VOLT, Calibration
from scopestudio.dsp.interpolation import (
    decimate_minmax,
    decimate_window,
    interleave_minmax,
    linear_resample,
    sinc_resample,
    step_points,
)
from scopestudio.dsp.mask import Mask
from scopestudio.dsp.persistence import PALETTES, PersistenceMap, color_palette
from scopestudio.instrument import AnalysisResult, Instrument
from scopestudio.ui import theme

SUB_TICKS = 5  # per division
#: Real samples are marked when they are at least this many pixels apart.
SAMPLE_SPACING_AUTO, SAMPLE_SPACING_WANTED = 8.0, 3.0
#: Dense data are painted like on a cathode ray tube: the further the beam travels within one pixel column,
#: the dimmer.  Ribbons up to ``SOLID`` logical pixels are solid, ``DIM`` is the limit for tall ones.
SOLID, DIM = 14.0, 0.50
ENVELOPE_OPACITY = 0.30
#: Longest poly-line in pixels that is stroked.  Beyond it the picture is a solid area anyway, and
#: filling columns is faster.
MAX_STROKE_LENGTH = 50_000


# --------------------------------------------------------------------------------------
# Colours and fonts
# --------------------------------------------------------------------------------------


def mix(a: QColor | str, b: QColor | str, amount: float) -> QColor:
    """``a`` for amount 0, ``b`` for amount 1."""
    a, b = QColor(a), QColor(b)
    return QColor(*(round(p + (q - p) * amount) for p, q in zip(a.getRgb()[:3], b.getRgb()[:3], strict=True)))


def faded(color: QColor | str, opacity: float) -> QColor:
    color = QColor(color)
    color.setAlphaF(min(1.0, max(0.0, opacity)))
    return color


class Fonts:
    """The three fonts of the screen with their metrics; they follow the application font."""

    def __init__(self) -> None:
        size = QApplication.font().pointSizeF()
        self.small = theme.mono_font(max(6.5, size * 0.88))
        self.bold = theme.mono_font(max(6.5, size * 0.88), bold=True)
        self.text = QFont(QApplication.font())
        self.small_metrics = QFontMetricsF(self.small)
        self.bold_metrics = QFontMetricsF(self.bold)
        self.text_metrics = QFontMetricsF(self.text)
        self.line = math.ceil(self.small_metrics.height())

    def width(self, text: str, bold: bool = False) -> float:
        return (self.bold_metrics if bold else self.small_metrics).horizontalAdvance(text)


# --------------------------------------------------------------------------------------
# Coordinates
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Viewport:
    """Maps seconds and vertical divisions to a rectangle of pixels."""

    left: float
    top: float
    width: float
    height: float
    t_start: float
    t_stop: float
    low: float = -V_DIVS / 2  # divisions at the lower edge
    high: float = V_DIVS / 2

    @property
    def right(self) -> float:
        return self.left + self.width

    @property
    def bottom(self) -> float:
        return self.top + self.height

    @property
    def rect(self) -> QRectF:
        return QRectF(self.left, self.top, self.width, self.height)

    @property
    def duration(self) -> float:
        return self.t_stop - self.t_start

    @property
    def pixels_per_div(self) -> float:
        return self.height / (self.high - self.low)

    def x(self, t):
        return self.left + (t - self.t_start) / self.duration * self.width

    def time(self, x):
        return self.t_start + (x - self.left) / self.width * self.duration

    def y(self, div):
        return self.top + (self.high - div) * self.pixels_per_div

    def div(self, y):
        return self.high - (y - self.top) / self.pixels_per_div

    def in_device_pixels(self, ratio: float) -> Viewport:
        """The same view on a canvas with ``ratio`` pixels per unit, with borders on whole pixels."""
        left, top = round(self.left * ratio), round(self.top * ratio)
        return Viewport(
            left,
            top,
            max(1, round(self.right * ratio) - left),
            max(1, round(self.bottom * ratio) - top),
            self.t_start,
            self.t_stop,
            self.low,
            self.high,
        )


def tidy(value: float, step: float) -> float:
    """``value`` on a grid of about ``step``, without digits that nobody chose."""
    if not step > 0 or not math.isfinite(value):
        return value
    grid = 10.0 ** math.floor(math.log10(step) + 1e-9)
    return float(f"{round(value / grid) * grid:.12g}")


def tick_text(value: float, step: float, unit: str) -> str:
    """Label of an axis tick with as many digits as neighbouring ticks need to differ."""
    if abs(value) < 1e-6 * abs(step):
        return f"0 {unit}".rstrip()
    digits = max(3, min(12, math.ceil(math.log10(abs(value) / abs(step)) + 1e-9) + 1)) if step else 4
    exponent = max(-15, min(12, 3 * math.floor(math.log10(abs(value)) / 3 + 1e-9)))
    prefix = {-15: "f", -12: "p", -9: "n", -6: "µ", -3: "m", 0: "", 3: "k", 6: "M", 9: "G", 12: "T"}[exponent]
    return f"{float(f'{value / 10.0**exponent:.{digits}g}'):.12g} {prefix}{unit}".rstrip()


# --------------------------------------------------------------------------------------
# Traces
# --------------------------------------------------------------------------------------


class Same:
    """Part of a cache key that is equal only for the very same object.

    It keeps the object alive.  A plain ``id()`` would not do: the next record often gets the memory, and
    with it the id, of the one before.
    """

    __slots__ = ("_object",)
    __hash__ = None

    def __init__(self, thing: object) -> None:
        self._object = thing

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Same) and self._object is other._object


@dataclass
class TraceItem:
    """A trace with everything that decides where it is drawn."""

    key: str
    trace: Trace
    units_per_div: float
    position: float  # divisions, zero line
    color: QColor
    limits: tuple[float, float] | None = None  # units the ADC can represent, None if unknown

    def div(self, value):
        return value / self.units_per_div + self.position

    def value(self, div):
        return (div - self.position) * self.units_per_div


class ScaleLookup:
    """Units per division of every trace, with the slow automatic scale of references remembered."""

    def __init__(self, instrument: Instrument) -> None:
        self._instrument = instrument
        self._references: dict[str, tuple[weakref.ref, float]] = {}

    def __call__(self, key: str, settings: ScopeSettings) -> float:
        if key in CHANNELS:
            value = settings.channel(key).units_per_div
        elif key.startswith("MATH"):
            value = settings.math[int(key[4:]) - 1].units_per_div
        else:
            value = settings.references[int(key[3:]) - 1].units_per_div or self._automatic(key)
        return value if math.isfinite(value) and value > 0 else 1.0

    def _automatic(self, key: str) -> float:
        reference = self._instrument.references.get(key)
        if reference is None or not len(reference.y):
            return 1.0
        known = self._references.get(key)
        if known is None or known[0]() is not reference.y:
            known = weakref.ref(reference.y), self._instrument.units_per_div(key)
            self._references[key] = known
        return known[1]


def position_path(key: str) -> str:
    """Settings path of a trace's vertical position."""
    return _settings_path(key) + ".position_div"


def scale_path(key: str) -> str:
    return _settings_path(key) + (".volts_per_div" if key in CHANNELS else ".units_per_div")


def _settings_path(key: str) -> str:
    if key in CHANNELS:
        return key.lower()
    return f"math.{int(key[4:]) - 1}" if key.startswith("MATH") else f"references.{int(key[3:]) - 1}"


def trace_position(key: str, settings: ScopeSettings) -> float:
    if key in CHANNELS:
        return settings.channel(key).position_div
    if key.startswith("MATH"):
        return settings.math[int(key[4:]) - 1].position_div
    return settings.references[int(key[3:]) - 1].position_div


def trace_label(key: str, settings: ScopeSettings) -> str:
    """The name that the user gave to a trace, "" if there is none."""
    if key in CHANNELS:
        name = settings.channel(key).label
    elif key.startswith("MATH"):
        name = settings.math[int(key[4:]) - 1].label
    else:
        name = settings.references[int(key[3:]) - 1].label
    return name.strip()


def shown_keys(settings: ScopeSettings, references: Iterable[str] = ()) -> list[str]:
    """Traces the settings put on the screen, whether or not data exist for them yet."""
    keys = list(settings.enabled_channels)
    keys += [f"MATH{i + 1}" for i, m in enumerate(settings.math) if m.enabled]
    keys += [k for k in sorted(references) if settings.references[int(k[3:]) - 1].visible]
    return keys


def tag_text(key: str) -> str:
    """Short name for the zero marker: "1", "M2", "R1"."""
    return key[2:] if key in CHANNELS else f"{key[0]}{key[-1]}"


def input_limits(
    trace: Trace, settings: ChannelSettings, calibration: Calibration, sample_rate: float
) -> tuple[float, float] | None:
    """Lowest and highest reading the ADC can give for this trace, or None if that is not known.

    The range is taken from the resolution of the trace itself, because the settings may have moved on
    since a stopped record was taken.
    """
    if trace.name not in CHANNELS or trace.lsb <= 0 or not settings.scale:
        return None
    if settings.coupling is not Coupling.DC:
        return None  # the DC part that was removed is not known here
    volts_per_count = trace.lsb / abs(settings.scale)
    gain = min(COUNTS_PER_VOLT, key=lambda g: abs(math.log(COUNTS_PER_VOLT[g] * volts_per_count)))
    zero = calibration.zero(trace.name, gain, sample_rate)
    ends = [
        ((code - zero) * volts_per_count + settings.user_offset_v) * settings.scale + settings.unit_offset
        for code in (0, 255)
    ]
    return min(ends), max(ends)


def trace_items(
    result: AnalysisResult | None,
    settings: ScopeSettings,
    instrument: Instrument,
    scales: ScaleLookup,
    active: str,
    colors: theme.Theme,
    keys: Iterable[str] | None = None,
) -> list[TraceItem]:
    """The traces to draw, in drawing order: the active one last, i.e. on top.

    ``keys`` are the ones that are switched on, if the caller knows them already.
    """
    if result is None:
        return []
    items = []
    for key in shown_keys(settings, instrument.references) if keys is None else keys:
        trace = result.frame.traces.get(key)
        if trace is None or not len(trace.y) or not trace.dt > 0:
            continue
        limits = None
        if key in CHANNELS:
            limits = input_limits(
                trace, settings.channel(key), instrument.engine.calibration, result.frame.sample_rate
            )
        items.append(
            TraceItem(
                key,
                trace,
                scales(key, settings),
                trace_position(key, settings),
                theme.trace_color(settings, key, colors),
                limits,
            )
        )
    rank = {"R": 0, "M": 1, "C": 2}
    items.sort(key=lambda item: (item.key == active, rank[item.key[0]], -int(item.key[-1])))
    return items


class ExtremeCache:
    """Minimum and maximum per pixel column, with a reduced copy of long records.

    A window of a million samples is reduced in under a millisecond; 16 million take 10 ms, too long for
    every step of a drag.  For such records the extremes of blocks are computed once in the background.
    """

    BLOCK = 512
    LONG = 3_000_000

    def __init__(self) -> None:
        self._levels: dict[int, tuple[weakref.ref, np.ndarray, np.ndarray]] = {}
        self._busy: set[int] = set()
        self._pool: ThreadPoolExecutor | None = None

    def window(
        self, y: np.ndarray, t0: float, dt: float, t_start: float, t_stop: float, columns: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Like :func:`decimate_window`."""
        seen = min(len(y) * dt, t_stop - t_start) / dt
        if seen >= self.LONG and seen / columns >= 4 * self.BLOCK:
            level = self._level(y)
            if level is not None:
                step = dt * self.BLOCK
                t, low, _ = decimate_window(level[0], t0, step, t_start, t_stop, columns)
                return t, low, decimate_window(level[1], t0, step, t_start, t_stop, columns)[2]
        return decimate_window(y, t0, dt, t_start, t_stop, columns)

    def _level(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        key = id(y)
        entry = self._levels.get(key)
        if entry is not None and entry[0]() is y:
            return entry[1], entry[2]
        if key not in self._busy:
            self._busy.add(key)
            if self._pool is None:
                self._pool = ThreadPoolExecutor(1, thread_name_prefix="extremes")
            self._pool.submit(self._reduce, y)
        return None

    def _reduce(self, y: np.ndarray) -> None:
        key = id(y)
        try:
            whole = len(y) // self.BLOCK
            _, low, high = decimate_minmax(y[: whole * self.BLOCK], whole)
            rest = y[whole * self.BLOCK :]
            if len(rest):
                _, last_low, last_high = decimate_minmax(rest, 1)
                low, high = np.append(low, last_low), np.append(high, last_high)
            self._levels = {k: v for k, v in self._levels.items() if v[0]() is not None}
            self._levels[key] = weakref.ref(y), low, high
        finally:
            self._busy.discard(key)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None


@dataclass(frozen=True)
class TraceStyle:
    interpolation: Interpolation = Interpolation.SINC
    mark_samples: bool = False
    width: float = 1.5  # device pixels
    intensity: float = 0.8
    antialias: bool = True
    ratio: float = 1.0  # device pixels per logical pixel

    @classmethod
    def of(cls, display: DisplaySettings, ratio: float) -> TraceStyle:
        width = max(1.0, min(6.0, display.line_width) * ratio)
        return cls(
            display.interpolation,
            display.dots,
            width,
            min(1.0, max(0.0, display.intensity)),
            display.antialias,
            ratio,
        )

    def shade(self, color: QColor, screen: QColor | str) -> QColor:
        """Intensity mixes with the screen colour, so that overlapping strokes do not add up."""
        return mix(screen, color, 0.25 + 0.75 * self.intensity)


@dataclass
class Shape:
    """One trace in device pixels.  Column arrays start at the left edge of the view; NaN = no data."""

    band: tuple[np.ndarray, np.ndarray] | None = None  # upper and lower outline per column
    envelope: tuple[np.ndarray, np.ndarray] | None = None
    line: tuple[np.ndarray, np.ndarray] | None = None
    dots: tuple[np.ndarray, np.ndarray] | None = None
    dot_radius: float = 0.0
    clipped: list[tuple[np.ndarray, float]] = field(default_factory=list)  # columns, height

    @property
    def empty(self) -> bool:
        return self.band is None and self.line is None and self.envelope is None and self.dots is None


def column_extremes(
    cache: ExtremeCache, low: np.ndarray, high: np.ndarray, trace: Trace, view: Viewport
) -> tuple[np.ndarray, np.ndarray]:
    """Minimum of ``low`` and maximum of ``high`` in every pixel column, NaN where there are no samples."""
    columns = int(view.width)

    def window(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return cache.window(y, trace.t0, trace.dt, view.t_start, view.t_stop, columns)

    t, least, most = window(low)
    if high is not low:
        t, _, most = window(high)
    if len(t) == columns:
        return least, most
    lowest, highest = np.full(columns, np.nan), np.full(columns, np.nan)
    if len(t):
        index = np.rint((t - view.t_start) / view.duration * columns - 0.5).astype(np.int64)
        index = np.clip(index, 0, columns - 1)
        lowest[index], highest[index] = least, most
    return lowest, highest


def shape_trace(item: TraceItem, view: Viewport, style: TraceStyle, cache: ExtremeCache) -> Shape:
    """Work out what to draw for ``item``.  ``view`` is in device pixels."""
    trace, shape = item.trace, Shape()
    margin = 20 * view.height

    def rows(values: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", over="ignore"):
            y = view.y(item.div(np.asarray(values, dtype=np.float64)))
        return np.clip(y, view.top - margin, view.bottom + margin)

    columns = int(view.width)
    dense = view.duration / trace.dt > columns
    has_envelope = trace.y_min is not None and trace.y_max is not None
    half = 0.5 * (style.width - 1)
    if dense:
        low, high = column_extremes(cache, trace.y, trace.y, trace, view)
        if style.interpolation is Interpolation.DOTS:
            x = view.left + np.arange(columns) + 0.5
            shape.dots = np.concatenate((x, x)), np.concatenate((rows(low), rows(high)))
            shape.dot_radius = max(0.8, 0.6 * style.width)
        else:
            shape.band = rows(high) - half, rows(low) + half
        if has_envelope:
            low, high = column_extremes(cache, trace.y_min, trace.y_max, trace, view)
            shape.envelope = rows(high) - half, rows(low) + half
    else:
        near = _nearby(trace, view)
        if near.stop <= near.start:
            return shape
        _shape_samples(shape, trace, view, style, near, rows)
        t = view.time(view.left + np.arange(columns) + 0.5)
        nearest = np.rint((t - trace.t0) / trace.dt)
        outside = (nearest < 0) | (nearest > len(trace.y) - 1)
        index = np.where(outside, 0, nearest).astype(np.int64)
        low, high = trace.y[index].astype(np.float64), trace.y[index].astype(np.float64)
        if has_envelope:
            upper = linear_resample(trace.y_max, trace.t0, trace.dt, t, fill=math.nan)
            lower = linear_resample(trace.y_min, trace.t0, trace.dt, t, fill=math.nan)
            shape.envelope = rows(upper) - half, rows(lower) + half
            low, high = trace.y_min[index].astype(np.float64), trace.y_max[index].astype(np.float64)
        low[outside], high[outside] = np.nan, np.nan
    _shape_clipping(shape, item, low, high, rows)
    return shape


def _nearby(trace: Trace, view: Viewport) -> slice:
    """Samples in the view and one neighbour on each side, so that lines run on to the border."""
    first = math.floor((view.t_start - trace.t0) / trace.dt)
    last = math.ceil((view.t_stop - trace.t0) / trace.dt) + 1
    return slice(max(0, min(first, len(trace.y))), max(0, min(last, len(trace.y))))


def _shape_samples(
    shape: Shape,
    trace: Trace,
    view: Viewport,
    style: TraceStyle,
    near: slice,
    rows: Callable[[np.ndarray], np.ndarray],
) -> None:
    """Few samples: a line through or between them, and the samples themselves."""
    y = trace.y[near]
    t = trace.t0 + np.arange(near.start, near.stop) * trace.dt
    x, spacing = view.x(t), view.width * trace.dt / view.duration
    kind = style.interpolation
    if kind is Interpolation.SINC and len(trace.y) >= 4 and len(y) >= 2:
        # One point per logical pixel; between them a straight line cannot be told from the curve.
        grid = np.arange(view.left - 0.5, view.right + 1, max(1, round(style.ratio)))
        grid = grid[(grid > x[0]) & (grid < x[-1])]
        grid = np.concatenate((x[:1], grid, x[-1:]))
        shape.line = grid, rows(sinc_resample(trace.y, trace.t0, trace.dt, view.time(grid)))
    elif kind is Interpolation.STEP:
        corners, levels = step_points(y, t[0], trace.dt)
        shape.line = view.x(corners), rows(levels)
    elif kind is not Interpolation.DOTS:
        shape.line = x, rows(y)
    wanted = SAMPLE_SPACING_WANTED if style.mark_samples else SAMPLE_SPACING_AUTO
    if kind is Interpolation.DOTS or spacing >= wanted * style.ratio:
        shape.dots = x, rows(y)
        shape.dot_radius = min(0.45 * max(spacing, 2.0), 1.1 * style.width + 0.6 * style.ratio)


def _shape_clipping(
    shape: Shape, item: TraceItem, low: np.ndarray, high: np.ndarray, rows: Callable[[np.ndarray], np.ndarray]
) -> None:
    """Columns in which the ADC was at the end of its range."""
    trace = item.trace
    if not (trace.clipped_low or trace.clipped_high):
        return
    if item.limits is not None:
        least, most = item.limits
    else:
        with np.errstate(invalid="ignore"):
            least, most = float(np.nanmin(trace.y)), float(np.nanmax(trace.y))
    slack = 0.5 * trace.lsb
    with np.errstate(invalid="ignore"):
        for flagged, columns, level in (
            (trace.clipped_high, high >= most - slack, most),
            (trace.clipped_low, low <= least + slack, least),
        ):
            if flagged and columns.any():
                shape.clipped.append((columns, float(rows(np.array([level]))[0])))


# --------------------------------------------------------------------------------------
# Drawing in pixels
# --------------------------------------------------------------------------------------


def polygon(x: np.ndarray, y: np.ndarray) -> QPolygonF:
    """QPolygonF from arrays without a Python loop."""
    points = QPolygonF()
    points.resize(len(x))
    if len(x):
        memory = shiboken6.VoidPtr(points.data(), len(x) * 16, True)
        view = np.frombuffer(memory, np.float64).reshape(-1, 2)
        view[:, 0], view[:, 1] = x, y
    return points


def finite_runs(y: np.ndarray) -> Iterator[slice]:
    """Stretches without NaN."""
    if not len(y):
        return
    if math.isfinite(float(np.sum(y))):
        yield slice(0, len(y))
        return
    good = np.concatenate(([False], np.isfinite(y), [False]))
    edges = np.flatnonzero(good[1:] != good[:-1])
    for start, stop in zip(edges[0::2].tolist(), edges[1::2].tolist(), strict=True):
        yield slice(start, stop)


class Canvas:
    """An opaque picture in device pixels that NumPy and QPainter draw into side by side."""

    SPARSE = 0.1  # below this share of filled pixels it is faster to visit them one by one

    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = max(1, width), max(1, height)
        self.pixels = np.zeros((self.height, self.width), np.uint32)
        self.image = self._wrap(self.pixels, QImage.Format.Format_RGB32)
        self._layer = np.zeros((self.height, self.width), np.uint32)
        self._layer_image = self._wrap(self._layer, QImage.Format.Format_ARGB32_Premultiplied)

    def _wrap(self, pixels: np.ndarray, kind: QImage.Format) -> QImage:
        return QImage(pixels.data, self.width, self.height, 4 * self.width, kind)

    def load(self, other: Canvas) -> None:
        np.copyto(self.pixels, other.pixels)

    def show(self, painter: QPainter, ratio: float) -> None:
        """Copy the picture to a widget.

        The painter is scaled instead of the image: only then Qt sees that the pixels fit one to one and
        does not resample them at fractional ratios such as 1.5.
        """
        painter.save()
        painter.scale(1 / ratio, 1 / ratio)
        self.image.setDevicePixelRatio(1.0)
        painter.drawImage(QPoint(0, 0), self.image)
        painter.restore()

    def trace(
        self, painter: QPainter, shape: Shape, color: QColor, style: TraceStyle, view: Viewport
    ) -> None:
        """Draw a shape in ``color``.  ``painter`` paints on this canvas, clipped to the view."""
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, style.antialias)
        if shape.envelope is not None:
            self._area(painter, *shape.envelope, color, ENVELOPE_OPACITY, view, outline=0.5)
        if shape.band is not None:
            with np.errstate(invalid="ignore"):
                height = np.nan_to_num(shape.band[1] - shape.band[0]) / (SOLID * style.ratio)
            opacity = np.maximum(DIM, np.minimum(0.92, 0.92 * np.maximum(height, 1.0) ** -0.22))
            self._area(painter, *shape.band, color, opacity, view, outline=0.95)
        if shape.line is not None:
            self._line(painter, *shape.line, color, style.width, view)
        if shape.dots is not None:
            self._dots(*shape.dots, shape.dot_radius, color, view)

    def bar(self, painter: QPainter, columns: np.ndarray, y: float, thickness: float, color: QColor, view: Viewport) -> None:  # fmt: skip
        """Thick horizontal line in the given columns, e.g. where a trace is clipped."""
        y = min(view.bottom - 0.5 * thickness, max(view.top + 0.5 * thickness, y))
        top = np.where(columns, y - 0.5 * thickness, np.nan)
        self._spans(painter, top, top + thickness, color, 1.0, view)

    # -- areas -------------------------------------------------------------------------

    def _area(
        self,
        painter: QPainter,
        top: np.ndarray,
        bottom: np.ndarray,
        color: QColor,
        opacity: float | np.ndarray,
        view: Viewport,
        outline: float,
    ) -> None:
        """Dense data: a translucent inside with a crisp outline.

        The outline fades the more it jumps up and down.  Where it is as long as :data:`MAX_STROKE_LENGTH`
        it would be an area itself.
        """
        with np.errstate(invalid="ignore"):
            thick = bottom - top
        if np.nanmax(thick, initial=0.0) > 1.0:
            self._spans(painter, top, bottom, color, opacity, view)
        x = view.left + np.arange(len(top)) + 0.5
        for edge in (top, bottom):
            strength = min(1.0, 2.0 - 2.0 * self._length(edge, view) / MAX_STROKE_LENGTH)
            if strength > 0.05:
                self._stroke(painter, x, edge, faded(color, outline * strength))

    def _spans(
        self,
        painter: QPainter,
        top: np.ndarray,
        bottom: np.ndarray,
        color: QColor,
        opacity: float | np.ndarray,
        view: Viewport,
    ) -> None:
        """Fill the rows from ``top`` to ``bottom`` in every column; ``opacity`` may differ per column."""
        with np.errstate(invalid="ignore"):
            a = np.nan_to_num(np.clip(np.rint(top), view.top, view.bottom), nan=view.top)
            b = np.nan_to_num(np.clip(np.rint(bottom), view.top, view.bottom), nan=view.top)
        filled = b > a
        length = np.where(filled, b - a, 0).astype(np.int64)
        total = int(length.sum())
        if not total:
            return
        first, last = int(a[filled].min()), int(b[filled].max())
        if total <= self.SPARSE * (last - first) * len(a) or total < 2000:
            start = np.cumsum(length) - length
            rows = np.arange(total) + np.repeat(a.astype(np.int64) - start, length)
            columns = np.repeat(np.arange(len(a)) + int(view.left), length)
            cover = np.repeat(np.broadcast_to(np.asarray(opacity) * color.alphaF(), len(a)), length)
            self._blend(rows, columns, cover, color)
            return
        left, columns = int(view.left), len(a)
        rows = np.arange(last - first, dtype=np.int16)[:, None]
        start = (a - first).astype(np.int16)
        # Negative differences wrap around to large numbers, so that one comparison is enough.
        inside = np.subtract(rows, start).view(np.uint16) < length.astype(np.uint16)
        alpha = np.broadcast_to(np.rint(255 * np.asarray(opacity) * color.alphaF()), columns).astype(
            np.uint32
        )
        value = alpha << 24
        for shift, channel in zip((16, 8, 0), color.getRgb()[:3], strict=True):
            value |= channel * alpha // 255 << shift
        region = self._layer[first:last, left : left + columns]
        np.multiply(inside, value, out=region, casting="unsafe")
        source = QRect(left, first, region.shape[1], last - first)
        painter.drawImage(source.topLeft(), self._layer_image, source)

    # -- lines -------------------------------------------------------------------------

    @staticmethod
    def _length(y: np.ndarray, view: Viewport) -> float:
        with np.errstate(invalid="ignore"):
            return float(np.nansum(np.abs(np.diff(np.clip(y, view.top, view.bottom)))))

    def _line(
        self, painter: QPainter, x: np.ndarray, y: np.ndarray, color: QColor, width: float, view: Viewport
    ) -> None:
        if self._length(y, view) > MAX_STROKE_LENGTH:
            half = 0.5 * (width - 1)
            top, bottom = _columns_of_line(x, y, view)
            self._spans(painter, top - half, np.fmax(bottom + half, top - half + 1), color, 1.0, view)
            return
        strokes = 1 if width <= 1.05 else math.ceil((width - 1) / 0.7) + 1
        for run in finite_runs(y):
            px, py = x[run], y[run]
            if len(px) == 1:
                px, py = np.array([px[0] - 0.5, px[0] + 0.5]), np.repeat(py, 2)
            if strokes == 1:
                self._stroke(painter, px, py, color)
                continue
            dx, dy = np.gradient(px), np.gradient(py)
            length = np.hypot(dx, dy)
            length[length == 0] = 1.0
            nx, ny = -dy / length, dx / length
            for offset in np.linspace(-0.5, 0.5, strokes) * (width - 0.85):
                self._stroke(painter, px + nx * offset, py + ny * offset, color)

    @staticmethod
    def _stroke(painter: QPainter, x: np.ndarray, y: np.ndarray, color: QColor) -> None:
        painter.setPen(QPen(color, 1.0))
        for run in finite_runs(y):
            painter.drawPolyline(polygon(x[run], y[run]))

    # -- dots --------------------------------------------------------------------------

    def _dots(self, x: np.ndarray, y: np.ndarray, radius: float, color: QColor, view: Viewport) -> None:
        """Round dots with sub-pixel positions, blended straight into the pixels."""
        with np.errstate(invalid="ignore"):
            seen = (x > view.left - radius) & (x < view.right + radius)
            seen &= (y > view.top - radius) & (y < view.bottom + radius)
        x, y = x[seen], y[seen]
        if not len(x):
            return
        reach = math.ceil(radius)
        steps = np.arange(-reach, reach + 1)
        column, row = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        for dy in steps:
            for dx in steps:
                cx, cy = column + dx, row + dy
                cover = radius + 0.5 - np.hypot(cx + 0.5 - x, cy + 0.5 - y)
                keep = (cover > 0) & (cx >= view.left) & (cx < view.right)
                keep &= (cy >= view.top) & (cy < view.bottom)
                if keep.any():
                    self._blend(cy[keep], cx[keep], np.minimum(cover[keep], 1.0), color)

    def _blend(self, rows: np.ndarray, columns: np.ndarray, cover: np.ndarray, color: QColor) -> None:
        """Mix ``color`` into single pixels.  Two colour channels share each 32-bit multiplication."""
        flat, index = self.pixels.reshape(-1), rows * self.width + columns
        old = flat[index]
        share = np.rint(256 * cover).astype(np.uint32)
        rest = np.uint32(256) - share
        r, g, b, _ = color.getRgb()
        outer, inner = np.uint32(0xFF00FF), np.uint32(0x00FF00)
        red_blue = ((old & outer) * rest + np.uint32(r << 16 | b) * share) >> np.uint32(8) & outer
        green = ((old & inner) * rest + np.uint32(g << 8) * share) >> np.uint32(8) & inner
        flat[index] = red_blue | green | np.uint32(0xFF000000)


def _columns_of_line(x: np.ndarray, y: np.ndarray, view: Viewport) -> tuple[np.ndarray, np.ndarray]:
    """Highest and lowest row that a poly-line passes in every pixel column."""
    columns = int(view.width)
    borders = view.left + np.arange(columns + 1)
    good = np.isfinite(y)
    x, y = x[good], y[good]
    at_border = np.interp(borders, x, y, left=np.nan, right=np.nan)
    top, bottom = np.fmin(at_border[:-1], at_border[1:]), np.fmax(at_border[:-1], at_border[1:])
    column = np.floor(x - view.left).astype(np.int64)
    inside = (column >= 0) & (column < columns)
    np.fmin.at(top, column[inside], y[inside])
    np.fmax.at(bottom, column[inside], y[inside])
    return top, bottom


def draw_shape_as_vectors(
    painter: QPainter, shape: Shape, color: QColor, style: TraceStyle, view: Viewport
) -> None:
    """The same picture made of paths, for SVG, where every element stays editable.

    SVG files made by Qt ignore clipping, so everything is cut to the view here.
    """

    def outline(top: np.ndarray, bottom: np.ndarray, opacity: float) -> None:
        x = view.left + np.arange(len(top)) + 0.5
        with np.errstate(invalid="ignore"):
            hidden = (bottom < view.top) | (top > view.bottom)
        top, bottom = (np.where(hidden, np.nan, np.clip(y, view.top, view.bottom)) for y in (top, bottom))
        good = np.isfinite(top) & np.isfinite(bottom)
        for run in finite_runs(np.where(good, 0.0, np.nan)):
            around = np.concatenate((x[run], x[run][::-1]))
            points = polygon(around, np.concatenate((top[run], bottom[run][::-1])))
            painter.setBrush(faded(color, opacity))
            painter.setPen(QPen(faded(color, min(1.0, 1.6 * opacity)), 0.7))
            painter.drawPolygon(points)
        painter.setBrush(Qt.BrushStyle.NoBrush)

    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    if shape.envelope is not None:
        outline(*shape.envelope, ENVELOPE_OPACITY)
    if shape.band is not None:
        outline(*shape.band, 0.75)
    if shape.line is not None:
        painter.setPen(QPen(color, style.width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))  # fmt: skip
        x, y = shape.line
        inside = np.clip(y, view.top, view.bottom)
        with np.errstate(invalid="ignore"):
            cut = np.concatenate(([True], inside != y, [True]))
        y = np.where(cut[:-2] & cut[1:-1] & cut[2:], np.nan, inside)  # a point that no visible line touches
        x = np.clip(x, view.left, view.right)
        for run in finite_runs(y):
            painter.drawPolyline(polygon(x[run], y[run]))
    if shape.dots is not None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        for x, y in zip(*(a.tolist() for a in shape.dots), strict=True):
            if view.top <= y <= view.bottom and view.left <= x <= view.right:
                painter.drawEllipse(QPointF(x, y), shape.dot_radius, shape.dot_radius)
        painter.setBrush(Qt.BrushStyle.NoBrush)


def draw_bar_as_vectors(
    painter: QPainter, columns: np.ndarray, y: float, thickness: float, color: QColor, view: Viewport
) -> None:
    """What :meth:`Canvas.bar` draws, made of one rectangle per stretch of columns."""
    y = min(view.bottom - 0.5 * thickness, max(view.top + 0.5 * thickness, y))
    for run in finite_runs(np.where(columns, 0.0, np.nan)):
        left, right = view.left + run.start, min(view.right, view.left + run.stop)
        painter.fillRect(QRectF(left, y - 0.5 * thickness, right - left, thickness), color)


# --------------------------------------------------------------------------------------
# Graticule and other still parts
# --------------------------------------------------------------------------------------


def grid_colors(colors: theme.Theme, intensity: float) -> tuple[QColor, QColor]:
    """Colour of the division lines and of the axes for an intensity of 0 ... 1; 0.5 is the theme's own."""
    intensity = min(1.0, max(0.0, intensity))
    if intensity <= 0.5:
        return mix(colors.screen, colors.grid, 2 * intensity), mix(colors.screen, colors.axis, 2 * intensity)
    extra = intensity - 0.5
    return mix(colors.grid, colors.screen_text, extra * 0.7), mix(colors.axis, colors.screen_text, extra)


def draw_graticule(
    painter: QPainter, view: Viewport, colors: theme.Theme, style: str, intensity: float
) -> None:
    """Ten by eight divisions: ``full`` grid, ``half`` (crosses at the corners), ``cross`` or ``none``."""
    grid, axis = grid_colors(colors, intensity)
    ratio = painter.device().devicePixelRatioF()

    def snap(value: float) -> float:
        return round(value * ratio) / ratio

    line = max(1, round(ratio)) / ratio

    def vertical(x: float, y0: float, y1: float, color: QColor) -> None:
        painter.fillRect(QRectF(snap(x), snap(y0), line, y1 - y0), color)

    def horizontal(y: float, x0: float, x1: float, color: QColor) -> None:
        painter.fillRect(QRectF(snap(x0), snap(y), x1 - x0, line), color)

    xs = [view.left + view.width * i / H_DIVS for i in range(H_DIVS + 1)]
    ys = [view.top + view.height * i / V_DIVS for i in range(V_DIVS + 1)]
    middle_x, middle_y = xs[H_DIVS // 2], ys[V_DIVS // 2]
    if style == "full":
        for x in xs[1:-1]:
            vertical(x, view.top, view.bottom, grid)
        for y in ys[1:-1]:
            horizontal(y, view.left, view.right, grid)
    elif style == "half":
        for x in xs[1:-1]:
            for y in ys[1:-1]:
                vertical(x, y - 3, y + 4, axis)
                horizontal(y, x - 3, x + 4, axis)
    if style in ("full", "cross"):
        vertical(middle_x, view.top, view.bottom, axis)
        horizontal(middle_y, view.left, view.right, axis)
    if style != "none":
        for i in range(H_DIVS * SUB_TICKS + 1):
            x, size = view.left + view.width * i / (H_DIVS * SUB_TICKS), 5 if i % SUB_TICKS == 0 else 3
            vertical(x, view.top, view.top + size, axis)
            vertical(x, view.bottom - size, view.bottom, axis)
            if style != "half":
                vertical(x, middle_y - size + 1, middle_y + size, axis)
        for i in range(V_DIVS * SUB_TICKS + 1):
            y, size = view.top + view.height * i / (V_DIVS * SUB_TICKS), 5 if i % SUB_TICKS == 0 else 3
            horizontal(y, view.left, view.left + size, axis)
            horizontal(y, view.right - size, view.right, axis)
            if style != "half":
                horizontal(y, middle_x - size + 1, middle_x + size, axis)
    for x in (view.left, view.right):
        vertical(x, view.top, view.bottom + line, axis)
    for y in (view.top, view.bottom):
        horizontal(y, view.left, view.right + line, axis)


def draw_hatching(painter: QPainter, area: QRectF, color: QColor, spacing: float, rising: bool) -> None:
    """Diagonal lines; two channels use opposite directions so that both can be told apart.

    The ends are computed instead of clipped, because SVG files do not take over the clipping.
    """
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(color, 1.0))
    width, height = area.width(), area.height()
    start = -height + (-(area.left() + area.top()) % spacing)
    for offset in np.arange(start, width, spacing).tolist():
        x0, x1 = max(0.0, offset), min(width, offset + height)
        if x1 - x0 < 0.5:
            continue
        y0, y1 = x0 - offset, x1 - offset  # distance from the edge where the line begins
        if rising:
            y0, y1 = height - y0, height - y1
        painter.drawLine(
            QPointF(area.left() + x0, area.top() + y0), QPointF(area.left() + x1, area.top() + y1)
        )


def draw_input_limits(
    painter: QPainter,
    view: Viewport,
    items: Iterable[TraceItem],
    active: str,
    fonts: Fonts,
    colors: theme.Theme,
) -> None:
    """Mark the part of the screen that lies outside the input range of the ADC.

    The whole zone is hatched for a trace that reaches into it.  Otherwise a narrow edge is enough, and only
    for the active trace: with stacked channels the zones would cover most of the screen.
    """
    for item in items:
        clipped = item.trace.clipped_low or item.trace.clipped_high
        if item.limits is None or not (clipped or item.key == active):
            continue
        for value, above in zip(item.limits, (False, True), strict=True):
            div = item.div(value)
            if (above and div >= view.high) or (not above and div <= view.low):
                continue
            y = min(view.bottom, max(view.top, view.y(div)))
            height = (y - view.top) if above else (view.bottom - y)
            if not clipped:
                height = min(height, 7.0)
            area = QRectF(view.left, y - height if above else y, view.width, height)
            draw_hatching(painter, area, mix(colors.screen, item.color, 0.30), 9.0, item.key == "CH1")
            painter.fillRect(QRectF(view.left, y - 0.5, view.width, 1), mix(colors.screen, item.color, 0.5))
            if not clipped:
                continue
            side = "above" if above else "below"
            text = f"{item.key} cannot read {side} {format_si(value, item.trace.unit, 3)}"
            size = fonts.width(text) + 10
            box = QRectF(view.right - size - 8, y - fonts.line - 9 if above else y + 9, size, fonts.line)
            if item.key != "CH1":
                box.moveLeft(view.left + 8)
            if box.top() < view.top or box.bottom() > view.bottom:
                continue
            painter.fillRect(box, QColor(colors.screen))
            painter.setFont(fonts.small)
            painter.setPen(mix(colors.screen, item.color, 0.85))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)


def draw_mask_limits(
    painter: QPainter, view: Viewport, mask: Mask, item: TraceItem, colors: theme.Theme
) -> None:
    """Forbidden zones of a mask test: above the upper line, below the lower one, inside polygons."""
    columns = max(2, int(view.width))
    t = view.time(view.left + np.arange(columns) + 0.5)
    x = view.x(t)
    color = QColor(colors.error)
    painter.save()
    painter.setClipRect(view.rect, Qt.ClipOperation.IntersectClip)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    for limit, edge in zip(mask.limits(t), (view.top, view.bottom), strict=True):
        with np.errstate(invalid="ignore", over="ignore"):
            y = np.clip(view.y(item.div(limit)), view.top, view.bottom)
        for run in finite_runs(np.where(np.isfinite(limit), y, np.nan)):
            if run.stop - run.start < 2:
                continue
            ends = np.array([edge, edge])
            points = polygon(
                np.concatenate((x[run], x[run][[-1, 0]])),
                np.concatenate((y[run], ends)),
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(faded(color, 0.13))
            painter.drawPolygon(points)
            painter.setPen(QPen(faded(color, 0.75), 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolyline(polygon(x[run], y[run]))
    painter.setPen(QPen(faded(color, 0.75), 1.0))
    painter.setBrush(faded(color, 0.13))
    for corners in mask.polygons:
        x, y = view.x(corners[:, 0]), view.y(item.div(corners[:, 1]))
        painter.drawPolygon(polygon(np.clip(x, view.left, view.right), np.clip(y, view.top, view.bottom)))
    painter.restore()


def chip_box(x: float, y: float, text: str, fonts: Fonts) -> QRectF:
    """Area that :func:`draw_chip` covers."""
    return QRectF(x, y, fonts.width(text) + 14, fonts.line + 6)


def draw_chip(
    painter: QPainter, x: float, y: float, text: str, fonts: Fonts, ink: QColor, fill: QColor, border: QColor
) -> QRectF:
    """Small rounded label with its upper left corner at (x, y); returns the area it covers."""
    box = chip_box(x, y, text, fonts)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(border, 1))
    painter.setBrush(fill)
    painter.drawRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(ink)
    painter.setFont(fonts.small)
    painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
    return box


def draw_tag(
    painter: QPainter, tip: QPointF, text: str, size: tuple[float, float], point: str, color: QColor,
    fonts: Fonts, *, shift: float = 0.0, hollow: str = "",
) -> QRectF:  # fmt: skip
    """Marker with a point at ``tip``: ``point`` is the direction it looks in ("right", "left", "down").

    ``shift`` moves the body along the edge while the tip stays, so that neighbours do not cover each other.
    ``hollow`` is a fill colour for markers that are not selected.
    """
    width, height = size
    nose = 6.0
    if point == "down":
        body = QRectF(tip.x() - width / 2 + shift, tip.y() - nose - height, width, height)
        corners = [body.bottomLeft(), body.topLeft(), body.topRight(), body.bottomRight(), tip]
    elif point == "right":
        body = QRectF(tip.x() - nose - width, tip.y() - height / 2 + shift, width, height)
        corners = [body.topRight(), body.topLeft(), body.bottomLeft(), body.bottomRight(), tip]
    else:
        body = QRectF(tip.x() + nose, tip.y() - height / 2 + shift, width, height)
        corners = [body.topLeft(), body.topRight(), body.bottomRight(), body.bottomLeft(), tip]
    path = QPainterPath()
    path.addPolygon(QPolygonF(corners))
    path.closeSubpath()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(
        QPen(color, 1.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    )
    painter.setBrush(QColor(hollow) if hollow else color)
    painter.drawPath(path)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(color if hollow else theme.ink_on(color))
    painter.setFont(fonts.bold)
    painter.drawText(body, Qt.AlignmentFlag.AlignCenter, text)
    return body.united(QRectF(tip.x() - 1, tip.y() - 1, 2, 2))


def spread(positions: list[float], gap: float, low: float, high: float) -> list[float]:
    """Move labels apart until they are ``gap`` away from each other, keeping their order."""
    order = sorted(range(len(positions)), key=positions.__getitem__)
    placed = [0.0] * len(positions)
    previous = -math.inf
    for index in order:
        previous = placed[index] = max(positions[index], previous + gap, low)
    limit = high
    for index in reversed(order):
        placed[index] = min(placed[index], limit)
        limit = placed[index] - gap
    return placed


# --------------------------------------------------------------------------------------
# Phosphor
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PhosphorSetup:
    """What the persistence picture shows.  A change of anything geometric clears it."""

    view: Viewport  # in map pixels
    traces: tuple[tuple[str, float, float, str], ...]  # key, units per division, position, colour
    interpolation: Interpolation
    infinite: bool
    seconds: float
    palette: str
    dark: bool
    generation: int = 0  # raised by "clear" and by settings that change what the traces mean

    def geometry(self) -> tuple:
        return self.view, self.traces, self.interpolation, self.infinite, self.generation


def phosphor_palette(name_or_color: str, dark: bool) -> np.ndarray:
    """Look-up table that is readable on the screen colour of the theme.

    The palettes end in white, which cannot be seen on paper.  On a light screen single colours get
    stronger instead of brighter, and the others run backwards.
    """
    if name_or_color in PALETTES:
        table = PALETTES[name_or_color]
        if dark or name_or_color == "spectral":
            return table
        turned = table[::-1].copy()
        turned[:, 3] = table[:, 3]
        return turned
    if dark:
        return color_palette(name_or_color)
    table = np.empty((256, 4), np.uint8)
    table[:, :3] = QColor(name_or_color).getRgb()[:3]
    table[:, 3] = np.round(255 * np.linspace(0, 1, 256) ** 0.6)
    return table


class Phosphor(QObject):
    """Accumulates every triggered record on its own thread and hands finished pictures to the GUI.

    Feeding is thread-safe and never blocks: records that come faster than they can be drawn are dropped.
    """

    updated = Signal()

    MAX_COLUMNS, MAX_ROWS = 1000, 480
    INTERVAL = 1 / 30  # s between pictures
    BUDGET = 0.4  # share of the interval that may be spent on adding records

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._wake = threading.Condition()
        self._waiting: deque[Mapping[str, Trace]] = deque(maxlen=64)
        self._setup: PhosphorSetup | None = None
        self._fading = False
        self._thread: threading.Thread | None = None
        self._images: list[QImage] = []
        self._cache = ExtremeCache()
        self._last_number: int | None = None
        self._maps_lock = threading.Lock()  # held while the maps are written or read
        self._maps: dict[str, PersistenceMap] = {}
        self._mapped: PhosphorSetup | None = None  # what the maps were made for

    @property
    def images(self) -> list[QImage]:
        return self._images

    def images_in(self, colors: Mapping[str, str], dark: bool) -> list[QImage]:
        """The present pictures for another theme, given by its trace colours and whether its screen is dark.

        Like :attr:`images` this is empty until something has been collected.
        """
        with self._maps_lock:
            setup = self._setup
            if setup is None or not self._images or self._mapped is None:
                return []
            if self._mapped.geometry() != setup.geometry():
                return []  # the maps still show what was wanted before
            traces = tuple((key, *place, colors.get(key, color)) for key, *place, color in setup.traces)
            setup = replace(setup, traces=traces, dark=dark)
            return [self._picture(one, key, setup) for key, one in self._maps.items() if one.traces]

    @property
    def active(self) -> bool:
        return self._setup is not None

    def configure(self, setup: PhosphorSetup | None, fading: bool) -> None:
        """``setup`` None switches the phosphor off.  ``fading`` False freezes the picture."""
        with self._wake:
            if setup == self._setup and fading == self._fading:
                return
            if setup is None or self._setup is None or setup.geometry() != self._setup.geometry():
                self._waiting.clear()
                self._images = []
                self._last_number = None
            self._setup, self._fading = setup, fading
            if setup is not None and self._thread is None:
                self._thread = threading.Thread(target=self._work, name="phosphor", daemon=True)
                self._thread.start()
            self._wake.notify()

    def feed(self, traces: Mapping[str, Trace], number: int | None = None) -> None:
        """Add a record.  One that comes again with the same ``number`` is not drawn twice in one picture."""
        with self._wake:
            if self._setup is None or (number is not None and number == self._last_number):
                return
            if number is not None:
                self._last_number = number
            self._waiting.append(traces)
            self._wake.notify()

    def close(self) -> None:
        """Switch off and wait for the thread."""
        thread = self._thread
        self.configure(None, False)
        if thread is not None:
            thread.join(timeout=2)

    # -- worker thread -----------------------------------------------------------------

    def _work(self) -> None:
        setup: PhosphorSetup | None = None
        last = time.perf_counter()
        bright = False  # something is left to fade
        while True:
            with self._wake:
                if not self._waiting and setup is self._setup:
                    self._wake.wait(self.INTERVAL if self._fading and bright else None)
                if self._setup is None:
                    self._thread, self._maps, self._mapped = None, {}, None
                    return
                before, setup, fading = setup, self._setup, self._fading
                records = list(self._waiting)
                self._waiting.clear()
            started = time.perf_counter()
            with self._maps_lock:
                if before is None or before.geometry() != setup.geometry():
                    self._maps = self._new_maps(setup)
                self._mapped, maps = setup, self._maps
                for one in maps.values():
                    one.time_constant = math.inf if setup.infinite else setup.seconds
                    if fading:
                        one.decay(started - last)
                last = started
                for traces in reversed(records):  # the newest first; what does not fit in time is lost
                    self._add(maps, setup, traces)
                    if time.perf_counter() - started > self.BUDGET * self.INTERVAL:
                        break
                images = [self._picture(one, key, setup) for key, one in maps.items() if one.traces]
            bright = bool(images)
            with self._wake:
                if self._setup is not setup and (
                    self._setup is None or self._setup.geometry() != setup.geometry()
                ):
                    continue
                self._images = images
            try:
                self.updated.emit()
            except RuntimeError:  # the widget was deleted
                return
            time.sleep(max(0.0, self.INTERVAL - (time.perf_counter() - started)))

    @staticmethod
    def _new_maps(setup: PhosphorSetup) -> dict[str, PersistenceMap]:
        """One map per trace in its own colour, or one for all when colour means frequency."""
        keys = [""] if setup.infinite else [key for key, *_ in setup.traces]
        maps = {key: PersistenceMap(int(setup.view.width), int(setup.view.height)) for key in keys}
        for one in maps.values():
            one.set_view((setup.view.t_start, setup.view.t_stop), (setup.view.low, setup.view.high))
        return maps

    def _add(
        self, maps: dict[str, PersistenceMap], setup: PhosphorSetup, traces: Mapping[str, Trace]
    ) -> None:
        for key, units_per_div, position, _ in setup.traces:
            trace = traces.get(key)
            if trace is None or not len(trace.y):
                continue
            t, y = self._points(trace, setup)
            if len(t):
                maps["" if setup.infinite else key].add(t, y / units_per_div + position)

    def _points(self, trace: Trace, setup: PhosphorSetup) -> tuple[np.ndarray, np.ndarray]:
        view, columns = setup.view, int(setup.view.width)
        near = _nearby(trace, view)
        count = near.stop - near.start
        if count > 64 * columns or (trace.y_min is not None and count > columns):
            low = trace.y if trace.y_min is None else trace.y_min
            high = trace.y if trace.y_max is None else trace.y_max
            fine = Viewport(0, 0, min(count, 16 * columns), 1, view.t_start, view.t_stop)
            least, most = column_extremes(self._cache, low, high, trace, fine)
            _, levels = interleave_minmax(least, least, most)
            # Evenly spaced in time, so that the beam also dwells between the extremes.
            return fine.time(0.5 * np.arange(len(levels)) + 0.25), levels
        t = trace.t0 + np.arange(near.start, near.stop) * trace.dt
        if setup.interpolation is Interpolation.STEP and count:
            return step_points(trace.y[near], t[0], trace.dt)
        if setup.interpolation is Interpolation.SINC and 4 <= count < columns:
            t = np.linspace(max(view.t_start, t[0]), min(view.t_stop, t[-1]), columns)
            return t, sinc_resample(trace.y, trace.t0, trace.dt, t)
        return t, trace.y[near]

    @staticmethod
    def _picture(one: PersistenceMap, key: str, setup: PhosphorSetup) -> QImage:
        colors = {name: color for name, _, _, color in setup.traces}
        pixels = one.to_rgba(phosphor_palette(colors.get(key, setup.palette), setup.dark))
        image = QImage(pixels.data, one.width, one.height, 4 * one.width, QImage.Format.Format_RGBA8888)
        return image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)  # a copy, fast to draw
