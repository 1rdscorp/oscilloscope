# SPDX-License-Identifier: GPL-3.0-or-later
"""Math channels: a small, safe expression language over traces.

An expression such as ``lowpass(CH1 - CH2, 10k) * 2`` is parsed with :mod:`ast` and
evaluated by a walker that knows a fixed set of node types, names and functions.  Python's
``eval`` is never involved: attribute access, subscripts, strings, keyword arguments and
everything else outside the white list is refused with a message that names the column.

Language
--------
* Traces ``CH1 CH2 MATH1..MATH4 REF1..REF4`` (also ``C1``, ``M1``, ``R1``; any case), ``t`` =
  time in seconds relative to the trigger, constants ``pi``, ``e``, ``dt`` (sample interval)
  and ``fs`` (sample rate).  Numbers take SI suffixes: ``10k``, ``2.5M``, ``3u``.
* ``+ - * / // % **``; comparisons and ``and or not`` (or ``& | ^ ~``) give 1 or 0;
  ``a if condition else b``.
* Functions: see :data:`FUNCTIONS`.

Traces with different sampling are brought to the finest sample interval over the time
span they share (linear interpolation).  Samples without a finite result become NaN.

Units follow the operations: V * A = W, V / A = ohm, V * V = V squared, a derivative is per second, an
integral times second.  Sums of unlike units, and functions of numbers such as ``sin``,
have no unit.  The unit typed by the user always wins.
"""

from __future__ import annotations

import ast
import difflib
import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import scipy.ndimage
import scipy.signal

from ..core.types import FilterKind, MathSettings, Trace
from .filters import zero_phase_butterworth
from .interpolation import linear_resample, sinc_resample
from .jitter import find_edges
from .spectrum import fill_gaps

log = logging.getLogger(__name__)

MAX_LENGTH = 500
MAX_DEPTH = 64
MAX_GRID = 1 << 25

TRACE_NAMES = (
    "CH1", "CH2", *(f"MATH{i}" for i in range(1, 5)), *(f"REF{i}" for i in range(1, 5)),
)  # fmt: skip
CONSTANTS = {
    "t": "time in seconds, 0 at the trigger",
    "pi": "3.14159...",
    "e": "2.71828...",
    "dt": "sample interval in seconds",
    "fs": "sample rate in hertz",
}
_TRACE_ALIASES = {
    **{name.lower(): name for name in TRACE_NAMES},
    **{f"c{i}": f"CH{i}" for i in (1, 2)},
    **{f"m{i}": f"MATH{i}" for i in range(1, 5)},
    **{f"r{i}": f"REF{i}" for i in range(1, 5)},
}


class MathError(ValueError):
    """An expression that cannot be used; the message is meant for the user."""

    def __init__(self, message: str, column: int = 0) -> None:
        super().__init__(f"{message} (column {column})" if column else message)
        self.column = column  # 1-based, 0 = not tied to a position


# --------------------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------------------

_Dims = tuple[tuple[str, float], ...]  # sorted (symbol, exponent) pairs; () = plain number
_NUMBER: _Dims = ()

_NAMED_UNITS: dict[str, _Dims] = {
    "W": (("A", 1), ("V", 1)),
    "\N{GREEK CAPITAL LETTER OMEGA}": (("A", -1), ("V", 1)),
    "S": (("A", 1), ("V", -1)),
    "Hz": (("s", -1),),
    "J": (("A", 1), ("V", 1), ("s", 1)),
    "C": (("A", 1), ("s", 1)),
}
_UNIT_SPELLINGS = {"ohm": "\N{GREEK CAPITAL LETTER OMEGA}", "Ohm": "\N{GREEK CAPITAL LETTER OMEGA}", "\N{OHM SIGN}": "\N{GREEK CAPITAL LETTER OMEGA}"}  # fmt: skip
_NAMED_DIMS = {dims: name for name, dims in _NAMED_UNITS.items()}


def _parse_unit(unit: str) -> _Dims:
    unit = _UNIT_SPELLINGS.get(unit.strip(), unit.strip())
    if not unit:
        return _NUMBER
    if unit.endswith("\N{SUPERSCRIPT TWO}"):
        return _unit_power(_parse_unit(unit[:-1]), 2)
    return _NAMED_UNITS.get(unit, ((unit, 1),))


def _unit_product(a: _Dims, b: _Dims, sign: int = 1) -> _Dims:
    total = dict(a)
    for symbol, exponent in b:
        total[symbol] = total.get(symbol, 0) + sign * exponent
    return tuple(sorted((s, x) for s, x in total.items() if x))


def _unit_power(a: _Dims, exponent: float) -> _Dims:
    return tuple((s, x * exponent) for s, x in a) if exponent else _NUMBER


def _format_unit(dims: _Dims) -> str:
    if not dims:
        return ""
    if dims in _NAMED_DIMS:
        return _NAMED_DIMS[dims]
    for name, named in _NAMED_UNITS.items():  # squares of W, ohm ...
        if dims == _unit_power(named, 2):
            return f"{name}\N{SUPERSCRIPT TWO}"

    def factor(symbol: str, x: float) -> str:
        marks = {1: "", 2: "\N{SUPERSCRIPT TWO}", 3: "\N{SUPERSCRIPT THREE}"}
        return symbol + marks.get(x, f"^{x:g}")

    above = "\N{MIDDLE DOT}".join(factor(s, x) for s, x in dims if x > 0)
    below = "\N{MIDDLE DOT}".join(factor(s, -x) for s, x in dims if x < 0)
    return above if not below else f"{above or '1'}/{below}"


# --------------------------------------------------------------------------------------
# Common time grid
# --------------------------------------------------------------------------------------


@dataclass
class TimeGrid:
    t0: float
    dt: float
    n: int
    y: dict[str, np.ndarray] = field(default_factory=dict)  # float64 on this grid


def align_traces(traces: Mapping[str, Trace], dt: float | None = None) -> TimeGrid:
    """Bring traces to one time grid without touching those that already fit.

    The grid covers the span that all traces share, with the smallest sample interval or
    ``dt``.  The finest trace keeps its own sampling instants.  Linear interpolation does
    not filter: a ``dt`` larger than that of the traces can alias.
    """
    if not traces:
        raise MathError("There is no trace to calculate with.")
    if any(tr.dt <= 0 or len(tr.y) == 0 for tr in traces.values()):
        raise MathError("A trace is empty.")
    finest = min(traces.values(), key=lambda tr: tr.dt)
    step = dt if dt and dt > 0 else finest.dt
    tolerance = 1e-6 * finest.dt
    same = all(
        len(tr.y) == len(finest.y)
        and abs(tr.t0 - finest.t0) <= tolerance
        and abs(tr.dt - finest.dt) * len(tr.y) <= tolerance
        for tr in traces.values()
    )
    if same and step == finest.dt:
        grid = TimeGrid(finest.t0, step, len(finest.y))
        grid.y = {name: np.asarray(tr.y, dtype=np.float64) for name, tr in traces.items()}
        return grid
    start = max(tr.t0 for tr in traces.values())
    stop = min(tr.t0 + (len(tr.y) - 1) * tr.dt for tr in traces.values())
    first = math.ceil((start - finest.t0) / finest.dt - 1e-6)
    start = finest.t0 + first * finest.dt
    if stop < start - tolerance:
        raise MathError("The traces do not overlap in time.")
    n = math.floor((stop - start) / step + 1e-6) + 1
    if n > MAX_GRID:
        raise MathError(f"The result would have {n / 1e6:.0f} million samples.")
    grid = TimeGrid(start, step, n)
    index = np.arange(n, dtype=np.float64)
    for name, tr in traces.items():
        y = np.asarray(tr.y, dtype=np.float64)
        offset, ratio = (start - tr.t0) / tr.dt, step / tr.dt
        whole = round(offset)
        if abs(offset - whole) < 1e-6 and abs(ratio - 1) * n < 1e-6 and whole + n <= len(y):
            grid.y[name] = y[whole : whole + n]
        else:
            grid.y[name] = np.interp(offset + index * ratio, np.arange(len(y), dtype=np.float64), y)
    return grid


# --------------------------------------------------------------------------------------
# Functions
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Value:
    data: np.ndarray | np.float64  # an array on the grid or a number
    unit: _Dims = _NUMBER


_Impl = Callable[..., _Value]


@dataclass(frozen=True)
class MathFunction:
    """Help entry and implementation of one function."""

    name: str
    signature: str
    help: str
    group: str
    min_args: int
    max_args: int
    number_args: tuple[int, ...]  # positions that take a number, not a trace
    gives_number: bool  # the result is one number for the whole record
    impl: _Impl = field(repr=False, compare=False)


#: Function name -> help, in the order of the documentation.
FUNCTIONS: dict[str, MathFunction] = {}
_FUNCTION_ALIASES = {
    "normalize": "normalise",
    "sqr": "sq",
    "movavg": "avg",
    "smooth": "avg",
    "stdev": "std",
    "integral": "integ",
    "derivative": "diff",
}


def _function(
    signature: str, help_text: str, group: str, *, numbers: tuple[int, ...] = (), gives_number: bool = False
) -> Callable[[_Impl], _Impl]:
    """Register an implementation ``impl(grid, *values) -> _Value``.

    The argument count follows from the signature: ``n=5`` is optional, ``...`` repeats.
    """

    def decorate(impl: _Impl) -> _Impl:
        name, _, rest = signature.partition("(")
        args = [a.strip() for a in rest.rstrip(")").split(",")]
        open_ended = args[-1] == "..."
        args = [a for a in args if a != "..."]
        required = sum("=" not in a for a in args)
        FUNCTIONS[name] = MathFunction(
            name,
            signature,
            help_text,
            group,
            required,
            16 if open_ended else len(args),
            numbers,
            gives_number,
            impl,
        )
        return impl

    return decorate


def _array(grid: TimeGrid, v: _Value) -> np.ndarray:
    return v.data if np.ndim(v.data) else np.full(grid.n, float(v.data))


def _is_plain(v: _Value) -> bool:
    return np.ndim(v.data) == 0 and v.unit == _NUMBER


def _shared_unit(*values: _Value) -> _Dims:
    """Unit of a sum: plain numbers adapt to the others, unlike units give none."""
    units = {v.unit for v in values if not _is_plain(v)}
    return units.pop() if len(units) == 1 else _NUMBER


def _truth(x: np.ndarray | np.float64) -> np.ndarray:
    return (x != 0) & ~np.isnan(x)


def _through(x: np.ndarray, operation: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Apply an operation with memory; invalid samples are bridged first and stay invalid."""
    bad = ~np.isfinite(x)
    if not bad.any():
        return operation(x)
    y = np.array(operation(fill_gaps(x)))
    y[bad] = np.nan
    return y


def _count(v: _Value, n: int, *, odd: bool = True) -> int:
    """A window length in samples between 1 and the record length."""
    value = float(v.data)
    if not math.isfinite(value) or value < 1:
        raise MathError("the number of samples must be at least 1")
    count = min(round(value), max(n, 1))
    if odd and count % 2 == 0:
        count += 1 if count < n else -1
    return max(count, 1)


def _elementwise(ufunc: np.ufunc, unit: _Dims | None) -> _Impl:
    """``unit`` None keeps the unit of the argument."""

    def impl(grid: TimeGrid, x: _Value) -> _Value:
        return _Value(ufunc(x.data), x.unit if unit is None else unit)

    return impl


def _reduction(reduce: Callable[[np.ndarray], float]) -> _Impl:
    def impl(grid: TimeGrid, x: _Value) -> _Value:
        data = np.atleast_1d(x.data)
        data = data[np.isfinite(data)]
        return _Value(np.float64(reduce(data) if len(data) else np.nan), x.unit)

    return impl


for _name, _ufunc, _unit, _help in (
    ("abs", np.abs, None, "Absolute value"),
    ("sign", np.sign, _NUMBER, "-1, 0 or 1"),
    ("floor", np.floor, None, "Next integer below"),
    ("ceil", np.ceil, None, "Next integer above"),
    ("exp", np.exp, _NUMBER, "e to the power of x"),
    ("ln", np.log, _NUMBER, "Natural logarithm; no result for x <= 0"),
    ("log10", np.log10, _NUMBER, "Logarithm to base 10"),
    ("log2", np.log2, _NUMBER, "Logarithm to base 2"),
    ("sin", np.sin, _NUMBER, "Sine of x in radians"),
    ("cos", np.cos, _NUMBER, "Cosine of x in radians"),
    ("tan", np.tan, _NUMBER, "Tangent of x in radians"),
    ("asin", np.arcsin, _NUMBER, "Arc sine in radians"),
    ("acos", np.arccos, _NUMBER, "Arc cosine in radians"),
    ("atan", np.arctan, _NUMBER, "Arc tangent in radians"),
    ("sinh", np.sinh, _NUMBER, "Hyperbolic sine"),
    ("cosh", np.cosh, _NUMBER, "Hyperbolic cosine"),
    ("tanh", np.tanh, _NUMBER, "Hyperbolic tangent"),
):
    _group = "Arithmetic" if _name in ("abs", "sign", "floor", "ceil") else "Exponential and trigonometric"
    _function(f"{_name}(x)", _help, _group)(_elementwise(_ufunc, _unit))


@_function("sqrt(x)", "Square root; no result for x < 0", "Arithmetic")
def _sqrt(grid: TimeGrid, x: _Value) -> _Value:
    return _Value(np.sqrt(x.data), _unit_power(x.unit, 0.5))


@_function("sq(x)", "Square", "Arithmetic")
def _sq(grid: TimeGrid, x: _Value) -> _Value:
    return _Value(x.data * x.data, _unit_power(x.unit, 2))


@_function("round(x, digits=0)", "Round to a number of decimals", "Arithmetic", numbers=(1,))
def _round(grid: TimeGrid, x: _Value, digits: _Value = _Value(np.float64(0))) -> _Value:
    decimals = float(digits.data)
    if not -15 <= decimals <= 15:
        raise MathError("the number of decimals must be between -15 and 15")
    return _Value(np.round(x.data, round(decimals)), x.unit)


@_function("atan2(y, x)", "Angle of the point (x, y) in radians, -pi ... pi", "Exponential and trigonometric")
def _atan2(grid: TimeGrid, y: _Value, x: _Value) -> _Value:
    return _Value(np.arctan2(y.data, x.data))


@_function("clip(x, low, high)", "Limit x to the range low ... high", "Arithmetic")
def _clip(grid: TimeGrid, x: _Value, low: _Value, high: _Value) -> _Value:
    return _Value(np.minimum(np.maximum(x.data, low.data), high.data), _shared_unit(x, low, high))


def _extreme(pairwise: np.ufunc) -> _Impl:
    def impl(grid: TimeGrid, first: _Value, *others: _Value) -> _Value:
        if not others:
            return _reduction(pairwise.reduce)(grid, first)
        result = first.data
        for other in others:
            result = pairwise(result, other.data)
        return _Value(result, _shared_unit(first, *others))

    return impl


_function(
    "min(a, ...)", "Smallest of several arguments, sample by sample; min(CH1) is the minimum of the record", "Arithmetic"
)(_extreme(np.minimum))  # fmt: skip
_function(
    "max(a, ...)", "Largest of several arguments, sample by sample; max(CH1) is the maximum of the record", "Arithmetic"
)(_extreme(np.maximum))  # fmt: skip


@_function("where(condition, a, b)", "a where the condition is true (not 0), else b", "Logic")
def _where(grid: TimeGrid, condition: _Value, a: _Value, b: _Value) -> _Value:
    return _Value(np.where(_truth(condition.data), a.data, b.data), _shared_unit(a, b))


@_function("deadband(x, width)", "x where |x| > width, else 0", "Logic")
def _deadband(grid: TimeGrid, x: _Value, width: _Value) -> _Value:
    return _Value(np.where(np.abs(x.data) > width.data, x.data, 0.0), x.unit)


@_function(
    "schmitt(x, low, high)",
    "Comparator with hysteresis: 1 from x >= high until x <= low",
    "Logic",
    numbers=(1, 2),
)
def _schmitt(grid: TimeGrid, x: _Value, low: _Value, high: _Value) -> _Value:
    lo, hi = float(low.data), float(high.data)
    if not lo <= hi:
        raise MathError("the low threshold must not be above the high threshold")
    y = _array(grid, x)
    state = np.where(y >= hi, 1, np.where(y <= lo, 0, -1)).astype(np.int8)
    last = np.maximum.accumulate(np.where(state >= 0, np.arange(len(y)), 0))
    held = state[last]
    held[held < 0] = int(len(y) > 0 and y[0] >= (lo + hi) / 2)
    return _Value(held.astype(np.float64))


for _name, _reduce, _help in (
    ("mean", np.mean, "Mean value of the record"),
    ("rms", lambda y: math.sqrt(np.mean(y * y)), "Root mean square of the record, DC included"),
    ("std", np.std, "Standard deviation of the record = AC RMS"),
    ("median", np.median, "Median of the record"),
    ("vpp", np.ptp, "Peak-to-peak value of the record"),
):
    _function(f"{_name}(x)", _help, "Whole record", gives_number=True)(_reduction(_reduce))


def _slope(x: np.ndarray, window: int) -> np.ndarray:
    """Least-squares slope per sample over a centred window (odd, >= 3)."""
    if len(x) < 3:
        return np.gradient(x) if len(x) == 2 else np.zeros_like(x)
    window = min(max(window, 3), len(x) if len(x) % 2 else len(x) - 1)
    half = window // 2
    ramp = np.arange(half, -half - 1, -1, dtype=np.float64)
    # Odd reflection continues the trend beyond both ends of the record.
    padded = np.pad(x, half, mode="reflect", reflect_type="odd")
    return scipy.signal.convolve(padded, ramp / np.sum(ramp * ramp), mode="valid")


@_function(
    "diff(x, n=5)",
    "Derivative dx/dt: slope of a straight line fitted to n samples. A larger n gives less noise",
    "Calculus",
    numbers=(1,),
)
def _diff(grid: TimeGrid, x: _Value, n: _Value = _Value(np.float64(5))) -> _Value:
    window = _count(n, grid.n)
    y = _through(_array(grid, x), lambda v: _slope(v, window)) / grid.dt
    return _Value(y, _unit_product(x.unit, (("s", 1),), -1))


@_function(
    "integ(x, remove_mean=0)",
    "Integral over time, starting with 0 at the left end. integ(x, 1) removes the mean first, so that an offset does not run away",
    "Calculus",
    numbers=(1,),
)
def _integ(grid: TimeGrid, x: _Value, remove_mean: _Value = _Value(np.float64(0))) -> _Value:
    y = fill_gaps(_array(grid, x))
    if remove_mean.data:
        y -= y.mean()
    area = np.zeros_like(y)
    np.cumsum((y[1:] + y[:-1]) * (0.5 * grid.dt), out=area[1:])
    return _Value(area, _unit_product(x.unit, (("s", 1),)))


@_function("cumsum(x)", "Running sum of the samples", "Calculus")
def _cumsum(grid: TimeGrid, x: _Value) -> _Value:
    return _Value(np.cumsum(fill_gaps(_array(grid, x))), x.unit)


def _zero_phase(grid: TimeGrid, y: np.ndarray, kind: str, corners: Sequence[float], order: int) -> np.ndarray:
    """``corners`` in Hz, below half the sample rate."""
    low, high = (max(c * grid.dt, 1e-15) for c in (corners[0], corners[-1]))
    return _through(y, lambda v: zero_phase_butterworth(v, FilterKind(kind), low, high, order))


def _butterworth(grid: TimeGrid, x: _Value, kind: str, corners: Sequence[_Value], order: _Value) -> _Value:
    """Zero-phase Butterworth filter.

    Corners at or above half the sample rate leave everything (low pass) or nothing (high
    pass), so that an expression survives a change of the time base.
    """
    f = [float(c.data) for c in corners]
    if not all(math.isfinite(c) and c > 0 for c in f):
        raise MathError("the corner frequency must be above 0")
    if len(f) == 2 and f[0] >= f[1]:
        raise MathError("the lower corner frequency must be below the upper one")
    poles = float(order.data)
    if not 1 <= poles <= 8:
        raise MathError("the filter order must be between 1 and 8")
    nyquist = 0.5 / grid.dt
    y = _array(grid, x)
    if f[0] >= nyquist:
        return _Value(np.array(y) if kind in ("lowpass", "bandstop") else np.zeros_like(y), x.unit)
    if len(f) == 2 and f[1] >= nyquist:
        kind, f = ("highpass" if kind == "bandpass" else "lowpass"), f[:1]
    return _Value(_zero_phase(grid, y, kind, f, round(poles)), x.unit)


_ORDER = _Value(np.float64(2))


@_function(
    "lowpass(x, fc, order=2)",
    "Butterworth low pass without phase shift; -6 dB at fc because it runs forwards and backwards",
    "Filters",
    numbers=(1, 2),
)
def _lowpass(grid: TimeGrid, x: _Value, fc: _Value, order: _Value = _ORDER) -> _Value:
    return _butterworth(grid, x, "lowpass", (fc,), order)


@_function(
    "highpass(x, fc, order=2)",
    "Butterworth high pass without phase shift; -6 dB at fc",
    "Filters",
    numbers=(1, 2),
)
def _highpass(grid: TimeGrid, x: _Value, fc: _Value, order: _Value = _ORDER) -> _Value:
    return _butterworth(grid, x, "highpass", (fc,), order)


@_function(
    "bandpass(x, f1, f2, order=2)", "Keeps f1 ... f2, without phase shift", "Filters", numbers=(1, 2, 3)
)
def _bandpass(grid: TimeGrid, x: _Value, f1: _Value, f2: _Value, order: _Value = _ORDER) -> _Value:
    return _butterworth(grid, x, "bandpass", (f1, f2), order)


@_function(
    "bandstop(x, f1, f2, order=2)", "Removes f1 ... f2, without phase shift", "Filters", numbers=(1, 2, 3)
)
def _bandstop(grid: TimeGrid, x: _Value, f1: _Value, f2: _Value, order: _Value = _ORDER) -> _Value:
    return _butterworth(grid, x, "bandstop", (f1, f2), order)


@_function(
    "notch(x, f0, q=10)", "Removes one frequency, e.g. 50 Hz hum; width = f0 / q", "Filters", numbers=(1, 2)
)
def _notch(grid: TimeGrid, x: _Value, f0: _Value, q: _Value = _Value(np.float64(10))) -> _Value:
    frequency, quality = float(f0.data), float(q.data)
    if not (frequency > 0 and quality > 0):
        raise MathError("the frequency and q must be above 0")
    y = _array(grid, x)
    if frequency >= 0.5 / grid.dt:
        return _Value(np.array(y), x.unit)
    # Corners of a first-order band stop with its zero exactly at the frequency.
    centre = math.tan(math.pi * frequency * grid.dt)
    width = math.tan(math.pi * min(frequency * grid.dt / quality, 0.49)) * (1 + centre * centre)
    upper = width / 2 + math.hypot(width / 2, centre)
    corners = [math.atan(t) / (math.pi * grid.dt) for t in (centre * centre / upper, upper)]
    return _Value(_zero_phase(grid, y, "bandstop", corners, 1), x.unit)


@_function("avg(x, n)", "Moving average over n samples, centred (n is made odd)", "Filters", numbers=(1,))
def _avg(grid: TimeGrid, x: _Value, n: _Value) -> _Value:
    size = _count(n, grid.n)

    def average(v: np.ndarray) -> np.ndarray:
        y = scipy.ndimage.uniform_filter1d(v, size, mode="nearest")
        # Rounding must not push the average of squares below zero.
        return np.clip(y, v.min(), v.max(), out=y) if len(v) else y

    return _Value(_through(_array(grid, x), average), x.unit)


@_function(
    "medfilt(x, n)",
    "Moving median over n samples (at most 501): removes spikes, keeps edges",
    "Filters",
    numbers=(1,),
)
def _medfilt(grid: TimeGrid, x: _Value, n: _Value) -> _Value:
    size = min(_count(n, grid.n), 501)
    y = _through(_array(grid, x), lambda v: scipy.ndimage.median_filter(v, size, mode="nearest"))
    return _Value(y, x.unit)


@_function("detrend(x)", "Subtracts the best straight line", "Filters")
def _detrend(grid: TimeGrid, x: _Value) -> _Value:
    return _Value(_through(_array(grid, x), scipy.signal.detrend), x.unit)


@_function("ac(x)", "Subtracts the mean of the record", "Filters")
def _ac(grid: TimeGrid, x: _Value) -> _Value:
    return _Value(x.data - _reduction(np.mean)(grid, x).data, x.unit)


@_function(
    "delay(x, seconds)",
    "Shifts x to later times (negative: earlier); no result where x is unknown",
    "Time",
    numbers=(1,),
)
def _delay(grid: TimeGrid, x: _Value, seconds: _Value) -> _Value:
    shift = float(seconds.data) / grid.dt
    if not math.isfinite(shift):
        raise MathError("the delay is not a number")
    if abs(shift - round(shift)) < 1e-6:
        shift = round(shift)  # 100u / 1u must hit the samples exactly
    index = np.arange(grid.n, dtype=np.float64)
    return _Value(np.interp(index - shift, index, _array(grid, x), left=np.nan, right=np.nan), x.unit)


@_function(
    "resample(x, rate, mode=1)",
    "x as if sampled only rate times per second, without a filter before it, so aliasing shows. "
    "Between those samples: mode 0 holds the value, 1 draws straight lines, 2 follows sin(x)/x",
    "Time",
    numbers=(1, 2),
)
def _resample(grid: TimeGrid, x: _Value, rate: _Value, mode: _Value = _Value(np.float64(1))) -> _Value:
    per_second, kind = float(rate.data), float(mode.data)
    if not (math.isfinite(per_second) and per_second > 0):
        raise MathError("the sample rate must be above 0")
    if kind not in (0, 1, 2):
        raise MathError("the mode is 0 (hold), 1 (straight lines) or 2 (sin(x)/x)")
    if per_second * grid.dt >= 1 - 1e-9:
        return _Value(_array(grid, x), x.unit)  # nothing to leave out
    # The new samples stand at whole multiples of their interval, so that one falls on the trigger.
    position = (grid.t0 + np.arange(grid.n, dtype=np.float64) * grid.dt) * per_second
    first, last = math.ceil(position[0] - 1e-6), math.floor(position[-1] + 1e-6)
    if last < first:
        return _Value(np.full(grid.n, np.nan), x.unit)  # none of the new samples falls into the record
    instants = np.arange(first, last + 1, dtype=np.float64) / per_second
    position -= first
    nearest = np.rint(position)
    position = np.where(np.abs(position - nearest) < 1e-6, nearest, position)

    def through_fewer(v: np.ndarray) -> np.ndarray:
        few = linear_resample(v, grid.t0, grid.dt, instants)
        if kind == 0:
            held = few[np.clip(np.floor(position), 0, len(few) - 1).astype(np.int64)]
            return np.where(position < 0, np.nan, held)
        between = linear_resample if kind == 1 else sinc_resample
        return between(few, 0.0, 1.0, position, fill=math.nan)

    return _Value(_through(_array(grid, x), through_fewer), x.unit)


def _analytic(x: np.ndarray) -> np.ndarray:
    return scipy.signal.hilbert(x - x.mean())


@_function("envelope(x)", "Amplitude of the AC part (Hilbert transform): demodulates AM", "Modulation")
def _envelope(grid: TimeGrid, x: _Value) -> _Value:
    return _Value(_through(_array(grid, x), lambda v: np.abs(_analytic(v))), x.unit)


@_function("hilbert_phase(x)", "Phase of the AC part in degrees, continuous over many periods", "Modulation")
def _hilbert_phase(grid: TimeGrid, x: _Value) -> _Value:
    y = _through(_array(grid, x), lambda v: np.degrees(np.unwrap(np.angle(_analytic(v)))))
    return _Value(y, _parse_unit("\N{DEGREE SIGN}"))


@_function(
    "freq(x, n=21)",
    "Instantaneous frequency of a sine-like signal, smoothed over n samples: demodulates FM",
    "Modulation",
    numbers=(1,),
)
def _freq(grid: TimeGrid, x: _Value, n: _Value = _Value(np.float64(21))) -> _Value:
    window = _count(n, grid.n)

    def frequency(v: np.ndarray) -> np.ndarray:
        return _slope(np.unwrap(np.angle(_analytic(v))), window) / (2 * np.pi * grid.dt)

    return _Value(_through(_array(grid, x), frequency), _parse_unit("Hz"))


def _per_cycle(grid: TimeGrid, x: _Value, kind: str) -> np.ndarray:
    """One value per cycle, drawn as steps; NaN before the first and after the last cycle."""
    y = fill_gaps(_array(grid, x))
    positions, rising = find_edges(y)
    start = positions[rising]
    out = np.full(grid.n, np.nan)
    if len(start) < 2:
        return out
    period = np.diff(start)
    if kind in ("width", "duty"):
        fall = positions[~rising]
        width = fall[np.searchsorted(fall, start[:-1])] - start[:-1]
        value = width / period if kind == "duty" else width * grid.dt
    elif kind in ("mean", "rms"):
        source = y * y if kind == "rms" else y
        area = np.concatenate([[0.0], np.cumsum((source[1:] + source[:-1]) * 0.5)])
        value = np.diff(np.interp(start, np.arange(grid.n), area)) / period
        value = np.sqrt(np.maximum(value, 0.0)) if kind == "rms" else value
    else:
        value = period * grid.dt if kind == "period" else 1 / (period * grid.dt)
    cycle = np.searchsorted(start, np.arange(grid.n), side="right") - 1
    inside = (cycle >= 0) & (cycle < len(value))
    out[inside] = value[cycle[inside]]
    return out


def _cycle_function(kind: str, unit: str | None) -> _Impl:
    def impl(grid: TimeGrid, x: _Value) -> _Value:
        return _Value(_per_cycle(grid, x, kind), x.unit if unit is None else _parse_unit(unit))

    return impl


for _kind, _symbol, _help in (
    ("freq", "Hz", "Frequency of each cycle"),
    ("period", "s", "Period of each cycle"),
    ("width", "s", "Width of the positive pulse of each cycle"),
    ("duty", "", "Duty cycle of each cycle, 0 ... 1: demodulates PWM"),
    ("mean", None, "Mean value of each cycle"),
    ("rms", None, "RMS value of each cycle"),
):
    _function(f"cycle_{_kind}(x)", f"{_help}, drawn as steps", "Trend per cycle")(
        _cycle_function(_kind, _symbol)
    )


@_function("db(x)", "20 log10 |x|", "Exponential and trigonometric")
def _decibel(grid: TimeGrid, x: _Value) -> _Value:
    return _Value(20 * np.log10(np.abs(x.data)), _parse_unit("dB"))


@_function("dbv(x)", "20 log10 |x / 1 V|", "Exponential and trigonometric")
def _decibel_volt(grid: TimeGrid, x: _Value) -> _Value:
    return _Value(20 * np.log10(np.abs(x.data)), _parse_unit("dBV"))


@_function("normalise(x)", "Scales the record to 0 ... 1", "Whole record")
def _normalise(grid: TimeGrid, x: _Value) -> _Value:
    y = _array(grid, x)
    good = y[np.isfinite(y)]
    if len(good) == 0:
        return _Value(np.full(grid.n, np.nan))
    low, span = good.min(), np.ptp(good)
    return _Value((y - low) / span if span > 0 else np.where(np.isfinite(y), 0.0, np.nan))


@_function(
    "xcorr(x, y)",
    "Correlation -1 ... 1 of the AC parts; the time axis is the lag, a peak at t > 0 means that y comes later than x",
    "Whole record",
)
def _xcorr(grid: TimeGrid, x: _Value, y: _Value) -> _Value:
    a, b = fill_gaps(_array(grid, x)), fill_gaps(_array(grid, y))
    a -= a.mean()
    b -= b.mean()
    norm = math.sqrt(float(a @ a) * float(b @ b))
    if norm == 0:
        return _Value(np.zeros(grid.n))
    full = scipy.signal.correlate(b, a, mode="full", method="fft") / norm
    index = round(grid.t0 / grid.dt) + np.arange(grid.n) + grid.n - 1
    valid = (index >= 0) & (index < len(full))
    out = np.zeros(grid.n)
    out[valid] = full[index[valid]]
    return _Value(out)


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------

_SI = {
    "p": -12,
    "n": -9,
    "u": -6,
    "\N{MICRO SIGN}": -6,
    "\N{GREEK SMALL LETTER MU}": -6,
    "m": -3,
    "k": 3,
    "M": 6,
    "G": 9,
}
_SI_NUMBER = re.compile(rf"(?<![\w.])(\d+\.?\d*|\.\d+)([{''.join(_SI)}])(?![\w.(])")

_BINARY = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
    ast.FloorDiv: np.floor_divide,
    ast.Mod: np.mod,
    ast.Pow: np.power,
}
_LOGIC = {ast.BitAnd: np.logical_and, ast.BitOr: np.logical_or, ast.BitXor: np.logical_xor}
_COMPARE = {
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
    ast.Eq: np.equal,
    ast.NotEq: np.not_equal,
}


@dataclass(frozen=True)
class _Program:
    root: ast.expr
    names: frozenset[str]  # traces used, canonical names
    columns: tuple[int, ...]  # UTF-8 offset in the translated source -> column typed by the user


def _translate(text: str) -> tuple[str, tuple[int, ...]]:
    """Expand SI suffixes and remember where every byte came from."""
    source, columns = [], []

    def emit(piece: str, position: int, fixed: bool = False) -> None:
        for offset, char in enumerate(piece):
            source.append(char)
            columns.extend([position + (0 if fixed else offset)] * len(char.encode()))

    last = 0
    for match in _SI_NUMBER.finditer(text):
        emit(text[last : match.end(1)], last)
        emit(f"e{_SI[match.group(2)]}", match.start(2), fixed=True)
        last = match.end()
    emit(text[last:], last)
    columns.append(len(text))
    return "".join(source), tuple(columns)


class _Checker:
    """Static check of the syntax tree against the white list."""

    def __init__(self, source: bytes, columns: tuple[int, ...]) -> None:
        self.source = source
        self.columns = columns
        self.names: set[str] = set()

    def column(self, node: ast.AST) -> int:
        offset = min(getattr(node, "col_offset", 0), len(self.columns) - 1)
        return self.columns[offset] + 1

    def fail(self, message: str, node: ast.AST) -> MathError:
        return MathError(message, self.column(node))

    def check(self, node: ast.AST, depth: int = 0) -> bool:
        """Raise MathError for anything not allowed; True if ``node`` is a single number."""
        if depth > MAX_DEPTH:
            raise MathError("The expression is nested too deeply.")
        depth += 1
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float, bool):
                raise self.fail(f"{node.value!r:.20} is not a number", node)
            if abs(node.value) > 1e300:
                raise self.fail("The number is too large", node)
            return True
        if isinstance(node, ast.Name):
            return self._check_name(node)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return self.check(node.left, depth) & self.check(node.right, depth)
        if isinstance(node, ast.BinOp) and type(node.op) in _LOGIC:
            self._check_logic(node)
            return self.check(node.left, depth) & self.check(node.right, depth)
        if isinstance(node, ast.UnaryOp):
            return self.check(node.operand, depth)
        if isinstance(node, ast.BoolOp):
            return all([self.check(v, depth) for v in node.values])
        if isinstance(node, ast.Compare):
            for op in node.ops:
                if type(op) not in _COMPARE:
                    raise self.fail("Only < <= > >= == != can compare values", node)
            for operand in (node.left, *node.comparators):
                self._check_operand(operand)
            return all([self.check(v, depth) for v in (node.left, *node.comparators)])
        if isinstance(node, ast.IfExp):
            return all([self.check(v, depth) for v in (node.test, node.body, node.orelse)])
        if isinstance(node, ast.Call):
            return self._check_call(node, depth)
        raise self.fail(f"{_describe_node(node)} cannot be used here", node)

    def _check_logic(self, node: ast.BinOp) -> None:
        for operand in (node.left, node.right):
            if isinstance(operand, ast.Constant) and operand.value not in (0, 1):
                if isinstance(node.op, ast.BitXor):
                    raise self.fail("^ is a logic operation (exclusive or); write ** for a power", operand)
                raise self.fail("& and | combine conditions, not numbers", operand)

    def _check_operand(self, node: ast.expr) -> None:
        """Refuse ``CH1 > 1 & CH2 > 1``: & binds tighter than >, which surprises everybody."""
        if isinstance(node, ast.BinOp) and type(node.op) in _LOGIC:
            before = self.source[: node.col_offset].rstrip()
            after = self.source[node.end_col_offset :].lstrip()
            if not (before.endswith(b"(") and after.startswith(b")")):
                raise self.fail(
                    "Put the comparisons in parentheses or write 'and' / 'or' instead of & and |", node
                )

    def _check_name(self, node: ast.Name) -> bool:
        if node.id in CONSTANTS:
            return node.id != "t"
        name = _TRACE_ALIASES.get(node.id.lower())
        if name:
            self.names.add(name)
            return False
        if node.id.lower() in FUNCTIONS:
            raise self.fail(f"{node.id} is a function: write {FUNCTIONS[node.id.lower()].signature}", node)
        if re.fullmatch(r"[a-zA-Z]+\d+", node.id):
            hint = ": there are CH1, CH2, MATH1 to MATH4 and REF1 to REF4"
        else:
            hint = _suggest(node.id, [*TRACE_NAMES, *CONSTANTS])
        raise self.fail(f"Unknown name '{node.id:.30}'{hint}", node)

    def _check_call(self, node: ast.Call, depth: int) -> bool:
        if not isinstance(node.func, ast.Name):
            raise self.fail("Only the listed functions can be called", node)
        function = _lookup(node.func.id)
        if function is None:
            if node.func.id.lower() == "log":
                raise self.fail("Write ln(x) for the natural or log10(x) for the decimal logarithm", node)
            raise self.fail(f"Unknown function '{node.func.id:.30}'{_suggest(node.func.id, FUNCTIONS)}", node)
        if node.keywords:
            raise self.fail(f"Write the arguments without names: {function.signature}", node)
        if not function.min_args <= len(node.args) <= function.max_args:
            raise self.fail(f"Wrong number of arguments: {function.signature}", node)
        numeric = [self.check(arg, depth) for arg in node.args]
        for position in function.number_args:
            if position < len(numeric) and not numeric[position]:
                message = f"Argument {position + 1} of {function.signature} must be a number, not a trace"
                raise self.fail(message, node.args[position])
        return (
            function.gives_number
            or (function.name in ("min", "max") and len(numeric) == 1)
            or (all(numeric) and function.group in ("Arithmetic", "Exponential and trigonometric"))
        )


def _lookup(name: str) -> MathFunction | None:
    key = name.lower()
    return FUNCTIONS.get(_FUNCTION_ALIASES.get(key, key))


def _suggest(name: str, candidates: Sequence[str] | Mapping[str, object]) -> str:
    folded = {c.lower(): c for c in candidates}
    close = difflib.get_close_matches(name.lower(), folded, n=1, cutoff=0.6)
    return f", did you mean {folded[close[0]]}?" if close else ""


def _describe_node(node: ast.AST) -> str:
    names = {
        ast.Attribute: "A dot",
        ast.Subscript: "An index in [ ]",
        ast.Lambda: "lambda",
        ast.Tuple: "A comma",
        ast.List: "A list",
        ast.Starred: "*",
        ast.JoinedStr: "Text",
        ast.NamedExpr: ":=",
    }
    if isinstance(node, ast.BinOp):
        return "This operator"
    return names.get(type(node), type(node).__name__)


@lru_cache(maxsize=128)
def _compile(expression: str) -> _Program:
    if not expression.strip():
        raise MathError("The expression is empty.")
    if len(expression) > MAX_LENGTH:
        raise MathError(f"The expression is longer than {MAX_LENGTH} characters.")
    # Leading blanks would be an indentation error, line breaks would end the expression.
    text = re.sub(r"[\r\n\t]", " ", expression)
    margin = len(text) - len(text.lstrip())
    source, columns = _translate(text)
    columns = columns[margin:]
    try:
        root = ast.parse(source[margin:], mode="eval").body
    except SyntaxError as exc:
        body = source[margin:]
        if not exc.offset or exc.offset > len(body.rstrip()):
            raise MathError("The expression is incomplete", len(text.rstrip()) + 1) from None
        position = len(body[: exc.offset - 1].encode())
        message = (exc.msg or "invalid syntax").split(". Perhaps")[0]
        raise MathError(f"Syntax error: {message}", columns[position] + 1) from None
    except (ValueError, RecursionError, MemoryError):
        raise MathError("The expression cannot be read.") from None
    checker = _Checker(source[margin:].encode(), columns)
    checker.check(root)
    return _Program(root, frozenset(checker.names), columns)


def validate(expression: str) -> str | None:
    """None if the expression is well-formed, else a message with the column."""
    try:
        _compile(expression)
    except MathError as exc:
        return str(exc)
    return None


def used_traces(expression: str) -> frozenset[str]:
    """Traces the expression refers to; raises :class:`MathError` if it is invalid."""
    return _compile(expression).names


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------


class _Evaluator:
    def __init__(self, grid: TimeGrid, units: Mapping[str, _Dims], columns: tuple[int, ...]) -> None:
        self.grid = grid
        self.units = units
        self.columns = columns

    def visit(self, node: ast.expr) -> _Value:
        if isinstance(node, ast.Constant):
            return _Value(np.float64(node.value))
        if isinstance(node, ast.Name):
            return self._name(node.id)
        if isinstance(node, ast.BinOp):
            return self._binary(node)
        if isinstance(node, ast.UnaryOp):
            x = self.visit(node.operand)
            if isinstance(node.op, ast.USub):
                return _Value(-x.data, x.unit)
            return x if isinstance(node.op, ast.UAdd) else _flag(~_truth(x.data))
        if isinstance(node, ast.BoolOp):
            combine = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            result = _truth(self.visit(node.values[0]).data)
            for other in node.values[1:]:
                result = combine(result, _truth(self.visit(other).data))
            return _flag(result)
        if isinstance(node, ast.Compare):
            values = [self.visit(v).data for v in (node.left, *node.comparators)]
            result: np.ndarray | np.bool_ = np.True_
            for op, a, b in zip(node.ops, values[:-1], values[1:], strict=True):
                result = result & _COMPARE[type(op)](a, b)
            return _flag(result)
        if isinstance(node, ast.IfExp):
            return _where(self.grid, self.visit(node.test), self.visit(node.body), self.visit(node.orelse))
        return self._call(node)

    def _name(self, name: str) -> _Value:
        grid = self.grid
        if name == "t":
            return _Value(grid.t0 + np.arange(grid.n) * grid.dt, _parse_unit("s"))
        if name in CONSTANTS:
            constants = {"pi": math.pi, "e": math.e, "dt": grid.dt, "fs": 1 / grid.dt}
            return _Value(np.float64(constants[name]))
        key = _TRACE_ALIASES[name.lower()]
        return _Value(grid.y[key], self.units[key])

    def _binary(self, node: ast.BinOp) -> _Value:
        a, b = self.visit(node.left), self.visit(node.right)
        op = type(node.op)
        if op in _LOGIC:
            return _flag(_LOGIC[op](_truth(a.data), _truth(b.data)))
        data = _BINARY[op](a.data, b.data)
        if op is ast.Mult:
            return _Value(data, _unit_product(a.unit, b.unit))
        if op in (ast.Div, ast.FloorDiv):
            return _Value(data, _unit_product(a.unit, b.unit, -1))
        if op is ast.Pow:
            return _Value(data, _unit_power(a.unit, float(b.data)) if np.ndim(b.data) == 0 else _NUMBER)
        return _Value(data, _shared_unit(a, b))

    def _call(self, node: ast.Call) -> _Value:
        function = _lookup(node.func.id)
        args = [self.visit(arg) for arg in node.args]
        try:
            return function.impl(self.grid, *args)
        except (ValueError, ArithmeticError, MemoryError) as exc:  # MathError or from numpy and scipy
            raise MathError(f"{function.name}: {exc}", self.columns[node.col_offset] + 1) from exc


def _flag(truth: np.ndarray | np.bool_) -> _Value:
    return _Value(np.float64(truth) if np.ndim(truth) == 0 else truth.astype(np.float64))


def evaluate(
    expression: str,
    traces: Mapping[str, Trace],
    dt: float | None = None,
    *,
    name: str = "MATH1",
    unit: str = "",
    label: str = "",
) -> Trace:
    """Evaluate ``expression`` over ``traces`` and return a new float64 trace.

    An expression without any trace, such as ``sin(2*pi*1k*t)``, takes its time axis from
    the first trace given.  ``unit`` "" infers the unit.  Raises :class:`MathError`.
    """
    program = _compile(expression)
    missing = sorted(program.names - traces.keys())
    if missing:
        raise MathError(f"{' and '.join(missing)} is not available. Is it switched on?")
    used = {k: traces[k] for k in program.names} or dict(list(traces.items())[:1])
    grid = align_traces(used, dt)
    units = {k: _parse_unit(tr.unit) for k, tr in used.items()}
    try:
        with np.errstate(all="ignore"):
            result = _Evaluator(grid, units, program.columns).visit(program.root)
    except MathError:
        raise
    except (ValueError, ArithmeticError, MemoryError) as exc:
        raise MathError(f"The expression cannot be calculated: {exc}") from exc
    y = _array(grid, result)
    if any(y is source for source in grid.y.values()) or y.base is not None:
        y = y.copy()  # never hand out the input
    bad = ~np.isfinite(y)
    if bad.any():
        y[bad] = np.nan
    inputs = [traces[k] for k in program.names]
    return Trace(
        name=name,
        y=y,
        dt=grid.dt,
        t0=grid.t0,
        unit=unit or _format_unit(result.unit),
        label=label,
        lsb=_step_size(program.root, traces) or 0.0,
        clipped_low=any(tr.clipped_low for tr in inputs),
        clipped_high=any(tr.clipped_high for tr in inputs),
    )


def _step_size(node: ast.expr, traces: Mapping[str, Trace]) -> float | None:
    """ADC step of a linear combination of traces; None where it is not defined.

    Constants have the step 0.  Only sums, differences and constant factors keep the steps of the
    converter; everything else spreads them.
    """
    if _constant(node) is not None:
        return 0.0
    if isinstance(node, ast.Name) and node.id in traces:
        return abs(traces[node.id].lsb) or None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        return _step_size(node.operand, traces)
    if not isinstance(node, ast.BinOp):
        return None
    if isinstance(node.op, ast.Add | ast.Sub):
        left, right = _step_size(node.left, traces), _step_size(node.right, traces)
        return None if left is None or right is None else left + right
    factor, other = _constant(node.right), node.left
    if factor is None and isinstance(node.op, ast.Mult):
        factor, other = _constant(node.left), node.right
    step = _step_size(other, traces)
    if not factor or step is None or not isinstance(node.op, ast.Mult | ast.Div):
        return None
    return step * abs(factor) if isinstance(node.op, ast.Mult) else step / abs(factor)


def _constant(node: ast.expr) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)
    if isinstance(node, ast.Name):
        return {"pi": math.pi, "e": math.e}.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _constant(node.operand)
        return None if value is None else -value
    return None


@dataclass
class MathResult:
    traces: dict[str, Trace] = field(default_factory=dict)  # MATHn -> result, enabled ones only
    errors: dict[str, str] = field(default_factory=dict)  # MATHn -> message for the user


def evaluate_all(
    settings: Sequence[MathSettings], traces: Mapping[str, Trace], dt: float | None = None
) -> MathResult:
    """Evaluate the math channels in the order their references demand.

    ``settings[0]`` is MATH1.  A channel that is switched off is still calculated if
    another one refers to it, but it is not part of the result.  References in a circle and
    failures are reported per channel and do not disturb the others.
    """
    known = {f"MATH{i + 1}": s for i, s in enumerate(settings)}
    done = {k: tr for k, tr in traces.items() if k not in known}
    failed: dict[str, str] = {}

    def resolve(name: str, path: tuple[str, ...]) -> None:
        if name in done or name in failed:
            return
        if name in path:
            circle = " \N{RIGHTWARDS ARROW} ".join((*path[path.index(name) :], name))
            raise MathError(f"The expressions refer to each other in a circle: {circle}")
        item = known[name]
        try:
            for other in sorted(_compile(item.expression).names & known.keys()):
                resolve(other, (*path, name))
                if other in failed:
                    raise MathError(f"{other} has an error: {failed[other]}")
            done[name] = evaluate(item.expression, done, dt, name=name, unit=item.unit, label=item.label)
        except MathError as exc:
            failed[name] = str(exc)
        except Exception as exc:
            log.debug("%s failed", name, exc_info=True)  # not an error log: this happens once per frame
            failed[name] = f"The expression cannot be calculated: {exc}"

    result = MathResult()
    for name, item in known.items():
        if not item.enabled:
            continue
        resolve(name, ())
        if name in failed:
            result.errors[name] = failed[name]
        else:
            result.traces[name] = done[name]
    return result


# --------------------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MathPreset:
    label: str
    expression: str
    unit: str = ""  # "" = inferred from the channels
    group: str = "Two channels"


PRESETS: tuple[MathPreset, ...] = (
    MathPreset("CH1 + CH2", "CH1 + CH2"),
    MathPreset("CH1 - CH2 (differential)", "CH1 - CH2"),
    MathPreset("CH2 - CH1", "CH2 - CH1"),
    MathPreset("CH1 \N{MULTIPLICATION SIGN} CH2", "CH1 * CH2"),
    MathPreset("CH1 / CH2", "CH1 / CH2"),
    MathPreset("Power (CH1 = V, CH2 = A)", "CH1 * CH2", "W"),
    MathPreset("Energy (CH1 = V, CH2 = A)", "integ(CH1 * CH2)", "J"),
    MathPreset("Common mode", "(CH1 + CH2) / 2"),
    MathPreset("Magnitude of X and Y", "sqrt(sq(CH1) + sq(CH2))"),
    MathPreset("Correlation over lag", "xcorr(CH1, CH2)"),
    MathPreset("Inverted", "-CH1", group="One channel"),
    MathPreset("Without DC", "ac(CH1)", group="One channel"),
    MathPreset("Absolute value (rectifier)", "abs(CH1)", group="One channel"),
    MathPreset("Square", "sq(CH1)", group="One channel"),
    MathPreset("Derivative", "diff(CH1)", group="One channel"),
    MathPreset("Integral", "integ(CH1)", group="One channel"),
    MathPreset("Integral without offset", "integ(CH1, 1)", group="One channel"),
    MathPreset("Moving average, 15 samples", "avg(CH1, 15)", group="Filters"),
    MathPreset("Low pass, 10 kHz", "lowpass(CH1, 10k)", group="Filters"),
    MathPreset("High pass, 100 Hz", "highpass(CH1, 100)", group="Filters"),
    MathPreset("Band pass, 300 Hz to 3.4 kHz", "bandpass(CH1, 300, 3.4k)", group="Filters"),
    MathPreset("Remove 50 Hz hum", "notch(CH1, 50)", group="Filters"),
    MathPreset("Remove 60 Hz hum", "notch(CH1, 60)", group="Filters"),
    MathPreset("Remove spikes", "medfilt(CH1, 5)", group="Filters"),
    MathPreset("RMS envelope", "sqrt(avg(sq(ac(CH1)), 200))", group="Demodulation"),
    MathPreset("AM envelope", "envelope(CH1)", group="Demodulation"),
    MathPreset("FM: frequency over time", "freq(CH1)", "Hz", "Demodulation"),
    MathPreset("Frequency per cycle", "cycle_freq(CH1)", "Hz", "Demodulation"),
    MathPreset("PWM: duty cycle", "cycle_duty(CH1) * 100", "%", "Demodulation"),
    MathPreset("Logic AND at 1.4 V", "CH1 > 1.4 and CH2 > 1.4", group="Logic"),
    MathPreset("Comparator with hysteresis", "schmitt(CH1, 0.8, 2.0)", group="Logic"),
)
