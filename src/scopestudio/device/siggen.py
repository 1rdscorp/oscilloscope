# SPDX-License-Identifier: GPL-3.0-or-later
"""Virtual signal generator behind the demo device.

Every signal is a pure function of the *absolute* sample index, so any sequence of
:meth:`SignalSource.samples` calls returns exactly the same bits as one long call, and two
sources built on the same time line stay correlated.  Two measures make that possible:

* Frequencies, periods and sample rates are exact fractions (taken from the decimal text of
  the number).  The phase at the start of a block is reduced with integer arithmetic, so
  nothing drifts after hours of stream time.
* Rendering happens in blocks that are aligned to absolute multiples of :data:`BLOCK`.

A periodic signal whose pattern repeats after a moderate number of samples is rendered once
and then only copied, which is what makes 24 MS/s possible in real time.

:data:`SIGNALS` holds the single-line signals and :data:`PAIRS` the two-line ones.  Both map a
key to a factory that also describes its parameters, so that a GUI can build a form.  All
levels are volts at the BNC, *behind* the probe: a 12 V LIN bus seen through a x10 probe is
generated as 1.2 V.
"""

from __future__ import annotations

import abc
import copy
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

#: Rendering granularity in samples.  Noise is seeded per block, phases are exact per block.
BLOCK = 1 << 16
#: Longest repeating pattern that is kept in memory (samples; 4 bytes each).
MAX_LOOP = 1 << 21
#: Largest table that replaces the direct computation of a complicated period.
_MAX_TABLE = 1 << 20

_RAMP = np.arange(BLOCK, dtype=np.float64)
#: Full width of a raised-cosine edge divided by its 10-90 % rise time.
_EDGE_WIDTH = math.pi / (math.acos(-0.8) - math.acos(0.8))
#: Rise time x bandwidth of a first-order system.
_RISE_BANDWIDTH = 0.35


def exact(value: float | Fraction) -> Fraction:
    """The number a person typed: ``exact(0.1) == Fraction(1, 10)``."""
    return value if isinstance(value, Fraction) else Fraction(repr(float(value)))


def common_period(periods: Iterable[Fraction | None]) -> Fraction | None:
    """Least common multiple of periods in seconds, None if one part never repeats."""
    result: Fraction | None = None
    for p in periods:
        if p is None:
            return None
        if result is None:
            result = p
        else:
            result = Fraction(
                math.lcm(result.numerator, p.numerator), math.gcd(result.denominator, p.denominator)
            )
    return result


def _phase(start: int, n: int, fs: Fraction, frequency: Fraction) -> np.ndarray:
    """Cycles modulo 1 at samples ``start .. start + n - 1`` (n <= BLOCK)."""
    step = frequency / fs
    p = _RAMP[:n] * float(step % 1)
    p += float(start * step % 1)
    p -= np.floor(p)
    return p


def _sin(cycles: np.ndarray) -> np.ndarray:
    """Sine of a phase in cycles.  Single precision is fast on every platform."""
    return np.sin(((cycles - np.rint(cycles)) * math.tau).astype(np.float32))


# --------------------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------------------


class SignalSource(abc.ABC):
    """A voltage as a function of the absolute sample index."""

    #: Exact repetition time in seconds; None if the signal never repeats.
    period: Fraction | None = None
    #: First-order bandwidth in hertz that the source models analytically, see :meth:`limited`.
    bandwidth: float = math.inf

    _loop: tuple[Fraction, np.ndarray] | None = None
    _last: tuple[Fraction, int, np.ndarray] | None = None
    _table: _Table | None = None

    def samples(self, start_index: int, n: int, rate: float) -> np.ndarray:
        """Volts (float32) at ``(start_index + i) / rate`` seconds for ``i < n``.

        ``rate`` is in samples per second.  The result is a new array and does not depend on
        how a range is split into calls.
        """
        fs = exact(rate)
        if fs <= 0:
            raise ValueError("The sample rate must be positive.")
        start = int(start_index)
        out = np.empty(max(int(n), 0), dtype=np.float32)
        loop = self._repeating_pattern(fs)
        done = 0
        while done < len(out):
            if loop is not None:
                offset = (start + done) % len(loop)
                data = loop
            else:
                block, offset = divmod(start + done, BLOCK)
                data = self._block(fs, block)
            part = min(len(out) - done, len(data) - offset)
            out[done : done + part] = data[offset : offset + part]
            done += part
        return out

    def limited(self, bandwidth: float) -> SignalSource:
        """The same signal behind a first-order low pass at ``bandwidth`` hertz.

        The effect is computed for the continuous-time signal (tone amplitude and phase, edge
        rise time) because a digital filter cannot act above half the sample rate.
        """
        clone = copy.copy(self)
        clone.bandwidth = min(self.bandwidth, bandwidth)
        clone._loop = clone._last = clone._table = None
        return clone

    def mean(self) -> float:
        """Average voltage over one period, or over one second if there is no period."""
        span = self.period or Fraction(1)
        return float(self._render(0, BLOCK, BLOCK / span).mean(dtype=np.float64))

    @abc.abstractmethod
    def _render(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        """Compute ``n <= BLOCK`` samples.  Always called with the same split of the time axis."""

    def _render_fast(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        """Like :meth:`_render`, for signals that cannot be looped; may be a little less exact."""
        return self._render(start, n, fs)

    def _render_from_table(self, start: int, n: int, fs: Fraction, points: int) -> np.ndarray:
        """Interpolate in one period that was rendered once with ``points`` samples."""
        assert self.period is not None
        if self._table is None:
            fine = points / self.period
            parts = [self._render(i, min(BLOCK, points - i), fine) for i in range(0, points, BLOCK)]
            self._table = _Table(np.concatenate(parts))
        return self._table.read(_phase(start, n, fs, 1 / self.period))

    def _block(self, fs: Fraction, block: int) -> np.ndarray:
        last = self._last
        if last is None or last[0] != fs or last[1] != block:
            data = self._render_fast(block * BLOCK, BLOCK, fs).astype(np.float32, copy=False)
            last = self._last = (fs, block, data)
        return last[2]

    def _repeating_pattern(self, fs: Fraction) -> np.ndarray | None:
        loop = self._loop
        if loop is not None and loop[0] == fs:
            return loop[1]
        if self.period is None:
            return None
        length = (self.period * fs).numerator  # samples in a whole number of periods
        if length > MAX_LOOP:
            return None
        parts = [self._render(i, min(BLOCK, length - i), fs) for i in range(0, length, BLOCK)]
        data = np.concatenate(parts).astype(np.float32, copy=False)
        if length < BLOCK:  # long enough that copying does not degenerate into tiny pieces
            data = np.tile(data, -(-BLOCK // length))
        self._loop = (fs, data)
        return data


class _Table:
    """One period of a waveform at equidistant points, read with linear interpolation."""

    def __init__(self, values: np.ndarray) -> None:
        self._values = np.append(values, values[0]).astype(np.float32)

    def read(self, phase: np.ndarray) -> np.ndarray:
        """Values at ``phase`` (0 <= phase < 1); the argument is overwritten."""
        phase *= len(self._values) - 1
        i = phase.astype(np.intp)
        phase -= i
        y = self._values[i]
        y += phase.astype(np.float32) * (self._values[i + 1] - y)
        return y


class _Constant(SignalSource):
    def __init__(self, volts: float) -> None:
        self._volts = volts

    def _render(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        return np.full(n, self._volts, dtype=np.float32)


class _Tones(SignalSource):
    """Sum of sines ``amplitude * sin(2 pi (f t + phase))``; phases in cycles."""

    def __init__(self, tones: Sequence[tuple[Fraction, float, float]], offset: float = 0.0) -> None:
        self._tones = [tone for tone in tones if tone[1] != 0.0]
        self._offset = offset
        self.period = common_period(1 / f for f, _, _ in self._tones)
        # 700 points per cycle of the highest tone keep the interpolation error below -100 dB.
        cycles = max((f for f, _, _ in self._tones), default=0) * (self.period or 0)
        self._points = 700 * int(cycles) if len(self._tones) > 2 else 0

    def _render_fast(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        if 0 < self._points <= _MAX_TABLE:
            return self._render_from_table(start, n, fs, self._points)
        return self._render(start, n, fs)

    def _render(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        y = np.full(n, self._offset, dtype=np.float32)
        for frequency, amplitude, phase in self._tones:
            ratio = float(frequency) / self.bandwidth
            p = _phase(start, n, fs, frequency)
            p += phase - math.atan(ratio) / math.tau
            s = _sin(p)
            s *= amplitude / math.hypot(1.0, ratio)
            y += s
        return y


class _AmplitudeModulation(SignalSource):
    def __init__(self, carrier: Fraction, modulation: Fraction, amplitude: float, depth: float) -> None:
        self._carrier, self._modulation = carrier, modulation
        self._amplitude, self._depth = amplitude, depth
        self.period = common_period((1 / carrier, 1 / modulation))

    def _render(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        y = _sin(_phase(start, n, fs, self._modulation))
        y *= self._depth
        y += 1.0
        y *= _sin(_phase(start, n, fs, self._carrier))
        y *= self._amplitude / math.hypot(1.0, float(self._carrier) / self.bandwidth)
        return y


class _FrequencyModulation(SignalSource):
    def __init__(self, carrier: Fraction, modulation: Fraction, amplitude: float, deviation: float) -> None:
        self._carrier, self._modulation, self._amplitude = carrier, modulation, amplitude
        self._index = deviation / float(modulation) / math.tau  # peak phase deviation in cycles
        self.period = common_period((1 / carrier, 1 / modulation))

    def _render(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        cycles = _phase(start, n, fs, self._carrier)
        cycles += self._index * _sin(_phase(start, n, fs, self._modulation)).astype(np.float64)
        y = _sin(cycles)
        y *= self._amplitude / math.hypot(1.0, float(self._carrier) / self.bandwidth)
        return y


class _Sweep(SignalSource):
    """Repeated sweep from ``f0`` to ``f1``.  The phase runs on when the frequency jumps back."""

    def __init__(self, f0: Fraction, f1: Fraction, duration: Fraction, amplitude: float, log: bool) -> None:
        self._f0, self._f1, self._duration, self._amplitude = float(f0), float(f1), duration, amplitude
        self._rate = math.log(self._f1 / self._f0) if log else 0.0  # nepers per sweep
        if self._rate:
            self._cycles = exact((self._f1 - self._f0) * float(duration) / self._rate)
        else:
            self._cycles = (f0 + f1) / 2 * duration
        # The pattern repeats once the phase left over by each sweep has added up to whole cycles.
        repeats = self._cycles.denominator
        self.period = duration * repeats if repeats <= 1000 else None

    def _render(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        position = start / fs / self._duration  # in sweeps
        first = math.floor(position)
        x = _RAMP[:n] * float(1 / fs / self._duration)
        x += float(position - first)
        sweep = np.floor(x)
        x -= sweep
        span = float(self._duration)
        if self._rate:
            growth = np.exp(self._rate * x)
            cycles = (growth - 1.0) * (self._f0 * span / self._rate)
            frequency = growth * self._f0
        else:
            cycles = (self._f0 + 0.5 * (self._f1 - self._f0) * x) * x * span
            frequency = self._f0 + (self._f1 - self._f0) * x
        cycles += sweep * float(self._cycles % 1)
        cycles += float(first * self._cycles % 1)
        y = _sin(cycles)
        y *= self._amplitude
        if math.isfinite(self.bandwidth):
            y /= np.hypot(1.0, frequency / self.bandwidth)
        return y


class _Noise(SignalSource):
    """White Gaussian noise; the same seed gives the same noise."""

    def __init__(self, rms: float, mean: float = 0.0, seed: int = 0) -> None:
        self._rms, self._mean, self._seed = rms, mean, seed

    def _render(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        generator = np.random.Generator(np.random.SFC64([self._seed, start % (1 << 64)]))
        y = generator.standard_normal(n, dtype=np.float32)
        y *= self._rms
        y += self._mean
        return y


class _Function(SignalSource):
    """Periodic waveform given as volts over the phase 0..1.

    ``table`` > 0 replaces an expensive function by a table with that many points.
    """

    def __init__(
        self, period: Fraction, function: Callable[[np.ndarray], np.ndarray], table: int = 0
    ) -> None:
        self.period = period
        self._function = _Table(function(np.arange(table) / table)).read if table else function

    def _render(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        assert self.period is not None
        return self._function(_phase(start, n, fs, 1 / self.period))


class _Sum(SignalSource):
    """Weighted sum of sources plus a constant."""

    def __init__(self, parts: Sequence[tuple[float, SignalSource]], offset: float = 0.0) -> None:
        self._parts, self._offset = tuple(parts), offset
        self.period = common_period(source.period for _, source in parts)

    def limited(self, bandwidth: float) -> SignalSource:
        clone = super().limited(bandwidth)
        clone._parts = tuple((w, source.limited(bandwidth)) for w, source in self._parts)
        return clone

    def _render(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        return self._mix(n, [source._render(start, n, fs) for _, source in self._parts])

    def _render_fast(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        return self._mix(n, [source._render_fast(start, n, fs) for _, source in self._parts])

    def _mix(self, n: int, parts: Sequence[np.ndarray]) -> np.ndarray:
        y = np.full(n, self._offset, dtype=np.float32)
        for (weight, _), part in zip(self._parts, parts, strict=True):
            y += np.float32(weight) * part.astype(np.float32, copy=False)
        return y


class EdgeWave(SignalSource):
    """Piecewise constant levels with smooth edges, repeated with a period.

    ``times`` (seconds, ascending, within one period) are the 50 % points of the edges and
    ``levels`` the volts after them; the last level also applies before the first edge.  An
    edge is a raised cosine with the given 10-90 % rise time.  ``rise_time`` is one value or
    one per edge; ``fall_time`` replaces it for falling edges.  Edges that are closer together
    than they are wide superpose like in a linear system.
    """

    def __init__(
        self,
        period: Fraction,
        times: Sequence[float] | np.ndarray,
        levels: Sequence[float] | np.ndarray,
        rise_time: float | np.ndarray,
        fall_time: float | None = None,
    ) -> None:
        t = np.asarray(times, dtype=np.float64)
        v = np.asarray(levels, dtype=np.float64)
        if len(t) == 0 or len(t) != len(v):
            raise ValueError("An edge list needs as many levels as times, and at least one.")
        if np.any(np.diff(t) < 0) or t[0] < 0 or t[-1] >= float(period):
            raise ValueError("Edge times must ascend within one period.")
        rise = np.broadcast_to(np.asarray(rise_time, dtype=np.float64), t.shape)
        delta = v - np.roll(v, 1)
        keep = delta != 0
        self.period = period
        self._idle = float(v[-1])
        self._times, self._levels, self._delta = t[keep], v[keep], delta[keep]
        self._rise = rise[keep]
        if fall_time is not None:
            self._rise = np.where(self._delta < 0, fall_time, self._rise)

    def _half_width(self) -> np.ndarray:
        """Half the full width of every edge in seconds, including the bandwidth limit."""
        return 0.5 * _EDGE_WIDTH * np.hypot(self._rise, _RISE_BANDWIDTH / self.bandwidth)

    def _render_fast(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        assert self.period is not None
        if len(self._times) > 0.05 * self.period * fs:  # below that, edge by edge is faster
            points = math.ceil(100 * float(self.period) / (2 * self._half_width().min()))
            if points <= _MAX_TABLE:  # 100 points per edge: error of about 1e-4 of its height
                return self._render_from_table(start, n, fs, points)
        return self._render(start, n, fs)

    def _render(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        assert self.period is not None
        edges = len(self._times)
        if edges == 0:
            return np.full(n, self._idle, dtype=np.float32)
        per_period = self.period * fs
        if edges > per_period:
            return self._render_undersampled(start, n, fs)
        half = self._half_width() * float(fs)
        guard = math.ceil(half.max()) + 1
        first = (start - guard) // per_period
        last = (start + n + guard) // per_period
        origins = _span(int(last - first) + 1) * float(per_period) + float(first * per_period - start)
        position = (origins[:, None] + self._times * float(fs)).ravel()
        lo, hi = np.searchsorted(position, (-guard, n + guard))
        position = position[lo:hi]
        index = np.arange(lo, hi) % edges

        runs = np.diff(np.clip(np.ceil(position), 0, n).astype(np.intp), prepend=0, append=n)
        y = np.repeat(np.append(self._levels[(lo - 1) % edges], self._levels[index]), runs)

        half, delta = half[index], self._delta[index]
        for width in np.unique(half):
            chosen = half == width
            centre = position[chosen, None]
            sample = np.ceil(centre - width) + np.arange(int(2 * width) + 1)
            x = np.clip((sample - centre) / (2 * width) + 0.5, 0.0, 1.0)
            correction = (0.5 - 0.5 * np.cos(math.pi * x) - (sample >= centre)) * delta[chosen, None]
            valid = (sample >= 0) & (sample < n)
            y += np.bincount(sample[valid].astype(np.intp), correction[valid], minlength=n)
        return y

    def _render_undersampled(self, start: int, n: int, fs: Fraction) -> np.ndarray:
        """Per-sample evaluation for the case of far more edges than samples."""
        assert self.period is not None
        times, delta, edges, span = self._times, self._delta, len(self._times), float(self.period)
        half = self._half_width()
        turns = math.ceil(half.max() / span) + 1
        tiled = (np.arange(turns + 1)[:, None] * span + times).ravel()
        reach = int(np.max(np.searchsorted(tiled, times + half.max(), side="right") - np.arange(edges)))
        u = _phase(start, n, fs, 1 / self.period) * span
        after = np.searchsorted(times, u, side="right")  # index of the next edge
        y = self._levels[after - 1].copy()
        for k in range(-reach, reach):
            turn, j = np.divmod(after + k, edges)
            distance = u - times[j] - turn * span
            x = np.clip(distance / (2 * half[j]) + 0.5, 0.0, 1.0)
            y += (0.5 - 0.5 * np.cos(math.pi * x) - (distance >= 0)) * delta[j]
        return y


def _span(n: int) -> np.ndarray:
    return _RAMP[:n] if n <= BLOCK else np.arange(n, dtype=np.float64)


@dataclass(frozen=True)
class SignalPair:
    """Two correlated lines, e.g. clock and data, on one time line."""

    ch1: SignalSource
    ch2: SignalSource

    def limited(self, bandwidth: float) -> SignalPair:
        return SignalPair(self.ch1.limited(bandwidth), self.ch2.limited(bandwidth))

    def samples(self, start_index: int, n: int, rate: float) -> np.ndarray:
        """Volts of both lines, shape (n, 2)."""
        return np.stack([s.samples(start_index, n, rate) for s in (self.ch1, self.ch2)], axis=1)


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SignalParam:
    """One user parameter; the type of ``default`` (bool, int, float, str) selects the editor."""

    key: str
    label: str
    default: Any
    min: float | None = None
    max: float | None = None
    unit: str = ""
    choices: tuple[Any, ...] = ()
    help: str = ""

    def check(self, value: Any) -> Any:
        """``value`` converted to the type of the default.  Raises ValueError with a readable text."""
        kind = type(self.default)
        try:
            if kind is bool:
                if value not in (0, 1):
                    raise ValueError
                result: Any = bool(value)
            elif kind is int and float(value) != int(value):
                raise ValueError
            else:
                result = kind(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{self.label}: {value!r} is not valid.") from None
        if self.choices and result not in self.choices:
            raise ValueError(f"{self.label}: choose one of {', '.join(map(str, self.choices))}.")
        if kind in (int, float):
            low = -math.inf if self.min is None else self.min
            high = math.inf if self.max is None else self.max
            if not (math.isfinite(result) and low <= result <= high):
                raise ValueError(
                    f"{self.label}: {result:g} is outside {low:g} ... {high:g} {self.unit}".rstrip()
                )
        return result


@dataclass(frozen=True)
class _Definition:
    key: str
    label: str
    group: str
    params: tuple[SignalParam, ...]
    description: str
    build: Callable[..., Any]

    @property
    def defaults(self) -> dict[str, Any]:
        return {p.key: p.default for p in self.params}

    def resolve(self, **params: Any) -> dict[str, Any]:
        """The complete, checked parameter set.  Unknown names and bad values raise ValueError."""
        unknown = set(params) - {p.key for p in self.params}
        if unknown:
            raise ValueError(f"{self.label} has no parameter {', '.join(sorted(unknown))}.")
        return {p.key: p.check(params.get(p.key, p.default)) for p in self.params}


@dataclass(frozen=True)
class SignalDef(_Definition):
    """Factory for a :class:`SignalSource` plus the description of its parameters."""

    def __call__(self, **params: Any) -> SignalSource:
        return self.build(**self.resolve(**params))


@dataclass(frozen=True)
class PairDef(_Definition):
    """Factory for a :class:`SignalPair`; ``lines`` names what CH1 and CH2 carry."""

    lines: tuple[str, str] = ("CH1", "CH2")

    def __call__(self, **params: Any) -> SignalPair:
        return self.build(**self.resolve(**params))


SIGNALS: dict[str, SignalDef] = {}
PAIRS: dict[str, PairDef] = {}

_P = SignalParam


def _signal(key: str, label: str, group: str, *params: SignalParam) -> Callable[[Callable], Callable]:
    def add(build: Callable[..., SignalSource]) -> Callable[..., SignalSource]:
        SIGNALS[key] = SignalDef(key, label, group, params, _summary(build), build)
        return build

    return add


def _pair(
    key: str, label: str, group: str, lines: tuple[str, str], *params: SignalParam
) -> Callable[[Callable], Callable]:
    def add(build: Callable[..., SignalPair]) -> Callable[..., SignalPair]:
        PAIRS[key] = PairDef(key, label, group, params, _summary(build), build, lines)
        return build

    return add


def _summary(function: Callable) -> str:
    return " ".join((function.__doc__ or "").split())


def _frequency(default: float, low: float = 0.01, high: float = 20e6) -> SignalParam:
    return _P("frequency", "Frequency", default, low, high, "Hz")


def _amplitude(default: float = 2.0) -> SignalParam:
    return _P("amplitude", "Amplitude (peak-peak)", default, 0.0, 40.0, "V")


def _offset(default: float = 0.0) -> SignalParam:
    return _P("offset", "Offset", default, -20.0, 20.0, "V")


def _rise(default: float = 20e-9, high: float = 1e-3) -> SignalParam:
    return _P("rise_time", "Rise time (10-90 %)", default, 1e-9, high, "s")


def _high(default: float = 3.3) -> SignalParam:
    return _P("high", "High level", default, -20.0, 20.0, "V")


def _low(default: float = 0.0) -> SignalParam:
    return _P("low", "Low level", default, -20.0, 20.0, "V")


def _interval(default: float) -> SignalParam:
    return _P(
        "interval", "Repeat every", default, 1e-4, 10.0, "s", help="Extended if the message takes longer."
    )


def _fault(text: str) -> SignalParam:
    return _P("fault", "Insert an error", False, help=text)


# --------------------------------------------------------------------------------------
# Standard waveforms
# --------------------------------------------------------------------------------------

_BASIC = "Standard waveforms"


def _square(
    period: Fraction, high_time: Fraction, low: float, high: float, rise: float, fall: float | None = None
) -> EdgeWave:
    """Rectangle that is high from t = 0.  Edges are limited so that both levels are reached."""
    limit = float(min(high_time, period - high_time)) / _EDGE_WIDTH
    fall = rise if fall is None else fall
    return EdgeWave(period, [0.0, float(high_time)], [high, low], min(rise, limit), min(fall, limit))


@_signal("dc", "DC", _BASIC, _P("voltage", "Voltage", 1.0, -20.0, 20.0, "V"))
def _build_dc(voltage: float) -> SignalSource:
    """A constant voltage, for example as the reference of the gain calibration."""
    return _Constant(voltage)


@_signal(
    "sine",
    "Sine",
    _BASIC,
    _frequency(1000.0),
    _amplitude(),
    _offset(),
    _P("phase", "Phase", 0.0, -360.0, 360.0, "°"),
)
def _build_sine(frequency: float, amplitude: float, offset: float, phase: float) -> SignalSource:
    """Pure sine wave."""
    return _Tones([(exact(frequency), amplitude / 2, phase / 360)], offset)


@_signal(
    "square",
    "Square",
    _BASIC,
    _frequency(1000.0),
    _amplitude(),
    _offset(),
    _P("duty", "Duty cycle", 50.0, 0.1, 99.9, "%"),
    _rise(),
    _P("overshoot", "Overshoot", 0.0, 0.0, 80.0, "%", help="Peak of the ringing after each edge."),
    _P("ring_frequency", "Ringing frequency", 2e6, 1.0, 20e6, "Hz"),
    _P(
        "ring_cycles", "Ringing decay", 3.0, 0.2, 100.0, "cycles", help="Cycles until it has decayed to 37 %."
    ),
)
def _build_square(
    frequency: float,
    amplitude: float,
    offset: float,
    duty: float,
    rise_time: float,
    overshoot: float,
    ring_frequency: float,
    ring_cycles: float,
) -> SignalSource:
    """Rectangle with adjustable duty cycle, finite edges and optional ringing."""
    period = 1 / exact(frequency)
    high_time = period * exact(duty) / 100
    half = amplitude / 2
    square = _square(period, high_time, offset - half, offset + half, rise_time)
    if not overshoot:
        return square
    span, delay = float(period), float(high_time)
    omega, tau = math.tau * ring_frequency, ring_cycles / ring_frequency
    first_peak = math.atan(omega * tau) / omega
    peak = math.exp(-first_peak / tau) * math.sin(omega * first_peak)
    # Geometric sum over the ringing of all previous periods.
    sum_ = 1 / (1 - np.exp(complex(-1 / tau, omega) * span))
    height, lead = amplitude * overshoot / 100 / peak * abs(sum_), np.angle(sum_) / math.tau

    def oscillation(t: np.ndarray) -> np.ndarray:
        y = np.zeros(len(t), dtype=np.float32)
        active = np.flatnonzero(t < 16 * tau)  # afterwards less than 1e-6 is left
        t = t[active]
        y[active] = np.exp(t / -tau) * _sin(t * ring_frequency + lead)
        return y

    def ringing(phase: np.ndarray) -> np.ndarray:
        since_rise = phase * span
        since_fall = np.where(since_rise < delay, since_rise + span, since_rise) - delay
        return height * (oscillation(since_rise) - oscillation(since_fall))

    return _Sum([(1.0, square), (1.0, _Function(period, ringing))])


@_signal(
    "probe_comp",
    "Probe compensation",
    _BASIC,
    _P("frequency", "Frequency", 1000.0, 32.0, 100e3, "Hz"),
    _P(
        "compensation",
        "Probe misadjustment",
        0.0,
        -50.0,
        50.0,
        "%",
        help="< 0 rounded, > 0 overshooting edges",
    ),
)
def _build_probe_comp(frequency: float, compensation: float) -> SignalSource:
    """The 0/2 V square of the scope's own test terminal; the probe can be badly adjusted."""
    period = 1 / exact(frequency)
    square = _square(period, period / 2, 0.0, 2.0, 50e-9)
    if not compensation:
        return square
    c = compensation / 100
    return _Sum([(1 + c, square), (-c, _rc_response(period, 0.5, 50e-6, 0.0, 2.0))])


@_signal(
    "triangle",
    "Triangle",
    _BASIC,
    _frequency(1000.0),
    _amplitude(),
    _offset(),
    _P("symmetry", "Rising part", 50.0, 0.1, 99.9, "%"),
)
def _build_triangle(frequency: float, amplitude: float, offset: float, symmetry: float) -> SignalSource:
    """Triangle with adjustable symmetry."""
    s = symmetry / 100
    low = offset - amplitude / 2
    return _Function(
        1 / exact(frequency), lambda p: low + amplitude * np.minimum(p / s, (1.0 - p) / (1.0 - s))
    )


@_signal(
    "ramp",
    "Ramp",
    _BASIC,
    _frequency(1000.0),
    _amplitude(),
    _offset(),
    _P("falling", "Falling", False),
    _P("flyback", "Flyback time", 1e-6, 1e-8, 1.0, "s"),
)
def _build_ramp(
    frequency: float, amplitude: float, offset: float, falling: bool, flyback: float
) -> SignalSource:
    """Sawtooth with a finite flyback time."""
    back = min(flyback * frequency, 0.5)
    slope = -amplitude if falling else amplitude
    return _Function(
        1 / exact(frequency),
        lambda p: offset + slope * (np.minimum(p / (1.0 - back), (1.0 - p) / back) - 0.5),
    )


@_signal(
    "pulse",
    "Pulse train",
    _BASIC,
    _frequency(1000.0),
    _P("width", "Pulse width", 100e-6, 10e-9, 10.0, "s"),
    _high(),
    _low(),
    _rise(),
    _P("fall_time", "Fall time (10-90 %)", 20e-9, 1e-9, 1e-3, "s"),
)
def _build_pulse(
    frequency: float, width: float, high: float, low: float, rise_time: float, fall_time: float
) -> SignalSource:
    """Pulses of a given width with separate rise and fall times."""
    period = 1 / exact(frequency)
    high_time = exact(width)
    if high_time >= period:
        raise ValueError("The pulse width must be shorter than the period.")
    return _square(period, high_time, low, high, rise_time, fall_time)


@_signal(
    "staircase",
    "Staircase",
    _BASIC,
    _frequency(100.0),
    _P("steps", "Steps", 8, 2, 1000),
    _amplitude(4.0),
    _offset(),
    _rise(),
)
def _build_staircase(
    frequency: float, steps: int, amplitude: float, offset: float, rise_time: float
) -> SignalSource:
    """Equal voltage steps, for linearity and resolution."""
    period = 1 / exact(frequency)
    times = [float(period * i / steps) for i in range(steps)]
    levels = offset + amplitude * (np.arange(steps) / (steps - 1) - 0.5)
    return EdgeWave(period, times, levels, min(rise_time, float(period) / steps / _EDGE_WIDTH))


@_signal(
    "damped",
    "Damped oscillation",
    _BASIC,
    _P("frequency", "Oscillation frequency", 10e3, 0.1, 20e6, "Hz"),
    _P("cycles", "Decay time constant", 5.0, 0.2, 1000.0, "cycles"),
    _P("repetition", "Repetition rate", 500.0, 0.01, 1e6, "Hz"),
    _P("amplitude", "Start amplitude", 2.0, 0.0, 20.0, "V"),
    _offset(),
)
def _build_damped(
    frequency: float, cycles: float, repetition: float, amplitude: float, offset: float
) -> SignalSource:
    """Exponentially decaying sine, started again and again."""
    period = 1 / exact(repetition)
    omega = math.tau * frequency * float(period)
    decay = float(period) * frequency / cycles
    return _Function(period, lambda p: offset + amplitude * np.exp(-decay * p) * np.sin(omega * p))


def _rc_response(period: Fraction, duty: float, tau: float, low: float, high: float) -> _Function:
    """Steady state of an R-C low pass that is driven by a rectangle."""
    turns = float(period) / tau
    top = math.expm1(-turns * duty) / math.expm1(-turns)
    bottom = top * math.exp(-turns * (1 - duty))

    def volts(p: np.ndarray) -> np.ndarray:
        charging = p < duty
        y = np.exp(-turns * np.where(charging, p, p - duty))
        y *= np.where(charging, bottom - 1.0, top)
        y += charging
        return low + (high - low) * y

    return _Function(period, volts)


@_signal(
    "rc",
    "RC charge / discharge",
    _BASIC,
    _frequency(100.0),
    _P("tau", "Time constant R*C", 1e-3, 1e-7, 100.0, "s"),
    _P("duty", "Charging part", 50.0, 1.0, 99.0, "%"),
    _high(4.0),
    _low(),
)
def _build_rc(frequency: float, tau: float, duty: float, high: float, low: float) -> SignalSource:
    """Voltage of a capacitor that is charged and discharged through a resistor."""
    return _rc_response(1 / exact(frequency), duty / 100, tau, low, high)


# --------------------------------------------------------------------------------------
# Modulation, spectra and noise
# --------------------------------------------------------------------------------------

_MODULATION = "Modulation and spectra"


@_signal(
    "noise",
    "White noise",
    _MODULATION,
    _P("rms", "Level (RMS)", 0.5, 0.0, 10.0, "V"),
    _offset(),
    _P("seed", "Seed", 1, 0, 1_000_000),
)
def _build_noise(rms: float, offset: float, seed: int) -> SignalSource:
    """Gaussian noise that is white up to half the sample rate."""
    return _Noise(rms, offset, seed)


@_signal(
    "sine_noise",
    "Sine + noise",
    _MODULATION,
    _frequency(1000.0),
    _amplitude(),
    _P("noise", "Noise (RMS)", 0.1, 0.0, 10.0, "V"),
    _offset(),
)
def _build_sine_noise(frequency: float, amplitude: float, noise: float, offset: float) -> SignalSource:
    """Sine with noise on top, for averaging, filters and trigger hysteresis."""
    sine = _Tones([(exact(frequency), amplitude / 2, 0.0)], offset)
    return _Sum([(1.0, sine), (1.0, _Noise(noise, seed=2))])


@_signal(
    "am",
    "AM",
    _MODULATION,
    _P("frequency", "Carrier", 100e3, 1.0, 20e6, "Hz"),
    _P("modulation", "Modulation frequency", 1000.0, 0.01, 1e6, "Hz"),
    _P("depth", "Modulation depth", 50.0, 0.0, 100.0, "%"),
    _amplitude(),
)
def _build_am(frequency: float, modulation: float, depth: float, amplitude: float) -> SignalSource:
    """Amplitude modulation; the amplitude is that of the unmodulated carrier."""
    return _AmplitudeModulation(exact(frequency), exact(modulation), amplitude / 2, depth / 100)


@_signal(
    "fm",
    "FM",
    _MODULATION,
    _P("frequency", "Carrier", 100e3, 1.0, 20e6, "Hz"),
    _P("modulation", "Modulation frequency", 1000.0, 0.01, 1e6, "Hz"),
    _P("deviation", "Frequency deviation", 10e3, 0.0, 10e6, "Hz"),
    _amplitude(),
)
def _build_fm(frequency: float, modulation: float, deviation: float, amplitude: float) -> SignalSource:
    """Frequency modulation with a sine."""
    return _FrequencyModulation(exact(frequency), exact(modulation), amplitude / 2, deviation)


@_signal(
    "sweep",
    "Frequency sweep",
    _MODULATION,
    _P("start", "Start frequency", 100.0, 0.1, 20e6, "Hz"),
    _P("stop", "Stop frequency", 10e3, 0.1, 20e6, "Hz"),
    _P("duration", "Sweep time", 0.1, 1e-3, 100.0, "s"),
    _P("log", "Logarithmic", False),
    _amplitude(),
)
def _build_sweep(start: float, stop: float, duration: float, log: bool, amplitude: float) -> SignalSource:
    """Linear or logarithmic chirp that starts again without a phase jump."""
    return _Sweep(exact(start), exact(stop), exact(duration), amplitude / 2, log and start != stop)


@_signal(
    "multitone",
    "Multi-tone",
    _MODULATION,
    _P("frequency", "First tone", 1000.0, 0.1, 10e6, "Hz"),
    _P("spacing", "Tone spacing", 1000.0, 0.1, 10e6, "Hz"),
    _P("count", "Number of tones", 5, 1, 20),
    _P("amplitude", "Amplitude of each tone (peak)", 0.3, 0.0, 10.0, "V"),
)
def _build_multitone(frequency: float, spacing: float, count: int, amplitude: float) -> SignalSource:
    """Equal tones with Newman phases, which keep the crest factor low."""
    f0, df = exact(frequency), exact(spacing)
    return _Tones([(f0 + k * df, amplitude, k * k / (2 * count) + 0.25) for k in range(count)])


@_signal(
    "distorted",
    "Distorted sine",
    _MODULATION,
    _frequency(1000.0, high=4e6),
    _amplitude(),
    _P("h2", "2nd harmonic", 1.0, 0.0, 100.0, "%"),
    _P("h3", "3rd harmonic", 0.5, 0.0, 100.0, "%"),
    _P("h4", "4th harmonic", 0.0, 0.0, 100.0, "%"),
    _P("h5", "5th harmonic", 0.2, 0.0, 100.0, "%"),
)
def _build_distorted(
    frequency: float, amplitude: float, h2: float, h3: float, h4: float, h5: float
) -> SignalSource:
    """Sine with harmonics of known level: THD = sqrt(h2² + h3² + h4² + h5²)."""
    f, a = exact(frequency), amplitude / 2
    return _Tones(
        [
            (f, a, 0.0),
            *((k * f, a * h / 100, 0.0) for k, h in zip((2, 3, 4, 5), (h2, h3, h4, h5), strict=True)),
        ]
    )


@_signal(
    "two_tone",
    "Two-tone intermodulation",
    _MODULATION,
    _P("f1", "Tone 1", 19e3, 1.0, 9e6, "Hz"),
    _P("f2", "Tone 2", 20e3, 1.0, 9e6, "Hz"),
    _P("amplitude", "Amplitude of each tone (peak)", 1.0, 0.0, 10.0, "V"),
    _P("imd2", "2nd-order products", -50.0, -140.0, 0.0, "dBc"),
    _P("imd3", "3rd-order products", -40.0, -140.0, 0.0, "dBc"),
)
def _build_two_tone(f1: float, f2: float, amplitude: float, imd2: float, imd3: float) -> SignalSource:
    """Two tones plus their products at f2 - f1, f1 + f2, 2 f1 - f2 and 2 f2 - f1."""
    a, b = sorted((exact(f1), exact(f2)))
    if a == b:
        raise ValueError("The two tones need different frequencies.")
    second, third = amplitude * 10 ** (imd2 / 20), amplitude * 10 ** (imd3 / 20)
    tones = [(a, amplitude, 0.0), (b, amplitude, 0.0), (b - a, second, 0.0), (a + b, second, 0.0)]
    tones.append((2 * b - a, third, 0.0))
    if a * 2 != b:
        tones.append((abs(2 * a - b), third, 0.0))
    return _Tones(tones)


@_signal(
    "audio",
    "Audio (plucked notes)",
    _MODULATION,
    _P("amplitude", "Amplitude (peak)", 1.0, 0.0, 10.0, "V"),
    _P("tempo", "Notes per second", 4.0, 1.0, 10.0, "1/s"),
)
def _build_audio(amplitude: float, tempo: float) -> SignalSource:
    """An arpeggio of decaying notes with harmonics, a typical music-like signal."""
    notes = (220.0, 277.18, 329.63, 440.0, 329.63, 277.18, 246.94, 164.81)
    span = len(notes) / tempo

    def melody(phase: np.ndarray) -> np.ndarray:
        t = phase * span
        y = np.zeros_like(t)
        for i, note in enumerate(notes):
            age = (t - i / tempo) % span
            envelope = np.exp(-age * 5.0) * (1.0 - np.exp(-age * 400.0))
            for k in range(1, 6):
                y += envelope * np.sin(math.tau * note * k * age) / k**1.5
        return y * (amplitude / np.max(np.abs(y)))

    return _Function(len(notes) / exact(tempo), melody, table=1 << 17)


# --------------------------------------------------------------------------------------
# Rare events, clocks and power electronics
# --------------------------------------------------------------------------------------

_EVENTS = "Pulses and rare events"


@_signal(
    "events",
    "Pulses with rare events",
    _EVENTS,
    _frequency(10e3, 1.0, 5e6),
    _P("event", "Event", "glitch", choices=("glitch", "runt", "missing", "wide", "slow edge")),
    _P("every", "One event in", 1000, 2, 20_000, "pulses"),
    _P("glitch_width", "Glitch width", 200e-9, 10e-9, 1e-3, "s"),
    _P("runt_height", "Runt height", 45.0, 5.0, 95.0, "%"),
    _high(),
    _low(),
    _rise(),
)
def _build_events(
    frequency: float,
    event: str,
    every: int,
    glitch_width: float,
    runt_height: float,
    high: float,
    low: float,
    rise_time: float,
) -> SignalSource:
    """A clean 50 % clock in which one pulse in many is wrong; made for the special triggers."""
    clock = 1 / exact(frequency)
    t0 = float(clock)
    times = (np.arange(every)[:, None] + (0.0, 0.5)).ravel() * t0
    levels = np.tile((high, low), every).astype(float)
    rise = np.full(2 * every, min(rise_time, 0.5 * t0 / _EDGE_WIDTH))
    victim = 2 * (every // 2)
    if event == "glitch":
        width = min(glitch_width, 0.25 * t0)
        start = times[victim + 1] + 0.25 * t0 - width / 2  # in the middle of a low phase
        times = np.insert(times, victim + 2, (start, start + width))
        levels = np.insert(levels, victim + 2, (high, low))
        rise = np.insert(rise, victim + 2, (min(rise[0], width / _EDGE_WIDTH),) * 2)
    elif event == "runt":
        levels[victim] = low + (high - low) * runt_height / 100
    elif event == "missing":
        levels[victim] = low
    elif event == "wide":
        times[victim + 1] += 0.25 * t0
    else:
        rise[victim] = 0.25 * t0  # full width 0.42 of the period: the level is still reached
    return EdgeWave(clock * every, times, levels, rise)


@_signal(
    "prbs",
    "PRBS (NRZ data)",
    _EVENTS,
    _P("bit_rate", "Bit rate", 1e6, 1.0, 20e6, "bit/s"),
    _P("order", "Pattern length 2^n - 1", 7, choices=(7, 9, 11, 15)),
    _P("jitter", "Random jitter (RMS)", 2.0, 0.0, 15.0, "% UI"),
    _high(1.0),
    _low(-1.0),
    _rise(100e-9),
)
def _build_prbs(
    bit_rate: float, order: int, jitter: float, high: float, low: float, rise_time: float
) -> SignalSource:
    """Pseudo-random NRZ bits (ITU-T O.150 polynomials) with Gaussian edge jitter, for eye diagrams."""
    bits = prbs_bits(order)
    bits = np.tile(bits, -(-(1 << 13) // len(bits)))  # enough edges for jitter statistics
    ui = 1 / exact(bit_rate)
    changed = np.flatnonzero(bits != np.roll(bits, 1))
    noise = np.random.Generator(np.random.PCG64(order)).standard_normal(len(changed))
    shift = 0.45 + np.clip(noise * jitter / 100, -0.4, 0.4)  # keeps every edge inside its own bit
    times = (changed + shift) * float(ui)
    slow = min(rise_time, 2 / bit_rate)  # more would leave nothing but a DC level
    return EdgeWave(ui * len(bits), times, np.where(bits[changed], high, low), slow)


def prbs_bits(order: int) -> np.ndarray:
    """One period of the maximum-length sequence x^n + x^m + 1 as booleans."""
    tap = {7: 6, 9: 5, 11: 9, 15: 14}[order]
    state = (1 << order) - 1
    out = np.empty((1 << order) - 1, dtype=bool)
    for i in range(len(out)):
        bit = (state >> (order - 1) ^ state >> (tap - 1)) & 1
        state = (state << 1 | bit) & ((1 << order) - 1)
        out[i] = bit
    return out


@_signal(
    "pwm",
    "PWM motor drive",
    _EVENTS,
    _P("frequency", "Switching frequency", 20e3, 10.0, 5e6, "Hz"),
    _P("modulation", "Output frequency", 50.0, 0.1, 10e3, "Hz"),
    _P("duty", "Mean duty cycle", 50.0, 5.0, 95.0, "%"),
    _P("depth", "Duty variation (+-)", 40.0, 0.0, 47.0, "%"),
    _high(),
    _low(),
    _rise(50e-9),
)
def _build_pwm(
    frequency: float, modulation: float, duty: float, depth: float, high: float, low: float, rise_time: float
) -> SignalSource:
    """Pulse width that follows a sine; the output frequency is rounded to whole switching periods."""
    clock = 1 / exact(frequency)
    pulses = min(max(1, round(frequency / modulation)), 100_000)
    wanted = duty / 100 + depth / 100 * np.sin(math.tau * np.arange(pulses) / pulses)
    ratio = np.clip(wanted, 0.02, 0.98)
    times = (np.arange(pulses)[:, None] + np.stack([np.zeros(pulses), ratio], axis=1)).ravel()
    rise = min(rise_time, 0.02 * float(clock) / _EDGE_WIDTH)
    return EdgeWave(clock * pulses, times * float(clock), np.tile((high, low), pulses), rise)


_POWER = "Power and analog"


@_signal(
    "ecg",
    "ECG",
    _POWER,
    _P("rate", "Heart rate", 72.0, 20.0, 300.0, "1/min"),
    _P("amplitude", "R wave height", 1.0, 0.0, 10.0, "V"),
    _P("noise", "Noise (RMS)", 0.01, 0.0, 1.0, "V"),
)
def _build_ecg(rate: float, amplitude: float, noise: float) -> SignalSource:
    """Heart beat with P, Q, R, S and T waves behind an ECG amplifier (about 1000 times)."""
    #         centre (s from R), height, width (s)
    waves = (
        (-0.17, 0.14, 0.022),
        (-0.028, -0.12, 0.008),
        (0.0, 1.0, 0.010),
        (0.030, -0.24, 0.009),
        (0.26, 0.30, 0.040),
    )
    span = 60.0 / rate
    shrink = min(1.0, math.sqrt(span))  # intervals get shorter with the heart rate

    def beat(phase: np.ndarray) -> np.ndarray:
        y = np.zeros_like(phase)
        for centre, height, width in waves:
            distance = (phase - 0.35 - centre * shrink / span + 0.5) % 1.0 - 0.5
            y += height * np.exp(-0.5 * (distance * span / (width * shrink)) ** 2)
        return amplitude * y

    source = _Function(60 / exact(rate), beat, table=1 << 15)
    return _Sum([(1.0, source), (1.0, _Noise(noise, seed=3))]) if noise else source


@_signal(
    "mains",
    "Mains voltage",
    _POWER,
    _P("frequency", "Mains frequency", 50.0, 10.0, 500.0, "Hz"),
    _P("voltage", "Voltage (RMS)", 230.0, 1.0, 400.0, "V"),
    _P("divider", "Differential probe ratio", 200.0, 100.0, 1000.0, ":1"),
    _P("flat", "Flat top (3rd harmonic)", 2.0, 0.0, 20.0, "%"),
)
def _build_mains(frequency: float, voltage: float, divider: float, flat: float) -> SignalSource:
    """Mains voltage behind a differential probe, slightly flattened like in real buildings."""
    peak = voltage / divider * math.sqrt(2) / math.hypot(1.0, flat / 100)
    f = exact(frequency)
    return _Tones([(f, peak, 0.0), (3 * f, peak * flat / 100, 0.0)])


@_pair(
    "mains",
    "Mains voltage and current",
    _POWER,
    ("Voltage", "Current"),
    _P("frequency", "Mains frequency", 50.0, 10.0, 500.0, "Hz"),
    _P("voltage", "Voltage (RMS)", 230.0, 1.0, 400.0, "V"),
    _P("divider", "Differential probe ratio", 200.0, 100.0, 1000.0, ":1"),
    _P("current", "Linear load current (RMS)", 0.5, 0.0, 100.0, "A"),
    _P("phase", "Current lags by", 30.0, -90.0, 90.0, "°"),
    _P("rectifier", "Rectifier current (peak)", 3.0, 0.0, 100.0, "A"),
    _P("clamp", "Current clamp", 0.1, 0.001, 1.0, "V/A"),
)
def _build_mains_pair(
    frequency: float,
    voltage: float,
    divider: float,
    current: float,
    phase: float,
    rectifier: float,
    clamp: float,
) -> SignalPair:
    """Voltage, and the current of a motor in parallel with a rectifier that charges its capacitor."""
    lag = math.radians(phase)

    def load(p: np.ndarray) -> np.ndarray:
        angle = math.tau * p
        # The diodes conduct for 60 degrees around 80 degrees, just before the voltage peak.
        distance = (p % 0.5) * 360.0 - 80.0
        pulse = np.where(np.abs(distance) < 30.0, np.cos(np.radians(distance * 1.5)) ** 2, 0.0)
        pulse *= np.where(p < 0.5, rectifier, -rectifier)
        return clamp * (current * math.sqrt(2) * np.sin(angle - lag) + pulse)

    return SignalPair(
        _build_mains(frequency, voltage, divider, 2.0), _Function(1 / exact(frequency), load, table=1 << 14)
    )


@_pair(
    "switching",
    "Switching transistor",
    _POWER,
    ("Drain voltage", "Drain current"),
    _P("frequency", "Switching frequency", 50e3, 100.0, 1e6, "Hz"),
    _P("duty", "Duty cycle", 40.0, 5.0, 90.0, "%"),
    _P("voltage", "Blocking voltage at the BNC", 4.0, 0.1, 5.0, "V"),
    _P("current", "Peak current at the BNC", 1.0, 0.01, 5.0, "V"),
    _P(
        "transition",
        "Switching time",
        2.0,
        0.1,
        5.0,
        "%",
        help="Part of the period in which one edge takes place.",
    ),
)
def _build_switching(
    frequency: float, duty: float, voltage: float, current: float, transition: float
) -> SignalPair:
    """Hard-switched transistor with an inductive load: voltage and current overlap at each edge."""
    d, t = duty / 100, transition / 100
    # Turn-on: the current rises, then the voltage falls.  Turn-off: the other way round.
    corners = np.array([0.0, t / 2, t, d, d + t / 2, d + t, 1.0])
    volts = np.array([1.0, 1.0, 0.02, 0.03, 1.0, 1.0, 1.0]) * voltage
    amps = np.array([0.0, 0.6, 0.62, 1.0, 1.0, 0.0, 0.0]) * current
    period = 1 / exact(frequency)
    return SignalPair(
        _Function(period, lambda p: np.interp(p, corners, volts)),
        _Function(period, lambda p: np.interp(p, corners, amps)),
    )


@_pair(
    "lissajous",
    "Lissajous figure",
    _POWER,
    ("X", "Y"),
    _frequency(1000.0, high=1e6),
    _P("ratio_x", "Cycles in X", 2, 1, 20),
    _P("ratio_y", "Cycles in Y", 3, 1, 20),
    _P("phase", "Phase of Y", 90.0, -360.0, 360.0, "°"),
    _P("amplitude", "Amplitude (peak)", 2.0, 0.0, 10.0, "V"),
)
def _build_lissajous(
    frequency: float, ratio_x: int, ratio_y: int, phase: float, amplitude: float
) -> SignalPair:
    """Two sines with a rational frequency ratio; equal ratios show the phase angle."""
    f = exact(frequency)
    return SignalPair(
        _Tones([(f * ratio_x, amplitude, 0.0)]), _Tones([(f * ratio_y, amplitude, phase / 360)])
    )


@_pair(
    "filter",
    "RC low pass, input and output",
    _POWER,
    ("Input", "Output"),
    _frequency(1000.0),
    _P("corner", "Corner frequency", 1000.0, 1.0, 20e6, "Hz"),
    _amplitude(4.0),
)
def _build_filter(frequency: float, corner: float, amplitude: float) -> SignalPair:
    """A sine before and behind a first-order low pass, for gain and phase measurements."""
    sine = _Tones([(exact(frequency), amplitude / 2, 0.0)])
    return SignalPair(sine, sine.limited(corner))


_COMPONENTS = ("resistor", "capacitor", "diode", "zener", "LED")


@_pair(
    "iv_curve",
    "Component tester",
    _POWER,
    ("Voltage", "Current"),
    _P("component", "Component", "zener", choices=_COMPONENTS),
    _P("frequency", "Test frequency", 50.0, 1.0, 10e3, "Hz"),
    _P("drive", "Test voltage (peak)", 4.5, 0.1, 5.0, "V"),
    _P("resistor", "Series resistor", 1000.0, 10.0, 1e6, "Ohm"),
)
def _build_iv_curve(component: str, frequency: float, drive: float, resistor: float) -> SignalPair:
    """Voltage of a two-terminal part and the current through it (as the drop over the series resistor)."""
    f = exact(frequency)
    if component == "capacitor":  # reactance equal to the resistor: an ellipse
        part = drive / math.sqrt(2)
        return SignalPair(_Tones([(f, part, -0.125)]), _Tones([(f, part, 0.125)]))

    def current(v: np.ndarray) -> np.ndarray:
        if component == "resistor":
            return v / 1000.0
        saturation, slope = (1e-18, 0.052) if component == "LED" else (1e-12, 0.0286)
        i = saturation * np.expm1(np.minimum(v / slope, 60.0))
        if component == "zener":
            i -= 1e-6 * np.expm1(np.minimum(-(v + 2.7) / 0.05, 60.0)) * (v < -2.7)
        return i

    # Drive = V + R I(V) rises strictly with V, so the operating point follows by interpolation.
    v = np.linspace(-drive, drive, 200_001)
    drop = resistor * current(v)
    total = v + drop

    def line(values: np.ndarray) -> _Function:
        return _Function(
            1 / f, lambda p: np.interp(drive * np.sin(math.tau * p), total, values), table=1 << 14
        )

    return SignalPair(line(v), line(drop))


@_pair(
    "transistor",
    "Transistor curves",
    _POWER,
    ("Vce", "Ic"),
    _P("frequency", "Sweep frequency", 200.0, 1.0, 10e3, "Hz"),
    _P("steps", "Base current steps", 5, 1, 16),
    _P("gain", "Current gain", 200.0, 10.0, 1000.0),
    _P("early", "Early voltage", 60.0, 5.0, 500.0, "V"),
    _P("base_step", "Base current per step", 10e-6, 1e-7, 1e-3, "A"),
    _P("shunt", "Emitter shunt", 100.0, 1.0, 1000.0, "Ohm"),
)
def _build_transistor(
    frequency: float, steps: int, gain: float, early: float, base_step: float, shunt: float
) -> SignalPair:
    """Output characteristics: Vce sweeps 0 ... 4.8 V, the base current rises by one step per sweep."""

    def sweep(p: np.ndarray) -> np.ndarray:
        return 4.8 * np.sin(math.pi * (p * steps % 1.0))

    def collector(p: np.ndarray) -> np.ndarray:
        vce = sweep(p)
        base = base_step * (np.floor(p * steps) + 1.0)
        return shunt * gain * base * (1.0 + vce / early) * -np.expm1(-vce / 0.1)

    period = steps / exact(frequency)
    return SignalPair(
        _Function(period, sweep, table=steps * 8192), _Function(period, collector, table=steps * 8192)
    )


# --------------------------------------------------------------------------------------
# Composite video
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _VideoStandard:
    line: Fraction  # seconds
    lines: int
    pulses: int  # equalising and broad pulses per group
    first_broad: int  # half line in which the broad pulses of field 1 start
    sync: float
    equalising: float
    serration: float
    active: tuple[float, float]  # picture part of a line, seconds after the sync edge
    picture: tuple[tuple[int, int], tuple[int, int]]  # active half lines of both fields
    levels: tuple[float, float, float]  # sync tip, black, white; blanking is 0 V


_VIDEO = {
    # ITU-R BT.470 / BT.1700.  Half line 0 is the start of line 1.
    "PAL": _VideoStandard(
        Fraction(64, 1_000_000), 625, 5, 0, 4.7e-6, 2.35e-6, 4.7e-6, (10.5e-6, 62.5e-6),
        ((45, 620), (670, 1245)), (-0.3, 0.0, 0.7),
    ),
    "NTSC": _VideoStandard(
        Fraction(286, 4_500_000), 525, 6, 6, 4.7e-6, 2.3e-6, 4.7e-6, (10.7e-6, 62.05e-6),
        ((42, 525), (567, 1050)), (-0.2857, 0.0536, 0.7143),
    ),
}  # fmt: skip


@_signal(
    "video",
    "Composite video",
    "Video",
    _P("standard", "Standard", "PAL", choices=tuple(_VIDEO)),
    _P(
        "amplitude",
        "Amplitude (peak-peak)",
        1.0,
        0.1,
        5.0,
        "V",
        help="1 V into 75 Ohm, 2 V without termination",
    ),
    _P("rise_time", "Edge rise time", 150e-9, 50e-9, 500e-9, "s"),
)
def _build_video(standard: str, amplitude: float, rise_time: float) -> SignalSource:
    """Interlaced monochrome picture with grey bars and a diagonal line, and full field sync.

    The period starts with line 1 (PAL: first broad pulse, NTSC: first equalising pulse).
    """
    s = _VIDEO[standard]
    half = float(s.line) / 2
    porch = float(s.line) - s.active[1]
    sync, black, white = s.levels
    times: list[float] = []
    levels: list[float] = []

    def edge(time: float, level: float) -> None:
        times.append(time)
        levels.append(level)

    def picture(h: int, first: int, last: int) -> None:
        """The part of the picture that falls into half line ``h``; times count from the line start."""
        begin, end = s.active
        origin = h // 2 * float(s.line)
        if h % 2 == 0:
            start, stop = begin, half if h + 1 < last else half - porch
        else:
            start, stop = half if h > first else half + begin, end
        width = (end - begin) / 8
        marker = begin + (h - first) / (last - first) * (end - begin - 1e-6)
        cuts = {start}
        cuts.update(
            c for c in (marker, marker + 1e-6, *(begin + k * width for k in range(8))) if start < c < stop
        )
        for cut in sorted(cuts):
            bar = min(7, int((cut - begin) / width + 1e-6))
            level = white - (white - black) * bar / 7
            if marker <= cut < marker + 1e-6:
                level = black if bar < 4 else white
            edge(origin + cut, level)
        if stop != half:
            edge(origin + stop, 0.0)

    for h in range(2 * s.lines):
        t = h // 2 * float(s.line) + h % 2 * half
        # Half lines since the first equalising pulse of the field; a field has ``lines`` of them.
        group = (h - s.first_broad + s.pulses) % s.lines // s.pulses
        if group < 3:
            edge(t, sync)
            edge(t + (half - s.serration if group == 1 else s.equalising), 0.0)
        elif h % 2 == 0:
            edge(t, sync)
            edge(t + s.sync, 0.0)
        for first, last in s.picture:
            if first <= h < last:
                picture(h, first, last)
    return EdgeWave(s.line * s.lines, times, np.asarray(levels) * amplitude, rise_time)


# --------------------------------------------------------------------------------------
# Serial buses: helpers
# --------------------------------------------------------------------------------------

_SERIAL = "Serial buses"


def _bits(value: int, count: int, msb_first: bool = False) -> list[int]:
    order = range(count - 1, -1, -1) if msb_first else range(count)
    return [value >> i & 1 for i in order]


def _text(text: str) -> bytes:
    """UTF-8 bytes of ``text``; understands the escapes \\r \\n \\t \\0 \\\\ and \\xNN."""
    names = {b"r": b"\r", b"n": b"\n", b"t": b"\t", b"0": b"\0", b"\\": b"\\"}

    def replace(match: re.Match[bytes]) -> bytes:
        code = match.group(1)
        return names[code] if code in names else bytes([int(code[1:], 16)])

    data = re.sub(rb"\\(x[0-9A-Fa-f]{2}|[rnt0\\])", replace, text.encode())
    if not 1 <= len(data) <= 512:
        raise ValueError("The message must have 1 to 512 bytes.")
    return data


def _hex(text: str, limit: int) -> bytes:
    """Bytes written as hexadecimal pairs, e.g. "01 A0 FF"."""
    try:
        data = bytes.fromhex(text.replace("0x", "").replace(",", " "))
    except ValueError:
        raise ValueError(f"{text!r} is not a list of hexadecimal bytes.") from None
    if len(data) > limit:
        raise ValueError(f"At most {limit} bytes are possible here.")
    return data


def _number(text: str, limit: int) -> int:
    """A hexadecimal identifier such as "0x123"."""
    try:
        value = int(text, 16)
    except ValueError:
        raise ValueError(f"{text!r} is not a hexadecimal number.") from None
    if not 0 <= value <= limit:
        raise ValueError(f"{text} is outside 0 ... {limit:#x}.")
    return value


class _Timeline:
    """Records logic levels of one or more lines while the time advances (seconds)."""

    def __init__(self, **idle: int) -> None:
        self.now = 0.0
        self._idle = idle
        self._edges: dict[str, list[tuple[float, int]]] = {line: [] for line in idle}

    def set(self, **levels: int) -> None:
        for line, level in levels.items():
            self._edges[line].append((self.now, level))

    def wait(self, seconds: float) -> None:
        self.now += seconds

    def hold(self, line: str, level: int, seconds: float) -> None:
        self.set(**{line: level})
        self.wait(seconds)

    def wave(
        self,
        line: str,
        period: Fraction,
        low: float,
        high: float,
        rise_time: float,
        fall_time: float | None = None,
    ) -> EdgeWave:
        """The recorded line as a signal; it is idle from the last edge to the end of the period."""
        edges = self._edges[line] or [(0.0, self._idle[line])]
        times, levels = zip(*edges, strict=True)
        volts = np.where(np.asarray(levels) != 0, high, low)
        return EdgeWave(period, times, volts, rise_time, fall_time)

    def period(self, interval: float) -> Fraction:
        """``interval``, or the next longer time that leaves 10 % idle after the message."""
        needed = Fraction(math.ceil(self.now * 1.1e6), 1_000_000)
        return max(exact(interval), needed)


def _uart_character(
    timeline: _Timeline,
    line: str,
    value: int,
    bit: float,
    *,
    data_bits: int = 8,
    parity: str = "none",
    stop_bits: float = 1.0,
    fault: bool = False,
) -> None:
    """One asynchronous character.  A fault is a wrong parity bit, or a low stop bit without parity."""
    data = _bits(value, data_bits)
    frame = [0, *data]
    if parity != "none":
        odd = sum(data) & 1
        level = {"even": odd, "odd": 1 - odd, "mark": 1, "space": 0}[parity]
        frame.append(level ^ fault)
        fault = False
    for level in frame:
        timeline.hold(line, level, bit)
    if fault:
        timeline.hold(line, 0, bit)
    timeline.hold(line, 1, stop_bits * bit)


def crc15_can(bits: Iterable[int]) -> int:
    """CRC-15/CAN (polynomial 0x4599) over unstuffed bits."""
    crc = 0
    for bit in bits:
        flip = bit ^ crc >> 14
        crc = crc << 1 & 0x7FFF
        if flip:
            crc ^= 0x4599
    return crc


def crc8_maxim(data: bytes) -> int:
    """CRC-8/MAXIM of the 1-Wire bus (reflected polynomial 0x8C)."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = crc >> 1 ^ (0x8C if crc & 1 else 0)
    return crc


def crc16_modbus(data: bytes) -> int:
    """CRC-16/MODBUS (reflected polynomial 0xA001, start value 0xFFFF)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = crc >> 1 ^ (0xA001 if crc & 1 else 0)
    return crc


def crc4_sent(nibbles: Iterable[int]) -> int:
    """SAE J2716 CRC-4 (x^4 + x^3 + x^2 + 1, seed 5) with the recommended final zero nibble."""
    crc = 5
    for nibble in (*nibbles, 0):
        for _ in range(4):
            crc = crc << 1 ^ (0xD if crc & 8 else 0)
        crc = crc & 0xF ^ nibble
    return crc


# --------------------------------------------------------------------------------------
# Serial buses: one line
# --------------------------------------------------------------------------------------

_PARITIES = ("none", "even", "odd", "mark", "space")


@_signal(
    "uart",
    "UART / RS-232",
    _SERIAL,
    _P("baud", "Baud rate", 115200.0, 50.0, 5e6, "Bd"),
    _P("text", "Text", "Hello, world!\\r\\n"),
    _P("data_bits", "Data bits", 8, choices=(5, 6, 7, 8, 9)),
    _P("parity", "Parity", "none", choices=_PARITIES),
    _P("stop_bits", "Stop bits", 1.0, choices=(1.0, 1.5, 2.0)),
    _P("inverted", "Inverted (RS-232 levels)", False),
    _P("gap_bits", "Pause between characters", 0.0, 0.0, 1000.0, "bits"),
    _interval(5e-3),
    _fault("The last character has a wrong parity bit, or no stop bit if there is no parity."),
    _high(),
    _low(),
    _rise(),
)
def _build_uart(
    baud: float,
    text: str,
    data_bits: int,
    parity: str,
    stop_bits: float,
    inverted: bool,
    gap_bits: float,
    interval: float,
    fault: bool,
    high: float,
    low: float,
    rise_time: float,
) -> SignalSource:
    """Asynchronous serial text, least significant bit first."""
    bit = 1 / baud
    tl = _Timeline(tx=1)
    tl.wait(12 * bit)
    data = _text(text)
    for i, value in enumerate(data):
        bad = fault and i == len(data) - 1
        _uart_character(
            tl, "tx", value, bit, data_bits=data_bits, parity=parity, stop_bits=stop_bits, fault=bad
        )
        tl.wait(gap_bits * bit)
    if inverted:
        low, high = high, low
    return tl.wave("tx", tl.period(interval), low, high, min(rise_time, 0.3 * bit))


@_signal(
    "midi",
    "MIDI",
    _SERIAL,
    _P("tempo", "Tempo", 480.0, 30.0, 1000.0, "beats/min"),
    _P("channel", "Channel", 1, 1, 16),
    _high(),
    _low(),
    _rise(1e-6, 5e-6),
)
def _build_midi(tempo: float, channel: int, high: float, low: float, rise_time: float) -> SignalSource:
    """Notes of a scale at 31250 Bd with volume and program changes, as seen at the UART."""
    tl = _Timeline(tx=1)
    beat = 60 / tempo
    bit = 1 / 31250
    tl.wait(1e-3)

    def send(*message: int) -> None:
        for value in (message[0] | channel - 1, *message[1:]):
            _uart_character(tl, "tx", value, bit)

    send(0xC0, 5)
    send(0xB0, 7, 100)
    notes = (60, 62, 64, 65)
    for i, note in enumerate(notes):
        tl.now = 5e-3 + i * beat
        send(0x90, note, 100)
        tl.now = 5e-3 + (i + 0.6) * beat
        send(0x80, note, 64)
    return tl.wave("tx", len(notes) * exact(beat), low, high, rise_time)


@_signal(
    "dmx",
    "DMX512",
    _SERIAL,
    _P("channels", "Channels", 24, 1, 512),
    _P("break_time", "Break", 176e-6, 92e-6, 1e-3, "s"),
    _P("mark_time", "Mark after break", 12e-6, 12e-6, 1e-3, "s"),
    _interval(5e-3),
    _high(),
    _low(),
    _rise(50e-9, 500e-9),
)
def _build_dmx(
    channels: int,
    break_time: float,
    mark_time: float,
    interval: float,
    high: float,
    low: float,
    rise_time: float,
) -> SignalSource:
    """Stage lighting packets at 250 kBd, 8N2: break, mark, start code 0 and one byte per channel."""
    tl = _Timeline(tx=1)
    tl.wait(100e-6)
    tl.hold("tx", 0, break_time)
    tl.hold("tx", 1, mark_time)
    for value in (0, *((i * 37 + 16) % 256 for i in range(channels))):
        _uart_character(tl, "tx", value, 4e-6, stop_bits=2)
    return tl.wave("tx", tl.period(interval), low, high, rise_time)


@_signal(
    "modbus",
    "Modbus RTU",
    _SERIAL,
    _P("baud", "Baud rate", 19200.0, 1200.0, 1e6, "Bd"),
    _P("parity", "Parity", "even", choices=("none", "even", "odd")),
    _P("address", "Slave address", 1, 1, 247),
    _interval(50e-3),
    _fault("The reply has a wrong checksum."),
    _high(),
    _low(),
    _rise(100e-9, 10e-6),
)
def _build_modbus(
    baud: float,
    parity: str,
    address: int,
    interval: float,
    fault: bool,
    high: float,
    low: float,
    rise_time: float,
) -> SignalSource:
    """Read holding registers 0 and 1: request and reply with CRC-16 and 3.5 character pauses."""
    tl = _Timeline(tx=1)
    bit = 1 / baud
    character = 11 * bit
    request = bytes((address, 3, 0, 0, 0, 2))
    reply = bytes((address, 3, 4, 0x00, 0xE6, 0x01, 0xC2))
    for message, wrong in ((request, 0), (reply, 0x0100 if fault else 0)):
        tl.wait(5 * character)
        for value in message + (crc16_modbus(message) ^ wrong).to_bytes(2, "little"):
            _uart_character(tl, "tx", value, bit, parity=parity, stop_bits=2 if parity == "none" else 1)
    tl.wait(5 * character)
    return tl.wave("tx", tl.period(interval), low, high, min(rise_time, 0.3 * bit))


@_signal(
    "lin",
    "LIN",
    _SERIAL,
    _P("baud", "Baud rate", 19200.0, 1000.0, 20000.0, "Bd"),
    _P("identifier", "Identifier (hex)", "0x23"),
    _P("data", "Data (hex)", "01 80 5A FF"),
    _P("checksum", "Checksum", "enhanced", choices=("enhanced", "classic")),
    _interval(20e-3),
    _fault("The checksum is wrong."),
    _high(1.2),
    _low(0.1),
    _rise(5e-6, 15e-6),
)
def _build_lin(
    baud: float,
    identifier: str,
    data: str,
    checksum: str,
    interval: float,
    fault: bool,
    high: float,
    low: float,
    rise_time: float,
) -> SignalSource:
    """Break, sync, protected identifier, data and checksum on a 12 V bus behind a x10 probe."""
    payload = _hex(data, 8)
    pid = lin_protected_id(_number(identifier, 0x3F))
    total = sum(payload) + (pid if checksum == "enhanced" else 0)
    while total > 255:
        total = (total & 0xFF) + (total >> 8)
    check = ~total & 0xFF ^ (0x10 if fault else 0)
    bit = 1 / baud
    tl = _Timeline(bus=1)
    tl.wait(12 * bit)
    tl.hold("bus", 0, 13 * bit)
    tl.hold("bus", 1, bit)
    for value in (0x55, pid, *payload, check):
        _uart_character(tl, "bus", value, bit)
    return tl.wave("bus", tl.period(interval), low, high, rise_time)


def lin_protected_id(identifier: int) -> int:
    """Identifier 0..63 with the parity bits P0 and P1 of the LIN header."""
    b = _bits(identifier, 6)
    p0 = b[0] ^ b[1] ^ b[2] ^ b[4]
    p1 = 1 ^ b[1] ^ b[3] ^ b[4] ^ b[5]
    return identifier | p0 << 6 | p1 << 7


def can_frame(
    identifier: int, data: bytes, *, extended: bool = False, remote: bool = False, fault: bool = False
) -> list[int]:
    """Bits on the bus (1 = recessive) of a CAN 2.0 frame including stuff bits and 3 idle bits.

    With ``fault`` one CRC bit is wrong: nobody acknowledges and an error flag follows.
    """
    length = _bits(len(data), 4, msb_first=True)
    if extended:
        head = [0, *_bits(identifier >> 18, 11, True), 1, 1, *_bits(identifier, 18, True), int(remote), 0, 0]
    else:
        head = [0, *_bits(identifier, 11, True), int(remote), 0, 0]
    body = head + length
    if not remote:
        body += [bit for byte in data for bit in _bits(byte, 8, True)]
    body += _bits(crc15_can(body) ^ (0x0010 if fault else 0), 15, True)
    bus: list[int] = []
    run = 0
    for bit in body:
        run = run + 1 if bus and bit == bus[-1] else 1
        bus.append(bit)
        if run == 5:
            bus.append(1 - bit)
            run = 1
    if fault:
        return [*bus, 1, 1, 1, *[0] * 6, *[1] * 11]
    return [*bus, 1, 0, 1, *[1] * 10]


def _can_timeline(
    bit_rate: float, identifier: str, extended: bool, data: str, others: bool, fault: bool
) -> _Timeline:
    payload = _hex(data, 8)
    frames = [can_frame(_number(identifier, 0x1FFFFFFF if extended else 0x7FF), payload, extended=extended)]
    if others:
        frames.append(can_frame(0x18DAF110, bytes.fromhex("0322F190"), extended=True))
        frames.append(can_frame(0x7DF, bytes(2), remote=True))
        frames.append(can_frame(0x000, bytes(8)))  # the most stuff bits
    if fault:
        frames.append(can_frame(0x2A5, b"\xde\xad", fault=True))
    tl = _Timeline(rx=1)
    bit = 1 / bit_rate
    tl.wait(15 * bit)
    for frame in frames:
        for level in frame:
            tl.hold("rx", level, bit)
        tl.wait(8 * bit)
    return tl


_CAN_PARAMS = (
    _P("bit_rate", "Bit rate", 500e3, 10e3, 1e6, "bit/s"),
    _P("identifier", "Identifier (hex)", "0x123"),
    _P("extended", "Extended (29 bit)", False),
    _P("data", "Data (hex)", "11 22 33 44 55 66 77 88"),
    _P("others", "Other traffic", True, help="Adds an extended, a remote and an all-zero frame."),
    _interval(5e-3),
    _fault("A further frame has a wrong CRC and is destroyed by an error flag."),
    _rise(50e-9, 300e-9),
)


@_signal(
    "can",
    "CAN",
    _SERIAL,
    _P("line", "Line", "CAN_H", choices=("CAN_H", "CAN_L", "RX")),
    *_CAN_PARAMS,
)
def _build_can(
    line: str,
    bit_rate: float,
    identifier: str,
    extended: bool,
    data: str,
    others: bool,
    interval: float,
    fault: bool,
    rise_time: float,
) -> SignalSource:
    """CAN 2.0 frames with stuff bits, CRC and acknowledge.  CAN_H is high when dominant."""
    tl = _can_timeline(bit_rate, identifier, extended, data, others, fault)
    dominant, recessive = {"CAN_H": (3.5, 2.5), "CAN_L": (1.5, 2.5), "RX": (0.0, 3.3)}[line]
    return tl.wave("rx", tl.period(interval), dominant, recessive, rise_time)


@_pair("can", "CAN_H and CAN_L", _SERIAL, ("CAN_H", "CAN_L"), *_CAN_PARAMS)
def _build_can_pair(
    bit_rate: float,
    identifier: str,
    extended: bool,
    data: str,
    others: bool,
    interval: float,
    fault: bool,
    rise_time: float,
) -> SignalPair:
    """Both lines of the bus; CH1 - CH2 is the differential signal."""
    tl = _can_timeline(bit_rate, identifier, extended, data, others, fault)
    period = tl.period(interval)
    return SignalPair(
        tl.wave("rx", period, 3.5, 2.5, rise_time),
        tl.wave("rx", period, 1.5, 2.5, rise_time),
    )


@_signal(
    "onewire",
    "1-Wire",
    _SERIAL,
    _P("temperature", "Temperature", 23.5, -55.0, 125.0, "°C"),
    _P("present", "Sensor present", True),
    _interval(30e-3),
    _high(5.0),
    _low(),
    _rise(1e-6, 3e-6),
)
def _build_onewire(
    temperature: float, present: bool, interval: float, high: float, low: float, rise_time: float
) -> SignalSource:
    """Master and DS18B20: read ROM, then read the scratchpad with the temperature."""
    tl = _Timeline(dq=1)
    tl.wait(200e-6)

    def reset() -> None:
        tl.hold("dq", 0, 480e-6)
        tl.hold("dq", 1, 30e-6)
        if present:
            tl.hold("dq", 0, 120e-6)
        tl.set(dq=1)
        tl.wait(450e-6 - (120e-6 if present else 0.0))

    def transfer(data: bytes, from_slave: bool) -> None:
        for byte in data:
            for bit in _bits(byte, 8):
                low_time = 6e-6 if bit else (30e-6 if from_slave else 60e-6)
                tl.hold("dq", 0, low_time)
                tl.hold("dq", 1, 70e-6 - low_time)

    rom = bytes.fromhex("28FF641E0F160C")
    raw = round(temperature * 16).to_bytes(2, "little", signed=True)
    memory = raw + bytes.fromhex("4B467FFF0C10")
    for command, reply in ((b"\x33", rom), (b"\xcc\xbe", memory)):
        reset()
        if not present:
            continue  # nobody answered: the master gives up and tries again
        transfer(command, from_slave=False)
        transfer(reply + bytes([crc8_maxim(reply)]), from_slave=True)
        tl.wait(300e-6)
    return tl.wave("dq", tl.period(interval), low, high, rise_time, min(rise_time, 100e-9))


@_signal(
    "sent",
    "SENT (SAE J2716)",
    _SERIAL,
    _P("tick", "Tick time", 3.0, 0.5, 90.0, "µs"),
    _P("pause", "Pause pulse", True, help="Fills every message up to 300 ticks."),
    _fault("One message has a wrong CRC."),
    _high(5.0),
    _low(0.2),
)
def _build_sent(tick: float, pause: bool, fault: bool, high: float, low: float) -> SignalSource:
    """Pressure sensor: sync, status, two 12-bit values that swing slowly, CRC and pause pulse."""
    messages = 32
    unit = exact(tick) / 1_000_000
    falls: list[int] = [0]
    for i in range(messages):
        first = round(2048 + 1500 * math.sin(math.tau * i / messages))
        second = 4095 - first
        data = [*_bits_to_nibbles(first), *reversed(_bits_to_nibbles(second))]
        wrong = 1 if fault and i == messages // 2 else 0
        ticks = [56, 12, *(12 + n for n in data), 12 + (crc4_sent(data) ^ wrong)]
        if pause:
            ticks.append(300 - sum(ticks))
        for length in ticks:
            falls.append(falls[-1] + length)
    period = falls.pop() * unit
    times = (np.asarray(falls, dtype=np.float64)[:, None] + (0.0, 5.0)).ravel() * float(unit)
    return EdgeWave(period, times, np.tile((low, high), len(falls)), min(1e-6, float(unit)))


def _bits_to_nibbles(value: int) -> list[int]:
    return [value >> 8 & 15, value >> 4 & 15, value & 15]


def _biphase(tl: _Timeline, line: str, bits: Iterable[int], half: float) -> None:
    """Manchester bits: 1 is low then high, 0 is high then low."""
    for bit in bits:
        tl.hold(line, 1 - bit, half)
        tl.hold(line, bit, half)


@_signal(
    "manchester",
    "Manchester",
    _SERIAL,
    _P("bit_rate", "Bit rate", 100e3, 100.0, 5e6, "bit/s"),
    _P("data", "Data (hex)", "D5 DE AD BE EF"),
    _P("preamble", "Preamble bytes 0x55", 2, 0, 8),
    _P("convention", "Convention", "IEEE 802.3", choices=("IEEE 802.3", "G. E. Thomas")),
    _interval(2e-3),
    _high(),
    _low(),
    _rise(),
)
def _build_manchester(
    bit_rate: float,
    data: str,
    preamble: int,
    convention: str,
    interval: float,
    high: float,
    low: float,
    rise_time: float,
) -> SignalSource:
    """Self-clocking data, most significant bit first, with an idle low line between messages."""
    payload = b"\x55" * preamble + _hex(data, 256)
    if not payload:
        raise ValueError("There is nothing to send.")
    flip = int(convention == "G. E. Thomas")
    tl = _Timeline(d=0)
    half = 0.5 / bit_rate
    tl.wait(6 * half)
    _biphase(tl, "d", (bit ^ flip for byte in payload for bit in _bits(byte, 8, True)), half)
    tl.hold("d", 0, 6 * half)
    return tl.wave("d", tl.period(interval), low, high, min(rise_time, 0.3 * half))


_IR_PARAMS = (
    _P("address", "Address (hex)", "0x04"),
    _P("command", "Command (hex)", "0x08"),
    _P("carrier", "With carrier", False, help="LED current instead of the receiver output"),
    _high(),
    _low(),
)


def _infrared(
    marks: list[tuple[float, float]], carrier: float, period: Fraction, low: float, high: float
) -> SignalSource:
    """Signal from (start, duration) of all marks: receiver output (low = mark) or carrier bursts."""
    if not carrier:
        times = [t for start, length in marks for t in (start, start + length)]
        return EdgeWave(period, times, np.tile((low, high), len(marks)), 1e-6)
    pulses = np.concatenate([start + np.arange(round(d * carrier)) / carrier for start, d in marks])
    times = (pulses[:, None] + (0.0, 1 / carrier / 3)).ravel()
    return EdgeWave(period, times, np.tile((high, low), len(pulses)), 0.5e-6)


@_signal("nec", "Infrared remote (NEC)", _SERIAL, *_IR_PARAMS)
def _build_nec(address: str, command: str, carrier: bool, high: float, low: float) -> SignalSource:
    """One key press and one repeat code; bytes are followed by their complement."""
    a, c = _number(address, 0xFFFF), _number(command, 0xFF)
    word = a if a > 0xFF else a | (a ^ 0xFF) << 8
    word |= c << 16 | (c ^ 0xFF) << 24
    unit = 562.5e-6
    marks = [(5e-3, 16 * unit)]
    now = 5e-3 + 24 * unit
    for bit in _bits(word, 32):
        marks.append((now, unit))
        now += (4 if bit else 2) * unit
    marks.append((now, unit))
    repeat = 5e-3 + 108e-3
    marks += [(repeat, 16 * unit), (repeat + 20 * unit, unit)]
    return _infrared(marks, 38e3 if carrier else 0.0, Fraction(216, 1000), low, high)


@_signal("rc5", "Infrared remote (RC-5)", _SERIAL, *_IR_PARAMS)
def _build_rc5(address: str, command: str, carrier: bool, high: float, low: float) -> SignalSource:
    """Two key presses with a changing toggle bit; 14 Manchester bits of 1.778 ms."""
    a, c = _number(address, 0x1F), _number(command, 0x7F)
    half = 889e-6
    marks: list[tuple[float, float]] = []
    for press in range(2):
        start = 5e-3 + press * 113.778e-3
        bits = [1, 1 - (c >> 6), press, *_bits(a, 5, True), *_bits(c, 6, True)]
        for i, bit in enumerate(bits):  # a 1 has its mark in the second half
            begin = start + (2 * i + bit) * half
            if marks and abs(marks[-1][0] + marks[-1][1] - begin) < 1e-6:
                marks[-1] = (marks[-1][0], marks[-1][1] + half)
            else:
                marks.append((begin, half))
    return _infrared(marks, 36e3 if carrier else 0.0, Fraction(227556, 1_000_000), low, high)


@_signal(
    "ws2812",
    "WS2812 LEDs",
    _SERIAL,
    _P("leds", "LEDs", 8, 1, 300),
    _P("brightness", "Brightness", 128, 1, 255),
    _interval(2e-3),
    _high(),
    _low(),
    _rise(),
)
def _build_ws2812(
    leds: int, brightness: int, interval: float, high: float, low: float, rise_time: float
) -> SignalSource:
    """Rainbow on a strip of RGB LEDs: 24 bits per LED in the order G R B, then a reset pause."""
    tl = _Timeline(din=0)
    tl.wait(100e-6)
    for i in range(leds):
        hue = 3.0 * i / leds
        colour = [round(brightness * max(0.0, 1.0 - min(abs(hue - k), 3.0 - abs(hue - k)))) for k in range(3)]
        for value in (colour[1], colour[0], colour[2]):
            for bit in _bits(value, 8, True):
                high_time = 800e-9 if bit else 400e-9
                tl.hold("din", 1, high_time)
                tl.hold("din", 0, 1250e-9 - high_time)
    tl.wait(300e-6)
    return tl.wave("din", tl.period(interval), low, high, min(rise_time, 200e-9))


@_signal(
    "dali",
    "DALI",
    _SERIAL,
    _P("address", "Address byte (hex)", "0xFE"),
    _P("command", "Data byte (hex)", "0x80"),
    _P("answer", "Lamp answers", True),
    _interval(50e-3),
    _high(1.6),
    _low(),
    _rise(10e-6, 25e-6),
)
def _build_dali(
    address: str, command: str, answer: bool, interval: float, high: float, low: float, rise_time: float
) -> SignalSource:
    """Lighting control at 1200 Bd: forward frame and backward frame, 16 V bus behind a x10 probe."""
    half = 1 / 2400
    tl = _Timeline(bus=1)
    tl.wait(10 * half)
    word = _number(address, 0xFF) << 8 | _number(command, 0xFF)
    _biphase(tl, "bus", (1, *_bits(word, 16, True)), half)
    tl.hold("bus", 1, 4 * half)
    if answer:
        tl.wait(10 * half)
        _biphase(tl, "bus", (1, *_bits(0xFF, 8, True)), half)
        tl.hold("bus", 1, 4 * half)
    return tl.wave("bus", tl.period(interval), low, high, rise_time)


@_signal(
    "dcc",
    "DCC model railway",
    _SERIAL,
    _P("address", "Locomotive address", 3, 1, 127),
    _P("speed", "Speed step", 10, 0, 126),
    _P("level", "Rail voltage at the BNC", 1.4, 0.1, 5.0, "V"),
    _rise(1e-6, 5e-6),
)
def _build_dcc(address: int, speed: int, level: float, rise_time: float) -> SignalSource:
    """Speed command (128 steps, forward) and idle packets on the rails, behind a x10 probe."""
    tl = _Timeline(rail=0)
    for packet in ((address, 0x3F, 0x80 | (speed + 1 if speed else 0)), (0xFF, 0x00)):
        check = 0
        bits = [1] * 16
        for value in packet:
            check ^= value
            bits += [0, *_bits(value, 8, True)]
        bits += [0, *_bits(check, 8, True), 1]
        for bit in bits:
            half = 58e-6 if bit else 100e-6
            tl.hold("rail", 1, half)
            tl.hold("rail", 0, half)
    return tl.wave("rail", Fraction(round(tl.now * 1e6), 1_000_000), -level, level, rise_time)


# --------------------------------------------------------------------------------------
# Serial buses: two lines
# --------------------------------------------------------------------------------------


@_pair(
    "i2c",
    "I²C (SCL, SDA)",
    _SERIAL,
    ("SCL", "SDA"),
    _P("frequency", "Clock", 100e3, 1e3, 1e6, "Hz"),
    _P("address", "Sensor address (hex)", "0x48"),
    _P("temperature", "First temperature", 23.5, -55.0, 125.0, "°C"),
    _P("stretch", "Clock stretching", 20e-6, 0.0, 1e-3, "s"),
    _P("missing", "Also call a missing device", True, help="The address 0x23 is not acknowledged."),
    _interval(10e-3),
    _high(),
    _low(),
    _rise(200e-9, 1e-6),
)
def _build_i2c(
    frequency: float,
    address: str,
    temperature: float,
    stretch: float,
    missing: bool,
    interval: float,
    high: float,
    low: float,
    rise_time: float,
) -> SignalPair:
    """An LM75 sensor is read four times; the bus has slow rising and fast falling edges."""
    device = _number(address, 0x7F)
    half, quarter = 0.5 / frequency, 0.25 / frequency
    tl = _Timeline(scl=1, sda=1)
    tl.wait(4 * half)

    def start() -> None:
        tl.set(sda=0)
        tl.wait(half)
        tl.set(scl=0)

    def clock(bit: int) -> None:
        tl.wait(quarter)
        tl.set(sda=bit)
        tl.wait(quarter)
        tl.set(scl=1)
        tl.wait(half)
        tl.set(scl=0)

    def restart() -> None:
        tl.wait(quarter)
        tl.set(sda=1)
        tl.wait(quarter)
        tl.set(scl=1)
        tl.wait(half)
        start()

    def stop() -> None:
        tl.wait(quarter)
        tl.set(sda=0)
        tl.wait(quarter)
        tl.set(scl=1)
        tl.wait(half)
        tl.set(sda=1)
        tl.wait(8 * half)

    def byte(value: int, ack: bool) -> None:
        for bit in _bits(value, 8, True):
            clock(bit)
        clock(0 if ack else 1)

    for reading in range(4):
        raw = round((temperature + reading * 0.5) * 256) & 0xFFFF
        start()
        byte(device << 1, ack=True)
        byte(0x00, ack=True)
        restart()
        byte(device << 1 | 1, ack=True)
        tl.wait(stretch)  # the sensor holds SCL low while it prepares the value
        byte(raw >> 8, ack=True)
        byte(raw & 0xFF, ack=False)
        stop()
    if missing:
        start()
        byte(0x23 << 1, ack=False)
        stop()
    period = tl.period(interval)
    rise = min(rise_time, 0.5 * quarter)
    fall = min(rise, 20e-9)
    return SignalPair(
        tl.wave("scl", period, low, high, rise, fall), tl.wave("sda", period, low, high, rise, fall)
    )


@_pair(
    "spi",
    "SPI (clock, data)",
    _SERIAL,
    ("SCK", "MOSI"),
    _P("frequency", "Clock", 500e3, 1e3, 12e6, "Hz"),
    _P("mode", "Mode (CPOL, CPHA)", 0, choices=(0, 1, 2, 3)),
    _P("data", "Data (hex)", "9F 00 EF 40 18"),
    _P("word_gap", "Pause between bytes", 2.0, 0.0, 1000.0, "clocks"),
    _P("lsb_first", "LSB first", False),
    _interval(1e-3),
    _high(),
    _low(),
    _rise(10e-9),
)
def _build_spi(
    frequency: float,
    mode: int,
    data: str,
    word_gap: float,
    lsb_first: bool,
    interval: float,
    high: float,
    low: float,
    rise_time: float,
) -> SignalPair:
    """Clock and one data line; without chip select a frame ends when the clock pauses."""
    payload = _hex(data, 256)
    if not payload:
        raise ValueError("There is nothing to send.")
    idle, late = mode >> 1, mode & 1
    half = 0.5 / frequency
    tl = _Timeline(sck=idle, mosi=0)
    tl.wait(10 * half)
    for value in payload:
        for bit in _bits(value, 8, not lsb_first):
            if late:  # data changes with the first clock edge and is sampled at the second
                tl.set(sck=1 - idle, mosi=bit)
                tl.wait(half)
                tl.set(sck=idle)
                tl.wait(half)
            else:
                tl.set(mosi=bit)
                tl.wait(half)
                tl.set(sck=1 - idle)
                tl.wait(half)
                tl.set(sck=idle)
        tl.wait(half + 2 * word_gap * half)
    tl.set(mosi=0)
    tl.wait(20 * half)
    period = tl.period(interval)
    rise = min(rise_time, 0.3 * half)
    return SignalPair(tl.wave("sck", period, low, high, rise), tl.wave("mosi", period, low, high, rise))


@_pair(
    "i2s",
    "I²S (bit clock, data)",
    _SERIAL,
    ("SCK", "SD"),
    _P("sample_rate", "Audio sample rate", 8000.0, 1000.0, 192e3, "Hz"),
    _P("bits", "Bits per channel", 16, choices=(16, 24, 32)),
    _P("frames", "Frames per tone cycle", 32, 4, 1024),
    _P("level", "Tone level", 80.0, 0.0, 100.0, "%"),
    _high(),
    _low(),
    _rise(10e-9),
)
def _build_i2s(
    sample_rate: float, bits: int, frames: int, level: float, high: float, low: float, rise_time: float
) -> SignalPair:
    """Stereo sine (right at half level).  Data follows the word clock by one bit and is valid at rising edges.

    The period starts with the word clock edge to the left channel.
    """
    bit = 1 / (exact(sample_rate) * 2 * bits)
    full = level / 100 * (2 ** (bits - 1) - 1)
    stream: list[int] = []
    for i in range(frames):
        tone = math.sin(math.tau * i / frames)
        for value in (round(full * tone), round(full * tone / 2)):
            stream += _bits(value & (1 << bits) - 1, bits, True)
    sent = np.roll(np.asarray(stream, dtype=np.float64), 1)
    count = len(sent)
    period = bit * count
    clock = (np.arange(count)[:, None] + (0.0, 0.5)).ravel() * float(bit)
    rise = min(rise_time, 0.15 * float(bit))
    return SignalPair(
        EdgeWave(period, clock, np.tile((low, high), count), rise),
        EdgeWave(period, np.arange(count) * float(bit), low + (high - low) * sent, rise),
    )


@_pair(
    "quadrature",
    "Quadrature encoder (A, B)",
    _SERIAL,
    ("A", "B"),
    _P("cycles", "Cycles per direction", 50, 1, 5000),
    _P("duration", "Time for both directions", 0.1, 1e-3, 100.0, "s"),
    _P("reverse", "Change direction", True, help="Otherwise the shaft turns forward at constant speed."),
    _high(),
    _low(),
    _rise(100e-9),
)
def _build_quadrature(
    cycles: int, duration: float, reverse: bool, high: float, low: float, rise_time: float
) -> SignalPair:
    """Shaft that turns to and fro with a sinusoidal speed; A leads B when it turns forward."""
    states = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=np.float64)
    if reverse:
        steps = np.arange(4 * cycles)
        forward = np.arccos(1 - 2 * (steps + 0.5) / (4 * cycles)) / math.tau
        times = np.concatenate([forward, 1 - forward[::-1]]) * duration
        state = states[np.concatenate([steps + 1, steps[::-1]]) % 4]
    else:
        steps = np.arange(8 * cycles)
        times = (steps + 0.5) / (8 * cycles) * duration
        state = states[(steps + 1) % 4]
    volts = low + (high - low) * state
    rise = min(rise_time, 0.3 * float(np.min(np.diff(times))))
    period = exact(duration)
    return SignalPair(EdgeWave(period, times, volts[:, 0], rise), EdgeWave(period, times, volts[:, 1], rise))


@_pair(
    "ps2",
    "PS/2 keyboard (clock, data)",
    _SERIAL,
    ("CLK", "DATA"),
    _P("frequency", "Clock", 12.5e3, 10e3, 16.7e3, "Hz"),
    _P("codes", "Scan codes (hex)", "1C F0 1C 32 F0 32"),
    _interval(50e-3),
    _fault("The last code has a wrong parity bit."),
    _high(5.0),
    _low(),
    _rise(500e-9, 2e-6),
)
def _build_ps2(
    frequency: float, codes: str, interval: float, fault: bool, high: float, low: float, rise_time: float
) -> SignalPair:
    """Keys A and B pressed and released (set 2); data is valid at the falling clock edge."""
    payload = _hex(codes, 64)
    if not payload:
        raise ValueError("There is nothing to send.")
    quarter = 0.25 / frequency
    tl = _Timeline(clk=1, data=1)
    tl.wait(20 * quarter)
    for i, code in enumerate(payload):
        data = _bits(code, 8)
        parity = 1 - sum(data) % 2 ^ (fault and i == len(payload) - 1)
        for bit in (0, *data, parity, 1):
            tl.set(data=bit)
            tl.wait(quarter)
            tl.hold("clk", 0, 2 * quarter)
            tl.hold("clk", 1, quarter)
        tl.wait(20 * quarter)
    period = tl.period(interval)
    fall = min(rise_time, 50e-9)
    return SignalPair(
        tl.wave("clk", period, low, high, rise_time, fall),
        tl.wave("data", period, low, high, rise_time, fall),
    )
