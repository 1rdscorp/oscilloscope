# SPDX-License-Identifier: GPL-3.0-or-later
"""Digital filters for channels and math traces.

Rules that hold for every design:

* The **corner frequencies are the -3 dB points** of the finished filter, also when it runs
  forwards and backwards, and also for Chebyshev and elliptic designs.
* ``order`` is the total roll-off order per band edge.  In zero-phase mode each of the two
  passes gets half of it (rounded up), so switching the mode does not change the steepness.
* The pass band gain is 1 at DC (low pass, band stop), at the centre (band pass) and at half
  the sample rate (high pass).  Chebyshev and elliptic designs have 0.5 dB ripple, elliptic
  ones 60 dB stop band attenuation.
* Corners outside the usable range never raise: a low pass at or above half the sample rate,
  or a high pass at 0 Hz, does nothing, and a corner of a band filter that is out of range
  drops out.

Corners far below the sample rate (under 1e-4) are filtered on an averaged-down copy, which is
both faster and free of the rounding errors that recursive filters suffer there.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import signal
from scipy.optimize import brentq

from scopestudio.core.types import FilterKind, FilterSettings
from scopestudio.dsp.interpolation import as_float, fill_nonfinite

DESIGNS = {
    "butterworth": "Butterworth",
    "bessel": "Bessel",
    "chebyshev1": "Chebyshev I",
    "elliptic": "Elliptic",
}
MAX_ORDER = 12
RIPPLE_DB = 0.5
STOPBAND_DB = 60.0

_TOP = 0.49  # highest usable corner in cycles per sample
_SLOW = 1e-4  # below this corner the signal is decimated first
_SLOW_TARGET = 0.002  # ... to about this corner
_WIDE = 1000.0  # band edges further apart than this factor are treated as two separate filters
_WIDE_STEEP = 30.0  # the same for steep band stops, whose recursion otherwise loses all precision
_STEEP = 8  # order per pass; an elliptic design has zeros near its poles and does not need it
_MAX_PAD = 1 << 22


@dataclass(frozen=True)
class _Stage:
    """One designed filter; corners in cycles per sample."""

    kind: FilterKind
    low: float
    high: float
    zeros: np.ndarray
    poles: np.ndarray
    gain: float

    @property
    def corner(self) -> float:
        """The highest corner that matters for the choice of the working rate."""
        return self.low if self.kind is FilterKind.HIGHPASS else self.high

    def response(self, f: np.ndarray) -> np.ndarray:
        return signal.freqz_zpk(self.zeros, self.poles, self.gain, 2 * np.pi * f)[1]


def _corners(settings: FilterSettings, dt: float) -> tuple[FilterKind, float, float]:
    """Effective kind and corners in cycles per sample after dropping corners out of range."""
    if not (math.isfinite(dt) and dt > 0):
        raise ValueError("dt must be positive")
    try:
        kind = FilterKind(settings.kind)
    except ValueError:
        kind = FilterKind.NONE
    low, high = (0.0 if math.isnan(v) else max(0.0, v) * dt for v in (settings.low_hz, settings.high_hz))
    if kind is FilterKind.LOWPASS:
        return (kind, 0.0, max(high, 1e-15)) if high < _TOP else (FilterKind.NONE, 0.0, 0.0)
    if kind is FilterKind.HIGHPASS:
        return (kind, min(low, _TOP), 0.0) if low > 0 else (FilterKind.NONE, 0.0, 0.0)
    if kind is FilterKind.NONE:
        return kind, 0.0, 0.0
    low, high = min(low, high), max(low, high)
    if 0 < low < _TOP and high < 1.02 * low:  # a notch given by its centre only
        centre = math.sqrt(low * high)
        low, high = centre / 1.01, centre * 1.01
    passes = kind is FilterKind.BANDPASS
    if low <= 0 and high >= _TOP:
        return (FilterKind.NONE, 0.0, 0.0) if passes else (FilterKind.HIGHPASS, _TOP, 0.0)
    if low <= 0:
        if passes:
            return FilterKind.LOWPASS, 0.0, max(high, 1e-15)
        return (FilterKind.HIGHPASS, high, 0.0) if high > 0 else (FilterKind.NONE, 0.0, 0.0)
    if high >= _TOP:
        return (
            (FilterKind.HIGHPASS, min(low, _TOP), 0.0)
            if passes
            else (FilterKind.LOWPASS, 0.0, min(low, _TOP))
        )
    return kind, low, high


@lru_cache(maxsize=64)
def _prototype(design: str, order: int, passes: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Analogue low pass with DC gain 1: zeros, poles, gain, and its corner in rad/s.

    The corner is where ``passes`` runs together attenuate by 3 dB.
    """
    ripple, stop = RIPPLE_DB / passes, STOPBAND_DB / passes
    if design == "bessel":
        z, p, k = signal.besselap(order, norm="mag")
    elif design == "chebyshev1":
        z, p, k = signal.cheb1ap(order, ripple)
    elif design == "elliptic":
        z, p, k = signal.ellipap(order, ripple, stop)
    else:
        z, p, k = signal.buttap(order)
    k /= abs(signal.freqs_zpk(z, p, k, [0.0])[1][0])

    def excess(omega: np.ndarray | float) -> np.ndarray:
        """Power left after all passes, minus one half."""
        return np.abs(signal.freqs_zpk(z, p, k, np.atleast_1d(omega))[1]) ** (2 * passes) - 0.5

    omega = np.geomspace(0.05, 50.0, 1001)
    i = int(np.argmax(excess(omega) < 0))
    corner = brentq(lambda w: float(excess(w)[0]), omega[i - 1], omega[i], xtol=1e-14)
    return z, p, float(k), corner


@lru_cache(maxsize=256)
def _design(kind: FilterKind, low: float, high: float, order: int, design: str, passes: int) -> _Stage:
    z, p, k, corner = _prototype(design, order, passes)
    # Bilinear transform with the band edges moved so that they end up where they belong.
    edge_low, edge_high = 4.0 * math.tan(math.pi * low), 4.0 * math.tan(math.pi * high)
    if kind is FilterKind.LOWPASS:
        analogue = signal.lp2lp_zpk(z, p, k, edge_high / corner)
    elif kind is FilterKind.HIGHPASS:
        analogue = signal.lp2hp_zpk(z, p, k, edge_low * corner)
    else:
        centre, width = math.sqrt(edge_low * edge_high), edge_high - edge_low
        if kind is FilterKind.BANDPASS:
            analogue = signal.lp2bp_zpk(z, p, k, centre, width / corner)
        else:
            analogue = signal.lp2bs_zpk(z, p, k, centre, width * corner)
    zeros, poles, gain = signal.bilinear_zpk(*analogue, fs=2.0)
    return _Stage(kind, low, high, zeros, poles, float(np.real(gain)))


@dataclass(frozen=True)
class _Plan:
    """Filters to run; wide band filters consist of two, in series or in parallel."""

    stages: tuple[tuple[FilterKind, float, float], ...]
    parallel: bool
    order: int
    design: str
    passes: int
    each_pass: bool = False  # the corners are the -3 dB points of a single pass, not of both together

    def build(self, kind: FilterKind, low: float, high: float) -> _Stage:
        return _design(kind, low, high, self.order, self.design, 1 if self.each_pass else self.passes)


def _plan(settings: FilterSettings, dt: float) -> _Plan:
    kind, low, high = _corners(settings, dt)
    passes = 2 if settings.zero_phase else 1
    order = max(1, min(MAX_ORDER, int(settings.order)))
    design = settings.design if settings.design in DESIGNS else "butterworth"
    return _split(kind, low, high, math.ceil(order / passes), design, passes)


def _split(
    kind: FilterKind, low: float, high: float, order: int, design: str, passes: int, each_pass: bool = False
) -> _Plan:
    """Plan for corners in cycles per sample; ``order`` is that of a single pass."""
    stages: tuple[tuple[FilterKind, float, float], ...] = ((kind, low, high),)
    stops = kind is FilterKind.BANDSTOP
    wide = _WIDE_STEEP if stops and order >= _STEEP and design != "elliptic" else _WIDE
    if kind is FilterKind.NONE:
        stages = ()
    elif kind in (FilterKind.BANDPASS, FilterKind.BANDSTOP) and high > wide * low:
        lowpass, highpass = (low, high) if stops else (high, low)
        stages = ((FilterKind.LOWPASS, 0.0, lowpass), (FilterKind.HIGHPASS, highpass, 0.0))
    return _Plan(stages, stops and len(stages) == 2, order, design, passes, each_pass)


def apply_filter(y: np.ndarray, dt: float, settings: FilterSettings) -> np.ndarray:
    """Filter ``y`` (sample interval ``dt`` seconds); returns a new array of the same length.

    The filter starts settled to the mean of the first samples, and zero-phase filtering
    continues the record by mirror images, so that a steady signal shows no start-up
    transient.  Missing samples are bridged for the calculation and are missing in the result.
    """
    y = as_float(y)
    plan = _plan(settings, dt)
    if y.size == 0 or not plan.stages:
        return y.copy()
    filled, bad = fill_nonfinite(y)
    result = _apply(filled.astype(np.float64), plan).astype(y.dtype, copy=False)
    if bad is not None:
        result[bad] = np.nan
    return result


def zero_phase_butterworth(
    y: np.ndarray, kind: FilterKind, low: float, high: float, order: int
) -> np.ndarray:
    """Butterworth filter of ``order`` that runs forwards and backwards over finite float64 data.

    Unlike in :func:`apply_filter` the corners, here in cycles per sample below 0.5, are the
    -3 dB points of each of the two passes, so that the result is 6 dB down there.
    """
    return _apply(y, _split(kind, low, high, order, "butterworth", 2, each_pass=True))


def _apply(y: np.ndarray, plan: _Plan) -> np.ndarray:
    if plan.parallel:
        return sum(_filter(y, plan, stage) for stage in plan.stages)
    for stage in plan.stages:
        y = _filter(y, plan, stage)
    return y


def _filter(y: np.ndarray, plan: _Plan, corners: tuple[FilterKind, float, float]) -> np.ndarray:
    kind, low, high = corners
    top = low if kind is FilterKind.HIGHPASS else high
    if top >= _SLOW:
        return _run(y, plan.build(kind, low, high), plan.passes)
    keeps_fast = kind in (FilterKind.HIGHPASS, FilterKind.BANDSTOP)
    keeps_dc = kind in (FilterKind.LOWPASS, FilterKind.BANDSTOP)
    factor = int(min(_SLOW_TARGET / top, 2.0**62))
    if y.size < 16 * factor:
        # The record is a small fraction of one period of the corner: all of it is "DC".
        mean = float(y.mean())
        slow = mean if keeps_dc else 0.0
        return y - (mean - slow) if keeps_fast else np.full(y.size, slow)
    reduced = _reduce(y, factor)
    slow = _run(reduced, plan.build(kind, low * factor, high * factor), plan.passes)
    if keeps_fast:
        return y - _expand(reduced - slow, factor, y.size)
    return _expand(slow, factor, y.size)


def _reduce(y: np.ndarray, factor: int) -> np.ndarray:
    """Every ``factor``-th sample of ``y`` after a two-stage CIC (triangular) average.

    Point ``k`` is centred on sample ``k * factor``.  The last point lies at or behind the
    last sample; the record is continued by its mirror image for the averages at the ends.
    """
    count = math.ceil((y.size - 1) / factor) + 1
    tail = count * factor - y.size
    padded = np.concatenate((y[factor:0:-1], y, y[-2 : -tail - 2 : -1]))
    blocks = padded.reshape(count + 1, factor)
    whole, ramp = blocks.sum(axis=1), blocks @ (np.arange(factor) / factor)
    return (ramp[:-1] + whole[1:] - ramp[1:]) / factor


def _expand(points: np.ndarray, factor: int, size: int) -> np.ndarray:
    """Straight lines through ``points`` spaced ``factor`` samples; inverse of :func:`_reduce`."""
    ramp = np.arange(factor) / factor
    lines = points[:-1, None] + np.diff(points)[:, None] * ramp
    return np.append(lines.reshape(-1), points[-1])[:size]


def _run(y: np.ndarray, stage: _Stage, passes: int) -> np.ndarray:
    sections = signal.zpk2sos(stage.zeros, stage.poles, stage.gain)
    settled = signal.sosfilt_zi(sections)
    radius = float(np.max(np.abs(stage.poles)))
    memory = -1.0 / math.log(radius) if 0 < radius < 1 else 1.0  # samples until a decay to 1/e

    def once(x: np.ndarray) -> np.ndarray:
        start = float(np.mean(x[: max(1, min(x.size, math.ceil(3 * memory)))]))
        return signal.sosfilt(sections, x, zi=settled * start)[0]

    if passes == 1:
        return once(y)
    pad = min(y.size - 1, math.ceil(10 * memory), _MAX_PAD)
    extended = np.concatenate((y[pad:0:-1], y, y[-2 : -pad - 2 : -1]))
    return once(once(extended)[::-1])[::-1][pad : pad + y.size].copy()


def response(settings: FilterSettings, dt: float, f: np.ndarray) -> np.ndarray:
    """Complex gain at the frequencies ``f`` (Hz) of what :func:`apply_filter` really does.

    Real and positive in zero-phase mode; ``nan`` above half the sample rate.
    """
    plan = _plan(settings, dt)
    normalised = np.abs(np.atleast_1d(np.asarray(f, dtype=np.float64))) * dt
    inside = normalised <= 0.5 * (1 + 1e-12)
    x = normalised[inside]
    gains = [plan.build(*corners).response(x) for corners in plan.stages]
    if plan.passes == 2:
        gains = [np.abs(g) ** 2 + 0j for g in gains]
    combine: Callable = np.sum if plan.parallel else np.prod
    result = np.full(normalised.shape, complex(math.nan, math.nan))
    result[inside] = combine(gains, axis=0) if gains else 1.0
    return result


# --------------------------------------------------------------------------------------
# Averages
# --------------------------------------------------------------------------------------


def moving_average(y: np.ndarray, width: int) -> np.ndarray:
    """Mean of the ``width`` samples around each sample; cost does not depend on ``width``.

    The window shrinks at the ends of the record.  Even widths take one more sample after
    than before the centre.  Missing samples are bridged and stay missing in the result.
    """
    y = as_float(y)
    width = min(int(width), 2 * y.size)
    if width <= 1 or y.size == 0:
        return y.copy()
    filled, bad = fill_nonfinite(y)
    total = np.empty(y.size + 1)
    total[0] = 0.0
    np.cumsum(filled, dtype=np.float64, out=total[1:])
    before, after = (width - 1) // 2, width // 2 + 1
    result = np.empty(y.size, dtype=y.dtype)
    if y.size > width:  # everywhere but near the ends the window is complete
        result[before : y.size - after + 1] = (total[width:] - total[:-width]) / width
        index = np.concatenate((np.arange(before), np.arange(y.size - after + 1, y.size)))
    else:
        index = np.arange(y.size)
    start, stop = np.maximum(index - before, 0), np.minimum(index + after, y.size)
    result[index] = (total[stop] - total[start]) / (stop - start)
    if bad is not None:
        result[bad] = np.nan
    return result


def cic_filter(y: np.ndarray, width: int, stages: int = 3) -> np.ndarray:
    """``stages`` moving averages in a row, the smoothing of a CIC decimator without decimation.

    Three stages come close to a Gaussian: no overshoot, and 13 dB per stage side lobe
    suppression.  First zero at ``sample rate / width``.
    """
    y = as_float(y)
    result = y.copy()
    for _ in range(max(0, int(stages))):
        result = moving_average(result, width)
    return result


def boxcar_decimate(y: np.ndarray, factor: int) -> np.ndarray:
    """Mean of each block of ``factor`` samples; an incomplete last block is dropped.

    Point ``k`` lies at the centre of its block: ``t0 + (k * factor + (factor - 1) / 2) * dt``.
    White noise falls by the square root of ``factor``, half a bit per octave.
    """
    y = as_float(y)
    factor = max(1, int(factor))
    if factor == 1:
        return y.copy()
    blocks = y[: y.size // factor * factor].reshape(-1, factor)
    return blocks.mean(axis=1, dtype=np.float64).astype(y.dtype)
