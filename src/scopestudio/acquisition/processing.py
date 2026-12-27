# SPDX-License-Identifier: GPL-3.0-or-later
"""From raw ADC codes to traces in channel units, and the accumulating acquisition modes.

Raw data come in two forms: ``uint8`` ADC codes straight from the device, and ``uint16``
reduced data from :class:`StreamDecimator`, whose codes are multiplied by
:data:`FIXED_POINT` so that a mean keeps eight fractional bits.  Every function here
accepts both.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from ..core.types import ChannelSettings, Coupling, FilterKind, Trace
from ..device.base import Calibration
from ..dsp.filters import apply_filter

#: Scale of the uint16 codes of reduced data.
FIXED_POINT = 256
#: Corner of software AC coupling in roll mode, the same as that of the hardware
#: modification (100 nF into 1 MOhm).
AC_CORNER_HZ = 1.6
#: One-sided length in samples of the fractional-delay filter of :func:`shift_samples`.
SHIFT_TAPS = 12

# One-sided length in samples of the interpolation in refine_crossing().
_REFINE_REACH = 16
# Below this many samples per block a loop over the samples of a block is faster than a
# reduction along the short axis.
_SHORT_BLOCK = 12


# --------------------------------------------------------------------------------------
# Reduction of blocks of samples
# --------------------------------------------------------------------------------------


def block_mean(x: np.ndarray, n: int) -> np.ndarray:
    """float32 mean of every ``n`` consecutive samples; an incomplete last block is dropped."""
    m = len(x) // n
    if n == 1:
        return x.astype(np.float32)
    x = x[: m * n]
    if x.dtype == np.uint8 and n * 255 < 2**32:
        if n < _SHORT_BLOCK:
            total = x[0::n].astype(np.uint16)
            for k in range(1, n):
                total += x[k::n]
        else:
            total = x.reshape(m, n).sum(axis=1, dtype=np.uint32)
        return (total.astype(np.float64) / n).astype(np.float32)
    return x.reshape(m, n).mean(axis=1, dtype=np.float64).astype(np.float32)


def block_minmax(x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Minimum and maximum of every ``n`` consecutive samples, in the dtype of ``x``."""
    m = len(x) // n
    x = x[: m * n]
    if n == 1:
        return x.copy(), x.copy()
    if n < _SHORT_BLOCK:
        low, high = x[0::n].copy(), x[0::n].copy()
        for k in range(1, n):
            np.minimum(low, x[k::n], out=low)
            np.maximum(high, x[k::n], out=high)
        return low, high
    blocks = x.reshape(m, n)
    return blocks.min(axis=1), blocks.max(axis=1)


class StreamDecimator:
    """Reduce the raw stream to mean, minimum and maximum of every ``factor`` samples.

    Keeping the extremes means that a glitch of one raw sample stays visible at 1000 s/div.
    The output has three uint16 columns per channel (mean, minimum, maximum), scaled by
    :data:`FIXED_POINT`.  Blocks may span any number of calls to :meth:`push`.
    """

    COLUMNS = 3

    def __init__(self, channels: int, factor: int) -> None:
        if factor < 1:
            raise ValueError("the decimation factor must be at least 1")
        self.channels, self.factor = channels, factor
        self.reset()

    def reset(self) -> None:
        """Forget a started block, e.g. because the data are interrupted."""
        self._count = 0
        self._sum = np.zeros(self.channels, np.int64)
        self._low = np.full(self.channels, 255, np.uint8)
        self._high = np.zeros(self.channels, np.uint8)

    @property
    def pending(self) -> int:
        """Raw samples of the block that is not complete yet."""
        return self._count

    def push(self, samples: np.ndarray) -> np.ndarray:
        """Reduce raw samples of shape (n, channels) to shape (blocks, 3 * channels)."""
        factor, n = self.factor, len(samples)
        head = min(factor - self._count, n) if self._count else 0
        first = np.empty((0, self.COLUMNS * self.channels), np.uint16)
        if head:
            self._add(samples[:head])
            if self._count < factor:
                return first
            first = self._flush()
        blocks = (n - head) // factor
        stop = head + blocks * factor
        out = np.empty((len(first) + blocks, self.COLUMNS * self.channels), np.uint16)
        out[: len(first)] = first
        if blocks:
            for c in range(self.channels):
                x = samples[head:stop, c].copy()
                low, high = block_minmax(x, factor)
                column = out[len(first) :, self.COLUMNS * c :]
                column[:, 0] = np.rint(block_mean(x, factor).astype(np.float64) * FIXED_POINT)
                column[:, 1] = low.astype(np.uint16) * FIXED_POINT
                column[:, 2] = high.astype(np.uint16) * FIXED_POINT
        if stop < n:
            self._add(samples[stop:])
        return out

    def _add(self, samples: np.ndarray) -> None:
        self._count += len(samples)
        self._sum += samples.sum(axis=0, dtype=np.int64)
        np.minimum(self._low, samples.min(axis=0), out=self._low)
        np.maximum(self._high, samples.max(axis=0), out=self._high)

    def _flush(self) -> np.ndarray:
        mean = np.rint(self._sum * (FIXED_POINT / self._count))
        row = np.stack((mean, self._low * float(FIXED_POINT), self._high * float(FIXED_POINT)), axis=1)
        self.reset()
        return row.reshape(1, -1).astype(np.uint16)


# --------------------------------------------------------------------------------------
# Scaling
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ChannelScale:
    """Calibration of one channel at the range and rate in use."""

    zero: float = 128.0  # ADC code of 0 V
    volts_per_count: float = 0.04

    @classmethod
    def of(cls, calibration: Calibration, channel: str, gain_code: int, sample_rate: float) -> ChannelScale:
        return cls(
            calibration.zero(channel, gain_code, sample_rate),
            calibration.volts_per_count(channel, gain_code),
        )


def to_volts(raw: np.ndarray, scale: ChannelScale) -> np.ndarray:
    """float32 volts at the BNC."""
    per_code = scale.volts_per_count / (FIXED_POINT if raw.dtype == np.uint16 else 1)
    volts = raw.astype(np.float32)
    volts *= np.float32(per_code)
    volts -= np.float32(scale.zero * scale.volts_per_count)
    return volts


def high_pass(y: np.ndarray, dt: float, corner_hz: float) -> np.ndarray:
    """First-order high pass that behaves like a coupling capacitor charged to ``y[0]``."""
    if not len(y):
        return y.copy()
    keep = math.exp(-2 * math.pi * corner_hz * dt)
    gain = 0.5 * (1 + keep)
    x = y.astype(np.float64)
    x -= x[0]
    return lfilter([gain, -gain], [1.0, -keep], x).astype(np.float32)


def apply_channel(
    volts: np.ndarray,
    dt: float,
    settings: ChannelSettings,
    *,
    hardware_ac: bool = False,
    dc: float | None = None,
    roll: bool = False,
    filtered: bool = True,
) -> np.ndarray:
    """Volts at the BNC -> float32 channel units, with everything the channel menu offers.

    The order is that of the signal path: zero correction (``user_offset_v`` is *added*),
    coupling, probe, transducer and invert, transducer offset, filter.  Software AC removes
    ``dc`` volts, or the mean of ``volts`` if it is None; in roll mode, where the mean would
    keep changing, a :data:`AC_CORNER_HZ` high pass does it.
    """
    if settings.coupling is Coupling.GND:
        return np.zeros(len(volts), np.float32)
    offset = settings.user_offset_v
    if settings.coupling is Coupling.AC and not hardware_ac and len(volts):
        if roll:
            volts, offset = high_pass(volts, dt, AC_CORNER_HZ), 0.0
        else:
            offset = -(float(np.mean(volts, dtype=np.float64)) if dc is None else dc)
    y = volts.astype(np.float32)
    y += np.float32(offset)
    y *= np.float32(settings.scale)
    y += np.float32(settings.unit_offset)
    if filtered and settings.filter.kind is not FilterKind.NONE and len(y):
        y = np.asarray(apply_filter(y, dt, settings.filter)).astype(np.float32, copy=False)
    return y


def raw_to_trace(
    raw: np.ndarray,
    name: str,
    settings: ChannelSettings,
    scale: ChannelScale,
    *,
    dt: float,
    t0: float = 0.0,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
    reduce: int = 1,
    peak: bool = False,
    hardware_ac: bool = False,
    dc: float | None = None,
    roll: bool = False,
    bits_gained: float = 0.0,
    pad: tuple[int, int] = (0, 0),
) -> Trace:
    """Convert one channel of a record.

    ``raw`` holds codes at interval ``dt`` with the first at time ``t0``; ``low`` and
    ``high`` are the extremes that go with reduced data.  ``reduce`` samples are averaged
    into one, and with ``peak`` their extremes become the envelope of the trace.  ``pad``
    is the number of extra samples (a multiple of ``reduce``) in front of and behind the
    record proper, which let filters settle and are cut off at the end.

    The time of a trace sample is the centre of the raw samples behind it.
    """
    front, back = pad
    core = slice(front, len(raw) - back)
    ground = settings.coupling is Coupling.GND
    channel = {"hardware_ac": hardware_ac, "dc": dc, "roll": roll}
    bottom, top = _extremes(raw[core], low, high, core)
    has_filter = settings.filter.kind is not FilterKind.NONE
    envelope = None
    if reduce > 1 and peak and has_filter:
        # The envelope of the filtered signal cannot be had from the envelope of the raw one.
        y = apply_channel(to_volts(raw, scale), dt, settings, **channel)
        envelope = block_minmax(y, reduce)
        y = block_mean(y, reduce)
    else:
        if reduce > 1 and peak:
            envelope = tuple(to_volts(x, scale) for x in block_minmax(raw, reduce))
        elif reduce == 1 and low is not None and high is not None and not has_filter:
            envelope = to_volts(low, scale), to_volts(high, scale)
        volts = _mean_volts(raw, scale, reduce)
        y = apply_channel(volts, dt * reduce, settings, **channel)
        if envelope is not None:
            envelope = _scale_envelope(envelope, volts, y, settings, ground)
    trim = slice(front // reduce, len(y) - back // reduce)
    if settings.scale < 0:
        bottom, top = top, bottom
    return Trace(
        name=name,
        y=y[trim],
        dt=dt * reduce,
        t0=t0 + front * dt + 0.5 * (reduce - 1) * dt + settings.deskew_s,
        unit=settings.unit,
        label=settings.label,
        y_min=None if envelope is None else envelope[0][trim],
        y_max=None if envelope is None else envelope[1][trim],
        lsb=scale.volts_per_count * abs(settings.scale),
        clipped_low=bottom and not ground,
        clipped_high=top and not ground,
        enob_gain=bits_gained,
    )


def _extremes(
    raw: np.ndarray, low: np.ndarray | None, high: np.ndarray | None, core: slice
) -> tuple[bool, bool]:
    """Did the ADC reach its lowest / highest code inside the record?"""
    if not len(raw):
        return False, False
    unit = FIXED_POINT if raw.dtype == np.uint16 else 1
    lowest = raw if low is None else low[core]
    highest = raw if high is None else high[core]
    return int(lowest.min()) == 0, int(highest.max()) == 255 * unit


def _mean_volts(raw: np.ndarray, scale: ChannelScale, reduce: int) -> np.ndarray:
    if reduce == 1:
        return to_volts(raw, scale)
    mean = block_mean(raw, reduce)  # in codes, where the sum is exact
    if raw.dtype == np.uint16:
        mean /= np.float32(FIXED_POINT)
    mean -= np.float32(scale.zero)
    mean *= np.float32(scale.volts_per_count)
    return mean


def _scale_envelope(
    envelope: tuple[np.ndarray, np.ndarray],
    volts: np.ndarray,
    y: np.ndarray,
    settings: ChannelSettings,
    ground: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Give the extremes the same offset, scale and AC coupling as the mean values ``y``."""
    if ground:
        return y.copy(), y.copy()
    factor = np.float32(settings.scale)
    low, high = (y + (x - volts) * factor for x in envelope)
    return (high, low) if settings.scale < 0 else (low, high)


# --------------------------------------------------------------------------------------
# Tracking the DC component for software AC coupling
# --------------------------------------------------------------------------------------


class DcTracker:
    """Slowly following mean of a signal, in volts.

    The mean of a short record would follow the signal itself and make the trace jump, so
    software AC coupling subtracts the mean of about the last ``seconds``.  Until that much
    has been seen it is the plain mean of everything so far.
    """

    def __init__(self, seconds: float) -> None:
        self.seconds = max(seconds, 1e-9)
        self._seen = 0.0
        self.value: float | None = None

    def adopt(self, other: DcTracker) -> None:
        """Continue with what ``other`` has learnt."""
        self.value, self._seen = other.value, other._seen

    def update(self, mean_volts: float, seconds: float) -> None:
        if seconds <= 0 or not math.isfinite(mean_volts):
            return
        self._seen += seconds
        if self.value is None:
            self.value = mean_volts
            return
        weight = max(seconds / self._seen, 1.0 - math.exp(-seconds / self.seconds))
        self.value += weight * (mean_volts - self.value)


# --------------------------------------------------------------------------------------
# Sub-sample timing
# --------------------------------------------------------------------------------------


def refine_crossing(y: np.ndarray, position: float, level: float) -> float:
    """Improve a linearly interpolated level crossing by sin(x)/x interpolation.

    Near the Nyquist limit a straight line between two samples misses the true instant by
    several percent of a sample, which equivalent-time sampling and a sharp display cannot
    afford.  ``position`` must lie between two samples on different sides of ``level``,
    otherwise it is returned as it is.
    """
    i = math.floor(position)
    if i < 0 or i + 1 >= len(y):
        return position
    left, right = float(y[i]) - level, float(y[i + 1]) - level
    if not left * right < 0:
        return position
    first, last = max(0, i + 1 - _REFINE_REACH), min(len(y), i + 1 + _REFINE_REACH)
    k = np.arange(first - i, last - i, dtype=np.float64)
    # sin(pi (x - k)) = sin(pi x) (-1)^k, so one sine per evaluation is enough.
    signed = (y[first:last].astype(np.float64) - level) * (1.0 - 2.0 * (k % 2))
    if not np.isfinite(signed).all():
        return position
    x0, x1, x = 0.0, 1.0, position - i
    for _ in range(12):
        if not 1e-9 < x < 1 - 1e-9:
            break
        distance = x - k
        window = np.cos(distance * (0.5 * math.pi / (_REFINE_REACH + 1)))
        value = math.sin(math.pi * x) / math.pi * float(np.dot(signed, window * window / distance))
        if abs(value) < 1e-7 * (abs(left) + abs(right)):
            break
        # Regula falsi with the Illinois modification.
        if value * right < 0:
            x0, left, right = x, value, 0.5 * right
        else:
            x1, right, left = x, value, 0.5 * left
        x = x1 - right * (x1 - x0) / (right - left)
    return i + min(max(x, 0.0), 1.0)


def shift_samples(y: np.ndarray, fraction: float) -> np.ndarray:
    """``y`` resampled ``fraction`` (0..1) samples later, by a windowed-sinc filter.

    ``y`` needs :data:`SHIFT_TAPS` extra samples at both ends, which the result lacks:
    ``result[i] = y(i + SHIFT_TAPS + fraction)``.  Averaging records on a common time grid
    this way keeps edges sharp that would otherwise blur by up to one sample.
    """
    if len(y) <= 2 * SHIFT_TAPS:
        return y[:0].astype(np.float32)
    if abs(fraction) < 1e-4:
        return y[SHIFT_TAPS:-SHIFT_TAPS].astype(np.float32)
    distance = np.arange(-SHIFT_TAPS, SHIFT_TAPS + 1) - fraction
    window = np.clip(1.0 - (distance / (SHIFT_TAPS + 1)) ** 2, 0.0, None)
    kernel = np.sinc(distance) * np.i0(6.0 * np.sqrt(window))
    kernel = (kernel / kernel.sum()).astype(np.float32)
    return np.correlate(y.astype(np.float32, copy=False), kernel, "valid")


# --------------------------------------------------------------------------------------
# Accumulators
# --------------------------------------------------------------------------------------


class Averager:
    """Point-by-point mean over triggered records.

    Linear until ``target`` records are in, exponential with weight 1 / ``target`` from then
    on, so that the display starts quickly and then follows changes.
    """

    def __init__(self, target: int) -> None:
        self.target = max(1, int(target))
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self._mean = np.empty(0)

    def add(self, y: np.ndarray) -> None:
        """Add a record; one of another length starts again."""
        if len(y) != len(self._mean):
            self.reset()
        if self.count == 0:
            self._mean = y.astype(np.float64)
        else:
            self._mean += (y - self._mean) / min(self.count + 1, self.target)
        self.count += 1

    @property
    def result(self) -> np.ndarray:
        """float32 copy of the mean."""
        return self._mean.astype(np.float32)

    @property
    def bits_gained(self) -> float:
        return 0.5 * math.log2(max(1, min(self.count, self.target)))


class EnvelopeAccumulator:
    """Running minimum and maximum over the last ``target`` triggered records (0 = all).

    A limited envelope is made of two half windows, so it covers between half of ``target``
    and ``target`` records and never has to start from nothing on the screen.
    """

    def __init__(self, target: int = 0) -> None:
        self.target = max(0, int(target))
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self._in_block = 0
        self._current: tuple[np.ndarray, np.ndarray] | None = None
        self._previous: tuple[np.ndarray, np.ndarray] | None = None

    def add(self, low: np.ndarray, high: np.ndarray | None = None) -> None:
        """Add a record, given by its samples or by its own envelope."""
        high = low if high is None else high
        if self._current is not None and len(low) != len(self._current[0]):
            self.reset()
        self.count += 1
        if self.target and self._in_block >= max(1, self.target // 2):
            self._previous = self._current if self.target > 1 else None
            self._current, self._in_block = None, 0
        self._in_block += 1
        if self._current is None:
            self._current = low.astype(np.float32), high.astype(np.float32)
        else:
            np.fmin(self._current[0], low, out=self._current[0])
            np.fmax(self._current[1], high, out=self._current[1])

    @property
    def result(self) -> tuple[np.ndarray, np.ndarray]:
        """New arrays ``(low, high)``."""
        if self._current is None:
            return np.empty(0, np.float32), np.empty(0, np.float32)
        low, high = self._current
        if self._previous is None:
            return low.copy(), high.copy()
        return np.fmin(low, self._previous[0]), np.fmax(high, self._previous[1])


class EtsAccumulator:
    """Equivalent-time sampling: rebuild a repetitive signal finer than the sample interval.

    The trigger falls at a random phase of the sample clock.  Record ``k`` therefore samples
    the waveform on a grid shifted by a known fraction of a sample, and its samples go into
    bins of ``1 / factor`` sample.  Every bin averages like :class:`Averager`.
    """

    def __init__(self, factor: int, target: int = 16) -> None:
        self.factor = max(1, int(factor))
        self.target = max(1, int(target))
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self._mean = np.empty(0)
        self._hits = np.empty(0, np.int64)

    def add(self, y: np.ndarray, fraction: float) -> None:
        """Add a record whose sample ``i`` was taken ``fraction`` (0..1) samples early.

        That is, at time ``i - fraction`` on the time axis of the result.
        """
        bins = (len(y) + 1) * self.factor
        if bins != len(self._mean):
            self.reset()
            self._mean, self._hits = np.zeros(bins), np.zeros(bins, np.int64)
        first = self.factor - round(min(max(fraction, 0.0), 1.0) * self.factor)
        where = slice(first, first + len(y) * self.factor, self.factor)
        self._hits[where] += 1
        self._mean[where] += (y - self._mean[where]) / np.minimum(self._hits[where], self.target)
        self.count += 1

    @property
    def coverage(self) -> float:
        """Share of the bins that hold at least one sample."""
        core = self._hits[self.factor : -self.factor]
        return float(np.count_nonzero(core)) / len(core) if len(core) else 0.0

    @property
    def bits_gained(self) -> float:
        filled = self._hits[self._hits > 0]
        return 0.5 * math.log2(min(float(np.median(filled)), self.target)) if len(filled) else 0.0

    @property
    def result(self) -> np.ndarray:
        """float32 waveform with ``factor`` points per sample; point 0 is at sample 0.

        Bins without a sample are interpolated between their neighbours.
        """
        filled = np.flatnonzero(self._hits)
        if not len(filled):
            return np.empty(0, np.float32)
        if len(filled) == len(self._mean):
            y = self._mean[self.factor :]
        else:
            y = np.interp(np.arange(self.factor, len(self._mean)), filled, self._mean[filled])
        return y.astype(np.float32)
