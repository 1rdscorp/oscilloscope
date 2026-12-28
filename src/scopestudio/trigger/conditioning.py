# SPDX-License-Identifier: GPL-3.0-or-later
"""Trigger path in front of the event logic: coupling filters and the Schmitt comparator.

Everything here is evaluated lazily.  A live trigger search usually finds its event in the
first few thousand samples of a buffer that may hold millions, so both the filters and the
comparator only touch the part of the record that somebody asks for.

All filters have a symmetric impulse response.  A filter with group delay would move the
trigger point away from the edge the user sees on the (unfiltered) trace.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.types import TriggerCoupling

#: Corner of the LF-reject high pass and of the HF-reject low pass, hertz.
REJECT_CORNER_HZ = 50e3
#: Corner of trigger AC coupling, hertz.
AC_CORNER_HZ = 10.0

# A Gaussian response is exp(-2 (pi sigma f)^2).  These are sigma * f_corner for a -3 dB
# point of the low pass itself and of its complement 1 - H.
_SIGMA_LOWPASS = 0.13253
_SIGMA_HIGHPASS = 0.24939

_PAGE = 1 << 16
_BLOCK = 1 << 16
_FIRST_BACK_BLOCK = 1 << 12


# --------------------------------------------------------------------------------------
# Coupling filters
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Kernel:
    """Three cascaded moving averages (close to a Gaussian) on ``step``-sample means."""

    lengths: tuple[int, int, int]  # odd, in units of ``step`` samples
    step: int
    highpass: bool

    @property
    def reach(self) -> int:
        """Half width of the impulse response in units of ``step``."""
        return sum(length - 1 for length in self.lengths) // 2


def _odd(x: float) -> int:
    return max(1, 2 * round((x - 1) / 2) + 1)


def _box_lengths(sigma: float) -> tuple[int, int, int]:
    """Odd moving-average lengths whose cascade has standard deviation ``sigma`` samples."""
    total = 12.0 * sigma * sigma + 3.0  # a box of length L has variance (L^2 - 1) / 12
    a = _odd(math.sqrt(total / 3))
    b = _odd(math.sqrt(max(1.0, (total - a * a) / 2)))
    c = _odd(math.sqrt(max(1.0, total - a * a - b * b)))
    return a, b, c


def _lowpass_kernel(n: int, dt: float, corner_hz: float) -> _Kernel | None:
    sigma = min(_SIGMA_LOWPASS / (corner_hz * dt), n / 7)  # a wider kernel would outgrow the record
    kernel = _Kernel(_box_lengths(sigma), 1, False)
    return kernel if kernel.reach and 2 * kernel.reach < n else None


def _highpass_kernel(n: int, dt: float, corner_hz: float) -> _Kernel | None:
    """``None`` if the record is too short to tell anything slower than the corner from DC."""
    sigma = _SIGMA_HIGHPASS / (corner_hz * dt)
    # The slow part is smooth, so it can be computed on a coarse grid and interpolated.
    step = max(1, int(sigma / 16))
    kernel = _Kernel(_box_lengths(sigma / step), step, True)
    return kernel if 2 * kernel.reach * step < n else None


def _moving_average(x: np.ndarray, length: int) -> np.ndarray:
    """Mean over ``length`` samples; the result is ``length - 1`` samples shorter."""
    if length == 1:
        return x
    total = np.empty(len(x) + 1)
    total[0] = 0.0
    np.cumsum(x, dtype=np.float64, out=total[1:])
    return (total[length:] - total[:-length]) / length


def _fill_gaps(x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Bridge NaN/inf linearly, because a running sum would smear them over the whole block."""
    with np.errstate(invalid="ignore", over="ignore"):
        total = float(np.sum(x, dtype=np.float64))
    if math.isfinite(total):
        return x, None
    good = np.isfinite(x)
    if not good.any():
        return np.zeros(len(x)), ~good
    index = np.arange(len(x))
    return np.interp(index, index[good], x[good]), ~good


def _as_float(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if y.dtype in (np.float32, np.float64):
        return y
    return y.astype(np.result_type(y.dtype, np.float32))


class ConditionedSignal:
    """Read access to a waveform as the trigger comparator sees it.

    Filtered samples are computed page by page on demand and kept.  Every page is the same
    whatever was read before, so a search result does not depend on where the search began.
    """

    def __init__(self, y: np.ndarray, dt: float, coupling: TriggerCoupling = TriggerCoupling.DC) -> None:
        self._y = _as_float(y)
        self.size = len(self._y)
        self.dtype = self._y.dtype
        self._kernel: _Kernel | None = None
        self._offset = 0.0
        rate = 1.0 / dt
        if self.size == 0:
            return
        if coupling is TriggerCoupling.HF_REJECT:
            self._set_kernel(_lowpass_kernel(self.size, dt, min(REJECT_CORNER_HZ, rate / 10)))
        elif coupling in (TriggerCoupling.AC, TriggerCoupling.LF_REJECT):
            corner = (
                min(AC_CORNER_HZ, rate / 2000)
                if coupling is TriggerCoupling.AC
                else min(REJECT_CORNER_HZ, rate / 10)
            )
            self._set_kernel(_highpass_kernel(self.size, dt, corner))
            if self._kernel is None:
                self._subtract_mean()

    @classmethod
    def lowpass(cls, y: np.ndarray, dt: float, corner_hz: float) -> ConditionedSignal:
        """A zero-phase low pass with a free corner frequency."""
        signal = cls(y, dt)
        signal._set_kernel(_lowpass_kernel(signal.size, dt, corner_hz))
        return signal

    def _set_kernel(self, kernel: _Kernel | None) -> None:
        self._kernel = kernel
        if kernel is None:
            return
        self._page = max(_PAGE, 8 * kernel.reach * kernel.step)
        self._out = np.empty(self.size, self.dtype)
        self._ready = np.zeros(-(-self.size // self._page), bool)

    def _subtract_mean(self) -> None:
        with np.errstate(invalid="ignore", over="ignore"):
            mean = float(np.mean(self._y, dtype=np.float64))
        if not math.isfinite(mean):
            good = self._y[np.isfinite(self._y)]
            mean = float(np.mean(good, dtype=np.float64)) if good.size else 0.0
        self._offset = mean

    def read(self, start: int, stop: int) -> np.ndarray:
        """Samples ``start .. stop - 1``; do not modify the result."""
        start, stop = max(0, start), min(self.size, stop)
        if self._kernel is None:
            y = self._y[start:stop]
            return y if self._offset == 0.0 else (y - self._offset).astype(self.dtype, copy=False)
        if stop > start:
            for page in range(start // self._page, (stop - 1) // self._page + 1):
                if not self._ready[page]:
                    self._compute(page)
        return self._out[start:stop]

    def _compute(self, page: int) -> None:
        kernel = self._kernel
        assert kernel is not None
        step, reach = kernel.step, kernel.reach + 1  # + 1: neighbours for the interpolation
        a, b = page * self._page, min(self.size, (page + 1) * self._page)
        cells = -(-self.size // step)
        first, last = a // step - reach, (b - 1) // step + 1 + reach  # cells needed
        c0, c1 = max(0, first), min(cells, last)
        raw, bad = _fill_gaps(self._y[c0 * step : c1 * step])
        coarse = raw if step == 1 else _cell_means(raw, step)
        coarse = self._extend(coarse, c0 - first, last - c1)
        for length in kernel.lengths:
            coarse = _moving_average(coarse, length)
        # ``coarse[1]`` now belongs to cell a // step.
        if step == 1:
            slow = coarse[1 : 1 + b - a]
        else:
            slow = _interpolate_cells(coarse, step, a % step, b - a)
        offset = a - c0 * step
        out = raw[offset : offset + b - a] - slow if kernel.highpass else slow
        if bad is not None:
            out = np.where(bad[offset : offset + b - a], np.nan, out)
        self._out[a:b] = out
        self._ready[page] = True

    def _extend(self, cells: np.ndarray, before: int, after: int) -> np.ndarray:
        """Continue the signal beyond the borders of the record.

        Mirroring keeps the local mean of a periodic signal.  The trend is continued instead of
        mirrored, because a kink at the border would look like an edge after a high pass.
        """
        if not (before or after):
            return cells
        out = np.pad(cells, (before, after), mode="symmetric")
        if before:
            out[:before] -= self._trend(False) * (2 * np.arange(before, 0, -1) - 1)
        if after:
            out[len(out) - after :] += self._trend(True) * (2 * np.arange(1, after + 1) - 1)
        return out

    def _trend(self, at_end: bool) -> float:
        """Mean slope at the start or the end of the record, per cell."""
        kernel = self._kernel
        assert kernel is not None
        count = min(8 * kernel.reach, self.size // kernel.step)
        length = count * kernel.step
        part = self._y[self.size - length :] if at_end else self._y[:length]
        cells = _cell_means(_fill_gaps(part)[0], kernel.step)
        x = np.arange(count) - 0.5 * (count - 1)
        return float(x @ cells / (x @ x)) if count > 1 else 0.0

    def span(self, enough: float, start: int = 0) -> float:
        """Peak-to-peak value; the search ends early once it is at least ``enough``.

        ``start`` is only a hint where to look first.
        """
        lo, hi = math.inf, -math.inf
        block = 4 * _BLOCK
        for a, b in ((start, self.size), (0, start)):
            for i in range(a, b, block):
                y = self.read(i, min(b, i + block))
                y_min, y_max = float(y.min()), float(y.max())
                if not (math.isfinite(y_min) and math.isfinite(y_max)):
                    y = y[np.isfinite(y)]
                    if not y.size:
                        continue
                    y_min, y_max = float(y.min()), float(y.max())
                lo, hi = min(lo, y_min), max(hi, y_max)
                if hi - lo >= enough:
                    return hi - lo
        return max(0.0, hi - lo)


def _cell_means(x: np.ndarray, step: int) -> np.ndarray:
    whole = len(x) // step
    means = x[: whole * step].reshape(whole, step).mean(axis=1, dtype=np.float64)
    return means if whole * step == len(x) else np.append(means, x[whole * step :].mean(dtype=np.float64))


def _interpolate_cells(cells: np.ndarray, step: int, phase: int, count: int) -> np.ndarray:
    """Linear interpolation between cell centres.

    ``cells[1]`` covers samples ``0 .. step - 1``; returns ``count`` samples from ``phase``.
    """
    used = -(-(phase + count) // step)
    x = (np.arange(step) + 0.5) / step - 0.5  # sample position relative to the cell centre
    before, after = np.maximum(-x, 0.0), np.maximum(x, 0.0)
    middle = 1.0 - before - after
    left, centre, right = cells[:used, None], cells[1 : used + 1, None], cells[2 : used + 2, None]
    return (left * before + centre * middle + right * after).ravel()[phase : phase + count]


def condition(y: np.ndarray, dt: float, coupling: TriggerCoupling) -> np.ndarray:
    """``y`` as seen by the trigger comparator, without any time offset.

    AC removes everything below 10 Hz, or just the mean if the record is too short for that.
    LF reject is a 50 kHz high pass, HF reject a 50 kHz low pass.  At low sample rates the
    corners move down: the reject corners to at most 1/10, AC to at most 1/2000 of the rate.
    """
    signal = ConditionedSignal(y, dt, coupling)
    return signal.read(0, signal.size)


# --------------------------------------------------------------------------------------
# Schmitt comparator
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Scan:
    """Comparator result for one block of samples; indices are relative to the block."""

    first: int  # first sample outside the hysteresis band
    last: int  # last sample outside the hysteresis band
    initial: bool  # state at ``first``
    crossings: np.ndarray  # level crossings, alternating in direction


def _scan(y: np.ndarray, level: np.floating, lo: np.floating, hi: np.floating) -> _Scan | None:
    if not len(y):
        return None
    above, below = y > hi, y < lo
    entries = np.flatnonzero((above[1:] > above[:-1]) | (below[1:] > below[:-1])) + 1
    if above[0] or below[0]:
        entries = np.concatenate(([0], entries))
    if not entries.size:
        return None
    state = above[entries]
    flips = entries[1:][state[1:] != state[:-1]]
    initial = bool(state[0])
    crossings = np.empty(len(flips))
    crossings[0::2] = _last_crossing(y, flips[0::2], level, not initial)
    crossings[1::2] = _last_crossing(y, flips[1::2], level, initial)
    n = len(y)
    last = max(n - 1 - int(np.argmax(mask[::-1])) for mask in (above, below) if mask.any())
    return _Scan(int(entries[0]), last, initial, crossings)


def _last_crossing(y: np.ndarray, at: np.ndarray, level: np.floating, rising: bool) -> np.ndarray:
    """Interpolated position of the last crossing of ``level`` at or before each index ``at``.

    ``y[at]`` is beyond the level and some earlier sample is on the other side.  Samples
    that sit exactly on the level form no crossing of their own: the middle of such a
    plateau is reported, which is unbiased for a quantised ramp of either direction.
    """
    if not at.size:
        return np.empty(0)
    i = at - 1
    before = y[i] < level if rising else y[i] > level
    if not before.all():
        side = y < level if rising else y > level
        ends = np.flatnonzero(side[:-1] > side[1:])
        i = ends[np.searchsorted(ends, at) - 1]
    y0, y1 = y[i].astype(np.float64), y[i + 1].astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        fraction = (float(level) - y0) / (y1 - y0)
    fraction[~np.isfinite(fraction)] = 0.5  # the neighbour is NaN or infinite
    position = i + np.clip(fraction, 0.0, 1.0)
    tied = y1 == float(level)
    if tied.any():
        beyond = y > level if rising else y < level
        starts = np.flatnonzero(beyond[1:] > beyond[:-1]) + 1
        j = starts[np.searchsorted(starts, i[tied], side="right")]
        position[tied] = 0.5 * (i[tied] + j)
    return position


class EdgeTrack:
    """Schmitt-trigger edges of one signal at one level, extended in both directions on demand.

    ``positions`` holds the edges found so far, in samples from the start of the record.
    They alternate in direction and are complete between ``known_from`` and the point up to
    which :meth:`settle` was called.
    """

    def __init__(
        self,
        signal: ConditionedSignal,
        level: float,
        hysteresis: float,
        origin: int = 0,
        before: float | None = None,
    ) -> None:
        """Scanning starts at ``origin``, where the comparator state is already the right one.

        ``before`` is the last value outside the hysteresis band that the signal had before the
        record began.  It counts if all samples up to ``origin`` lie inside the band.
        """
        half = 0.5 * max(0.0, hysteresis)
        number = signal.dtype.type
        self._signal = signal
        with np.errstate(over="ignore"):
            self._level, self._lo, self._hi = number(level), number(level - half), number(level + half)
        self._from = self._to = min(max(0, origin), signal.size)
        self._first = self._last = -1  # outermost samples outside the hysteresis band
        self._initial = self._final = False
        self._parts: list[np.ndarray] = []
        self._back_block = _FIRST_BACK_BLOCK
        while self._first < 0 and self.extend_back():
            pass
        if self._first < 0 and before is not None and not self._lo <= number(before) <= self._hi:
            self._first = self._last = 0
            self._initial = self._final = bool(number(before) > self._hi)

    @property
    def positions(self) -> np.ndarray:
        if len(self._parts) != 1:
            self._parts = [np.concatenate(self._parts) if self._parts else np.empty(0)]
        return self._parts[0]

    @property
    def initial(self) -> bool:
        """State before the first edge in ``positions``."""
        if self._first < 0 and self._signal.size:
            return bool(self._signal.read(0, 1)[0] >= self._level)
        return self._initial

    @property
    def known_from(self) -> int:
        """Sample from which on no edge is missing."""
        return max(0, self._first)

    def extend_back(self) -> bool:
        """Scan one more (growing) block of earlier samples; False if there are none."""
        if self._from == 0:
            return False
        start = max(0, self._from - self._back_block)
        scan = _scan(self._signal.read(start, self._from), self._level, self._lo, self._hi)
        self._from = start
        self._back_block = min(2 * self._back_block, 16 * _BLOCK)
        if scan is not None:
            if self._first < 0:
                self._last, self._final = scan.last + start, _final_state(scan)
            elif _final_state(scan) != self._initial:
                self._parts.insert(0, self._between(scan.last + start, self._first, self._initial))
            self._parts.insert(0, scan.crossings + start)
            self._first, self._initial = scan.first + start, scan.initial
        return True

    def _extend_forward(self) -> None:
        start = self._to
        self._to = min(self._signal.size, start + _BLOCK)
        scan = _scan(self._signal.read(start, self._to), self._level, self._lo, self._hi)
        if scan is None:
            return
        if self._first < 0:
            self._first, self._initial = scan.first + start, scan.initial
        elif scan.initial != self._final:
            self._parts.append(self._between(self._last, scan.first + start, scan.initial))
        self._parts.append(scan.crossings + start)
        self._last, self._final = scan.last + start, _final_state(scan)

    def _between(self, i0: int, i1: int, rising: bool) -> np.ndarray:
        """The edge whose two decided samples ``i0`` and ``i1`` lie in different blocks.

        If the level was crossed before the record began, ``i0`` = 0 stands for that instant.
        """
        y = self._signal.read(i0, i1 + 1)
        if not np.any(y[:-1] < self._level if rising else y[:-1] > self._level):
            return np.array([float(i0)])
        return i0 + _last_crossing(y, np.array([i1 - i0]), self._level, rising)

    def settle(self, stop: int) -> None:
        """Make the list of edges before ``stop`` final.

        A crossing only counts once the signal has left the hysteresis band, so this may
        have to look some samples past ``stop``.
        """
        while self._to < self._signal.size and self._last < stop:
            self._extend_forward()

    def cover(self, start: float) -> None:
        """Look back until no edge after ``start`` is missing."""
        while self.known_from > start and self.extend_back():
            pass

    def has_edge_before(self, index: float) -> bool:
        return bool(self.positions.size and self.positions[0] < index)

    def state_at(self, position: np.ndarray | float) -> np.ndarray:
        """Comparator output; the new state applies at the edge itself."""
        flips = np.searchsorted(self.positions, position, side="right") & 1
        return flips.astype(bool) != self.initial


def _final_state(scan: _Scan) -> bool:
    return scan.initial != bool(len(scan.crossings) & 1)


def schmitt(y: np.ndarray, level: float, hyst: float) -> tuple[bool, np.ndarray, np.ndarray]:
    """Edges of ``y`` through ``level`` with total hysteresis ``hyst`` (in units of ``y``).

    The state becomes high above ``level + hyst / 2`` and low below ``level - hyst / 2``;
    a signal that starts high causes no edge.  Returns ``(initial_state, positions,
    directions)``: positions are float64 samples, ascending, where the signal last crossed
    ``level`` itself (linear interpolation) before the state changed; directions are int8,
    +1 rising and -1 falling, and always alternate.
    """
    signal = ConditionedSignal(y, 1.0)
    track = EdgeTrack(signal, level, hyst)
    track.settle(signal.size)
    positions, initial = track.positions, track.initial
    directions = np.ones(len(positions), np.int8)
    directions[0 if initial else 1 :: 2] = -1
    return initial, positions, directions
