# SPDX-License-Identifier: GPL-3.0-or-later
"""Reciprocal frequency counter and totaliser over a gapless stream of samples.

The counter measures whole periods, so its resolution depends on the gate time and not on the
input frequency.  Edge times are interpolated between samples, and a straight line is fitted
through all edges of a gate, which averages the timing error of the single edges ("omega"
counter).  What remains is the tolerance of the crystal in the scope, typically some 10 ppm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from scopestudio.dsp.interpolation import SINC_HALF_WIDTH, fill_nonfinite
from scopestudio.dsp.measurements import HYSTERESIS, is_fast, level_runs, mask_changes, reveal_peaks

_NAN = math.nan
_MIN_GATE_S = 1e-3
_MIN_TIMEOUT_S = 2.0
_BLOCK = 1 << 16  # samples that fit into the processor cache with all intermediate results
_PAST = 256  # samples kept for the interpolation and to judge the speed of the signal
_MAX_HIDDEN = 0.01  # of the cycles; with more of them missing there is no reading
_NOISE_SPAN = 16  # codes; a signal that covers more is never taken for noise


class EdgeStream:
    """Schmitt trigger that keeps its state between chunks.

    ``level`` and the total ``hysteresis`` are in units of the samples.  Positions refer to the
    start of the chunk just fed; they are negative if a slow edge began in an earlier chunk.

    The samples of a signal above about 0.3 of the sample rate can miss the peak of a cycle so
    far that it stays within the hysteresis band.  Then interpolated values between the samples
    are looked at too.  They depend on 15 samples of the future, by which the edges come later.
    """

    def __init__(self, level: float, hysteresis: float) -> None:
        self.level = float(level)
        self.half_band = abs(float(hysteresis)) / 2
        self.reset()

    def reset(self) -> None:
        """Forget the past; the next sample need not follow the last one."""
        self._past: np.ndarray | None = None  # the latest samples
        self._waiting = 0  # how many of them have not been evaluated yet
        self._fast = False
        self._high: bool | None = None  # None until the signal has left the hysteresis band
        self._crossing = _NAN  # start of the current run above or below the level
        self.hidden = 0.0  # share of the half cycles in the last chunk that could not be found

    def feed(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Positions (float samples) of the rising and falling edges that ``y`` completes."""
        size = y.size
        self.hidden = 0.0
        if size == 0:
            return np.empty(0), np.empty(0)
        done = 0  # the last sample evaluated so far, or the very first one
        if self._past is not None:
            done = self._past.size - 1 - self._waiting
            y = np.concatenate((self._past, y))
        level, upper, lower = self.level, self.level + self.half_band, self.level - self.half_band
        if y.dtype.kind in "iu":  # integer thresholds avoid converting the whole chunk
            level, upper, lower = math.floor(level), math.floor(upper), math.ceil(lower)
        stop = y.size  # end of the samples evaluated now
        if self._fast:
            stop = max(done + 1, stop - SINC_HALF_WIDTH + 1)
        samples = y[done:stop]
        cells, above, reaches = level_runs(samples, level, upper, lower)
        # A few samples cannot tell how fast the signal is.
        latest = samples if samples.size >= _PAST else y[-_PAST:]
        crossed = cells if latest is samples else mask_changes(latest > level)[0]
        fast = is_fast(crossed, latest.size)
        if fast and not self._fast and not reaches.all():
            self._fast = True
            stop = max(done + 1, stop - SINC_HALF_WIDTH + 1)
            samples = y[done:stop]
            cells, above, reaches = level_runs(samples, level, upper, lower)
        if self._fast:
            self.hidden = reveal_peaks(y, done, stop, (cells, above, reaches), upper, lower)
            self._fast = fast
        self._waiting = y.size - stop
        self._past = y[-_PAST:].copy()

        candidates = np.flatnonzero(reaches)
        side = above[candidates]
        if side.size and self._high is None:
            self._high = bool(side[0])
        changed = side != np.append(self._high, side[:-1]) if side.size else side
        a, rise = samples[cells].astype(np.float64), samples[1:][cells].astype(np.float64)
        rise -= a
        starts = np.empty(cells.size + 1)
        starts[0] = self._crossing
        np.divide(self.level - a, rise, out=starts[1:])
        starts[1:] += cells
        starts[1:] += done + size - y.size
        edges = starts[candidates[changed]]
        self._crossing = float(starts[-1]) - size
        if side.size:
            self._high = bool(side[-1])
        # Edges alternate, so every other one is a rising one.
        first_is_rising = bool(side[changed][0]) if edges.size else True
        return edges[0 if first_is_rising else 1 :: 2], edges[1 if first_is_rising else 0 :: 2]


@dataclass(frozen=True)
class CounterReading:
    """Result of one gate.  Indices are absolute sample numbers (rounded)."""

    frequency: float  # Hz
    cycles: int  # whole periods measured
    gate_s: float  # time they took
    duty: float  # high time / period, 0 ... 1
    uncertainty: float  # estimated relative standard error of the frequency, crystal excluded
    start_index: int
    stop_index: int

    @property
    def period(self) -> float:
        return 1.0 / self.frequency if self.frequency > 0 else _NAN

    @property
    def digits(self) -> int:
        """Significant digits worth showing, 3 ... 12."""
        if not self.uncertainty > 0:
            return 3
        return max(3, min(12, math.floor(-math.log10(self.uncertainty)) + 1))


@dataclass
class _Gate:
    """Sums over the edges of one gate; positions are relative to its first edge."""

    origin: int  # absolute sample index near the first edge
    first: float  # position of the first edge relative to ``origin``
    count: int = 1  # edges including the first
    last: float = 0.0
    nominal: float = 0.0  # provisional period that is subtracted to keep the sums small
    sums: np.ndarray = field(default_factory=lambda: np.zeros(3))  # r, k * r, r * r
    active: float = 0.0  # sum of opposite minus sum of reference edge positions
    opposite: int = 0
    hidden: float = 0.0  # cycles that are missing in ``count``

    def add(self, x: np.ndarray, opposite: np.ndarray, hidden: float = 0.0) -> None:
        """``hidden`` is the share of the half cycles that could not be found; each costs a cycle."""
        self.hidden += 2 * hidden * x.size
        self.active += float(np.sum(opposite))
        self.opposite += opposite.size
        if x.size == 0:
            return
        k = np.arange(self.count, self.count + x.size, dtype=np.float64)
        if self.nominal == 0.0:
            self.nominal = float(x[-1]) / float(k[-1])
        r = x - k * self.nominal
        # einsum instead of BLAS: waking BLAS threads for such short sums costs more than it saves.
        self.sums += (float(r.sum()), float(np.einsum("i,i->", k, r)), float(np.einsum("i,i->", r, r)))
        self.active -= float(np.sum(x[:-1])) + self.last
        self.last = float(x[-1])
        self.count += x.size

    def reading(self, rate: float, active_high: bool, edge_error: float) -> CounterReading:
        """``edge_error`` is the expected error of a single edge as a fraction of the period."""
        n, cycles = self.count, self.count - 1
        mean = self.last / cycles
        spread = n * (n * n - 1) / 12
        sum_r, sum_kr, sum_rr = self.sums
        slope = (sum_kr - cycles / 2 * sum_r) / spread
        variance = max(0.0, sum_rr - sum_r**2 / n - slope**2 * spread) / max(1, n - 2)
        if math.sqrt(variance) < 0.1 * mean:
            period, error = self.nominal + slope, math.sqrt(variance / spread)
        else:  # irregular events: only the average rate means something
            period, error = mean, math.sqrt(2.0 * variance) / cycles
        # The scatter of a few edges says nothing, and never shows what is the same for all.
        error = math.hypot(error, 0.01 / cycles)
        if n < 8:
            error = max(error, edge_error * mean / cycles)
        error += self.hidden / cycles * mean
        share = self.active / self.last if self.opposite == cycles else _NAN
        start = self.origin + self.first
        return CounterReading(
            frequency=rate / period,
            cycles=cycles,
            gate_s=self.last / rate,
            duty=share if active_high else 1.0 - share,
            uncertainty=error / period,
            start_index=round(start),
            stop_index=round(start + self.last),
        )


class FrequencyCounter:
    """Counts events and measures frequency and duty cycle in consecutive gates without dead time.

    ``feed`` takes chunks of any length, as raw ADC codes or as floats.  A gate opens at an
    edge and closes at the first like edge at least ``gate_s`` later, so slow signals extend
    it; if no edge comes for ``timeout_s`` (default: twice the gate, at least 2 s) there is no
    signal.  The lowest measurable frequency is therefore ``1 / timeout_s``.

    Without ``level`` the threshold follows the middle of the signal and the hysteresis is
    30 % of its amplitude.  ADC codes that vary by less than 5, or by less than 16 in the manner
    of noise, are no signal in that case, and while the level settles on a new signal an event
    may be missed or counted twice: give a fixed ``level`` where the total has to be exact.

    Very close to half the sample rate (from about 0.485, or 0.47 for a few ADC codes) cycles
    can no longer be told apart.  :attr:`too_fast` is then set, there is no reading, and the
    total comes out too small.
    ``slope`` (``rising``, ``falling`` or ``either``) selects the events for :attr:`total`;
    frequency is measured on rising edges unless ``falling`` is chosen.
    """

    def __init__(
        self,
        sample_rate: float,
        gate_s: float = 1.0,
        *,
        level: float | None = None,
        hysteresis: float | None = None,
        slope: str = "rising",
        timeout_s: float | None = None,
    ) -> None:
        if not (math.isfinite(sample_rate) and sample_rate > 0):
            raise ValueError("sample_rate must be positive")
        if slope not in ("rising", "falling", "either"):
            raise ValueError("slope must be rising, falling or either")
        self.sample_rate = float(sample_rate)
        self.slope = str(slope)
        self.gate_s = max(_MIN_GATE_S, float(gate_s))
        self.timeout_s = max(_MIN_TIMEOUT_S, 2 * self.gate_s) if timeout_s is None else float(timeout_s)
        self._fixed = None if level is None else (float(level), float(hysteresis or 0.0))
        self._hysteresis = hysteresis
        self.rising_total = 0
        self.falling_total = 0
        self.gaps = 0  # interruptions of the stream seen so far
        #: True if the last gate has no reading because too many cycles could not be resolved.
        self.too_fast = False
        self.reset()

    def reset(self) -> None:
        """Start afresh with the next chunk.  The totals are kept, see :meth:`reset_total`."""
        self.reading: CounterReading | None = None
        self._next: int | None = None
        self._restart()

    def _restart(self) -> None:
        self._stream = None if self._fixed is None else EdgeStream(*self._fixed)
        self._gate: _Gate | None = None
        self._quiet = 0  # samples since the last reference edge
        self.too_fast = False
        self._recent = self._previous = (math.inf, -math.inf)
        # How often each ADC code occurred, modulo 64; not kept for chunks with a large signal.
        self._recent_codes = self._previous_codes = np.zeros(64, dtype=np.int64)
        self._recent_size = 0
        self._edge_error = 0.0

    def reset_total(self) -> None:
        self.rising_total = self.falling_total = 0

    @property
    def total(self) -> int:
        """Events since the last :meth:`reset_total`."""
        if self.slope == "either":
            return self.rising_total + self.falling_total
        return self.rising_total if self.slope == "rising" else self.falling_total

    @property
    def frequency(self) -> float:
        """Frequency in Hz of the last complete gate, ``nan`` without a signal."""
        return self.reading.frequency if self.reading else _NAN

    @property
    def partial(self) -> CounterReading | None:
        """What the gate still running would give now, for display during long gates."""
        if self._gate is None or self._gate.count < 2:
            return None
        return self._reading(self._gate)

    @property
    def level(self) -> float:
        """Threshold in use, ``nan`` while there is no signal."""
        return self._stream.level if self._stream else _NAN

    def feed(
        self, samples: np.ndarray, start_index: int | None = None, *, discontinuity: bool = False
    ) -> list[CounterReading]:
        """Process the next chunk and return the gates completed by it (often none).

        ``start_index`` is the absolute index of the first sample.  If it does not continue
        the previous chunk, or if ``discontinuity`` is set, the running gate is discarded.
        """
        samples = np.asarray(samples).reshape(-1)
        if samples.dtype == bool:
            samples = samples.view(np.uint8)
        expected = self._next
        start = (expected or 0) if start_index is None else int(start_index)
        if discontinuity or (expected is not None and start != expected):
            self.gaps += expected is not None
            self._gate = None
            if self._stream:
                self._stream.reset()
        self._next = start + samples.size
        if samples.size == 0:
            return []
        if samples.dtype.kind == "f":
            samples, bad = fill_nonfinite(samples)
            if bad is not None and bad.all():
                self._gate = None
                if self._stream:
                    self._stream.reset()
                self._note_quiet(samples.size)
                return []
        if self._fixed is None:
            self._follow_level(samples)
        completed: list[CounterReading] = []
        for offset in range(0, samples.size, _BLOCK):
            completed += self._count(samples[offset : offset + _BLOCK], start + offset)
        return completed

    def _count(self, samples: np.ndarray, start: int) -> list[CounterReading]:
        if self._stream is None:
            self._note_quiet(samples.size)
            return []
        rising, falling = self._stream.feed(samples)
        self.rising_total += rising.size
        self.falling_total += falling.size
        hidden = self._stream.hidden
        reference, opposite = (falling, rising) if self.slope == "falling" else (rising, falling)
        if reference.size:
            self._quiet = samples.size - math.floor(reference[-1])
            return self._distribute(reference, opposite, start, hidden)
        if self._gate:
            self._gate.add(reference, opposite + (start - self._gate.origin - self._gate.first))
        self._note_quiet(samples.size)
        return []

    def _note_quiet(self, samples: int) -> None:
        self._quiet += samples
        if self._quiet > self.timeout_s * self.sample_rate:
            self._gate = None
            self.reading = None
            self.too_fast = False

    def _distribute(
        self, reference: np.ndarray, opposite: np.ndarray, start: int, hidden: float
    ) -> list[CounterReading]:
        """Hand the edges of one chunk to the running gate and to the gates that follow it."""
        completed = []
        length = self.gate_s * self.sample_rate
        while reference.size:
            if self._gate is None:
                base = math.floor(reference[0])
                self._gate = _Gate(start + base, float(reference[0]) - base)
                opposite = opposite[np.searchsorted(opposite, reference[0]) :]
                reference = reference[1:]
                continue
            gate = self._gate
            shift = start - gate.origin - gate.first
            closing = int(np.searchsorted(reference, length - shift - 1e-6))
            if closing == reference.size:
                break
            split = int(np.searchsorted(opposite, reference[closing]))
            gate.add(reference[: closing + 1] + shift, opposite[:split] + shift, hidden)
            self.reading = self._reading(gate)
            self.too_fast = self.reading is None
            if self.reading:
                completed.append(self.reading)
            # The closing edge also opens the next gate: no dead time.
            reference, opposite = reference[closing:], opposite[split:]
            self._gate = None
        shift = start - self._gate.origin - self._gate.first
        self._gate.add(reference + shift, opposite + shift, hidden)
        return completed

    def _reading(self, gate: _Gate) -> CounterReading | None:
        if gate.hidden > _MAX_HIDDEN * gate.count:
            return None
        return gate.reading(self.sample_rate, self.slope != "falling", self._edge_error)

    def _follow_level(self, samples: np.ndarray) -> None:
        """Keep the threshold in the middle of the signal seen in the last one to two timeouts."""
        low, high = float(np.min(samples)), float(np.max(samples))
        integers = samples.dtype.kind in "iu"
        if integers and high - low < _NOISE_SPAN:
            codes = np.bincount((samples & 63).astype(np.uint8), minlength=64)
            self._recent_codes = self._recent_codes + codes
        self._recent = (min(self._recent[0], low), max(self._recent[1], high))
        low, high = (min(self._recent[0], self._previous[0]), max(self._recent[1], self._previous[1]))
        codes = self._recent_codes + self._previous_codes
        self._recent_size += samples.size
        if self._recent_size > self.timeout_s * self.sample_rate:
            self._previous, self._recent = self._recent, (math.inf, -math.inf)
            self._previous_codes, self._recent_codes = self._recent_codes, np.zeros_like(codes)
            self._recent_size = 0
        span = high - low
        if not span > 0 or (integers and (span < 5 or (span < _NOISE_SPAN and _is_noise(codes, low, high)))):
            self._stream = None
            self._gate = None
            return
        # A sine passes one ADC code at the middle in 1 / (pi * span) of its period.
        self._edge_error = 0.3 / (math.pi * span) if integers else 0.0
        level = low + span / 2
        half_band = HYSTERESIS * span / 2 if self._hysteresis is None else self._hysteresis / 2
        if integers:
            # Half-way between two codes: there the code changes when the input crosses.
            level = math.floor(level) + 0.5
            half_band = max(half_band, 1.0)
        stream = self._stream
        if (
            stream is None
            or abs(stream.level - level) > 0.1 * span
            or not 0.5 * half_band <= stream.half_band <= 2.0 * half_band
        ):
            self._stream = EdgeStream(level, 2 * half_band)
            self._gate = None


def _is_noise(codes: np.ndarray, low: float, high: float) -> bool:
    """Whether samples between ``low`` and ``high`` are nothing but noise around one value.

    ``codes`` counts the samples of each ADC code modulo 64.  Noise reaches its extremes so
    rarely that they are far apart in units of the standard deviation: 5 for 100 samples, 7.7
    for 10000, 10.7 for 10 million.  A triangle has 3.5, a sine 2.8 and a square wave 2.  Rare
    pulses have as much as noise, but their quiet level is not half way between the extremes.
    """
    value = np.arange(int(low), int(high) + 1)
    count = codes[value & 63]
    total = int(count.sum())
    mean = float(count @ value) / total
    deviation = math.sqrt(float(count @ (value - mean) ** 2) / total)
    if high - low <= min(6.0, 1.8 * math.sqrt(math.log(total))) * deviation:
        return False
    usual = float(value[int(np.argmax(count))])
    return abs(usual - (low + high) / 2) <= max(HYSTERESIS * (high - low) / 2, 1.5)
