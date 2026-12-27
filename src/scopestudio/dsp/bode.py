# SPDX-License-Identifier: GPL-3.0-or-later
"""Frequency response (Bode) measurement with a stepped sine.

A generator, usually the sound card, drives the device under test.  The reference channel
measures the input, the other channel the output; their complex ratio is the response, so
neither level nor phase of the generator matters.  This module plans the sweep, evaluates
the records and produces the tone; it does not touch any sound hardware.

Phase convention: that of a transfer function.  A lagging output has a negative phase.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..core.types import Trace
from .spectrum import fill_gaps

_CHUNK = 1 << 18


# --------------------------------------------------------------------------------------
# Sweep plan
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SweepPoint:
    index: int
    frequency: float  # Hz
    settle_s: float  # wait after the tone has changed
    capture_s: float  # record length needed
    sample_rate: float = 0.0  # suggestion, 0 = none


def sweep_frequencies(start: float, stop: float, points: int, *, logarithmic: bool = True) -> np.ndarray:
    """``points`` frequencies from ``start`` to ``stop``, both included."""
    if not (math.isfinite(start) and math.isfinite(stop) and stop > 0 and start >= 0):
        raise ValueError("the sweep limits must be positive frequencies")
    if logarithmic and start <= 0:
        raise ValueError("a logarithmic sweep cannot start at 0 Hz")
    if start == stop or points < 2:
        return np.array([start or stop])
    if logarithmic:
        f = np.geomspace(start, stop, points)
    else:
        f = np.linspace(start, stop, points)
        f = f[f > 0]
    return f


def plan_sweep(
    start: float,
    stop: float,
    points: int = 50,
    *,
    logarithmic: bool = True,
    settle_s: float = 0.1,
    settle_cycles: float = 5.0,
    cycles: float = 10.0,
    min_capture_s: float = 0.02,
    sample_rates: Sequence[float] = (),
) -> list[SweepPoint]:
    """Frequencies with their waiting and recording times.

    The settling time is the longer of ``settle_s`` and ``settle_cycles`` periods.  Each
    record holds at least ``cycles`` periods and lasts ``min_capture_s``.  With
    ``sample_rates`` the lowest rate that gives 20 samples per period is suggested.
    """
    if cycles < 1 or settle_s < 0 or settle_cycles < 0 or min_capture_s < 0:
        raise ValueError("a point needs at least one period and no negative times")
    plan = []
    for index, f in enumerate(sweep_frequencies(start, stop, points, logarithmic=logarithmic).tolist()):
        # One more period, so that a whole number fits wherever the record starts.
        capture = max((cycles + 1) / f, min_capture_s)
        settle = max(settle_s, settle_cycles / f)
        plan.append(SweepPoint(index, f, settle, capture, suggest_sample_rate(f, sample_rates)))
    return plan


def suggest_sample_rate(frequency: float, sample_rates: Sequence[float], per_cycle: float = 20.0) -> float:
    """Lowest rate with ``per_cycle`` samples per period, else the highest; 0 without rates."""
    fitting = [r for r in sample_rates if r >= per_cycle * frequency]
    return min(fitting) if fitting else max(sample_rates, default=0.0)


def sweep_duration(plan: Iterable[SweepPoint]) -> float:
    """Shortest possible duration of the sweep in seconds."""
    return sum(p.settle_s + p.capture_s for p in plan)


# --------------------------------------------------------------------------------------
# One point
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tone:
    """Sine component of a record: ``amplitude * cos(2 pi f t + phase) + offset``."""

    phasor: complex  # peak amplitude and phase at t = 0
    offset: float
    residual_rms: float  # everything that is neither the tone nor DC
    cycles: float  # periods evaluated

    @property
    def amplitude(self) -> float:
        return abs(self.phasor)

    @property
    def snr_db(self) -> float:
        """Tone power over residual power in this record."""
        if self.residual_rms <= 0:
            return 300.0 if self.amplitude > 0 else math.nan
        return 20 * math.log10(max(self.amplitude / math.sqrt(2) / self.residual_rms, 1e-15))


def measure_tone(trace: Trace, frequency: float) -> Tone | None:
    """Amplitude and phase at ``frequency`` by windowed correlation over whole periods.

    A Hann window suppresses other components.  The correlation with cosine, sine and a
    constant is solved as a least-squares problem, so DC and the mirror frequency do not
    disturb even when only one or two periods were recorded.  None if there is less than
    one period or fewer than 8 samples.
    """
    n, dt = len(trace.y), trace.dt
    if n < 8 or dt <= 0 or not 0 < frequency < 0.5 / dt:
        return None
    periods = math.floor(n * dt * frequency + 1e-6)
    if periods < 1:
        return None
    count = min(round(periods / (frequency * dt)), n)
    y = fill_gaps(trace.y[:count])
    omega = 2 * math.pi * frequency
    matrix, vector, energy, weight_sum = np.zeros((3, 3)), np.zeros(3), 0.0, 0.0
    # Sine tables for one block; every other block is a rotation of them.
    k = np.arange(min(_CHUNK, count))
    carrier, taper = np.exp(1j * omega * dt * k), np.exp(2j * np.pi / count * k)
    for first in range(0, count, _CHUNK):
        part = y[first : first + _CHUNK]
        turned = carrier[: len(part)] * np.exp(1j * omega * (trace.t0 + first * dt))
        weight = 0.5 - 0.5 * (taper[: len(part)] * np.exp(2j * np.pi * (first + 0.5) / count)).real
        basis = np.stack([turned.real, turned.imag, np.ones(len(part))])
        weighted = basis * weight
        matrix += weighted @ basis.T
        vector += weighted @ part
        energy += float(weight @ (part * part))
        weight_sum += float(weight.sum())
    a, b, c = np.linalg.solve(matrix, vector)
    residual = max(energy - float(vector @ np.array([a, b, c])), 0.0) / weight_sum
    return Tone(complex(a, -b), float(c), math.sqrt(residual), float(periods))


def refine_frequency(trace: Trace, frequency: float) -> float:
    """Real frequency of a tone near ``frequency``.

    Sound card and oscilloscope run from different crystals (up to about 100 ppm apart).
    The phase that a tone gains between the two halves of the record gives the difference
    exactly.  Returns ``frequency`` unchanged if the tone is weak or the record too short.
    """
    half = len(trace.y) // 2
    if half < 16 or trace.dt <= 0:
        return frequency
    f = frequency
    for _ in range(3):
        first, second = (
            measure_tone(Trace(trace.name, part, trace.dt, trace.t0 + offset * trace.dt), f)
            for part, offset in ((trace.y[:half], 0), (trace.y[half : 2 * half], half))
        )
        if first is None or second is None or min(first.snr_db, second.snr_db) < 0:
            return frequency
        turn = float(np.angle(second.phasor * np.conj(first.phasor))) / (2 * math.pi)
        f += turn / (half * trace.dt)
        if not 0 < f < 0.5 / trace.dt:
            return frequency
        if abs(turn) < 1e-6:
            break
    # The method follows at most half a turn between the halves.
    limit = 0.5 / (half * trace.dt)
    return f if abs(f - frequency) <= limit else frequency


@dataclass(frozen=True)
class BodePoint:
    frequency: float  # Hz
    gain: complex  # output / input; nan if not measurable
    input_amplitude: float = math.nan  # peak, channel units
    output_amplitude: float = math.nan
    input_snr_db: float = math.nan
    output_snr_db: float = math.nan
    message: str = ""  # why the point is missing or doubtful

    @property
    def magnitude_db(self) -> float:
        magnitude = abs(self.gain)
        return 20 * math.log10(magnitude) if magnitude > 0 else math.nan

    @property
    def phase_deg(self) -> float:
        """-180 ... 180 degrees."""
        return math.degrees(math.atan2(self.gain.imag, self.gain.real)) if abs(self.gain) > 0 else math.nan


_NO_GAIN = complex(math.nan, math.nan)


def measure_point(
    reference: Trace, output: Trace, frequency: float, *, track_frequency: bool = True
) -> BodePoint:
    """Response at one frequency from simultaneous records of input and output.

    ``track_frequency`` corrects the nominal frequency from the reference record.  Traces
    may differ in sample rate and start time as long as they share the time axis.
    """
    f = refine_frequency(reference, frequency) if track_frequency else frequency
    x, y = measure_tone(reference, f), measure_tone(output, f)
    if x is None or y is None:
        return BodePoint(
            frequency, _NO_GAIN, message="The record is shorter than one period or undersampled."
        )
    if not x.amplitude > 0 or x.snr_db < 0:
        return BodePoint(
            f,
            _NO_GAIN,
            x.amplitude,
            y.amplitude,
            x.snr_db,
            y.snr_db,
            "There is no test signal on the reference channel.",
        )
    message = ""
    if any(tr.clipped_low or tr.clipped_high for tr in (reference, output)):
        message = "A channel is clipped."
    elif y.snr_db < 0:
        message = "The output signal is close to the noise."
    return BodePoint(f, y.phasor / x.phasor, x.amplitude, y.amplitude, x.snr_db, y.snr_db, message)


# --------------------------------------------------------------------------------------
# Complete response
# --------------------------------------------------------------------------------------


@dataclass
class Crossing:
    frequency: float
    falling: bool  # the magnitude falls with rising frequency there


@dataclass
class BodeResult:
    """Points of a sweep in ascending frequency; unusable points are NaN."""

    points: list[BodePoint] = field(default_factory=list)

    def add(self, point: BodePoint) -> None:
        """Insert a point; one within 0.05 % of the same frequency is replaced."""
        self.points = [p for p in self.points if not math.isclose(p.frequency, point.frequency, rel_tol=5e-4)]
        self.points.append(point)
        self.points.sort(key=lambda p: p.frequency)

    @property
    def frequency(self) -> np.ndarray:
        return np.array([p.frequency for p in self.points], dtype=np.float64)

    @property
    def gain(self) -> np.ndarray:
        return np.array([p.gain for p in self.points], dtype=np.complex128)

    @property
    def magnitude_db(self) -> np.ndarray:
        return np.array([p.magnitude_db for p in self.points], dtype=np.float64)

    @property
    def phase_deg(self) -> np.ndarray:
        """Continuous phase, starting between -180 and 180 degrees at the lowest frequency.

        Steps of more than 180 degrees between two points cannot be told apart from
        smaller ones: use enough points where the phase changes quickly.
        """
        phase = np.array([p.phase_deg for p in self.points], dtype=np.float64)
        good = np.isfinite(phase)
        phase[good] = np.unwrap(phase[good], period=360.0)
        return phase

    @property
    def group_delay(self) -> np.ndarray:
        """``-d(phase)/d(omega)`` in seconds at every point."""
        f, phase = self.frequency, np.radians(self.phase_deg)
        good = np.isfinite(phase)
        out = np.full(len(f), np.nan)
        if good.sum() >= 2:
            out[good] = -np.gradient(phase[good], 2 * np.pi * f[good])
        return out

    def normalised(self, through: BodeResult) -> BodeResult:
        """Divide by a sweep recorded with the device replaced by a wire.

        That removes differences between probes and channels.  The correction is
        interpolated over log frequency; points outside its range become NaN.
        """
        good = np.isfinite(through.magnitude_db)
        if good.sum() == 0:
            raise ValueError("the reference sweep has no usable point")
        at = np.log(through.frequency[good])
        magnitude, phase = through.magnitude_db[good], through.phase_deg[good]
        points = []
        for p in self.points:
            x = math.log(p.frequency)
            inside = at[0] - 1e-3 <= x <= at[-1] + 1e-3
            db, deg = float(np.interp(x, at, magnitude)), float(np.interp(x, at, phase))
            correction = 10 ** (db / 20) * complex(math.cos(math.radians(deg)), math.sin(math.radians(deg)))
            points.append(
                BodePoint(
                    p.frequency,
                    p.gain / correction if inside else _NO_GAIN,
                    p.input_amplitude,
                    p.output_amplitude,
                    p.input_snr_db,
                    p.output_snr_db,
                    p.message if inside else "Outside the range of the reference sweep.",
                )
            )
        return BodeResult(points)

    def crossings(self, level_db: float) -> list[Crossing]:
        """Where the magnitude passes ``level_db``, interpolated over log frequency."""
        f, level = self._usable(self.magnitude_db - level_db)
        return [Crossing(x, falling) for x, falling in _zero_crossings(np.log10(f), level)]

    def corner_frequencies(
        self, drop_db: float = 3.0103, reference_db: float | None = None
    ) -> list[Crossing]:
        """-3 dB points relative to the largest magnitude or to ``reference_db``.

        A falling crossing is an upper corner (low pass), a rising one a lower corner.
        """
        level = self.magnitude_db
        if not np.isfinite(level).any():
            return []
        reference = float(np.nanmax(level)) if reference_db is None else reference_db
        return self.crossings(reference - drop_db)

    def phase_margin(self, *, inverted: bool = False) -> tuple[float, float]:
        """(margin in degrees, crossover frequency) of a loop gain; ``nan`` without a crossover.

        The margin is the distance to -180 degrees where the gain falls through 0 dB; with
        several crossovers the smallest margin counts.  Set ``inverted`` if the measured
        phase contains the sign change of the negative feedback, as it does with injection
        into a closed loop; the margin then is the distance to 0 degrees.
        """
        loop = self._loop(inverted)
        f, level = loop._usable(loop.magnitude_db)
        if len(f) < 2:
            return math.nan, math.nan
        g, phase = loop._usable(loop.phase_deg)
        found = [
            (180 + float(np.interp(math.log10(x), np.log10(g), phase)), x)
            for x, falling in _zero_crossings(np.log10(f), level)
            if falling
        ]
        found = [((margin + 180) % 360 - 180, x) for margin, x in found]
        return min(found, key=lambda m: abs(m[0]), default=(math.nan, math.nan))

    def gain_margin(self, *, inverted: bool = False) -> tuple[float, float]:
        """(margin in dB, frequency) where the phase passes -180 degrees; see :meth:`phase_margin`."""
        loop = self._loop(inverted)
        f, phase = loop._usable(loop.phase_deg)
        if len(f) < 2:
            return math.nan, math.nan
        g, level = loop._usable(loop.magnitude_db)
        found = []
        for turn in range(math.floor(phase.min() / 360) - 1, math.ceil(phase.max() / 360) + 1):
            for x, _ in _zero_crossings(np.log10(f), phase - (360 * turn - 180)):
                found.append((-float(np.interp(math.log10(x), np.log10(g), level)), x))
        return min(found, key=lambda m: abs(m[0]), default=(math.nan, math.nan))

    def _loop(self, inverted: bool) -> BodeResult:
        if not inverted:
            return self
        return BodeResult([BodePoint(p.frequency, -p.gain) for p in self.points])

    def _usable(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        good = np.isfinite(values)
        return self.frequency[good], values[good]

    def csv_rows(self) -> list[list[str]]:
        """Header and one row per point; numbers with a decimal point."""
        rows = [["Frequency (Hz)", "Gain (dB)", "Phase (deg)", "Input (peak)", "Output (peak)", "Input SNR (dB)", "Output SNR (dB)", "Remark"]]  # fmt: skip
        for p, phase in zip(self.points, self.phase_deg, strict=True):
            numbers = (p.frequency, p.magnitude_db, phase, p.input_amplitude, p.output_amplitude, p.input_snr_db, p.output_snr_db)  # fmt: skip
            rows.append([f"{x:.7g}" if math.isfinite(x) else "" for x in numbers] + [p.message])
        return rows


def _zero_crossings(log_f: np.ndarray, y: np.ndarray) -> list[tuple[float, bool]]:
    """(frequency, falling) of the sign changes of ``y`` over a log10 frequency axis."""
    positive = y >= 0
    found = []
    for k in np.flatnonzero(positive[1:] != positive[:-1]):
        share = y[k] / (y[k] - y[k + 1])
        found.append((float(10 ** (log_f[k] + share * (log_f[k + 1] - log_f[k]))), bool(positive[k])))
    return found


# --------------------------------------------------------------------------------------
# Tone generation
# --------------------------------------------------------------------------------------


def tone_samples(
    frequency: float,
    duration: float,
    sample_rate: float = 48_000.0,
    *,
    amplitude: float = 0.5,
    ramp_s: float = 0.01,
    phase: float = 0.0,
) -> np.ndarray:
    """float32 sine for an audio output with raised-cosine ends against clicks.

    ``amplitude`` is relative to full scale (1.0); ``phase`` in radians.
    """
    _check_tone(frequency, sample_rate)
    n = max(round(duration * sample_rate), 0)
    y = min(max(amplitude, 0.0), 1.0) * np.sin(2 * np.pi * frequency / sample_rate * np.arange(n) + phase)
    ramp = min(round(ramp_s * sample_rate), n // 2)
    if ramp > 0:
        shape = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
        y[:ramp] *= shape
        y[n - ramp :] *= shape[::-1]
    return y.astype(np.float32)


def _check_tone(frequency: float, sample_rate: float) -> None:
    if not 0 < frequency < sample_rate / 2:
        raise ValueError(f"the sound output cannot produce {frequency:g} Hz at {sample_rate:g} S/s")


class ToneGenerator:
    """Endless sine for the callback of an audio stream.

    :meth:`set` may be called from another thread at any time.  A new frequency continues
    at the present phase and a new amplitude is approached over ``ramp_s``, so stepping
    through a sweep makes no clicks.
    """

    def __init__(self, sample_rate: float = 48_000.0, *, ramp_s: float = 0.01) -> None:
        self.sample_rate = float(sample_rate)
        self._step = 1.0 / max(ramp_s * sample_rate, 1.0)  # largest amplitude change per sample
        self._lock = threading.Lock()
        self._frequency = 1000.0
        self._target = 0.0
        self._amplitude = 0.0
        self._phase = 0.0  # in turns

    def set(self, frequency: float, amplitude: float = 0.5) -> None:
        """New tone; ``amplitude`` relative to full scale, 0 fades out."""
        _check_tone(frequency, self.sample_rate)
        with self._lock:
            self._frequency = float(frequency)
            self._target = min(max(float(amplitude), 0.0), 1.0)

    def stop(self) -> None:
        """Fade out."""
        with self._lock:
            self._target = 0.0

    @property
    def silent(self) -> bool:
        """True once the tone has faded out completely."""
        return self._target == 0.0 and self._amplitude == 0.0

    def next_block(self, n: int) -> np.ndarray:
        """The next ``n`` samples, float32."""
        with self._lock:
            frequency, target = self._frequency, self._target
        k = np.arange(1, n + 1)
        travel = target - self._amplitude
        envelope = self._amplitude + math.copysign(1.0, travel) * np.minimum(k * self._step, abs(travel))
        turns = self._phase + (k - 1) * (frequency / self.sample_rate)
        y = envelope * np.sin(2 * np.pi * turns)
        self._phase = (self._phase + n * frequency / self.sample_rate) % 1.0
        if n:
            self._amplitude = target if abs(travel) <= n * self._step else float(envelope[-1])
        return y.astype(np.float32)
