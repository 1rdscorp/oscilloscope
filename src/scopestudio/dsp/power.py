# SPDX-License-Identifier: GPL-3.0-or-later
"""Power analysis from a voltage and a current trace.

Averages are taken over a whole number of periods, found on the voltage, so that they do
not depend on where the record starts.  Definitions follow IEEE Std 1459 for single-phase
systems: active power ``P = mean(v i)``, apparent power ``S = Vrms Irms``, power factor
``P / S``.  Two different quantities are both called reactive power; this module keeps
them apart: ``reactive`` is that of the fundamental, signed (positive = current lags =
inductive), ``nonactive`` is ``sqrt(S**2 - P**2)`` and includes distortion.

The harmonic limits are those of IEC 61000-3-2 (up to 16 A per phase, 220-240 V mains).
A verdict here is an indication before a real compliance test, which also prescribes the
source, the observation time and the accuracy of the current sensor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.fft
import scipy.ndimage
import scipy.signal

from ..core.types import SpectrumSettings, Trace
from .jitter import find_edges, two_levels
from .math_channels import align_traces
from .spectrum import compute_spectrum, fill_gaps, find_peaks

MAX_HARMONIC = 40


# --------------------------------------------------------------------------------------
# Whole periods
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cycles:
    """A whole number of periods, as positions in samples."""

    start: float
    stop: float
    count: int

    @property
    def period(self) -> float:
        return (self.stop - self.start) / self.count


def find_cycles(y: np.ndarray, dt: float, frequency: float | None = None) -> Cycles | None:
    """Longest run of whole periods in ``y``, from rising mean crossings.

    Works on the signal as it is if its crossings are regular, else (several crossings
    per period) on its low-passed form.  ``frequency`` in Hz tells which component is the
    fundamental.  None if there is no complete period.
    """
    y = fill_gaps(y)
    if len(y) < 8 or not np.ptp(y) > 0:
        return None
    if frequency is None:
        cycles = _regular_cycles(y)
        if cycles:
            return cycles
        peaks = find_peaks(compute_spectrum(Trace("v", y, dt), SpectrumSettings(window="hann")), 1, -300.0)
        if not peaks:
            return None
        frequency = peaks[0].frequency
    corner = 2 * frequency * dt
    if not 0 < corner < 0.5:
        return _regular_cycles(y)
    sos = scipy.signal.butter(2, corner, fs=1.0, output="sos")
    padding = min(len(y) - 1, max(15, round(2 / corner)))
    return _regular_cycles(scipy.signal.sosfiltfilt(sos, y - y.mean(), padtype="even", padlen=padding))


def _regular_cycles(y: np.ndarray) -> Cycles | None:
    position, rising = find_edges(y, float(y.mean()), 0.2 * float(np.ptp(y)))
    up = position[rising]
    if len(up) < 2:
        return None
    period = np.diff(up)
    if len(period) > 1 and period.std() > 0.05 * period.mean():
        return None
    return Cycles(float(up[0]), float(up[-1]), len(period))


def _mean(x: np.ndarray, cycles: Cycles | None) -> float:
    """Mean over the whole periods; the samples at the ends count by their share."""
    if cycles is None:
        return float(np.mean(x))
    # Sample k stands for the interval k - 1/2 ... k + 1/2.
    first, last = math.floor(cycles.start + 0.5), min(math.floor(cycles.stop + 0.5), len(x) - 1)
    total = float(np.sum(x[first : last + 1]))
    total -= x[first] * (cycles.start - first + 0.5) + x[last] * (last + 0.5 - cycles.stop)
    return float(total / (cycles.stop - cycles.start))


def _harmonic_phasors(y: np.ndarray, cycles: Cycles, orders: int) -> np.ndarray:
    """RMS phasors of orders 0 ... ``orders``; angles refer to the start of the cycles.

    The periods are resampled to a length that makes every harmonic fall on an FFT bin,
    so no window is needed and nothing leaks.
    """
    n = scipy.fft.next_fast_len(
        max(round(cycles.stop - cycles.start), 2 * cycles.count * (orders + 1)), real=True
    )
    at = cycles.start + np.arange(n) * ((cycles.stop - cycles.start) / n)
    if cycles.period > 50 * MAX_HARMONIC or len(y) > 2_000_000:
        x = np.interp(at, np.arange(len(y)), y)
    else:
        x = scipy.ndimage.map_coordinates(y, at[None], order=3, mode="nearest")
    phasors = scipy.fft.rfft(x)[:: cycles.count][: orders + 1] * (math.sqrt(2) / n)
    phasors[0] /= math.sqrt(2)
    return phasors


# --------------------------------------------------------------------------------------
# IEC 61000-3-2
# --------------------------------------------------------------------------------------

#: Class A limits in A RMS.  Orders not listed: 0.15 * 15 / n (odd), 0.23 * 8 / n (even).
_CLASS_A = {2: 1.08, 3: 2.30, 4: 0.43, 5: 1.14, 6: 0.30, 7: 0.77, 9: 0.40, 11: 0.33, 13: 0.21}
#: Class C, more than 25 W: percent of the fundamental current; order 3 is 30 * power factor.
_CLASS_C = {2: 2.0, 5: 10.0, 7: 7.0, 9: 5.0}
#: Class D: mA per watt.  Odd orders not listed: 3.85 / n.
_CLASS_D = {3: 3.4, 5: 1.9, 7: 1.0, 9: 0.5, 11: 0.35}

IEC_CLASSES = {
    "A": "Class A: general equipment, balanced three-phase",
    "B": "Class B: portable tools",
    "C": "Class C: lighting",
    "D": "Class D: PCs, monitors, TV sets, 75 W to 600 W",
}


def iec_limit(
    iec_class: str, order: int, *, power: float = 0.0, fundamental: float = 0.0, power_factor: float = 1.0
) -> float:
    """Limit of a current harmonic in A RMS, ``nan`` where the class has none.

    ``power`` in watts matters for class D and small lamps, ``fundamental`` (A RMS) and
    ``power_factor`` for class C.  Lamps up to 25 W may alternatively fulfil conditions on
    the shape of the current; here they are held to the limits per watt.
    """
    if iec_class not in IEC_CLASSES:
        raise ValueError(f"unknown IEC 61000-3-2 class {iec_class!r}")
    if not 2 <= order <= MAX_HARMONIC:
        return math.nan
    odd = order % 2 == 1
    general = _CLASS_A.get(order, 0.15 * 15 / order if odd else 0.23 * 8 / order)
    if iec_class == "A":
        return general
    if iec_class == "B":
        return 1.5 * general
    if iec_class == "C" and power > 25:
        if order == 3:
            return 0.30 * min(abs(power_factor), 1.0) * fundamental
        percent = _CLASS_C.get(order, 3.0 if odd else math.nan)
        return percent / 100 * fundamental
    if not odd:
        return math.nan
    per_watt = _CLASS_D.get(order, 3.85 / order) / 1000 * abs(power)
    return per_watt if iec_class == "C" else min(per_watt, general)


@dataclass(frozen=True)
class HarmonicRow:
    order: int
    frequency: float  # Hz
    voltage: float  # V RMS
    current: float  # A RMS
    voltage_percent: float  # of the fundamental
    current_percent: float
    voltage_phase: float  # degrees, relative to the voltage fundamental
    current_phase: float
    limit: float = math.nan  # A RMS, nan = no limit
    passed: bool = True
    negligible: bool = False  # below 5 mA or 0.6 % of the input current: not judged


# --------------------------------------------------------------------------------------
# Power
# --------------------------------------------------------------------------------------


@dataclass
class PowerResult:
    """Power figures; ``nan`` = not defined for this signal (e.g. phase at DC)."""

    active: float = math.nan  # W, negative = power flows back (or the current probe is reversed)
    apparent: float = math.nan  # VA
    reactive: float = math.nan  # var of the fundamental, positive = inductive
    nonactive: float = math.nan  # VA, sqrt(S**2 - P**2)
    power_factor: float = math.nan
    displacement_factor: float = math.nan  # cos phi of the fundamental
    phase: float = math.nan  # degrees, positive = current lags the voltage
    v_rms: float = math.nan
    i_rms: float = math.nan
    v_mean: float = math.nan
    i_mean: float = math.nan
    v_peak: float = math.nan  # largest magnitude
    i_peak: float = math.nan
    p_peak: float = math.nan
    v_crest: float = math.nan
    i_crest: float = math.nan
    v_thd: float = math.nan  # percent of the fundamental, orders 2 ... 40
    i_thd: float = math.nan
    k_factor: float = math.nan  # transformer loading by current harmonics
    impedance: float = math.nan  # ohm, magnitude at the fundamental
    frequency: float = math.nan  # Hz
    cycles: int = 0  # whole periods evaluated; 0 = the complete record
    energy: float = math.nan  # J over the complete record
    duration: float = 0.0  # s, length of the record
    iec_class: str = ""
    harmonics: list[HarmonicRow] = field(default_factory=list)  # from order 1
    notes: list[str] = field(default_factory=list)  # for the user

    @property
    def energy_wh(self) -> float:
        return self.energy / 3600

    @property
    def harmonics_passed(self) -> bool | None:
        """Verdict on the limits, None without a limited harmonic."""
        judged = [row for row in self.harmonics if not math.isnan(row.limit)]
        return all(row.passed for row in judged) if judged else None


def _ratio(a: float, b: float) -> float:
    return float(a / b) if b > 0 else math.nan


def analyze_power(
    voltage: Trace,
    current: Trace,
    *,
    frequency: float | None = None,
    iec_class: str = "A",
    rated_power: float = 0.0,
    max_harmonic: int = MAX_HARMONIC,
) -> PowerResult:
    """Power, power factor, energy and harmonics of one record.

    ``voltage`` in V, ``current`` in A.  Without ``frequency`` (Hz) the most regular
    period of the voltage counts, which for a PWM inverter is its carrier: give the output
    frequency there.  ``rated_power`` (W) replaces the measured power in limits that depend
    on it.  ``iec_class`` "" switches limits off.
    """
    grid = align_traces({"v": voltage, "i": current})
    v, i, dt = fill_gaps(grid.y["v"]), fill_gaps(grid.y["i"]), grid.dt
    r = PowerResult(duration=grid.n * dt, iec_class=iec_class)
    if voltage.unit != "V":
        r.notes.append(f"The voltage trace is in {voltage.unit or 'no unit'}, not in V.")
    if current.unit != "A":
        r.notes.append(f"The current trace is in {current.unit or 'no unit'}, not in A: set the probe scale.")
    if any(tr.clipped_low or tr.clipped_high for tr in (voltage, current)):
        r.notes.append("A signal is clipped, all values are wrong. Choose a larger range.")

    p = v * i
    # A DC supply has its periods in the current, if anywhere.
    reference = v if np.ptp(v) > 0.05 * np.abs(v).max() else i
    cycles = find_cycles(reference, dt, frequency)
    r.active = _mean(p, cycles)
    r.v_rms, r.i_rms = math.sqrt(max(_mean(v * v, cycles), 0)), math.sqrt(max(_mean(i * i, cycles), 0))
    r.v_mean, r.i_mean = _mean(v, cycles), _mean(i, cycles)
    r.v_peak, r.i_peak = float(np.abs(v).max()), float(np.abs(i).max())
    r.p_peak = float(p[np.argmax(np.abs(p))])
    r.v_crest, r.i_crest = _ratio(r.v_peak, r.v_rms), _ratio(r.i_peak, r.i_rms)
    r.apparent = r.v_rms * r.i_rms
    r.power_factor = _ratio(r.active, r.apparent)
    r.nonactive = r.apparent * math.sqrt(max(1 - r.power_factor**2, 0.0)) if r.apparent > 0 else 0.0
    r.energy = float(np.trapezoid(p, dx=dt))
    if cycles is None:
        r.notes.append("No complete period found: the values are averages of the whole record.")
        return r

    r.cycles = cycles.count
    r.frequency = 1 / (cycles.period * dt)
    orders = max(1, min(max_harmonic, MAX_HARMONIC, math.ceil(cycles.period / 2) - 1))
    vh, ih = (_harmonic_phasors(x, cycles, orders) for x in (v, i))
    v1, i1 = float(abs(vh[1])), float(abs(ih[1]))
    if v1 > 1e-6 * r.v_peak and i1 > 1e-6 * r.i_peak:
        s1 = vh[1] * np.conj(ih[1])
        r.reactive = float(s1.imag)
        r.phase = math.degrees(math.atan2(s1.imag, s1.real))
        r.displacement_factor = float(s1.real / abs(s1))
        r.impedance = v1 / i1
    if orders > 1:
        magnitude = np.abs(ih[1:])
        r.v_thd = 100 * _ratio(float(np.linalg.norm(vh[2:])), v1)
        r.i_thd = 100 * _ratio(float(np.linalg.norm(ih[2:])), i1)
        weight = np.arange(1, orders + 1) ** 2
        r.k_factor = _ratio(float(np.sum(weight * magnitude**2)), float(np.sum(magnitude**2)))
    power = abs(rated_power or r.active)
    r.harmonics = _harmonic_rows(vh, ih, r, power)
    if iec_class:
        _add_limit_notes(r, power)
    return r


def _harmonic_rows(vh: np.ndarray, ih: np.ndarray, r: PowerResult, power: float) -> list[HarmonicRow]:
    v1, i1 = float(abs(vh[1])), float(abs(ih[1]))
    # Angles count from the rising zero crossing of the voltage fundamental.
    reference = math.degrees(np.angle(vh[1])) + 90
    threshold = max(0.005, 0.006 * r.i_rms)  # IEC 61000-3-2, clause on small harmonic currents
    rows = []
    for order in range(1, len(vh)):
        voltage, current = float(abs(vh[order])), float(abs(ih[order]))

        def phase(phasor: complex, magnitude: float, order: int = order) -> float:
            if not magnitude > 0:
                return math.nan
            return (math.degrees(np.angle(phasor)) + 90 - order * reference + 180) % 360 - 180

        limit = math.nan
        if order > 1 and r.iec_class:
            limit = iec_limit(r.iec_class, order, power=power, fundamental=i1, power_factor=r.power_factor)
        negligible = order > 1 and current < threshold
        rows.append(
            HarmonicRow(
                order=order,
                frequency=order * r.frequency,
                voltage=voltage,
                current=current,
                voltage_percent=100 * _ratio(voltage, v1),
                current_percent=100 * _ratio(current, i1),
                voltage_phase=phase(vh[order], voltage),
                current_phase=phase(ih[order], current),
                limit=limit,
                passed=math.isnan(limit) or negligible or current <= limit,
                negligible=negligible,
            )
        )
    return rows


def _add_limit_notes(r: PowerResult, power: float) -> None:
    if not 45 <= r.frequency <= 65:
        r.notes.append("The harmonic limits apply to 50 Hz and 60 Hz mains only.")
    elif not 200 <= r.v_rms <= 265:
        r.notes.append("The harmonic limits apply to 220 V to 240 V mains.")
    if r.iec_class == "C":
        if power <= 25:
            r.notes.append("Lamps up to 25 W are compared with the limits per watt; alternatives exist.")
    elif power <= 75:
        r.notes.append("Equipment up to 75 W has no harmonic limits; the comparison is for information.")
    if r.iec_class == "D" and power > 600:
        r.notes.append("Class D ends at 600 W; above it class A applies.")
    if len(r.harmonics) < MAX_HARMONIC:
        r.notes.append(f"The sample rate covers only {len(r.harmonics)} of 40 harmonics.")


def efficiency(input_power: PowerResult | float, output_power: PowerResult | float) -> tuple[float, float]:
    """(efficiency in percent, loss in watts) from two measurements."""
    p_in, p_out = (abs(p.active if isinstance(p, PowerResult) else p) for p in (input_power, output_power))
    return 100 * _ratio(p_out, p_in), p_in - p_out


# --------------------------------------------------------------------------------------
# Switching loss
# --------------------------------------------------------------------------------------


@dataclass
class SwitchingEdges:
    """All turn-on or all turn-off transitions of a record."""

    start: np.ndarray = field(default_factory=lambda: np.empty(0))  # seconds
    stop: np.ndarray = field(default_factory=lambda: np.empty(0))
    energy: np.ndarray = field(default_factory=lambda: np.empty(0))  # joules
    peak_power: np.ndarray = field(default_factory=lambda: np.empty(0))  # watts

    @property
    def mean_energy(self) -> float:
        return float(self.energy.mean()) if len(self.energy) else math.nan

    @property
    def mean_duration(self) -> float:
        return float((self.stop - self.start).mean()) if len(self.start) else math.nan


@dataclass
class SwitchingResult:
    turn_on: SwitchingEdges = field(default_factory=SwitchingEdges)
    turn_off: SwitchingEdges = field(default_factory=SwitchingEdges)
    frequency: float = math.nan  # Hz
    v_off: float = math.nan  # blocking voltage
    i_on: float = math.nan  # median current while conducting
    switching_loss: float = math.nan  # W
    conduction_loss: float = math.nan  # W
    off_loss: float = math.nan  # W, leakage and probe offset
    total_loss: float = math.nan  # W
    notes: list[str] = field(default_factory=list)


def switching_loss(
    voltage: Trace,
    current: Trace,
    *,
    v_percent: float = 10.0,
    i_percent: float = 10.0,
    r_on: float = 0.0,
) -> SwitchingResult:
    """Losses of a transistor from its voltage (drain-source) and its current.

    Turn-on lasts from the current passing ``i_percent`` of its on-state value until the
    voltage has fallen to ``v_percent`` of the blocking voltage, turn-off from the voltage
    passing ``v_percent`` until the current has fallen to ``i_percent``.  If the current
    does not cross its limit (zero-current switching), the 90 % point of the voltage takes
    its place.

    The on-state voltage is far below one step of an 8-bit converter that also has to
    show the blocking voltage; give ``r_on`` in ohms to calculate the conduction loss from
    the current instead.  Correct the delay between both probes first: it changes the
    result by as much as it covers of an edge.
    """
    grid = align_traces({"v": voltage, "i": current})
    v, i, dt = fill_gaps(grid.y["v"]), fill_gaps(grid.y["i"]), grid.dt
    r = SwitchingResult()
    low, high = two_levels(v)
    if not high > low:
        r.notes.append("The voltage does not switch.")
        return r
    swing = high - low
    position, rising = find_edges(v, 0.5 * (low + high), 0.3 * swing)
    on, off = position[~rising], position[rising]
    if len(on) == 0 and len(off) == 0:
        r.notes.append("The voltage does not switch.")
        return r
    conducting = v < 0.5 * (low + high)
    r.v_off = high
    r.i_on = float(np.median(i[conducting])) if conducting.any() else math.nan
    i_off = float(np.median(i[~conducting])) if not conducting.all() else 0.0
    v_limit, v_upper = low + v_percent / 100 * swing, low + 0.9 * swing
    i_limit = i_off + i_percent / 100 * (r.i_on - i_off)

    p = v * i
    energy = np.concatenate([[0.0], np.cumsum((p[1:] + p[:-1]) * (0.5 * dt))])
    v_up, v_down = _crossings(v, v_limit)
    v_up90, v_down90 = _crossings(v, v_upper)
    i_up, i_down = _crossings(i, i_limit)
    end = float(len(v) - 1)

    stop_on = _next(v_down, on, end)
    # Only a rise of the current since the previous turn-off belongs to this turn-on.
    previous_off = _previous(off, on, 0.0)
    start_on = _previous(i_up, stop_on, -1.0)
    start_on = np.where(start_on > previous_off, start_on, _previous(v_down90, on, 0.0))
    start_off = _previous(v_up, off, 0.0)
    next_on = _next(on, off, end)
    stop_off = _next(i_down, start_off, end + 1)
    stop_off = np.where(stop_off < next_on, stop_off, _next(v_up90, off, end))

    r.turn_on = _collect(start_on, stop_on, energy, p, grid.t0, dt)
    r.turn_off = _collect(start_off, stop_off, energy, p, grid.t0, dt)
    edges = on if len(on) > 1 else off
    if len(edges) < 2:
        r.notes.append("Less than one switching period: only the energies per edge are known.")
        return r
    r.frequency = (len(edges) - 1) / ((edges[-1] - edges[0]) * dt)
    loss = [e.mean_energy for e in (r.turn_on, r.turn_off) if len(e.energy)]
    r.switching_loss = sum(loss) * r.frequency

    whole = Cycles(float(edges[0]), float(edges[-1]), len(edges) - 1)
    r.total_loss = _mean(p, whole)
    conduction = np.where(conducting, r_on * i * i if r_on > 0 else p, 0.0)
    blocked = np.where(conducting, 0.0, p)
    # The transitions are already counted as switching loss.
    n = np.arange(len(v))
    busy = np.zeros(len(v), dtype=bool)
    for start, stop in ((start_on, stop_on), (start_off, stop_off)):
        inside = np.searchsorted(start, n, side="right") - 1
        busy |= (inside >= 0) & (n <= stop[np.maximum(inside, 0)])
    conduction[busy] = blocked[busy] = 0.0
    r.conduction_loss, r.off_loss = _mean(conduction, whole), _mean(blocked, whole)
    if r_on > 0:
        r.total_loss = r.switching_loss + r.conduction_loss + r.off_loss
    durations = np.concatenate([stop_on - start_on, stop_off - start_off])
    if np.median(durations) < 5:
        r.notes.append("The edges last fewer than 5 samples: the switching energies are rough estimates.")
    return r


def _crossings(y: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Positions of all upward and all downward crossings of ``level``."""
    above = y >= level
    k = np.flatnonzero(above[1:] != above[:-1])
    position = k + (level - y[k]) / (y[k + 1] - y[k])
    up = above[k + 1]
    return position[up], position[~up]


def _previous(events: np.ndarray, at: np.ndarray, missing: float) -> np.ndarray:
    """Last event at or before each position."""
    index = np.searchsorted(events, at, side="right") - 1
    found = events[np.maximum(index, 0)] if len(events) else np.zeros(len(at))
    return np.where(index >= 0, found, missing)


def _next(events: np.ndarray, at: np.ndarray, missing: float) -> np.ndarray:
    """First event at or after each position."""
    index = np.searchsorted(events, at, side="left")
    found = events[np.minimum(index, len(events) - 1)] if len(events) else np.zeros(len(at))
    return np.where(index < len(events), found, missing)


def _collect(
    start: np.ndarray, stop: np.ndarray, energy: np.ndarray, p: np.ndarray, t0: float, dt: float
) -> SwitchingEdges:
    """Energies of the transitions that lie completely inside the record."""
    inside = (start > 0) & (stop < len(p) - 1) & (stop > start)
    start, stop = start[inside], stop[inside]
    if len(start) == 0:
        return SwitchingEdges()
    n = np.arange(len(p))
    joules = np.interp(stop, n, energy) - np.interp(start, n, energy)
    bounds = np.stack([np.floor(start), np.ceil(stop) + 1], axis=1).astype(np.int64).ravel()
    np.minimum(bounds, len(p) - 1, out=bounds)
    peak = np.maximum.reduceat(p, bounds)[::2]
    return SwitchingEdges(t0 + start * dt, t0 + stop * dt, joules, peak)


# --------------------------------------------------------------------------------------
# Ripple
# --------------------------------------------------------------------------------------


@dataclass
class RippleResult:
    dc: float = math.nan  # channel units
    peak_to_peak: float = math.nan  # everything, spikes and noise included
    ripple: float = math.nan  # peak-to-peak up to the 20th harmonic of the ripple frequency
    rms: float = math.nan  # of the AC part
    percent: float = math.nan  # ripple relative to DC
    frequency: float = math.nan  # Hz, nan if no line stands out
    unit: str = "V"


def analyze_ripple(trace: Trace) -> RippleResult:
    """Ripple of a DC supply, with switching spikes and noise separated from it."""
    y = fill_gaps(np.ravel(trace.y))
    r = RippleResult(unit=trace.unit)
    if len(y) == 0:
        return r
    r.dc = float(y.mean())
    r.peak_to_peak = r.ripple = float(np.ptp(y))
    r.rms = float(y.std())
    spectrum = compute_spectrum(trace, SpectrumSettings(window="blackman-harris"))
    peaks = find_peaks(spectrum, 1, -300.0)
    if peaks and peaks[0].rms ** 2 > 0.1 * r.rms**2:
        r.frequency = peaks[0].frequency
        corner = 20 * r.frequency * trace.dt
        if corner < 0.5:
            sos = scipy.signal.butter(2, corner, fs=1.0, output="sos")
            padding = min(len(y) - 1, max(15, round(2 / corner)))
            # Even padding: the default would mirror the record at its first sample, which
            # may be a spike.
            r.ripple = float(np.ptp(scipy.signal.sosfiltfilt(sos, y, padtype="even", padlen=padding)))
    r.percent = 100 * _ratio(r.ripple, abs(r.dc))
    return r
