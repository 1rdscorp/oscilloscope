# SPDX-License-Identifier: GPL-3.0-or-later
"""Spectrum analysis: calibrated FFT, averaging, peaks, distortion figures, spectrogram.

Calibration
-----------
``Spectrum.rms[k]`` is the RMS value, in channel units, of a sine that sits exactly on
bin ``k``.  It is independent of the window because the magnitude is divided by the sum of
the window.  Bins between DC and Nyquist carry the factor 2 for the folded negative
frequencies; DC and Nyquist do not.  Noise spreads over bins in proportion to the
equivalent noise bandwidth (ENBW), so densities are ``rms / sqrt(enbw_hz)`` and the power
in a band is ``sum(rms**2) / enbw_bins``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache

import numpy as np
import scipy.fft
import scipy.signal

from ..core.types import SpectrumSettings, Trace

log = logging.getLogger(__name__)

#: Longest single FFT.  Longer records are split and averaged (Welch).
MAX_FFT_SIZE = 1 << 22
#: Upper bound for the number of points transformed per spectrum, overlap included.
MAX_TOTAL_POINTS = 1 << 24
MIN_SAMPLES = 8
#: Everything below reads as this level, so that logarithms stay finite.
FLOOR_DB = -300.0
_FLOOR = 1e-15
_CHUNK = 1 << 21

UNITS = ("dBV", "dBu", "dBm", "dBc", "Vrms", "Vpk", "dBV/rtHz", "V/rtHz")
_DBU_OFFSET = -20 * math.log10(math.sqrt(0.6))  # 0 dBu = 1 mW in 600 ohm = 0.7746 V


# --------------------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowInfo:
    """Figures of merit after F. J. Harris (1978), computed from the window itself."""

    key: str
    label: str
    hint: str
    coherent_gain: float  # mean of the window
    enbw_bins: float  # equivalent noise bandwidth
    scallop_loss_db: float  # amplitude error of a sine halfway between two bins
    main_lobe_half_bins: float  # peak to first minimum
    sidelobe_db: float  # highest side lobe relative to the peak
    leak_bins: int  # half width that holds all but -90 dB of the energy of a sine (at most 40)


_SHAPES: dict[str, tuple[str, str, Callable[[int], object]]] = {
    "rectangular": ("Rectangular", "Whole number of periods in the record, or transients", lambda n: "boxcar"),
    "bartlett": ("Bartlett (triangle)", "Simple, little used today", lambda n: "bartlett"),
    "hann": ("Hann", "Good first choice for unknown signals", lambda n: "hann"),
    "hamming": ("Hamming", "Closely spaced tones of similar level", lambda n: "hamming"),
    "blackman": ("Blackman", "Weak tones away from a strong one", lambda n: "blackman"),
    "blackman-harris": (
        "Blackman-Harris",
        "Distortion and spurs, 92 dB side lobes",
        lambda n: "blackmanharris",
    ),
    "nuttall": ("Nuttall", "Distortion and spurs, 93 dB side lobes", lambda n: "nuttall"),
    "flattop": ("Flat top", "Best amplitude accuracy, poor resolution", lambda n: "flattop"),
    "kaiser": ("Kaiser (\N{GREEK SMALL LETTER BETA} = 10)", "Near-optimal compromise", lambda n: ("kaiser", 10.0)),
    "gaussian": (
        "Gaussian (\N{GREEK SMALL LETTER SIGMA} = N/8)",
        "Smooth lobe without side-lobe structure",
        lambda n: ("gaussian", n / 8.0),
    ),
    "tukey": (
        "Tukey (\N{GREEK SMALL LETTER ALPHA} = 0.25)",
        "Transients that must keep their energy",
        lambda n: ("tukey", 0.25),
    ),
    "cosine": ("Cosine", "Narrow lobe with modest side lobes", lambda n: "cosine"),
    "bohman": ("Bohman", "Fast side-lobe roll-off", lambda n: "bohman"),
    "parzen": ("Parzen", "Fast side-lobe roll-off, never negative", lambda n: "parzen"),
}  # fmt: skip

_ALIASES = {
    "rect": "rectangular",
    "boxcar": "rectangular",
    "none": "rectangular",
    "hanning": "hann",
    "triangular": "bartlett",
    "blackmanharris": "blackman-harris",
    "flat-top": "flattop",
    "gauss": "gaussian",
    "sine": "cosine",
}

_REFERENCE_N = 1024


@lru_cache(maxsize=4)
def window(key: str, n: int) -> np.ndarray:
    """The periodic (DFT-even) window ``key`` with ``n`` points; read-only, cached."""
    if key not in _SHAPES:
        raise ValueError(f"unknown window {key!r}")
    w = scipy.signal.get_window(_SHAPES[key][2](n), n, fftbins=True).astype(np.float64)
    w.setflags(write=False)
    return w


@lru_cache(maxsize=64)
def resolve_window(key: str) -> str:
    """Canonical window name; unknown names give Hann so that a bad preset still works."""
    k = str(key).strip().lower().replace("_", "-").replace(" ", "-")
    k = _ALIASES.get(k, k)
    if k in _SHAPES:
        return k
    log.warning("Unknown FFT window %r, using Hann", key)
    return "hann"


@lru_cache(maxsize=32)
def _reference_window(key: str) -> np.ndarray:
    return np.array(scipy.signal.get_window(_SHAPES[key][2](_REFERENCE_N), _REFERENCE_N, fftbins=True))


def _transform_db(key: str, bins: np.ndarray) -> np.ndarray:
    """|W(f)| / |W(0)| in dB at the (fractional) bin offsets ``bins``."""
    w = _reference_window(key)
    n = np.arange(_REFERENCE_N) / _REFERENCE_N
    magnitude = np.abs(np.exp(-2j * np.pi * np.outer(np.ravel(bins), n)) @ w) / w.sum()
    return 20 * np.log10(np.maximum(magnitude, _FLOOR)).reshape(np.shape(bins))


def _describe(key: str) -> WindowInfo:
    label, hint, _ = _SHAPES[key]
    w = _reference_window(key)
    total = float(w.sum())
    # 16-fold zero padding resolves the lobes.
    spectrum = np.abs(np.fft.rfft(w, 16 * _REFERENCE_N))[: 32 * 16] / total
    first_min = (
        int(np.flatnonzero((spectrum[1:-1] <= spectrum[:-2]) & (spectrum[1:-1] < spectrum[2:]))[0]) + 1
    )
    # Energy that a sine halfway between two bins leaves outside +-L bins.
    half_off = np.abs(np.fft.fft(w * np.exp(1j * np.pi * np.arange(_REFERENCE_N) / _REFERENCE_N))) ** 2
    distance = np.abs(np.fft.fftfreq(_REFERENCE_N, 1 / _REFERENCE_N) - 0.5)
    order = np.argsort(distance, kind="stable")
    outside = 1.0 - np.cumsum(half_off[order]) / half_off.sum()
    enough = np.flatnonzero(outside < 1e-9)
    leak = math.ceil(distance[order][enough[0]]) if len(enough) else 40
    lobe = first_min / 16
    return WindowInfo(
        key=key,
        label=label,
        hint=hint,
        coherent_gain=total / _REFERENCE_N,
        enbw_bins=float(_REFERENCE_N * np.sum(w * w) / total**2),
        scallop_loss_db=float(-_transform_db(key, np.array(0.5))),
        main_lobe_half_bins=lobe,
        sidelobe_db=float(20 * math.log10(max(spectrum[first_min:].max(), _FLOOR))),
        leak_bins=max(math.ceil(lobe), min(leak, 40)),
    )


#: Window key -> properties, in the order the UI should offer them.
WINDOWS: dict[str, WindowInfo] = {key: _describe(key) for key in _SHAPES}


# --------------------------------------------------------------------------------------
# Spectrum
# --------------------------------------------------------------------------------------


def fill_gaps(y: np.ndarray) -> np.ndarray:
    """``y`` as a float64 copy with NaN and infinities bridged by straight lines.

    A single NaN would otherwise spoil every FFT bin and every filter output.
    An array without any finite value becomes all zero.
    """
    y = np.array(y, dtype=np.float64)
    finite = np.isfinite(y)
    if finite.all():
        return y
    good = np.flatnonzero(finite)
    if len(good) == 0:
        return np.zeros_like(y)
    bad = np.flatnonzero(~finite)
    y[bad] = np.interp(bad, good, y[good])
    return y


def unit_label(units: str, unit: str = "V") -> str:
    """Axis label for a display unit when the trace is in ``unit``: ``("Vrms", "A") -> "A rms"``."""
    root = "\N{SQUARE ROOT}Hz"
    labels = {
        "dBV": f"dB{unit}",
        "dBu": "dBu",
        "dBm": "dBm",
        "dBc": "dBc",
        "Vrms": f"{unit} rms",
        "Vpk": f"{unit} pk",
        "dBV/rtHz": f"dB{unit}/{root}",
        "V/rtHz": f"{unit}/{root}",
    }
    return labels.get(units, units)


@dataclass
class Spectrum:
    """One-sided spectrum of a trace.  See the module docstring for the calibration."""

    freq: np.ndarray  # Hz, starts at 0
    rms: np.ndarray  # channel units RMS per bin
    df: float  # bin spacing in Hz
    n_fft: int  # transform length
    n_data: int  # samples per transform; smaller than n_fft when zero-padded
    sample_rate: float
    window: str = "hann"
    unit: str = "V"  # unit of the trace
    units: str = "dBV"  # display unit, one of UNITS
    ohms: float = 50.0  # load for dBm
    dc: float = 0.0  # window-weighted mean of the trace, also when it was removed
    dc_removed: bool = True
    segments: int = 1  # overlapping segments averaged inside this record
    averages: int = 1  # frames averaged, see SpectrumAverager
    name: str = ""

    def __len__(self) -> int:
        return len(self.rms)

    @property
    def info(self) -> WindowInfo:
        return WINDOWS[self.window]

    @property
    def padding(self) -> float:
        """FFT bins per natural bin (1 without zero padding)."""
        return self.n_fft / self.n_data if self.n_data else 1.0

    @property
    def enbw_bins(self) -> float:
        """Equivalent noise bandwidth in FFT bins."""
        return self.info.enbw_bins * self.padding

    @property
    def enbw_hz(self) -> float:
        return self.enbw_bins * self.df

    @property
    def nyquist(self) -> float:
        return self.sample_rate / 2

    @cached_property
    def carrier_rms(self) -> float:
        """RMS of the strongest component other than DC, corrected for scalloping."""
        start = _first_ac_bin(self)
        if len(self.rms) <= start:
            return math.nan
        return _interpolate_peak(self, start + int(np.argmax(self.rms[start:])))[1]

    def _offset_db(self, units: str) -> float:
        """What to add to ``20 log10(rms)`` for a dB display unit."""
        if units == "dBV":
            return 0.0
        if units == "dBu":
            return _DBU_OFFSET
        if units == "dBm":
            # P = V**2 / R for voltages and I**2 * R for currents, relative to 1 mW.
            sign = 1.0 if self.unit == "A" else -1.0
            return 30.0 + sign * 10 * math.log10(max(self.ohms, 1e-9))
        if units == "dBc":
            carrier = self.carrier_rms
            return -20 * math.log10(carrier) if carrier > 0 else 0.0
        if units == "dBV/rtHz":
            return -10 * math.log10(self.enbw_hz) if self.enbw_hz > 0 else 0.0
        raise ValueError(f"not a dB unit: {units!r}")

    def convert(self, rms: np.ndarray | float, units: str | None = None) -> np.ndarray:
        """Convert RMS values of sines (or of bins) to a display unit."""
        units = units or self.units
        rms = np.asarray(rms, dtype=np.float64)
        if units == "Vrms":
            return rms.copy()
        if units == "Vpk":
            return rms * math.sqrt(2.0)
        if units == "V/rtHz":
            return rms / math.sqrt(self.enbw_hz) if self.enbw_hz > 0 else rms.copy()
        return 20 * np.log10(np.maximum(rms, _FLOOR)) + self._offset_db(units)

    def values(self, units: str | None = None) -> np.ndarray:
        """The curve in ``units`` (default: the unit chosen in the settings)."""
        units = units or self.units
        v = self.convert(self.rms, units)
        if units == "Vpk" and len(v):
            v[0] = self.rms[0]  # DC and Nyquist are not sines: peak = RMS
            if self.n_fft % 2 == 0:
                v[-1] = self.rms[-1]
        return v

    @property
    def label(self) -> str:
        return unit_label(self.units, self.unit)


def _first_ac_bin(s: Spectrum) -> int:
    """First bin that is not part of the DC lobe."""
    return 1 if s.dc_removed else math.ceil(s.info.main_lobe_half_bins * s.padding) + 1


def _plan_fft(n: int, fft_size: int) -> tuple[int, int]:
    """(samples per segment, transform length) for a record of ``n`` samples."""
    if fft_size <= 0:
        size = scipy.fft.prev_fast_len(min(n, MAX_FFT_SIZE), real=True)
        return size, size
    size = scipy.fft.prev_fast_len(max(MIN_SAMPLES, min(fft_size, MAX_FFT_SIZE)), real=True)
    return min(size, n), size


def compute_spectrum(
    trace: Trace, settings: SpectrumSettings | None = None, *, remove_mean: bool = True
) -> Spectrum:
    """Amplitude spectrum of ``trace``.

    ``settings.fft_size`` 0 transforms the whole record (shortened by less than 5 % to a
    fast length).  A smaller size splits the record into half-overlapping segments whose
    powers are averaged (Welch); a larger one pads with zeros.  With ``remove_mean`` the
    DC line reads zero and its value is in ``Spectrum.dc``; without it DC leaks into the
    neighbouring bins as every other component does.
    """
    settings = settings or SpectrumSettings()
    key = resolve_window(settings.window)
    rate = trace.sample_rate
    y = np.asarray(trace.y)
    common = {
        "sample_rate": rate,
        "window": key,
        "unit": trace.unit,
        "units": settings.units if settings.units in UNITS else "dBV",
        "ohms": settings.dbm_ohms,
        "dc_removed": remove_mean,
        "name": trace.name,
    }
    if len(y) < MIN_SAMPLES or rate <= 0:
        empty = np.empty(0)
        return Spectrum(freq=empty, rms=empty, df=0.0, n_fft=0, n_data=0, **common)

    n_data, n_fft = _plan_fft(len(y), int(settings.fft_size))
    starts = _segment_starts(len(y), n_data)
    w = window(key, n_data)
    gain = 1.0 / w.sum()
    power = np.zeros(n_fft // 2 + 1)
    dc = 0.0
    per_chunk = max(1, _CHUNK // n_fft)
    for first in range(0, len(starts), per_chunk):
        block = starts[first : first + per_chunk]
        x = np.empty((len(block), n_data))
        for row, start in zip(x, block, strict=True):
            row[:] = y[start : start + n_data]
        if not np.isfinite(x).all():
            x = np.stack([fill_gaps(row) for row in x])
        means = x @ w * gain
        dc += float(means.sum())
        if remove_mean:
            x -= means[:, None]
        x *= w
        spec = scipy.fft.rfft(x, n_fft, axis=1, overwrite_x=True)
        power += np.einsum("ij,ij->j", spec.real, spec.real) + np.einsum("ij,ij->j", spec.imag, spec.imag)
    rms = np.sqrt(power * (2.0 / len(starts))) * gain
    rms[0] /= math.sqrt(2.0)
    if n_fft % 2 == 0:
        rms[-1] /= math.sqrt(2.0)
    if remove_mean:
        rms[0] = 0.0
    df = rate / n_fft
    return Spectrum(
        freq=np.arange(len(rms)) * df,
        rms=rms,
        df=df,
        n_fft=n_fft,
        n_data=n_data,
        dc=dc / len(starts),
        segments=len(starts),
        **common,
    )


def _segment_starts(n: int, n_data: int) -> np.ndarray:
    """Start indices of segments with 50 % overlap, thinned to MAX_TOTAL_POINTS."""
    hop = max(1, n_data // 2)
    count = 1 + (n - n_data) // hop
    limit = max(1, MAX_TOTAL_POINTS // n_data)
    if count > limit:
        return np.linspace(0, n - n_data, limit).astype(np.int64)
    return np.arange(count) * hop


# --------------------------------------------------------------------------------------
# Averaging over frames
# --------------------------------------------------------------------------------------


class SpectrumAverager:
    """Combines the spectra of successive frames.

    * ``rms``: power average; the first ``count`` frames weigh the same, afterwards each
      new frame has the weight ``1/count``, so the display settles and keeps following.
    * ``exponential``: power average with the weight ``2/(count + 1)`` from the start.
    * ``peak_hold``: largest value of each bin since the last reset.

    A new frequency grid, window, unit or mode restarts the average.
    """

    MODES = ("off", "rms", "exponential", "peak_hold")

    def __init__(self, mode: str = "rms", count: int = 8) -> None:
        self.mode = mode if mode in self.MODES else "off"
        self.count = max(1, int(count))
        self._key: tuple | None = None
        self._power: np.ndarray | None = None
        self.frames = 0

    def reset(self) -> None:
        self._key = None
        self._power = None
        self.frames = 0

    def configure(self, mode: str, count: int) -> None:
        """Change the parameters; a new mode restarts, a new count does not."""
        mode = mode if mode in self.MODES else "off"
        if mode != self.mode:
            self.reset()
        self.mode = mode
        self.count = max(1, int(count))

    def add(self, spectrum: Spectrum) -> Spectrum:
        """Include ``spectrum`` and return the average so far."""
        if self.mode == "off" or len(spectrum) == 0:
            return spectrum
        key = (spectrum.n_fft, spectrum.n_data, spectrum.sample_rate, spectrum.window, spectrum.unit)
        power = spectrum.rms**2
        if key != self._key or self._power is None:
            self._key, self._power, self.frames = key, power, 1
        else:
            self.frames += 1
            if self.mode == "peak_hold":
                np.maximum(self._power, power, out=self._power)
            else:
                alpha = 1 / min(self.frames, self.count) if self.mode == "rms" else 2 / (self.count + 1)
                self._power += alpha * (power - self._power)
        return replace(spectrum, rms=np.sqrt(self._power), averages=self.frames)


# --------------------------------------------------------------------------------------
# Peaks and harmonics
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SpectralPeak:
    frequency: float  # Hz, interpolated between bins
    level: float  # in ``unit``
    rms: float  # channel units
    index: int  # nearest bin
    unit: str = "dBV"


@lru_cache(maxsize=64)
def _peak_table(key: str, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ratio of the two strongest bins -> offset of the line and its scalloping.

    ``step`` is the bin spacing in natural bins.  Returns (ratio, offset in FFT bins,
    dB to add to the strongest bin).  Unlike a parabola through three points this is
    exact for a clean sine in every window, also where a neighbour falls into a null.
    """
    offset = np.linspace(0.0, 0.5, 201)
    centre = _transform_db(key, offset * step)
    neighbour = _transform_db(key, (1 - offset) * step)
    return np.maximum.accumulate(10 ** ((neighbour - centre) / 20)), offset, -centre


def _interpolate_peak(s: Spectrum, k: int) -> tuple[float, float]:
    """(frequency, RMS) of the sine whose strongest bin is ``k``."""
    if k <= 0 or k >= len(s.rms) - 1:
        return float(s.freq[k]), float(s.rms[k])
    left, mid, right = (float(v) for v in s.rms[k - 1 : k + 2])
    neighbour = max(left, right)
    if mid <= 0 or neighbour > mid:  # nothing there, or the flank of a stronger line
        return float(s.freq[k]), mid
    ratio, offset, gain_db = _peak_table(s.window, round(1 / s.padding, 9))
    d = float(np.interp(neighbour / mid, ratio, offset))
    gain = 10 ** (float(np.interp(d, offset, gain_db)) / 20)
    return (k + (d if right >= left else -d)) * s.df, mid * gain


_ENVELOPE_BINS = 128


@lru_cache(maxsize=32)
def _sidelobe_envelope(key: str) -> np.ndarray:
    """Upper bound of the window's leakage in dB at 0, 1/8, 2/8 ... 128 bins distance."""
    level = _transform_db(key, np.arange(0, _ENVELOPE_BINS * 8 + 1) / 8)
    lobe = math.ceil(WINDOWS[key].main_lobe_half_bins * 8)
    level[:lobe] = 0.0  # inside the main lobe nothing can be resolved
    return np.maximum.accumulate(level[::-1])[::-1]


def find_peaks(
    spectrum: Spectrum,
    count: int = 5,
    threshold_db: float = -80.0,
    *,
    f_min: float = 0.0,
    f_max: float = 0.0,
    units: str | None = None,
) -> list[SpectralPeak]:
    """The strongest ``count`` lines, strongest first.

    ``threshold_db`` is in the display unit if that is a dB unit, else in dBV.  Maxima
    that the leakage of a stronger line explains (side lobes) are not reported.
    ``f_max`` 0 means Nyquist.
    """
    s = spectrum
    units = units or s.units
    if len(s) < 3 or count <= 0:
        return []
    rms = s.rms
    offset = s._offset_db(units) if units.startswith("dB") else 0.0
    level_min = 10 ** ((threshold_db - offset) / 20)
    middle = rms[1:-1]
    candidate = (middle >= rms[:-2]) & (middle > rms[2:]) & (middle >= level_min) & (middle > 0)
    index = np.flatnonzero(candidate) + 1
    f_max = f_max if f_max > 0 else math.inf
    index = index[(index >= _first_ac_bin(s)) & (s.freq[index] >= f_min) & (s.freq[index] <= f_max)]
    level = 20 * np.log10(rms[index])
    envelope = _sidelobe_envelope(s.window)
    peaks: list[SpectralPeak] = []
    while len(index) and len(peaks) < count:
        best = int(np.argmax(level))
        k = int(index[best])
        frequency, value = _interpolate_peak(s, k)
        peaks.append(SpectralPeak(frequency, float(s.convert(value, units)), value, k, units))
        # Beyond the table every window decays at least like the Dirichlet kernel.
        distance = np.abs(index - frequency / s.df) / s.n_fft
        distance = np.sin(np.pi * np.minimum(distance, 0.5)) / np.pi * s.n_data
        leakage = envelope[np.minimum(distance * 8, len(envelope) - 1).astype(np.int64)]
        leakage = leakage - 20 * np.log10(np.maximum(distance / _ENVELOPE_BINS, 1.0))
        # 1 dB margin for noise riding on the side lobes.
        keep = level > 20 * math.log10(value) + leakage + 1.0
        keep[best] = False
        index, level = index[keep], level[keep]
    return peaks


@dataclass(frozen=True)
class Harmonic:
    order: int  # 1 = fundamental
    frequency: float  # where it shows up, folded at Nyquist if necessary
    rms: float  # channel units, noise subtracted
    level_dbc: float  # relative to the fundamental
    percent: float  # of the fundamental
    aliased: bool = False  # lies above Nyquist and folds back


@dataclass
class SpectralQuality:
    """Converter figures after IEEE Std 1241.  ``nan`` = not measurable, see ``reason``."""

    fundamental_hz: float = math.nan
    fundamental_rms: float = math.nan
    thd_db: float = math.nan  # dBc, negative for a good signal
    thd_percent: float = math.nan
    thd_n_db: float = math.nan
    thd_n_percent: float = math.nan
    snr_db: float = math.nan
    sinad_db: float = math.nan
    sfdr_db: float = math.nan
    spur_hz: float = math.nan  # frequency of the component that limits the SFDR
    enob: float = math.nan
    noise_rms: float = math.nan  # total noise in the analysed band, channel units
    noise_floor_db: float = math.nan  # mean noise per bin, dB re 1 unit RMS
    noise_density: float = math.nan  # channel units / sqrt(Hz)
    total_rms: float = math.nan  # everything except DC
    harmonics: list[Harmonic] = field(default_factory=list)
    reason: str = ""


def _fold(frequency: float, rate: float) -> float:
    """Where a component at ``frequency`` appears after sampling at ``rate``."""
    f = math.fmod(frequency, rate)
    return rate - f if f > rate / 2 else f


def _db(ratio: float) -> float:
    """Power ratio in dB, limited to +-300 dB."""
    if math.isnan(ratio):
        return math.nan
    return 10 * math.log10(min(max(ratio, 1e-30), 1e30))


def _noise_floor(power: np.ndarray, averages: int) -> float:
    """Mean power of the noise bins alone, from the median, which ignores spurs."""
    # Wilson-Hilferty: median / mean of a chi-square variable with 2 * averages freedoms.
    return min(float(np.median(power)) / (1 - 1 / (9 * averages)) ** 3, float(power.mean()))


def quality(
    spectrum: Spectrum,
    *,
    harmonics: int = 10,
    f_min: float = 0.0,
    f_max: float = 0.0,
    full_scale_vpp: float = 0.0,
) -> SpectralQuality:
    """THD, THD+N, SNR, SINAD, SFDR, ENOB and noise floor of a sine-wave test.

    Each component is the power sum over the bins its window lobe covers.  DC is left
    out.  The noise under the lobes is estimated from the remaining bins and subtracted
    from the harmonics, so that a clean but noisy sine does not show distortion; where
    nothing remains, THD reads the smallest value the noise would let us detect.
    ``f_min``/``f_max`` limit the evaluated band (audio: 20 Hz ... 20 kHz).  ENOB refers to
    the signal level unless ``full_scale_vpp`` (channel units) is given.  ``harmonics`` is
    the highest order that counts as distortion; the rest counts as noise.

    Use a low-leakage window (Blackman-Harris, Nuttall, Kaiser, flat top); with a
    rectangular window the leakage of the fundamental appears as noise unless the record
    holds a whole number of periods.
    """
    s = spectrum
    lobe = math.ceil(s.info.main_lobe_half_bins * s.padding)
    nyquist_bin = len(s) - 1
    top = nyquist_bin if f_max <= 0 or s.df <= 0 else min(nyquist_bin, int(f_max / s.df))
    first = max(_first_ac_bin(s), math.ceil(f_min / s.df) if s.df > 0 else 0)
    if top - first < 2:
        return SpectralQuality(reason="The record is too short.")
    k0 = first + int(np.argmax(s.rms[first : top + 1]))
    if s.rms[k0] <= 1e-12 * abs(s.dc):  # rounding residue of a constant
        return SpectralQuality(reason="There is no AC signal.")
    f0, a0 = _interpolate_peak(s, k0)
    spacing = f0 / s.df
    if spacing < 2 * lobe:
        periods = math.ceil(2 * s.info.main_lobe_half_bins)
        return SpectralQuality(
            fundamental_hz=f0,
            fundamental_rms=a0,
            reason=f"Too few periods: the {s.info.label} window needs at least {periods} in the record.",
        )
    skirt = max(lobe, min(math.ceil(s.info.leak_bins * s.padding), int((spacing - 1) / 2)))

    power = s.rms**2 / s.enbw_bins
    in_band = np.zeros(len(s), dtype=bool)
    in_band[first : top + 1] = True
    in_band[: lobe + 1] = False
    free = in_band.copy()  # neither fundamental nor harmonic

    def claim(centre: float, width: int) -> slice:
        k = round(centre / s.df)
        return slice(max(k - width, 0), min(k + width, nyquist_bin) + 1)

    fundamental_bins = claim(f0, skirt)
    fundamental = float(power[fundamental_bins].sum())
    free[fundamental_bins] = False
    claimed = np.zeros(len(s), dtype=bool)
    claimed[fundamental_bins] = True
    raw: list[tuple[int, float, bool, float, int]] = []
    for order in range(2, harmonics + 1):
        true = order * f0
        shown = _fold(true, s.sample_rate)
        bins = claim(shown, lobe)
        mask = in_band[bins] & ~claimed[bins]
        used = int(mask.sum())
        if used == 0:
            continue
        raw.append((order, shown, true > s.nyquist, float(power[bins][mask].sum()), used))
        claimed[bins] = True
        free[claim(shown, skirt)] = False

    free_count = int(free.sum())
    noise_per_bin = float(power[free].mean()) if free_count else math.nan
    band_bins = int(in_band.sum())
    noise = noise_per_bin * band_bins
    floor = _noise_floor(power[free], s.segments * s.averages) if free_count else 0.0
    # The sum of n noise bins scatters by sqrt(n) times their mean.
    harmonic_bins = sum(n for *_, n in raw)
    distortion = max(sum(p for *_, p, _ in raw) - harmonic_bins * floor, math.sqrt(harmonic_bins) * floor)
    fundamental_net = max(fundamental - floor * (fundamental_bins.stop - fundamental_bins.start), 1e-300)
    residue = float(power[in_band & ~claimed].sum()) + sum(p for *_, p, _ in raw)
    # Put back the noise hidden below the fundamental.
    residue += floor * int((claimed & in_band)[fundamental_bins].sum())

    table = [Harmonic(1, f0, math.sqrt(fundamental_net), 0.0, 100.0)]
    for order, shown, aliased, p, n in raw:
        ratio = max(p - n * floor, math.sqrt(n) * floor) / fundamental_net
        table.append(
            Harmonic(
                order, shown, math.sqrt(ratio * fundamental_net), _db(ratio), 100 * math.sqrt(ratio), aliased
            )
        )

    others = np.where(in_band, s.rms, 0.0)
    others[fundamental_bins] = 0.0
    spur = int(np.argmax(others))
    if others[spur] > 0:
        spur_hz, spur_rms = _interpolate_peak(s, spur)
        sfdr = _db((a0 / spur_rms) ** 2)
    else:
        spur_hz, sfdr = math.nan, _db(math.inf)

    sinad = _db(fundamental_net / residue) if residue > 0 else 300.0
    correction = 0.0
    if full_scale_vpp > 0:
        correction = 20 * math.log10(full_scale_vpp / (2 * math.sqrt(2) * math.sqrt(fundamental_net)))
    bandwidth = band_bins * s.df
    return SpectralQuality(
        fundamental_hz=f0,
        fundamental_rms=math.sqrt(fundamental_net),
        thd_db=_db(distortion / fundamental_net) if raw else math.nan,
        thd_percent=100 * math.sqrt(distortion / fundamental_net) if raw else math.nan,
        thd_n_db=-sinad,
        thd_n_percent=100 * 10 ** (-sinad / 20),
        snr_db=_db(fundamental_net / max(noise, 1e-300)) if free_count else math.nan,
        sinad_db=sinad,
        sfdr_db=sfdr,
        spur_hz=float(spur_hz),
        enob=(sinad + correction - 1.76) / 6.02,
        noise_rms=math.sqrt(noise) if free_count else math.nan,
        noise_floor_db=_db(noise_per_bin * s.enbw_bins) if free_count else math.nan,
        noise_density=math.sqrt(noise / bandwidth) if free_count else math.nan,
        total_rms=math.sqrt(fundamental_net + residue),
        harmonics=table,
        reason="" if free_count else "Too few bins between the harmonics to measure noise.",
    )


def trace_quality(trace: Trace, **options: float) -> SpectralQuality:
    """:func:`quality` with the window that suits it, whatever the display uses."""
    return quality(compute_spectrum(trace, SpectrumSettings(window="blackman-harris")), **options)


def harmonic_table(spectrum: Spectrum, count: int = 10) -> list[Harmonic]:
    """Fundamental and harmonics up to order ``count``."""
    return quality(spectrum, harmonics=count).harmonics


def band_rms(spectrum: Spectrum, f_start: float, f_stop: float) -> float:
    """RMS value of everything between two frequencies (channel power)."""
    s = spectrum
    if len(s) == 0:
        return math.nan
    lo, hi = sorted((f_start, f_stop))
    i0, i1 = np.searchsorted(s.freq, [lo, hi + 1e-9 * s.df])
    return math.sqrt(float(np.sum(s.rms[i0:i1] ** 2)) / s.enbw_bins)


# --------------------------------------------------------------------------------------
# Display helpers
# --------------------------------------------------------------------------------------


def decimate_curve(
    x: np.ndarray,
    y: np.ndarray,
    width: int,
    *,
    x_start: float | None = None,
    x_stop: float | None = None,
    log_x: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a curve to its ends and the minimum and maximum of each pixel column.

    Lines keep their exact height and frequency.  With ``log_x`` the columns are equally
    wide on a logarithmic axis and points at ``x <= 0`` are dropped.  ``x`` must ascend.
    """
    x, y = np.asarray(x), np.asarray(y)
    lo = x[0] if x_start is None and len(x) else (x_start or 0.0)
    hi = x[-1] if x_stop is None and len(x) else (x_stop or 0.0)
    # One extra point on each side keeps the line connected to the edge of the plot.
    i0 = max(0, int(np.searchsorted(x, lo, side="left")) - 1)
    i1 = min(len(x), int(np.searchsorted(x, hi, side="right")) + 1)
    x, y = x[i0:i1], y[i0:i1]
    if log_x:
        positive = int(np.searchsorted(x, 0.0, side="right"))
        x, y = x[positive:], y[positive:]
    if len(x) <= 2 * max(width, 1) or x[-1] <= x[0]:
        return x.copy(), y.copy()
    scale = np.log(x) if log_x else x
    column = ((scale - scale[0]) * (width / (scale[-1] - scale[0]))).astype(np.int64)
    np.minimum(column, width - 1, out=column)
    starts = np.flatnonzero(np.r_[True, column[1:] != column[:-1]])
    lengths = np.diff(np.r_[starts, len(x)])
    group = np.repeat(np.arange(len(starts)), lengths)
    chosen = [_first_match(y, reduce.reduceat(y, starts), group, lengths) for reduce in (np.fmin, np.fmax)]
    index = np.unique(np.concatenate([[0], *chosen, [len(x) - 1]]))
    return x[index], y[index]


def _first_match(y: np.ndarray, extreme: np.ndarray, group: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Index of the first sample of every group that equals the group's extreme."""
    hit = np.flatnonzero(y == np.repeat(extreme, lengths))
    _, first = np.unique(group[hit], return_index=True)
    return hit[first]


def display_curve(
    spectrum: Spectrum, width: int, *, f_start: float = 0.0, f_stop: float = 0.0, log_x: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """(frequency, level in the display unit) ready to draw on ``width`` pixels."""
    if len(spectrum) == 0:
        return np.empty(0), np.empty(0)
    stop = f_stop if f_stop > 0 else spectrum.nyquist
    return decimate_curve(spectrum.freq, spectrum.values(), width, x_start=f_start, x_stop=stop, log_x=log_x)


# --------------------------------------------------------------------------------------
# Spectrogram and waterfall
# --------------------------------------------------------------------------------------


@dataclass
class Spectrogram:
    times: np.ndarray  # centre of each segment, seconds relative to the trigger
    freq: np.ndarray  # Hz
    rms: np.ndarray  # float32, shape (len(freq), len(times)), channel units
    window: str = "hann"
    unit: str = "V"

    def db(self) -> np.ndarray:
        """Levels in dB relative to 1 channel unit RMS."""
        return 20 * np.log10(np.maximum(self.rms, _FLOOR, dtype=np.float32))


def spectrogram(
    trace: Trace,
    n_fft: int = 0,
    *,
    window_key: str = "hann",
    overlap: float = 0.75,
    max_columns: int = 1000,
) -> Spectrogram:
    """Short-time Fourier transform of one record.

    ``n_fft`` 0 picks a length that gives about as many lines as columns.  Where the
    overlap would give more than ``max_columns`` columns the hop is enlarged, so the cost
    does not grow with the record length.
    """
    key = resolve_window(window_key)
    y = np.asarray(trace.y)
    n = len(y)
    if n < MIN_SAMPLES or trace.sample_rate <= 0:
        return Spectrogram(np.empty(0), np.empty(0), np.empty((0, 0), np.float32), key, trace.unit)
    if n_fft <= 0:
        n_fft = 2 ** round(math.log2(max(16.0, min(4096.0, math.sqrt(4.0 * n)))))
    n_fft = scipy.fft.prev_fast_len(max(MIN_SAMPLES, min(int(n_fft), n, MAX_FFT_SIZE)), real=True)
    hop = max(1, round(n_fft * (1 - min(max(overlap, 0.0), 0.95))))
    count = 1 + (n - n_fft) // hop
    limit = max(1, max_columns)
    starts = np.linspace(0, n - n_fft, limit).astype(np.int64) if count > limit else np.arange(count) * hop
    w = window(key, n_fft)
    gain = 1.0 / w.sum()
    out = np.empty((n_fft // 2 + 1, len(starts)), np.float32)
    per_chunk = max(1, _CHUNK // n_fft)
    for first in range(0, len(starts), per_chunk):
        block = starts[first : first + per_chunk]
        x = fill_gaps(y[block[:, None] + np.arange(n_fft)].ravel()).reshape(len(block), n_fft)
        x -= (x @ w * gain)[:, None]
        x *= w
        spec = np.abs(scipy.fft.rfft(x, axis=1, overwrite_x=True)) * (gain * math.sqrt(2.0))
        if n_fft % 2 == 0:
            spec[:, -1] /= math.sqrt(2.0)
        out[:, first : first + len(block)] = np.minimum(spec.T, 1e38)
    times = trace.t0 + (starts + (n_fft - 1) / 2) * trace.dt
    return Spectrogram(times, np.arange(n_fft // 2 + 1) * trace.sample_rate / n_fft, out, key, trace.unit)


class Waterfall:
    """Scrolling history of spectra on a fixed grid of ``bins`` columns.

    Each column holds the strongest line it covers, so narrow lines stay visible.  The
    history restarts when the frequency range or the display unit changes.
    """

    def __init__(self, rows: int = 300, bins: int = 1000) -> None:
        self._data = np.full((max(1, rows), max(1, bins)), np.nan, np.float32)
        self._next = 0
        self._count = 0
        self._key: tuple | None = None

    @property
    def rows(self) -> int:
        return self._data.shape[0]

    @property
    def bins(self) -> int:
        return self._data.shape[1]

    def __len__(self) -> int:
        """Rows filled so far."""
        return self._count

    @property
    def frequency_range(self) -> tuple[float, float]:
        return (self._key[0], self._key[1]) if self._key else (0.0, 0.0)

    def clear(self) -> None:
        self._data.fill(np.nan)
        self._next = self._count = 0
        self._key = None

    def add(self, spectrum: Spectrum, f_start: float = 0.0, f_stop: float = 0.0) -> None:
        """Append one spectrum in its display unit, limited to a frequency range (0 = all)."""
        if len(spectrum) == 0:
            return
        lo = max(0.0, f_start)
        hi = f_stop if f_stop > lo else spectrum.nyquist
        key = (lo, hi, spectrum.units, spectrum.unit)
        if key != self._key:
            self.clear()
            self._key = key
        self._data[self._next] = self._resample(spectrum, lo, hi)
        self._next = (self._next + 1) % self.rows
        self._count = min(self._count + 1, self.rows)

    def _resample(self, s: Spectrum, lo: float, hi: float) -> np.ndarray:
        values = s.values()
        edges = lo + (hi - lo) * np.arange(self.bins + 1) / self.bins
        centres = 0.5 * (edges[1:] + edges[:-1])
        row = np.interp(centres, s.freq, values, right=np.nan)
        index = np.clip(np.searchsorted(s.freq, edges), 0, len(values))
        i0, i1 = index[:-1], index[1:]
        filled = np.flatnonzero(i1 > i0)
        if len(filled):
            # Consecutive filled columns share their borders, so reduceat covers them exactly.
            stop = i1[filled[-1]]
            row[filled] = np.maximum.reduceat(values[:stop], i0[filled])
        return row

    @property
    def image(self) -> np.ndarray:
        """float32 (rows, bins), newest row first, NaN where nothing was recorded yet."""
        return np.roll(self._data, -self._next, axis=0)[::-1]
