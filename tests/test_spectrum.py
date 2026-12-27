# SPDX-License-Identifier: GPL-3.0-or-later
"""Spectrum analysis against signals whose spectrum is known in closed form."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from scopestudio.core.types import SpectrumSettings, Trace
from scopestudio.dsp import spectrum as sp

FS = 1e6


def trace(y, fs=FS, t0=0.0, unit="V"):
    return Trace("CH1", np.asarray(y), 1 / fs, t0, unit)


def sine(f, amplitude=1.0, n=20_000, fs=FS, phase=0.3):
    return amplitude * np.sin(2 * np.pi * f * np.arange(n) / fs + phase)


# ------------------------------------------------------------------ windows

# F. J. Harris, "On the Use of Windows ...", Proc. IEEE 1978, table I, and
# Heinzel et al. 2002, table 2: ENBW (bins), scallop loss (dB), highest side lobe (dB).
HARRIS = {
    "rectangular": (1.00, 3.92, -13.3),
    "bartlett": (1.33, 1.82, -26.5),
    "hann": (1.50, 1.42, -31.5),
    "hamming": (1.36, 1.75, -42.7),
    "blackman": (1.73, 1.10, -58.1),
    "blackman-harris": (2.00, 0.83, -92.0),
    "nuttall": (1.976, 0.85, -98.2),
    "flattop": (3.77, 0.01, -93.0),
    "cosine": (1.23, 2.10, -23.0),
    "bohman": (1.79, 1.02, -46.0),
    "parzen": (1.92, 0.90, -53.1),
}


@pytest.mark.parametrize("key", HARRIS)
def test_window_figures_match_the_literature(key):
    enbw, scallop, sidelobe = HARRIS[key]
    info = sp.WINDOWS[key]
    assert info.enbw_bins == pytest.approx(enbw, abs=0.01)
    assert info.scallop_loss_db == pytest.approx(scallop, abs=0.02)
    assert info.sidelobe_db == pytest.approx(sidelobe, abs=0.3)


@pytest.mark.parametrize(
    ("key", "half_width"),
    [
        ("rectangular", 1),
        ("hann", 2),
        ("hamming", 2),
        ("blackman", 3),
        ("blackman-harris", 4),
        ("flattop", 5),
    ],
)
def test_main_lobe_width_equals_number_of_cosine_terms(key, half_width):
    assert sp.WINDOWS[key].main_lobe_half_bins == pytest.approx(half_width, abs=0.07)


def test_coherent_gain_is_the_constant_term_of_cosine_windows():
    for key, a0 in {
        "rectangular": 1.0,
        "hann": 0.5,
        "hamming": 0.54,
        "blackman": 0.42,
        "blackman-harris": 0.35875,
    }.items():
        assert sp.WINDOWS[key].coherent_gain == pytest.approx(a0, abs=1e-9)


def test_all_required_windows_exist_and_are_labelled():
    required = (
        "rectangular hann hamming blackman blackman-harris nuttall flattop kaiser gaussian bartlett tukey"
    )
    assert set(required.split()) <= set(sp.WINDOWS)
    assert all(w.label and w.hint for w in sp.WINDOWS.values())


@pytest.mark.parametrize(
    ("name", "key"),
    [("Hanning", "hann"), ("RECT", "rectangular"), ("blackman_harris", "blackman-harris"), ("bogus", "hann")],
)
def test_resolve_window(name, key):
    assert sp.resolve_window(name) == key


def test_window_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown window"):
        sp.window("bogus", 64)


# ------------------------------------------------------------------ calibration


@pytest.mark.parametrize("key", list(sp.WINDOWS))
def test_sine_on_a_bin_reads_its_rms_value_in_every_window(key):
    s = sp.compute_spectrum(trace(sine(5000.0, 2.0)), SpectrumSettings(window=key))
    k = round(5000 / s.df)
    assert s.rms[k] == pytest.approx(math.sqrt(2), rel=2e-5)
    assert s.values("dBV")[k] == pytest.approx(3.0103, abs=2e-4)


@pytest.mark.parametrize(
    ("units", "expected"),
    [
        ("dBV", 20 * math.log10(0.7746)),
        ("dBu", 0.0),  # 0 dBu is 0.7746 V RMS
        ("dBm", 10 * math.log10(0.7746**2 / 600 / 1e-3)),
        ("dBc", 0.0),
        ("Vrms", 0.7746),
        ("Vpk", 0.7746 * math.sqrt(2)),
        ("V/rtHz", 0.7746 / math.sqrt(1.5 * 50)),  # Hann, 50 Hz bins
        ("dBV/rtHz", 20 * math.log10(0.7746 / math.sqrt(75))),
    ],
)
def test_units(units, expected):
    y = sine(10_000.0, 0.7746 * math.sqrt(2))
    s = sp.compute_spectrum(trace(y), SpectrumSettings(units=units, dbm_ohms=600.0))
    assert s.values()[round(10_000 / s.df)] == pytest.approx(expected, abs=1e-3)
    assert s.label


def test_dbm_of_a_current_uses_i_squared_r():
    s = sp.compute_spectrum(
        trace(sine(10_000.0, math.sqrt(2)), unit="A"), SpectrumSettings(units="dBm", dbm_ohms=50.0)
    )
    assert s.values().max() == pytest.approx(10 * math.log10(50 / 1e-3), abs=1e-6)


def test_dc_and_nyquist_do_not_get_the_factor_two():
    n = 1000
    y = 3.0 + 0.5 * np.cos(np.pi * np.arange(n))
    s = sp.compute_spectrum(trace(y), SpectrumSettings(window="rectangular"), remove_mean=False)
    assert s.rms[0] == pytest.approx(3.0)
    assert s.rms[-1] == pytest.approx(0.5)  # +-0.5 V square has 0.5 V RMS
    assert s.values("Vpk")[0] == pytest.approx(3.0)
    assert s.values("Vpk")[-1] == pytest.approx(0.5)
    assert np.all(s.rms[1:-1] < 1e-12)


def test_mean_removal_keeps_the_dc_value_and_leaves_no_leakage():
    s = sp.compute_spectrum(trace(np.full(5000, 2.5)), SpectrumSettings())
    assert s.dc == pytest.approx(2.5)
    assert s.rms.max() < 1e-12


@pytest.mark.parametrize("key", ["rectangular", "hann", "blackman-harris", "flattop"])
def test_noise_density_is_independent_of_window_and_length(key):
    rng = np.random.default_rng(5)
    density = 0.01 / math.sqrt(FS / 2)  # 10 mV RMS spread evenly up to Nyquist
    for n in (30_000, 200_000):
        s = sp.compute_spectrum(trace(rng.normal(0, 0.01, n)), SpectrumSettings(window=key, units="V/rtHz"))
        assert math.sqrt(np.mean(s.values() ** 2)) == pytest.approx(density, rel=0.03)


def test_band_rms_is_parseval():
    rng = np.random.default_rng(1)
    y = sine(20_000.0, 1.0) + rng.normal(0, 0.1, 20_000)
    s = sp.compute_spectrum(trace(y))
    assert sp.band_rms(s, 0, FS / 2) == pytest.approx(math.sqrt(0.5 + 0.01), rel=0.01)
    assert sp.band_rms(s, 19_000, 21_000) == pytest.approx(math.sqrt(0.5), rel=0.002)


def test_welch_averages_segments_and_keeps_amplitude():
    y = sine(FS / 64, 1.0, n=100_000)
    s = sp.compute_spectrum(trace(y), SpectrumSettings(fft_size=1024))
    assert (s.n_fft, s.segments) == (1024, 194)  # 1 + (100000 - 1024) // 512
    assert s.rms[16] == pytest.approx(math.sqrt(0.5), rel=1e-9)


def test_welch_reduces_the_scatter_of_noise():
    y = np.random.default_rng(3).normal(size=65_536)
    long, short = (sp.compute_spectrum(trace(y), SpectrumSettings(fft_size=n)) for n in (0, 1024))
    assert np.std(short.rms**2) / np.mean(short.rms**2) < 0.2 < np.std(long.rms**2) / np.mean(long.rms**2)


def test_zero_padding_keeps_amplitude_and_noise_power():
    rng = np.random.default_rng(2)
    y = sine(50_000.0, 1.0, n=1000) + rng.normal(0, 0.05, 1000)
    s = sp.compute_spectrum(trace(y), SpectrumSettings(fft_size=8000))
    assert (s.n_data, s.n_fft) == (1000, 8000)
    assert s.carrier_rms == pytest.approx(math.sqrt(0.5), rel=0.01)
    assert sp.band_rms(s, 0, FS / 2) == pytest.approx(math.sqrt(0.5 + 0.0025), rel=0.01)


@pytest.mark.parametrize("n", [0, 1, 7])
def test_too_short_records_give_an_empty_spectrum(n):
    s = sp.compute_spectrum(trace(np.ones(n)))
    assert len(s) == 0 and len(s.values()) == 0
    assert sp.find_peaks(s) == []
    assert sp.quality(s).reason
    assert math.isnan(sp.band_rms(s, 0, 1))
    assert len(sp.display_curve(s, 100)[0]) == 0


def test_odd_lengths_and_primes():
    s = sp.compute_spectrum(trace(sine(10_000.0, 1.0, n=10_007)))
    assert 9_500 <= s.n_fft <= 10_007
    assert s.carrier_rms == pytest.approx(math.sqrt(0.5), rel=1e-6)


def test_nan_samples_are_bridged():
    y = sine(10_000.0)
    y[100:103] = np.nan
    y[5000] = np.inf
    s = sp.compute_spectrum(trace(y))
    assert np.isfinite(s.rms).all()
    assert s.carrier_rms == pytest.approx(math.sqrt(0.5), rel=1e-3)
    assert np.isfinite(sp.compute_spectrum(trace(np.full(100, np.nan))).values()).all()


def test_input_is_not_modified_and_float32_works():
    y = sine(10_000.0).astype(np.float32)
    before = y.copy()
    s = sp.compute_spectrum(trace(y))
    np.testing.assert_array_equal(y, before)
    assert s.carrier_rms == pytest.approx(math.sqrt(0.5), rel=1e-6)


def test_wrong_settings_do_not_raise():
    s = sp.compute_spectrum(
        trace(sine(1000.0)), SpectrumSettings(window="?", units="?", fft_size=-5, dbm_ohms=0.0)
    )
    assert s.window == "hann" and s.units == "dBV"
    assert np.isfinite(s.values("dBm")).all()


def test_one_million_points_are_fast():
    """Processor time, so that other processes do not count; about 40 ms on a free core."""
    t = trace(np.random.default_rng(0).normal(size=1 << 20).astype(np.float32))
    sp.compute_spectrum(t)  # creates the window
    durations = []
    for _ in range(4):
        start = time.thread_time()
        sp.compute_spectrum(t)
        durations.append(time.thread_time() - start)
    assert min(durations) < 0.2


def test_huge_records_are_split(monkeypatch):
    monkeypatch.setattr(sp, "MAX_FFT_SIZE", 4096)
    monkeypatch.setattr(sp, "MAX_TOTAL_POINTS", 20_000)
    s = sp.compute_spectrum(trace(sine(FS / 16, n=100_000)))
    assert s.n_fft == 4096 and s.segments == 4
    assert s.carrier_rms == pytest.approx(math.sqrt(0.5), rel=1e-6)


# ------------------------------------------------------------------ averaging


def test_rms_average_is_the_power_mean():
    a, b = (sp.compute_spectrum(trace(sine(10_000.0, v))) for v in (1.0, 3.0))
    k = round(10_000 / a.df)
    average = sp.SpectrumAverager("rms", 8)
    average.add(a)
    result = average.add(b)
    assert result.averages == 2
    assert result.rms[k] == pytest.approx(math.sqrt((0.5 + 4.5) / 2))


def test_exponential_average_and_continuation_of_rms():
    a, b = (sp.compute_spectrum(trace(sine(10_000.0, v))) for v in (1.0, 2.0))
    k = round(10_000 / a.df)
    exponential = sp.SpectrumAverager("exponential", 3)  # weight 1/2
    exponential.add(a)
    assert exponential.add(b).rms[k] ** 2 == pytest.approx(0.5 * 0.5 + 0.5 * 2.0)
    rms = sp.SpectrumAverager("rms", 2)
    for s in (a, a, b):
        result = rms.add(s)
    assert result.rms[k] ** 2 == pytest.approx(0.5 + (2.0 - 0.5) / 2)


def test_peak_hold_and_reset_on_grid_change():
    hold = sp.SpectrumAverager("peak_hold")
    hold.add(sp.compute_spectrum(trace(sine(10_000.0, 2.0))))
    result = hold.add(sp.compute_spectrum(trace(sine(30_000.0, 1.0))))
    assert result.rms[round(10_000 / result.df)] == pytest.approx(math.sqrt(2))
    assert result.rms[round(30_000 / result.df)] == pytest.approx(math.sqrt(0.5))
    other = hold.add(sp.compute_spectrum(trace(sine(30_000.0, 1.0, n=10_000))))
    assert other.averages == 1 and len(other) == 5001
    hold.configure("rms", 4)
    assert hold.frames == 0


def test_averager_off_passes_through():
    s = sp.compute_spectrum(trace(sine(1000.0)))
    assert sp.SpectrumAverager("off").add(s) is s
    assert sp.SpectrumAverager("nonsense").add(s) is s


# ------------------------------------------------------------------ peaks


@pytest.mark.parametrize("key", list(sp.WINDOWS))
@pytest.mark.parametrize("fraction", [0.0, 0.13, 0.37, 0.5, 0.81])
def test_peak_is_interpolated_exactly(key, fraction):
    f = (400 + fraction) * FS / 20_000
    s = sp.compute_spectrum(trace(sine(f, 1.5)), SpectrumSettings(window=key))
    peak = sp.find_peaks(s, 1)[0]
    assert peak.frequency == pytest.approx(f, abs=0.01 * s.df)
    assert peak.rms == pytest.approx(1.5 / math.sqrt(2), rel=2e-3)
    assert peak.level == pytest.approx(20 * math.log10(1.5 / math.sqrt(2)), abs=0.02)


def test_peak_table_finds_the_tones_and_no_side_lobes():
    y = sine(10_010.0, 1.0) + sine(23_456.0, 0.1) + sine(99_999.0, 0.01)
    for key in ("rectangular", "hann", "blackman-harris"):
        peaks = sp.find_peaks(sp.compute_spectrum(trace(y), SpectrumSettings(window=key)), 10, -45.0)
        assert [round(p.frequency / 100) for p in peaks] == [100, 235, 1000], key
        np.testing.assert_allclose([p.rms * math.sqrt(2) for p in peaks], [1, 0.1, 0.01], rtol=0.05)


def test_peak_threshold_count_and_range():
    s = sp.compute_spectrum(trace(sine(10_000.0, 1.0) + sine(50_000.0, 0.5) + sine(200_000.0, 0.25)))
    assert len(sp.find_peaks(s, 2)) == 2
    assert len(sp.find_peaks(s, 10, -10.0)) == 2  # -3, -9 and -15 dBV
    assert len(sp.find_peaks(s, 10, -10.0, units="dBc")) == 2  # 0, -6, -12 dBc
    assert [round(p.frequency) for p in sp.find_peaks(s, 10, f_min=20_000, f_max=100_000)] == [50_000]
    assert sp.find_peaks(s, 0) == []


def test_no_peaks_in_silence():
    assert sp.find_peaks(sp.compute_spectrum(trace(np.zeros(1000)))) == []


def test_peak_near_the_edges_of_the_spectrum():
    for f in (100.0, FS / 2 - 100.0):
        s = sp.compute_spectrum(trace(sine(f)))
        assert sp.find_peaks(s, 1)[0].frequency == pytest.approx(f, abs=2 * s.df)


# ------------------------------------------------------------------ quality


@pytest.mark.parametrize("key", ["blackman-harris", "nuttall", "kaiser", "flattop", "hann"])
def test_known_distortion(key):
    f = 1000.37
    y = sine(f, 1.0) + sine(2 * f, 0.01) + sine(3 * f, 0.02)
    q = sp.quality(sp.compute_spectrum(trace(y), SpectrumSettings(window=key)))
    assert q.fundamental_hz == pytest.approx(f, abs=0.1)
    assert q.fundamental_rms == pytest.approx(math.sqrt(0.5), rel=1e-3)
    assert q.thd_percent == pytest.approx(100 * math.hypot(0.01, 0.02), rel=0.01)
    assert q.thd_db == pytest.approx(20 * math.log10(math.hypot(0.01, 0.02)), abs=0.1)
    assert q.sfdr_db == pytest.approx(33.98, abs=0.1)
    assert q.spur_hz == pytest.approx(3 * f, abs=1)
    assert q.sinad_db == pytest.approx(-q.thd_db, abs=0.1)
    assert [h.order for h in q.harmonics] == list(range(1, 11))
    assert q.harmonics[2].percent == pytest.approx(2.0, rel=0.01)
    assert q.harmonics[2].level_dbc == pytest.approx(-33.98, abs=0.1)


@pytest.mark.parametrize("key", ["hann", "blackman-harris", "flattop", "kaiser"])
def test_snr_of_a_noisy_sine(key):
    y = sine(1000.37) + np.random.default_rng(7).normal(0, 0.01, 20_000)
    q = sp.quality(sp.compute_spectrum(trace(y), SpectrumSettings(window=key)))
    assert q.snr_db == pytest.approx(10 * math.log10(0.5 / 1e-4), abs=0.2)  # 36.99 dB
    assert q.sinad_db == pytest.approx(36.99, abs=0.2)
    assert q.noise_rms == pytest.approx(0.01, rel=0.03)
    assert q.noise_density == pytest.approx(0.01 / math.sqrt(FS / 2), rel=0.03)
    assert q.enob == pytest.approx((36.99 - 1.76) / 6.02, abs=0.04)
    assert q.thd_db < -60  # a clean sine must not read distortion because of noise
    assert q.total_rms == pytest.approx(math.sqrt(0.5 + 1e-4), rel=1e-3)


def test_ideal_eight_bit_converter():
    """Quantisation theory: SNR = 6.02 N + 1.76 dB = 49.9 dB, ENOB = 8."""
    y = np.round(127.49 * np.sin(2 * np.pi * 9973.0 * np.arange(65_536) / FS))
    q = sp.quality(sp.compute_spectrum(trace(y), SpectrumSettings(window="blackman-harris")))
    assert q.sinad_db == pytest.approx(49.9, abs=0.3)
    assert q.enob == pytest.approx(8.0, abs=0.05)


def test_enob_with_full_scale_correction():
    rng = np.random.default_rng(1)
    y = sine(1000.0, 0.5) + rng.normal(0, 1e-3, 20_000)
    s = sp.compute_spectrum(trace(y), SpectrumSettings(window="blackman-harris"))
    # A sine at half scale loses one bit against the full-scale figure.
    assert sp.quality(s, full_scale_vpp=2.0).enob - sp.quality(s).enob == pytest.approx(1.0, abs=0.01)


def test_clean_sine_is_limited_by_the_window_only():
    q = sp.trace_quality(trace(sine(1000.37)))
    assert q.sinad_db > 120 and q.thd_db < -120
    assert q.reason == ""


def test_harmonics_fold_at_nyquist():
    f = 180_000.0  # 3 f = 540 kHz shows up at 460 kHz
    y = sine(f) + 0.05 * np.sin(2 * np.pi * 3 * f * np.arange(20_000) / FS)
    q = sp.trace_quality(trace(y))
    third = next(h for h in q.harmonics if h.order == 3)
    assert third.aliased and third.frequency == pytest.approx(460_000, abs=1)
    assert third.percent == pytest.approx(5.0, rel=0.01)


def test_band_limit_excludes_noise_and_spurs():
    y = sine(1000.0) + sine(300_000.0, 0.1)
    s = sp.compute_spectrum(trace(y), SpectrumSettings(window="blackman-harris"))
    assert sp.quality(s).sinad_db == pytest.approx(20, abs=0.1)
    assert sp.quality(s, f_max=20_000).sinad_db > 100


def test_quality_reports_why_it_cannot_measure():
    flat = sp.quality(sp.compute_spectrum(trace(np.ones(1000))))
    assert "no AC" in flat.reason and math.isnan(flat.snr_db)
    few = sp.trace_quality(trace(sine(100.0, n=20_000)))  # 2 periods
    assert "periods" in few.reason and math.isnan(few.thd_db)


def test_dc_does_not_count():
    y = sine(1000.37) + 100.0
    s = sp.compute_spectrum(trace(y), SpectrumSettings(window="blackman-harris"), remove_mean=False)
    assert sp.quality(s).sinad_db > 100
    assert sp.quality(s).fundamental_hz == pytest.approx(1000.37, abs=0.1)
    assert sp.find_peaks(s, 1)[0].frequency == pytest.approx(1000.37, abs=0.1)


def test_harmonic_table_of_a_square_wave():
    f = FS / 200
    y = np.sign(np.sin(2 * np.pi * f * (np.arange(20_000) + 0.5) / FS))
    table = sp.harmonic_table(sp.compute_spectrum(trace(y), SpectrumSettings(window="blackman-harris")), 9)
    for h in table:
        if h.order % 2:
            # Fourier series of a sampled square wave: 1 / (N/2 sin(pi k / N)).
            expected = math.sin(math.pi / 200) / math.sin(math.pi * h.order / 200)
            assert h.percent == pytest.approx(100 * expected, rel=1e-3)
        else:
            assert h.percent < 1e-3


# ------------------------------------------------------------------ display


def test_decimation_keeps_a_single_line():
    x = np.arange(500_001) * 1.0
    y = np.full(500_001, -100.0)
    y[123_457] = -3.0
    y[300_000] = -140.0
    dx, dy = sp.decimate_curve(x, y, 1000)
    assert len(dx) <= 2002
    assert (dx[np.argmax(dy)], dy.max()) == (123_457.0, -3.0)
    assert dy.min() == -140.0
    assert np.all(np.diff(dx) > 0)


def test_logarithmic_decimation():
    x = np.arange(100_001) * 1.0
    y = np.zeros(100_001)
    y[[3, 77_777]] = 5.0
    dx, dy = sp.decimate_curve(x, y, 500, x_start=1.0, log_x=True)
    assert dx[0] > 0
    assert set(dx[dy == 5.0]) == {3.0, 77_777.0}
    assert len(dx) <= 1002


def test_decimation_of_short_and_empty_curves():
    x = np.arange(10.0)
    np.testing.assert_array_equal(sp.decimate_curve(x, x, 100)[0], x)
    assert len(sp.decimate_curve(np.empty(0), np.empty(0), 100)[0]) == 0
    dx, _ = sp.decimate_curve(x, x, 100, x_start=3.5, x_stop=5.5)
    np.testing.assert_array_equal(dx, [3, 4, 5, 6])  # one neighbour on each side


def test_display_curve_range():
    s = sp.compute_spectrum(trace(sine(40_000.0, n=200_000)))
    f, level = sp.display_curve(s, 800, f_start=30_000, f_stop=50_000)
    assert f[0] == pytest.approx(30_000, abs=2 * s.df) and f[-1] == pytest.approx(50_000, abs=2 * s.df)
    assert level.max() == pytest.approx(-3.01, abs=0.01)


# ------------------------------------------------------------------ spectrogram


def test_spectrogram_follows_a_frequency_step():
    y = np.concatenate([sine(50_000.0, 1.0, 50_000), sine(200_000.0, 0.5, 50_000)])
    g = sp.spectrogram(trace(y, t0=-0.05), 1000)
    strongest = g.freq[np.argmax(g.rms, axis=0)]
    assert np.all(strongest[g.times < -0.001] == 50_000)
    assert np.all(strongest[g.times > 0.001] == 200_000)
    assert g.db()[:, 3].max() == pytest.approx(-3.01, abs=0.01)
    assert g.db()[:, -3].max() == pytest.approx(-9.03, abs=0.01)
    assert g.times[0] == pytest.approx(-0.05 + 499.5e-6)


def test_spectrogram_size_is_bounded():
    g = sp.spectrogram(trace(np.zeros(1_000_000, np.float32)), max_columns=300)
    assert g.rms.shape[1] == 300 and g.rms.dtype == np.float32
    assert sp.spectrogram(trace(np.zeros(3))).rms.size == 0
    assert sp.spectrogram(trace(np.zeros(100)), 5000, overlap=7.0).rms.shape[0] == 51


def test_waterfall_scrolls_and_restarts():
    w = sp.Waterfall(rows=4, bins=100)
    for f in (100_000.0, 200_000.0, 300_000.0):
        w.add(sp.compute_spectrum(trace(sine(f))))
    image = w.image
    assert image.shape == (4, 100) and len(w) == 3
    assert [int(np.nanargmax(row)) for row in image[:3]] == [60, 40, 20]
    assert np.isnan(image[3]).all()
    assert np.nanmax(image) == pytest.approx(-3.01, abs=0.01)  # narrow lines keep their level
    w.add(sp.compute_spectrum(trace(sine(1000.0))), f_stop=10_000)
    assert len(w) == 1 and w.frequency_range == (0.0, 10_000)


def test_waterfall_with_more_columns_than_bins():
    w = sp.Waterfall(rows=2, bins=500)
    w.add(sp.compute_spectrum(trace(sine(250_000.0, n=100))))
    row = w.image[0]
    assert np.isfinite(row).all()
    assert abs(int(np.argmax(row)) - 250) <= 1
