# SPDX-License-Identifier: GPL-3.0-or-later
"""Analog to logic conversion, bit-rate estimation and the shared decoder helpers."""

import importlib
import math
import time
import warnings

import numpy as np
import pytest

from scopestudio import decoders
from scopestudio.core.types import DecoderSettings, Trace
from scopestudio.decoders import logic
from scopestudio.decoders.base import Annotation, LogicSignal, Option


def trace(y, dt=1e-6, t0=0.0, lsb=0.0):
    return Trace("CH1", np.asarray(y), dt, t0, lsb=lsb)


def random_bits(n, seed=0):
    return np.random.default_rng(seed).integers(0, 2, n)


# ---------------------------------------------------------------- edges


def test_edge_times_are_interpolated():
    """A trapezoid with known crossings: ramps from 0 to 4 V over ten samples."""
    x = np.array([0, 100, 110, 200, 210, 300]) + 0.37
    y = np.interp(np.arange(301), x, [0, 0, 4, 4, 0, 0])
    signal = logic.to_logic(trace(y, dt=1e-7, t0=-1e-5), threshold=1.0, hysteresis=0.4)
    assert signal.initial is False
    # 1.0 V is a quarter up the rising ramp and three quarters down the falling one.
    expected = -1e-5 + (np.array([102.5, 207.5]) + 0.37) * 1e-7
    assert signal.edges == pytest.approx(expected, abs=1e-12)
    assert signal.t_start == -1e-5 and signal.t_stop == pytest.approx(-1e-5 + 300e-7)
    assert signal.rising == pytest.approx(expected[:1]) and signal.falling == pytest.approx(expected[1:])


def test_noise_does_not_create_edges_but_a_slow_ramp_does_once():
    rng = np.random.default_rng(1)
    y = np.concatenate([np.zeros(500), np.linspace(0, 3.3, 1000), np.full(500, 3.3)])
    y += rng.normal(0, 0.08, y.size)
    signal = logic.to_logic(trace(y))
    assert signal.edges.size == 1
    assert signal.edges[0] == pytest.approx(1000e-6, abs=80e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
def test_every_transition_is_found(dtype):
    bits = random_bits(5000)
    y = (np.repeat(bits, 4) * 200).astype(dtype)
    before = y.copy()
    signal = logic.to_logic(trace(y))
    assert signal.initial == bool(bits[0])
    assert signal.edges / 1e-6 == pytest.approx((np.flatnonzero(np.diff(bits)) + 1) * 4 - 0.5, abs=1e-3)
    assert np.array_equal(y, before)


def test_runts_that_miss_the_hysteresis_band_are_ignored():
    y = np.zeros(1000)
    y[100:200] = 3.0
    y[300:310] = 1.6  # above the threshold, below the upper level
    y[400:500] = 3.0
    y[440:450] = 1.4
    assert logic.to_logic(trace(y), threshold=1.5, hysteresis=1.0).edges.size == 4


def test_nan_and_inf_samples():
    y = np.repeat(random_bits(200), 10) * 3.3
    clean = logic.to_logic(trace(y))
    y[[55, 56, 700]] = np.nan
    y[900] = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        signal = logic.to_logic(trace(y))
    assert abs(signal.edges.size - clean.edges.size) <= 2
    assert np.isfinite(signal.edges).all()


# ---------------------------------------------------------------- automatic threshold


@pytest.mark.parametrize(("low", "high"), [(0, 3.3), (0, 5), (-12, 12), (2.5, 3.5), (0, 0.4), (-1e-3, 1e-3)])
@pytest.mark.parametrize("duty", [0.02, 0.5, 0.98])
def test_threshold_is_in_the_middle(low, high, duty):
    rng = np.random.default_rng(3)
    y = np.where(rng.random(400) < duty, float(high), float(low)).repeat(20)
    y += rng.normal(0, 0.02 * (high - low), y.size)
    threshold, hysteresis = logic.auto_threshold(y)
    assert threshold == pytest.approx((low + high) / 2, abs=0.04 * (high - low))
    assert 0.1 * (high - low) < hysteresis < 0.55 * (high - low)


def test_overshoot_does_not_move_the_threshold():
    y = np.repeat(random_bits(500), 40) * 3.3
    edges = np.flatnonzero(np.diff(y)) + 1
    for k, amount in enumerate((0.9, -0.5, 0.25)):
        y[edges + k] += amount * np.sign(y[edges] - y[edges - 1]) * 3.3 / 1.5
    assert logic.auto_threshold(y)[0] == pytest.approx(1.65, abs=0.15)


def test_single_short_pulse_in_a_long_idle_record():
    rng = np.random.default_rng(4)
    y = rng.normal(0.02, 0.02, 2_000_000).astype(np.float32)
    y[1_234_567:1_234_572] = [3.6, 3.4, 3.3, 3.3, 3.2]
    signal = logic.to_logic(trace(y))
    assert signal.initial is False
    assert signal.edges / 1e-6 == pytest.approx([1_234_566.45, 1_234_571.5], abs=0.1)


def test_a_few_spikes_do_not_hide_the_signal():
    y = np.repeat(random_bits(500), 10) * 3.3
    y[[1000, 3000]] = -5.0
    assert logic.auto_threshold(y)[0] == pytest.approx(1.65, abs=0.1)


@pytest.mark.parametrize("n", [100, 1000, 100_000])
@pytest.mark.parametrize("level", [0.0, 3.3])
def test_noise_alone_has_no_edges(n, level):
    rng = np.random.default_rng(n)
    for _ in range(30):
        signal = logic.to_logic(trace(rng.normal(level, 0.03, n)))
        assert signal.edges.size == 0
        assert signal.initial == (level > 1)


def test_quantisation_noise_has_no_edges():
    """An idle 8-bit ADC toggles between neighbouring codes."""
    rng = np.random.default_rng(5)
    lsb = 0.04
    for sigma in (0.2, 0.5, 1.0):
        y = np.round(rng.normal(82.4, sigma, 5000)) * lsb
        assert logic.to_logic(trace(y, lsb=lsb)).edges.size == 0


@pytest.mark.parametrize("y", [[], [1.0], [2.0] * 100, [np.nan] * 10, [0.1 + 0.2, 0.3] * 20])
def test_degenerate_input(y):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        signal = logic.to_logic(trace(np.array(y, dtype=float)))
        assert all(math.isnan(v) for v in logic.auto_threshold(np.array(y, dtype=float)))
    assert signal.edges.size == 0
    assert signal.initial == (len(y) > 0 and y[0] > 0.8)


def test_analog_waveforms_are_sliced_at_the_centre():
    t = np.arange(10000)
    sine = 2.0 + np.sin(2 * np.pi * t / 500)
    assert logic.auto_threshold(sine)[0] == pytest.approx(2.0, abs=0.05)
    assert logic.to_logic(trace(sine)).edges.size in (39, 40)
    ramp = (t % 500) / 500
    assert logic.auto_threshold(ramp)[0] == pytest.approx(0.5, abs=0.05)


def test_user_threshold_near_a_level_still_works():
    y = np.repeat(random_bits(100), 10) * 5.0
    for threshold in (0.3, 4.8):
        assert logic.to_logic(trace(y), threshold).edges.size == np.count_nonzero(np.diff(y))
    assert logic.to_logic(trace(y), 7.0).edges.size == 0
    assert logic.to_logic(trace(y), 7.0).initial is False
    assert logic.to_logic(trace(y), -7.0).initial is True


def test_five_million_samples_are_fast():
    y = np.repeat(random_bits(500_000), 10) * 3.3
    y = (y + np.random.default_rng(0).normal(0, 0.05, y.size)).astype(np.float32)
    times = []
    for _ in range(5):
        start = time.process_time()
        signal = logic.to_logic(trace(y))
        times.append(time.process_time() - start)
    assert signal.edges.size > 200_000
    assert min(times) < 0.3  # CPU time; about 0.06 s on an idle machine


# ---------------------------------------------------------------- logic signal operations


def test_deglitch():
    edges = np.array([10, 20, 20.5, 30, 30.4, 30.8, 40, 40.1, 40.2, 40.3, 50])
    signal = LogicSignal(False, edges, 0, 100, 0.1)
    # one pulse vanishes; an odd group keeps its first edge; an even group vanishes
    assert logic.deglitch(signal, 1.0).edges.tolist() == [10, 30, 50]
    assert logic.deglitch(signal, 0.0) is signal


def test_pulses_and_crop():
    signal = LogicSignal(True, np.array([1.0, 2, 3, 4, 5]), 0, 10, 0.1)
    start, end = logic.pulses(signal, False)
    assert start.tolist() == [1, 3, 5] and end.tolist() == [2, 4, math.inf]
    start, end = logic.pulses(signal, True)
    assert start.tolist() == [2, 4] and end.tolist() == [3, 5]
    part = logic.crop(signal, 1.5, 4.5)
    assert part.edges.tolist() == [2, 3, 4] and part.initial is False
    assert (part.t_start, part.t_stop) == (1.5, 4.5)
    assert logic.crop(signal, 2.5, 99).initial is True


def test_word_starts():
    assert logic.word_starts(np.array([2, 20, 40]), np.array([2, 0, 3]), 8).tolist() == [2, 10, 40, 48, 56]


# ---------------------------------------------------------------- baud rate


def nrz(bits, samples_per_bit, phase=0.3):
    index = ((np.arange(int(len(bits) * samples_per_bit)) + phase) / samples_per_bit).astype(int)
    return np.asarray(bits)[np.minimum(index, len(bits) - 1)] * 3.3


@pytest.mark.parametrize("baud", [300, 9600, 31250, 115200, 921600, 1e6])
@pytest.mark.parametrize("samples_per_bit", [4, 4.6, 7.3, 50])
def test_estimate_baud(baud, samples_per_bit):
    y = nrz(random_bits(600, 7), samples_per_bit) + np.random.default_rng(0).normal(
        0, 0.03, int(600 * samples_per_bit)
    )
    assert logic.estimate_baud(logic.to_logic(trace(y, 1 / (baud * samples_per_bit)))) == baud


def test_unusual_rate_is_not_snapped():
    signal = logic.to_logic(trace(nrz(random_bits(600), 20), 1 / (20 * 87000)))
    assert logic.estimate_baud(signal) == pytest.approx(87000, rel=0.003)


@pytest.mark.parametrize("skew", [-0.35, 0.35])
def test_baud_with_unequal_high_and_low_times(skew):
    bits = random_bits(400, 2)
    edges = (np.flatnonzero(np.diff(bits)) + 1).astype(float)
    rising = bits[np.flatnonzero(np.diff(bits)) + 1] == 1
    edges[rising] += skew
    signal = LogicSignal(bool(bits[0]), edges / 9600, 0, 401 / 9600, 1e-7)
    assert logic.estimate_baud(signal) == 9600


def test_baud_with_glitches():
    bits = random_bits(2000, 3)
    y = nrz(bits, 20)
    y[np.random.default_rng(1).integers(0, y.size, 8)] = 1.65 * 2
    y[np.random.default_rng(2).integers(0, y.size, 8)] = 0
    assert logic.estimate_baud(logic.to_logic(trace(y, 1 / (20 * 19200)))) == 19200


def test_baud_without_data():
    empty = LogicSignal(True, np.empty(0), 0, 1, 1e-6)
    assert math.isnan(logic.estimate_baud(empty))
    assert math.isnan(logic.estimate_baud(LogicSignal(True, np.array([0.5]), 0, 1, 1e-6)))


def test_snap_rate():
    assert logic.snap_rate(9790) == 9600
    assert logic.snap_rate(9900) == 9900
    assert math.isnan(logic.snap_rate(math.nan)) and math.isnan(logic.snap_rate(-5))


# ---------------------------------------------------------------- options and text


def test_clean_options():
    options = (
        Option("f", "F", 1.5, minimum=0, maximum=10),
        Option("i", "I", 8, minimum=4, maximum=32),
        Option("b", "B", False),
        Option("c", "C", "x", ("x", "y")),
        Option("s", "S", 1.0, (1.0, 2.0)),
    )
    good = logic.clean_options(options, {"f": 3, "i": 9.0, "b": True, "c": "y", "s": 2, "unknown": 5})
    assert good == {"f": 3.0, "i": 9, "b": True, "c": "y", "s": 2.0}
    assert isinstance(good["i"], int) and isinstance(good["s"], float)
    bad = logic.clean_options(options, {"f": float("nan"), "i": "many", "b": "yes", "c": 3, "s": None})
    assert bad == {"f": 1.5, "i": 8, "b": False, "c": "x", "s": 1.0}
    assert logic.clean_options(options, {"f": 1e9, "i": -4})["f"] == 10
    assert logic.clean_options(options, {"i": -4})["i"] == 4


def test_format_value():
    assert logic.format_value(0x41, 8, "ascii") == ("A", "A")
    assert logic.format_value(10, 8, "ascii") == ("LF", "LF")
    assert logic.format_value(0xE9, 8, "ascii") == ("0xE9", "E9")
    assert logic.format_value(5, 9, "hex") == ("0x005", "005")
    assert logic.format_value(5, 8, "dec")[0] == "5"
    assert logic.format_value(5, 6, "bin") == ("0b000101", "000101")
    assert logic.format_sequence(b"Hi\r\n", 8, "ascii") == "Hi<CR><LF>"
    assert logic.format_sequence(range(100), 8, "hex", 3) == "00 01 02 \N{HORIZONTAL ELLIPSIS}"


def test_sort_annotations_removes_overlap():
    items = [
        Annotation(3, 5, "b", "b"),
        Annotation(1, 4, "a", "a"),
        Annotation(2, 9, "w", "w", row="warning"),
    ]
    result = logic.sort_annotations(items)
    assert [(a.kind, a.t_start, a.t_stop) for a in result] == [("a", 1, 3), ("w", 2, 9), ("b", 3, 5)]


# ---------------------------------------------------------------- package level


def uart_trace(data, name="CH1", baud=9600, sps=10):
    bits = [1] * 20
    for v in data:
        bits += [0, *(v >> i & 1 for i in range(8)), 1]
    return Trace(name, nrz(bits + [1] * 20, sps).astype(np.float32), 1 / (baud * sps))


def test_registry_is_complete_and_described():
    for module in decoders.MODULES:
        importlib.import_module(f"scopestudio.decoders.{module}")
    assert {"uart", "i2c", "spi", "can", "lin", "onewire", "midi", "dmx512", "modbus"} <= set(
        decoders.REGISTRY
    )
    assert [d.name for d in decoders.decoder_list()] == sorted(
        (d.name for d in decoders.REGISTRY.values()), key=str.lower
    )
    for cls in decoders.decoder_list():
        assert cls.name and cls.description and cls.lines and cls.trigger_events
        keys = [o.key for o in cls.options]
        assert len(keys) == len(set(keys))
        for option in cls.options:
            assert option.label
            assert isinstance(option.default, (bool, int, float, str))
            assert not option.choices or option.default in option.choices
            assert option.minimum is None or option.minimum <= option.default <= option.maximum


def test_run_decoder_with_defaults_and_explicit_sources():
    traces = {"CH1": uart_trace(b"ab"), "CH2": uart_trace(b"xyz", "CH2", 19200)}
    result = decoders.run_decoder(DecoderSettings(), traces)
    assert bytes(a.value for a in result if a.kind == "data") == b"ab"
    settings = DecoderSettings(sources={"tx": "CH1", "rx": "CH2", "bogus": "CH9"})
    result = decoders.run_decoder(settings, traces)
    assert bytes(a.value for a in result if a.row == "data") == b"ab"
    assert bytes(a.value for a in result if a.row == "data/rx") == b"xyz"
    rows = decoders.annotation_rows(result)
    assert rows == ["bits", "data", "frame", "bits/rx", "data/rx", "frame/rx"]


def test_run_decoder_threshold_applies_to_the_channel():
    traces = {"CH1": uart_trace(b"ab")}
    assert decoders.run_decoder(DecoderSettings(thresholds={"CH1": 1.0}), traces)
    assert decoders.run_decoder(DecoderSettings(thresholds={"CH1": 9.0}), traces) == []


def test_check_decoder_explains_problems():
    traces = {"CH1": uart_trace(b"ab")}
    assert decoders.check_decoder(DecoderSettings(), traces) == ""
    i2c = DecoderSettings(protocol="i2c")
    assert "SDA has no channel" in decoders.check_decoder(i2c, traces)
    assert decoders.run_decoder(i2c, traces) == []
    off = DecoderSettings(sources={"tx": "CH2"})
    assert "CH2, which is switched off" in decoders.check_decoder(off, traces)
    assert decoders.run_decoder(off, traces) == []
    unknown = DecoderSettings(protocol="nope")
    assert "Unknown" in decoders.check_decoder(unknown, traces)
    assert decoders.run_decoder(unknown, traces) == []
    assert decoders.run_decoder(DecoderSettings(enabled=False), traces) == []
    assert decoders.check_decoder(DecoderSettings(), {}) != ""


def test_assign_sources_prefers_required_lines():
    assert decoders.assign_sources("i2c", ["CH1", "CH2"]) == {"scl": "CH1", "sda": "CH2"}
    assert decoders.assign_sources("spi", ["CH1", "CH2"]) == {"clk": "CH1", "mosi": "CH2"}
    assert decoders.assign_sources("uart", ["CH1", "CH2"]) == {"tx": "CH1"}


def test_create_decoder():
    assert decoders.create_decoder("uart", {"baud": "9600"}).opt["baud"] == 9600.0
    with pytest.raises(ValueError, match="nope"):
        decoders.create_decoder("nope")
