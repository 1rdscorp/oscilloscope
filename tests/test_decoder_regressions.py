# SPDX-License-Identifier: GPL-3.0-or-later
"""Signals on which decoders once failed: idle inputs, few samples per bit, released lines, cut records."""

import json
import math

import numpy as np
import pytest

from scopestudio.core.types import DecoderSettings, SerialTriggerSettings, Trace, TriggerSettings, TriggerType
from scopestudio.decoders import check_decoder, run_decoder
from scopestudio.decoders.base import LogicSignal
from scopestudio.decoders.i2c import I2cDecoder
from scopestudio.decoders.i2s import I2sDecoder
from scopestudio.decoders.lin import LinDecoder, checksum, protected_id
from scopestudio.decoders.logic import auto_threshold, levels_missing, to_logic, unit_interval
from scopestudio.decoders.modbus import crc16
from scopestudio.trigger.conditioning import ConditionedSignal
from scopestudio.trigger.engine import TriggerInput, find_triggers
from scopestudio.trigger.serial import serial_search

LSB = 10 / 256


class Wave:
    """A logic line that is described piece by piece and then seen through an 8-bit converter."""

    def __init__(self, level=1):
        self.level, self.now = level, 0.0
        self.start, self.value = [0.0], [float(level)]

    def add(self, duration, level=None):
        if level is not None and level != self.level:
            self.level = level
            self.start.append(self.now)
            self.value.append(float(level))
        self.now += duration
        return self

    def bits(self, levels, bit):
        for level in levels:
            self.add(bit, level)
        return self

    def volts(self, rate, *, low=0.0, high=3.3, phase=0.0, rise=0.0, fall=0.0):
        """Samples in volts; ``rise`` and ``fall`` are RC time constants."""
        t = (np.arange(int(self.now * rate)) + phase) / rate
        start, value = np.array(self.start), np.array(self.value)
        index = np.searchsorted(start, t, side="right") - 1
        y = value[index]
        if rise or fall:
            reached = np.empty(len(value))  # level at the beginning of every piece
            reached[0] = value[0]
            for k, width in enumerate(np.diff(start)):
                tau = rise if value[k] > reached[k] else fall
                reached[k + 1] = value[k] + (reached[k] - value[k]) * (math.exp(-width / tau) if tau else 0)
            tau = np.where(value > reached, rise, fall)[index]
            with np.errstate(divide="ignore", invalid="ignore"):
                rest = np.where(tau > 0, np.exp(-(t - start[index]) / tau), 0.0)
            y = value[index] + (reached[index] - value[index]) * rest
        return low + (high - low) * y

    def logic(self, dt=1e-9):
        return LogicSignal(bool(self.value[0]), np.array(self.start[1:]), 0.0, self.now, dt)


def adc(volts, noise=0.4, seed=0):
    codes = np.round(volts / LSB + np.random.default_rng(seed).normal(0, noise, len(volts)))
    return (codes * LSB).astype(np.float32)


def trace(volts, rate, name="CH1", lsb=LSB, **kw):
    return Trace(name, adc(volts, **kw), 1 / rate, lsb=lsb)


def cut(source, start=0, stop=None):
    return Trace(source.name, source.y[start:stop], source.dt, start * source.dt, lsb=source.lsb)


def decode(protocol, sources, traces, **options):
    return run_decoder(DecoderSettings(protocol=protocol, options=options, sources=sources), traces)


def of(annotations, *kinds):
    return [a for a in annotations if a.kind in kinds]


def values(annotations, *kinds):
    return [a.value for a in of(annotations, *kinds)]


def errors(annotations):
    return [a.text for a in annotations if a.error]


def uart_bits(data, parity=None):
    out = []
    for v in data:
        bits = [v >> k & 1 for k in range(8)]
        out += [0, *bits, *([sum(bits) % 2] if parity == "even" else []), 1]
    return out


# ---------------------------------------------------------------- idle inputs


def idle_input(noise, n=20_000, seed=0):
    """A direct voltage somewhere between two codes, as an 8-bit converter reports it."""
    rng = np.random.default_rng(seed)
    return (np.round(84.5 + rng.random() + rng.normal(0, noise, n)) * LSB).astype(np.float32)


def serial_trigger(protocol, event, **kw):
    serial = SerialTriggerSettings(protocol=protocol, event=event, **kw)
    return TriggerSettings(type=TriggerType.SERIAL, source="CH1", serial=serial)


EVENTS = [
    ("uart", "data"), ("uart", "start"), ("i2c", "address"), ("i2c", "start"), ("spi", "data"),
    ("can", "error"), ("can", "sof"), ("lin", "break"), ("midi", "error"), ("modbus", "error"),
]  # fmt: skip


@pytest.mark.parametrize("noise", [0.1, 0.2, 0.3, 0.4, 0.5, 0.7])
def test_serial_trigger_ignores_the_noise_of_an_idle_line(noise):
    for seed in range(4):
        signals = {"CH1": idle_input(noise, seed=seed), "CH2": idle_input(noise, seed=100 + seed)}
        for protocol, event in EVENTS:
            data = TriggerInput(signals, 1e-6, {"CH1": 1.0, "CH2": 1.0})
            assert find_triggers(data, serial_trigger(protocol, event)).size == 0, (protocol, event)


def test_serial_trigger_knows_the_step_of_the_converter():
    """A slow drift over three codes is no noise, but no data either."""
    y = (np.round(80 + 1.4 * np.sin(np.arange(50_000) / 700)) * LSB).astype(np.float32)
    signals = {"CH1": ConditionedSignal(y, 1e-6)}
    settings = serial_trigger("uart", "start")
    assert serial_search(signals, 1e-6, settings)(y.size).size > 0
    assert serial_search(signals, 1e-6, settings, lsb={"CH1": LSB})(y.size).size == 0
    assert run_decoder(DecoderSettings(), {"CH1": Trace("CH1", y, 1e-6, lsb=LSB)}) == []


@pytest.mark.parametrize("noise", [0.1, 0.3, 0.7])
def test_serial_trigger_still_finds_the_first_byte_after_a_silence(noise):
    rate, bit = 1e6, 1 / 19200
    wave = Wave().add(0.2).bits(uart_bits(b"K"), bit).add(0.01)
    signals = {"CH1": ConditionedSignal(adc(wave.volts(rate), noise), 1 / rate)}
    search = serial_search(signals, 1 / rate, serial_trigger("uart", "data"), lsb={"CH1": LSB})
    assert search(signals["CH1"].size) / rate == pytest.approx([0.2 + 9 * bit], abs=0.2 * bit)


@pytest.mark.parametrize("noise", [0.1, 0.2, 0.3, 0.5])
def test_idle_math_trace_has_no_annotations(noise):
    """A calculated trace has no known converter step."""
    y = idle_input(noise, 200_000, 1) - idle_input(noise, 200_000, 2)
    traces = {"MATH1": Trace("MATH1", y, 1e-6)}
    for protocol, line in (("uart", "tx"), ("can", "can"), ("modbus", "bus"), ("dmx512", "dmx")):
        assert decode(protocol, {line: "MATH1"}, traces) == []


@pytest.mark.parametrize("samples_per_period", [2, 2.2, 2.5, 3, 4, 5, 7.3, 40])
def test_a_clean_clock_without_known_step_is_no_noise(samples_per_period):
    """Neighbouring samples of a clock with four samples per period are as unrelated as noise."""
    y = 3.3 * ((np.arange(20_000) / samples_per_period) % 1 < 0.5)
    threshold, hysteresis = auto_threshold(y)
    assert threshold == pytest.approx(1.65, abs=0.02) and hysteresis > 0.5
    y[2000:] = 0  # a burst in an idle record
    assert auto_threshold(y)[0] == pytest.approx(1.65, abs=0.02)


# ---------------------------------------------------------------- automatic baud rate


TEXT = b"Hello World, this is a test line\r\n" * 2


@pytest.mark.parametrize(
    ("baud", "rate"), [(57600, 200e3), (38400, 100e3), (28800, 100e3), (115200, 400e3), (9600, 25e3)]
)
def test_baud_rate_with_few_samples_per_bit(baud, rate):
    wave = Wave().add(30 / baud).bits(uart_bits(TEXT), 1 / baud).add(30 / baud)
    for k in range(12):
        source = trace(wave.volts(rate, phase=k / 12), rate, seed=k)
        found = decode("uart", {"tx": "CH1"}, {"CH1": source})
        assert bytes(values(found, "data")) == TEXT
        assert all(a.detail["baud"] == pytest.approx(baud) for a in of(found, "packet"))
        assert errors(found) == [] and of(found, "break") == []


@pytest.mark.parametrize("samples_per_bit", [2.3, 2.6, 2.8, 3.3, 3.47, 3.7, 4.4])
def test_unit_interval_is_a_mean_not_a_whole_number_of_samples(samples_per_bit):
    bits = np.random.default_rng(1).integers(0, 2, 600)
    index = (np.arange(int(600 * samples_per_bit)) / samples_per_bit).astype(int)
    signal = to_logic(Trace("CH1", 3.3 * bits[index], 1 / samples_per_bit))
    assert unit_interval(signal) == pytest.approx(1.0, rel=0.02)


@pytest.mark.parametrize("samples_per_bit", [3.47, 4.34, 8.68, 16.3])
@pytest.mark.parametrize("data", [b"\xff", b"\xff\xff"])
def test_a_single_start_bit_is_not_a_faster_rate(samples_per_bit, data):
    bit = 1 / 115200
    wave = Wave().add(30 * bit).bits(uart_bits(data), bit).add(30 * bit)
    for k in range(6):
        source = trace(wave.volts(samples_per_bit / bit, phase=k / 6), samples_per_bit / bit, seed=k)
        found = decode("uart", {"tx": "CH1"}, {"CH1": source})
        assert bytes(values(found, "data")) == data and errors(found) == []


def test_multiple_of_the_measured_rate_if_no_pulse_is_one_bit_long():
    wave = Wave().add(3e-3).bits(uart_bits(b"\xf0" * 20), 1 / 9600).add(3e-3)
    found = decode("uart", {"tx": "CH1"}, {"CH1": trace(wave.volts(1e5), 1e5)})
    assert bytes(values(found, "data")) == b"\xf0" * 20


@pytest.mark.parametrize("parity", [None, "even"])
def test_modbus_rate_with_few_samples_per_bit(parity):
    baud, rate = 57600, 200e3
    body = [17, 3, 0, 107, 0, 3]
    crc = crc16(body)
    frame = uart_bits([*body, crc & 255, crc >> 8], parity)
    wave = Wave().add(2e-3)
    for _ in range(3):
        wave.bits(frame, 1 / baud).add(5e-3)
    for k in range(6):
        found = decode("modbus", {"bus": "CH1"}, {"CH1": trace(wave.volts(rate, phase=k / 6), rate, seed=k)})
        assert [a.detail["crc_ok"] for a in of(found, "frame")] == [True] * 3 and errors(found) == []


# ---------------------------------------------------------------- lines that nobody drives


def rs485(idle, gap=20e-3, hold=2, rate=1e6):
    """A - B of ten Modbus frames with 19200 baud, 8E1, between which the bus rests at ``idle`` volts."""
    bit = 1 / 19200
    parts = [np.full(int(gap * rate), idle)]
    for k in range(5):
        for body in ([k + 1, 3, 0, 16, 0, 2], [k + 1, 3, 4, 0, k, 18, 52]):
            crc = crc16(body)
            bits = [1] * hold + uart_bits([*body, crc & 255, crc >> 8], "even") + [1] * hold
            wave = Wave().bits(bits, bit)
            parts += [wave.volts(rate, low=-2, high=2), np.full(int(gap * rate), idle)]
    return np.concatenate(parts), rate


@pytest.mark.parametrize("idle", [-0.3, -0.15, -0.05, 0.0, 0.05, 0.15, 0.3])
def test_modbus_on_a_bus_without_bias_resistors(idle):
    difference, rate = rs485(idle)
    traces = {
        "CH1": trace(2.5 + difference / 2, rate),
        "CH2": trace(2.5 - difference / 2, rate, "CH2", seed=1),
        "MATH1": Trace("MATH1", adc(2.5 + difference / 2) - adc(2.5 - difference / 2, seed=1), 1 / rate),
    }
    for channel in traces:
        found = decode("modbus", {"bus": channel}, traces, inverted=channel == "CH2")
        assert [a.detail["crc_ok"] for a in of(found, "frame")] == [True] * 10, channel
        assert errors(found) == [], channel


@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("data", [b"\xff" * 10, b"\x00" * 10, b"U\xaa"])
def test_released_line_whatever_level_dominates(inverted, data):
    """The driver of a single short message may hold the line for a long time afterwards."""
    rate, bit = 2e6, 1 / 115200
    parts = [np.full(20_000, 0.02)]
    for _ in range(4):
        wave = Wave().bits([*uart_bits(data), *[1] * 200], bit)
        parts += [wave.volts(rate, low=-2, high=2), np.full(20_000, 0.02)]
    y = np.concatenate(parts) * (-1 if inverted else 1)
    found = decode("uart", {"tx": "CH1"}, {"CH1": trace(y, rate)}, baud=115200.0, inverted=inverted)
    assert bytes(values(found, "data")) == data * 4 and errors(found) == []


@pytest.mark.parametrize("floating", [0.0, 1.2, 1.5, 1.65, 1.8, 2.2, 3.3])
def test_spi_with_a_data_line_that_floats_between_transfers(floating):
    words = [0x9F, 0xEF, 0x40, 0x18]
    half = 0.5e-6
    clock, data = Wave(0), Wave(0)
    active = []
    for _ in range(4):
        clock.add(100e-6, 0)
        data.add(100e-6)
        begin = clock.now
        for word in words:
            for k in range(7, -1, -1):
                clock.add(half, 0).add(half, 1)
                data.add(2 * half, word >> k & 1)
        active.append((begin, clock.now))
    clock.add(100e-6, 0)
    data.add(100e-6)
    rate = 16e6
    y = data.volts(rate)
    t = np.arange(y.size) / rate
    y[~np.any([(t >= a) & (t < b) for a, b in active], axis=0)] = floating
    traces = {"CH1": trace(clock.volts(rate), rate), "CH2": trace(y, rate, "CH2", seed=1)}
    assert values(decode("spi", {"clk": "CH1", "miso": "CH2"}, traces), "data") == words * 4


def test_other_levels_between_the_two_are_no_released_line():
    bits = np.random.default_rng(0).integers(0, 2, 3000)
    # Ringing with a first undershoot of 40 %: 0 V is then far from the lower end of the range.
    y = np.repeat(bits, 8) * 3.3
    edges = np.flatnonzero(np.diff(y)) + 1
    step = np.sign(y[edges] - y[edges - 1]) * 3.3
    for k, share in enumerate((0.4, 0.4, 0.07, 0.07)):
        y[edges + k] += share * step
    assert auto_threshold(adc(y), LSB)[0] == pytest.approx(1.65, abs=0.2)
    # Every edge is sampled once at half its height.
    y = np.repeat(bits, 8) * 3.3
    y[edges] = 1.6
    assert auto_threshold(adc(y), LSB)[0] == pytest.approx(1.65, abs=0.1)


def test_check_decoder_says_that_there_are_no_logic_levels():
    rng = np.random.default_rng(0)
    # Four levels at random, most often the two inner ones.
    steps = np.repeat(rng.choice([-3, -1, 0, 1, 3], 4000, p=[0.03, 0.3, 0.34, 0.3, 0.03]), 12)
    analog = Trace("CH1", adc(steps * 0.5), 1e-6, lsb=LSB)
    assert math.isnan(auto_threshold(analog.y, LSB)[0]) and levels_missing(analog.y, LSB)
    good = Trace("CH2", adc(np.repeat(rng.integers(0, 2, 2000), 10) * 3.3), 1e-6, lsb=LSB)
    idle = Trace("CH2", idle_input(0.4), 1e-6, lsb=LSB)
    noise = Trace("CH2", rng.normal(0, 0.5, 20_000), 1e-6, lsb=LSB)
    uart = DecoderSettings(sources={"tx": "CH1"})
    problem = check_decoder(uart, {"CH1": analog})
    assert "no two logic levels found on CH1" in problem and "threshold by hand" in problem
    assert check_decoder(uart, ["CH1"]) == ""  # names alone say nothing about levels
    assert (
        check_decoder(DecoderSettings(sources={"tx": "CH1"}, thresholds={"CH1": 0.2}), {"CH1": analog}) == ""
    )
    for quiet in (good, idle, noise):
        assert check_decoder(DecoderSettings(sources={"tx": "CH2"}), {"CH2": quiet}) == ""
    # The second line of a UART may be missing, the clock of an SPI bus may not.
    traces = {"CH1": analog, "CH2": good}
    assert check_decoder(DecoderSettings(sources={"tx": "CH2", "rx": "CH1"}), traces) == ""
    assert "CH1" in check_decoder(
        DecoderSettings(protocol="spi", sources={"clk": "CH1", "mosi": "CH2"}), traces
    )
    assert "CH1" in check_decoder(
        DecoderSettings(protocol="spi", sources={"clk": "CH2", "miso": "CH1"}), traces
    )


# ---------------------------------------------------------------- I2C


class I2cMaster:
    """Bus signals with every time of UM10204 table 11 under control, in microseconds."""

    def __init__(self, *, hold, low, high, setup, idle, data_hold):
        self.scl, self.sda = Wave().add(1e-5), Wave().add(1e-5)
        self.hold, self.low, self.high = hold, low, high
        self.setup, self.idle, self.data_hold = setup, idle, data_hold

    def wait(self, us, scl=None, sda=None):
        self.scl.add(us * 1e-6, scl)
        self.sda.add(us * 1e-6, sda)

    def bit(self, value):
        self.wait(self.data_hold, 0)
        self.wait(self.low - self.data_hold, 0, value)
        self.wait(self.high, 1)

    def byte(self, value, nack=0):
        for k in range(7, -1, -1):
            self.bit(value >> k & 1)
        self.bit(nack)

    def start(self):
        self.wait(self.hold, 1, 0)

    def restart(self):
        self.bit(1)
        self.wait(self.setup - self.high, 1)
        self.start()

    def stop(self):
        self.bit(0)
        self.wait(self.setup - self.high, 1)
        self.wait(self.idle, 1, 1)


FAST = {"hold": 0.6, "low": 1.3, "high": 0.9, "setup": 0.9, "idle": 1.3, "data_hold": 0.1}
FAST_PLUS = {"hold": 0.26, "low": 0.5, "high": 0.26, "setup": 0.26, "idle": 0.5, "data_hold": 0.05}


@pytest.mark.parametrize("address", [0x3C, 0x48, 0x50, 0x68, 0x76])
@pytest.mark.parametrize(
    ("timing", "rate", "rise"), [(FAST, 2e6, 0.13e-6), (FAST, 2.4e6, 0.0), (FAST_PLUS, 5e6, 0.01e-6)]
)
def test_i2c_start_shorter_than_two_samples(address, timing, rate, rise):
    master = I2cMaster(**timing)
    for register in range(20):
        master.start()
        master.byte(address << 1)
        master.byte(register)
        master.restart()
        master.byte(address << 1 | 1)
        master.byte(0xA5, 1)
        master.stop()
    master.wait(5)
    options = {"rise": rise, "fall": 0.02e-6 if rise else 0.0, "phase": 0.3}
    traces = {
        "CH1": trace(master.scl.volts(rate, **options), rate),
        "CH2": trace(master.sda.volts(rate, **options), rate, "CH2", seed=1),
    }
    found = decode("i2c", {"scl": "CH1", "sda": "CH2"}, traces)
    assert values(found, "address") == [address] * 40
    assert errors(found) == []


def test_i2c_still_ignores_spikes_of_one_sample():
    dt = 0.125e-6
    master = I2cMaster(**FAST)
    master.start()
    for value in (0x50 << 1, 0x33, 0xF0):
        master.byte(value)
    master.stop()
    scl, sda = master.scl.logic(dt), master.sda.logic(dt)
    clean = I2cDecoder().decode({"scl": scl, "sda": sda})
    assert values(clean, "address") == [0x50] and errors(clean) == []
    highs = zip(scl.rising[1:].tolist(), scl.falling[1:].tolist(), strict=False)
    for begin, end in list(highs)[:20]:
        middle = (begin + end) / 2
        edges = np.sort(np.concatenate((sda.edges, [middle, middle + dt])))
        spiked = LogicSignal(sda.initial, edges, sda.t_start, sda.t_stop, dt)
        found = I2cDecoder().decode({"scl": scl, "sda": spiked})
        assert [(a.kind, a.value) for a in found] == [(a.kind, a.value) for a in clean]


# ---------------------------------------------------------------- I2S without word select


def i2s_slot(left, right, width, slot, first=0):
    """Clocks per slot that the decoder finds, and the sample values."""
    words = np.stack((left, right), axis=1).ravel().astype(np.int64) & ((1 << width) - 1)
    bits = (words[:, None] >> np.arange(width)[::-1]) & 1
    bits = np.pad(bits, ((0, 0), (0, slot - width))).ravel()[first:]
    clock = LogicSignal(False, np.arange(1, 2 * bits.size) * 0.5, 0.0, float(bits.size), 0.01)
    changes = np.flatnonzero(np.diff(bits)) + 1.0
    data = LogicSignal(bool(bits[0]), changes, 0.0, float(bits.size), 0.01)
    found = I2sDecoder(bits="off").decode({"sck": clock, "sd": data})
    (stream,) = of(found, "stream")
    assert "unknown" not in stream.text
    return stream.detail["slot"], [a.detail["signed"] for a in of(found, "data")]


def audio(seed, size=300):
    """Noise with most of its energy at low frequencies, peak 1."""
    steps = np.random.default_rng(seed).normal(size=size + 200)
    y = np.convolve(steps, 0.95 ** np.arange(200), "valid")[:size]
    return y / np.abs(y).max()


@pytest.mark.parametrize(("width", "slot"), [(16, 16), (16, 32), (24, 32), (32, 32), (24, 24)])
@pytest.mark.parametrize("content", ["mono", "stereo", "one channel silent"])
def test_i2s_slot_length_without_word_select(width, slot, content):
    full_scale = 2 ** (width - 1) - 1
    for k in range(8):
        left = audio(k)
        right = {"mono": left, "stereo": 0.5 * left + 0.5 * audio(100 + k)}.get(content, 0 * left)
        for level in (0.8, 0.05):
            samples = [np.round(level * full_scale * y) for y in (left, right)]
            found, _ = i2s_slot(*samples, width, slot, first=(k * 11) % (2 * slot))
            assert found == slot


def test_i2s_mono_tone_in_long_slots():
    tone = np.round(12000 * np.sin(2 * np.pi * np.arange(300) / 48 + 0.4))
    for first in range(0, 64, 4):
        slot, found = i2s_slot(tone, tone, 16, 32, first)
        assert slot == 32
        sent = np.repeat(tone, 2).astype(int).tolist()
        shown = [v >> 16 for v in found]
        assert any(shown == sent[k : k + len(shown)] for k in range(3))


# ---------------------------------------------------------------- CAN


def crc(bits, width, polynomial, start=0):
    register = start
    for b in bits:
        carry = register >> (width - 1) & 1
        register = (register << 1) & ((1 << width) - 1)
        if carry ^ b:
            register ^= polynomial
    return register


def number(value, width):
    return [value >> k & 1 for k in range(width - 1, -1, -1)]


def stuffed(bits):
    out, run, last = [], 0, None
    for b in bits:
        run = run + 1 if b == last else 1
        out.append(b)
        last = b
        if run == 5:
            last = 1 - b
            out.append(last)
            run = 1
    return out


def can_frame(identifier, data):
    bits = [0, *number(identifier, 11), 0, 0, 0, *number(len(data), 4)]
    for v in data:
        bits += number(v, 8)
    return [*stuffed(bits + number(crc(bits, 15, 0x4599), 15)), 1, 0, 1, *[1] * 7]


def test_can_record_that_starts_inside_a_frame():
    bit, rate = 2e-6, 8e6
    wave = Wave().add(20 * bit)
    first = wave.now
    for identifier, data in (
        (0x2AD, b"\x10\x7c\x20\x3e\x00\xf8\x11\x84"),
        (0x1C9, b"\1\2\3\4"),
        (0x365, b"\xaaU"),
    ):
        wave.bits(can_frame(identifier, data), bit).add(3 * bit)
    wave.add(20 * bit)
    whole = trace(wave.volts(rate), rate)
    assert values(decode("can", {"can": "CH1"}, {"CH1": whole}), "frame") == [0x2AD, 0x1C9, 0x365]
    for k in range(int(first * rate) + 8, int((first + 100 * bit) * rate), 3):
        found = decode("can", {"can": "CH1"}, {"CH1": cut(whole, k)})
        assert errors(found) == [], k
        assert values(found, "frame") == [0x1C9, 0x365], k


def fd_wave(wave, identifier, data, bit, fast, sample_point, fast_sample_point, esi):
    """CAN FD frame with 8 or 16 data bytes and a bit-rate switch at the sample points."""
    head = [0, *number(identifier, 11), 0, 0, 1, 0, 1]
    tail = [esi, *number({8: 8, 16: 10}[len(data)], 4)]
    for v in data:
        tail += number(v, 8)
    slow = len(stuffed(head))
    whole = stuffed(head + tail)
    if len(whole) - len(stuffed(head + tail[:-1])) == 2:
        whole.pop()  # the first fixed stuff bit takes the place of a stuff bit
    count = (len(whole) - len(head + tail)) % 8
    gray = number(count ^ count >> 1, 3)
    gray.append(sum(gray) % 2)
    rest = gray + number(crc(whole + gray, 17, 0x1685B, 1 << 16), 17)
    for k, b in enumerate(rest):
        if k % 4 == 0:
            whole.append(1 - whole[-1])
        whole.append(b)
    wave.bits(whole[: slow - 1], bit)
    wave.add(sample_point * bit + (1 - fast_sample_point) * fast, 1)
    wave.bits(whole[slow:], fast)
    wave.add(fast_sample_point * fast + (1 - sample_point) * bit, 1)
    wave.bits([0, 1, *[1] * 7], bit)


@pytest.mark.parametrize("esi", [0, 1])
@pytest.mark.parametrize("rates", [(500e3, 2e6), (500e3, 4e6), (500e3, 5e6), (250e3, 2e6), (500e3, 8e6)])
def test_can_fd_with_any_sample_point(rates, esi):
    bit, fast = 1 / rates[0], 1 / rates[1]
    rng = np.random.default_rng(3)
    for points in ((0.8, 0.8), (0.875, 0.75), (0.875, 0.875), (0.75, 0.75), (0.7, 0.7), (0.6, 0.8)):
        wave = Wave().add(20 * bit)
        sent = [bytes(rng.integers(0, 256, n).tolist()) for n in (8, 16, 16)]
        for k, data in enumerate(sent):
            fd_wave(wave, 0x123 + k, data, bit, fast, *points, esi)
            wave.add(4 * bit)
        wave.add(30 * bit)
        found = decode("can", {"can": "CH1"}, {"CH1": trace(wave.volts(48e6), 48e6)})
        assert [bytes(a.detail["data"]) for a in of(found, "frame")] == sent, points
        assert errors(found) == [], points
        assert values(found, "esi") == [esi] * 3


def test_can_fd_details_are_plain_python_types():
    wave = Wave().add(1e-4)
    fd_wave(wave, 0x123, bytes(8), 2e-6, 0.5e-6, 0.8, 0.8, 0)
    wave.add(1e-4)
    found = decode("can", {"can": "CH1"}, {"CH1": trace(wave.volts(24e6), 24e6)})
    (frame,) = of(found, "frame")
    assert json.loads(json.dumps(frame.detail)) == frame.detail and frame.detail["ack"] is True


# ---------------------------------------------------------------- Manchester


@pytest.mark.parametrize("code", ["IEEE 802.3", "Biphase mark"])
@pytest.mark.parametrize("samples_per_bit", [4, 4.2, 4.4, 4.6, 4.8, 5.4, 6.6])
def test_manchester_bit_rate_with_few_samples(code, samples_per_bit):
    bit = 1e-6
    data = np.random.default_rng(5).integers(0, 256, 30).tolist()
    bits = [1, 0] * 8 + [1, 1] + [v >> k & 1 for v in data for k in range(7, -1, -1)] + [1, 0, 1]
    wave = Wave(0).add(20 * bit)
    for b in bits:
        if code == "IEEE 802.3":
            wave.add(bit / 2, 1 - b).add(bit / 2, b)
        else:
            wave.add(bit / 2, 1 - wave.level).add(bit / 2, 1 - wave.level if b else wave.level)
    wave.add(20 * bit)
    rate = samples_per_bit / bit
    for k in range(6):
        source = trace(wave.volts(rate, phase=k / 6), rate, seed=k)
        found = decode("manchester", {"data": "CH1"}, {"CH1": source}, code=code, sync="101011")
        assert values(found, "data")[:30] == data


# ---------------------------------------------------------------- LIN


def lin_frame(wave, identifier, data, bit):
    pid = protected_id(identifier)
    wave.add(13 * bit, 0).add(bit, 1)
    # Diagnostic frames always have the classic checksum.
    return wave.bits(uart_bits([0x55, pid, *data, checksum(data, None if identifier == 0x3C else pid)]), bit)


@pytest.mark.parametrize("bits", [0, 5, 8.6, 9, 9.6, 10, 10.4, 10.6, 12, 15])
def test_lin_record_that_ends_in_the_next_break(bits):
    bit, rate = 1 / 19200, 1e6
    for data in ([0x3B, 0xB6, 0xD5, 0x68], list(range(1, 9))):
        wave = lin_frame(Wave().add(10 * bit), 0x25, data, bit).add(3 * bit)
        end = wave.now
        wave.add(13 * bit, 0).add(5 * bit, 1)
        source = cut(trace(wave.volts(rate), rate), 0, int((end + bits * bit) * rate))
        found = decode("lin", {"lin": "CH1"}, {"CH1": source})
        (frame,) = of(found, "frame")
        assert frame.detail["data"] == data and frame.detail["checksum_ok"]
        assert errors(found) == []


def test_dmx_record_that_ends_in_the_next_break():
    bit, rate = 4e-6, 4e6
    slots = [10, 20, 30, 40]
    wave = Wave().add(1e-4).add(1e-4, 0).add(12e-6, 1)
    for v in (0, *slots):
        wave.bits([*uart_bits([v]), 1], bit)
    end = wave.now
    wave.add(1e-4, 0).add(1e-4, 1)
    whole = trace(wave.volts(rate), rate)
    for bits in np.arange(0, 24, 0.5):
        source = cut(whole, 0, int((end + bits * bit) * rate))
        found = decode("dmx512", {"dmx": "CH1"}, {"CH1": source})
        assert values(found, "slot") == slots and errors(found) == [], bits


@pytest.mark.parametrize("pulse", [260e-6, 600e-6, 1e-3, 5e-3])
def test_lin_wake_up_is_no_error(pulse):
    bit, rate = 1 / 19200, 2e5
    wave = lin_frame(Wave().add(1e-3), 0x3C, [0, *[0xFF] * 7], bit)  # go to sleep
    wave.add(0.15, 1).add(pulse, 0).add(0.15, 1)
    lin_frame(wave, 0x12, [1, 2, 3], bit).add(5e-3, 1)
    source = {"CH1": trace(wave.volts(rate), rate)}
    found = decode("lin", {"lin": "CH1"}, source)
    (wake_up,) = of(found, "wakeup")
    assert wake_up.detail["duration"] == pytest.approx(pulse, abs=3 / rate) and not wake_up.error
    assert len(of(found, "break")) == 2
    assert [a.detail["data"] for a in of(found, "frame")] == [[0, *[0xFF] * 7], [1, 2, 3]]
    assert errors(found) == []


def test_lin_wake_up_at_the_start_of_the_record():
    bit, rate = 1 / 19200, 1e6
    wave = lin_frame(Wave().add(5e-3).add(1e-3, 0).add(0.05, 1), 0x12, [1, 2, 3], bit).add(5e-3)
    found = decode("lin", {"lin": "CH1"}, {"CH1": trace(wave.volts(rate), rate)})
    assert len(of(found, "wakeup")) == 1 and errors(found) == []


def test_lin_break_without_sync_field_is_still_an_error():
    bit, rate = 1 / 19200, 1e6
    wave = lin_frame(Wave().add(1e-3), 0x12, [1, 2, 3], bit).add(0.01).add(13 * bit, 0).add(0.02, 1)
    lin_frame(wave, 0x12, [1, 2, 3], bit).add(5e-3)
    found = decode("lin", {"lin": "CH1"}, {"CH1": trace(wave.volts(rate), rate)})
    assert errors(found) == ["No sync field after the break"] and of(found, "wakeup") == []


def test_lin_without_a_single_pulse():
    spike = LogicSignal(True, np.array([1.0, 1.0 + 1e-7]), 0.0, 2.0, 1e-7)
    assert LinDecoder(baud=19200.0).decode({"lin": spike}) == []


# ---------------------------------------------------------------- records that end inside a character


def test_uart_does_not_guess_what_a_low_line_becomes():
    bit = 1 / 9600
    wave = Wave().add(5e-3).bits(uart_bits(b"A"), bit).add(2 * bit)
    start = wave.now
    wave.add(12 * bit, 0).add(5 * bit, 1)
    whole = trace(wave.volts(1e5), 1e5)
    for bits, breaks in ((8.7, 0), (9.3, 0), (9.8, 1), (11, 1)):
        source = cut(whole, 0, int((start + bits * bit) * 1e5))
        found = decode("uart", {"tx": "CH1"}, {"CH1": source}, baud=9600.0)
        assert values(found, "data") == [0x41] and len(of(found, "break")) == breaks


def test_modbus_parity_does_not_depend_on_where_the_record_ends():
    rate, bit = 1.2e5, 1 / 19200
    wave = Wave().add(5 * bit)
    for register in (27, 34, 79):
        body = [16, 3, 0, register, 0, 2]
        c = crc16(body)
        wave.bits(uart_bits([*body, c & 255, c >> 8], "even"), bit).add(50 * bit)
    whole = trace(wave.volts(rate), rate)
    end = whole.y.size - int(48 * bit * rate)
    for stop in range(end - int(16 * bit * rate), end):
        found = decode("modbus", {"bus": "CH1"}, {"CH1": cut(whole, 0, stop)}, baud=19200.0)
        assert errors(found) == [], stop


# ---------------------------------------------------------------- PS/2


class Ps2Bus:
    def __init__(self):
        self.period = 80e-6
        self.clock, self.data = Wave().add(1e-3), Wave().add(1e-3)

    def wait(self, duration, clock=None, data=None):
        self.clock.add(duration, clock)
        self.data.add(duration, data)

    def device(self, value, pause=3e-3):
        bits = [value >> k & 1 for k in range(8)]
        for b in [0, *bits, 1 - sum(bits) % 2, 1]:
            self.wait(self.period / 4, 1, b)
            self.wait(self.period / 2, 0)
            self.wait(self.period / 4, 1)
        self.wait(pause, 1, 1)

    def host(self, value, pause=3e-3):
        self.wait(110e-6, 0)
        self.wait(5e-6, 0, 0)
        self.wait(200e-6, 1)
        bits = [value >> k & 1 for k in range(8)]
        for b in [*bits, 1 - sum(bits) % 2, 1]:
            self.wait(self.period / 8, 0)
            self.wait(3 * self.period / 8, 0, b)
            self.wait(self.period / 2, 1)
        self.wait(self.period / 8, 1, 0)
        self.wait(self.period / 2, 0)
        self.wait(self.period / 8, 1)
        self.wait(pause, 1, 1)

    def traces(self, rate=2e5):
        return {
            "CH1": trace(self.clock.volts(rate, high=5), rate),
            "CH2": trace(self.data.volts(rate, high=5), rate, "CH2", seed=1),
        }


def ps2(traces):
    found = decode("ps2", {"clk": "CH1", "data": "CH2"}, traces)
    return [(a.kind, a.value) for a in of(found, "data", "command")], errors(found)


@pytest.mark.parametrize("command", [0xED, 0xF4, 0xFF, 0x02, 0xF3])
def test_ps2_record_that_starts_inside_a_transfer(command):
    bus = Ps2Bus()
    begin = bus.clock.now
    bus.host(command)
    end = bus.clock.now - 3e-3
    bus.device(0xFA)
    traces = bus.traces()
    reply = [("data", 0xFA)]
    for k in range(int(begin * 2e5), int(end * 2e5), 2):
        found, problems = ps2({name: cut(source, k) for name, source in traces.items()})
        assert found in (reply, [("command", command), *reply]) and problems == [], k


def test_ps2_host_interrupts_the_cut_byte():
    """The pause that ends a cut byte is the start of a transfer from the host."""
    bus = Ps2Bus()
    begin = bus.clock.now
    bus.device(0x5A, pause=0.0)
    bus.device(0x5A, pause=20e-6)
    bus.host(0xED)
    bus.device(0xFA)
    traces = bus.traces()
    for k in range(int((begin + 1.2 * bus.period) * 2e5), int((begin + 9 * bus.period) * 2e5), 3):
        found, problems = ps2({name: cut(source, k) for name, source in traces.items()})
        assert found[-2:] == [("command", 0xED), ("data", 0xFA)] and problems == [], k
        assert all(value == 0x5A for _, value in found[:-2]), k
