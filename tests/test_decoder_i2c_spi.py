# SPDX-License-Identifier: GPL-3.0-or-later
"""I2C and SPI decoders against independently written bus masters."""

import time

import numpy as np
import pytest

from scopestudio.core.types import DecoderSettings, Trace
from scopestudio.decoders import REGISTRY, run_decoder
from scopestudio.decoders.base import LogicSignal


class Wires:
    """Records the levels of several lines over time."""

    def __init__(self, **levels):
        self.now = 0.0
        self.level = dict(levels)
        self.initial = dict(levels)
        self.edges = {k: [] for k in levels}

    def set(self, **levels):
        for key, value in levels.items():
            if value != self.level[key]:
                self.level[key] = value
                self.edges[key].append(self.now)

    def wait(self, duration):
        self.now += duration

    def traces(self, rate, *, noise=0.05, high=3.3, phase=0.37, seed=0, tau=0.0):
        """Sample all lines; ``tau`` gives rising edges the exponential shape of a pull-up."""
        rng = np.random.default_rng(seed)
        when = (np.arange(int(self.now * rate)) + phase) / rate
        result = {}
        for number, (key, edges) in enumerate(self.edges.items(), 1):
            edges = np.array(edges)
            k = np.searchsorted(edges, when, side="right")
            up = (k % 2 == 1) != bool(self.initial[key])
            y = up * high
            if tau and edges.size:
                since = when - edges[np.maximum(k - 1, 0)]
                rising = up & (k > 0)
                y = np.where(rising, high * (1 - np.exp(-since / tau)), y)
            name = f"CH{number}"
            result[name] = Trace(name, (y + rng.normal(0, noise, when.size)).astype(np.float32), 1 / rate)
        return result

    def logic(self, dt=1e-9):
        return {
            k: LogicSignal(bool(self.initial[k]), np.array(e, dtype=float), 0.0, self.now, dt)
            for k, e in self.edges.items()
        }


def decode(protocol, wires, rate, sources, *, trace_options=None, **options):
    traces = wires.traces(rate, **(trace_options or {}))
    names = dict(zip(wires.edges, traces, strict=True))
    settings = DecoderSettings(
        protocol=protocol, options=options, sources={line: names[key] for line, key in sources.items()}
    )
    result = run_decoder(settings, traces)
    check_rows(result)
    return result


def of(annotations, *kinds):
    return [a for a in annotations if a.kind in kinds]


def values(annotations, kind="data", row="data"):
    return [a.value for a in annotations if a.kind == kind and a.row == row]


def errors(annotations):
    return [a for a in annotations if a.error]


def check_rows(annotations):
    assert [a.t_start for a in annotations] == sorted(a.t_start for a in annotations)
    end = {}
    for a in annotations:
        assert np.isfinite([a.t_start, a.t_stop]).all() and a.t_stop >= a.t_start - 1e-12, a
        assert a.t_start >= end.get(a.row, -np.inf) - 1e-12, a
        assert a.value is None or type(a.value) is int, a
        assert type(a.error) is bool, a
        end[a.row] = a.t_stop


# ---------------------------------------------------------------- I2C master


class I2c(Wires):
    def __init__(self, clock=400e3, idle=20e-6):
        super().__init__(scl=1, sda=1)
        self.q = 0.25 / clock
        self.wait(idle)

    def start(self):
        if not self.level["scl"]:  # repeated start
            self.set(sda=1)
            self.wait(2 * self.q)
            self.set(scl=1)
            self.wait(self.q)
        self.set(sda=0)
        self.wait(self.q)
        self.set(scl=0)
        self.wait(0.4 * self.q)

    def stop(self):
        self.set(sda=0)
        self.wait(1.6 * self.q)
        self.set(scl=1)
        self.wait(self.q)
        self.set(sda=1)
        self.wait(8 * self.q)

    def bit(self, value, stretch=0.0):
        self.set(sda=value)
        self.wait(1.6 * self.q + stretch)
        self.set(scl=1)
        self.wait(2 * self.q)
        self.set(scl=0)
        self.wait(0.4 * self.q)

    def byte(self, value, ack=True, stretch=0.0):
        for i in range(7, -1, -1):
            self.bit(value >> i & 1, stretch if i == 7 else 0.0)
        self.bit(0 if ack else 1)

    def transfer(self, first, data, *, stop=True, nack_last=False):
        self.start()
        self.byte(first)
        for i, v in enumerate(data):
            self.byte(v, ack=not (nack_last and i == len(data) - 1))
        if stop:
            self.stop()


I2C_LINES = {"scl": "scl", "sda": "sda"}


def i2c(bus, sps=20, **options):
    """Decode at ``sps`` samples per clock period."""
    return decode("i2c", bus, sps / (4 * bus.q), I2C_LINES, **options)


@pytest.mark.parametrize("sps", [5, 6.3, 20])
@pytest.mark.parametrize("clock", [100e3, 400e3])
def test_i2c_write_and_read(sps, clock):
    data = np.random.default_rng(0).integers(0, 256, 40).tolist()
    bus = I2c(clock)
    bus.transfer(0xA0, data)
    bus.transfer(0xA1, data[::-1], nack_last=True)
    result = i2c(bus, sps)
    assert values(result, "address") == [0x50, 0x50]
    assert [a.detail["read"] for a in of(result, "address")] == [False, True]
    assert values(result) == data + data[::-1]
    assert [a.detail["data"] for a in of(result, "transfer")] == [data, data[::-1]]
    assert len(of(result, "start")) == len(of(result, "stop")) == 2
    assert len(of(result, "ack")) == 81 and len(of(result, "nack")) == 1
    assert not errors(result)


def test_i2c_repeated_start_and_texts():
    bus = I2c()
    bus.transfer(0xD0, [0x3B], stop=False)
    bus.transfer(0xD1, [0x12, 0x34], nack_last=True)
    result = i2c(bus)
    kinds = [a.kind for a in result if a.row == "data"]
    assert kinds == [
        *("start", "address", "ack", "data", "ack"),
        *("restart", "address", "ack", "data", "ack", "data", "nack", "stop"),
    ]
    assert [a.text for a in of(result, "transfer")] == ["Write 0x68: 3B", "Read 0x68: 12 34"]
    assert [a.text for a in of(result, "address")] == ["Address: 0x68 W", "Address: 0x68 R"]


def test_i2c_eight_bit_addresses():
    bus = I2c()
    bus.transfer(0xD1, [1])
    (address,) = of(i2c(bus, address_format="8-bit"), "address")
    assert address.value == 0xD1 and address.text == "Address: 0xD1 R"


def test_i2c_exact_times():
    bus = I2c(100e3)
    bus.transfer(0x20, [0x81])
    q = bus.q
    result = decode("i2c", bus, 50e6, I2C_LINES, trace_options={"noise": 0})
    begin = 20e-6
    start, address, stop = of(result, "start")[0], of(result, "address")[0], of(result, "stop")[0]
    assert start.t_start == pytest.approx(begin, abs=3e-8)
    assert start.t_stop == pytest.approx(begin + q, abs=3e-8)
    # Bit cells run from one falling clock edge to the next.
    assert address.t_start == pytest.approx(begin + q, abs=3e-8)
    assert address.t_stop == pytest.approx(begin + q + 8 * 4 * q, abs=3e-8)
    assert stop.t_start == pytest.approx(bus.now - 8 * q, abs=3e-8)


def test_i2c_no_answer():
    bus = I2c()
    bus.start()
    bus.byte(0x42, ack=False)
    bus.stop()
    result = i2c(bus)
    (nack,), (transfer,) = of(result, "nack"), of(result, "transfer")
    assert nack.error and transfer.error and transfer.text == "Write 0x21 (no answer)"


def test_i2c_ten_bit_address():
    bus = I2c()
    bus.start()
    bus.byte(0xF0 | 2 << 1)  # A9..A8 = 2, write
    bus.byte(0xA5)
    bus.byte(0x11)
    bus.start()
    bus.byte(0xF0 | 2 << 1 | 1)
    bus.byte(0x99, ack=False)
    bus.stop()
    result = i2c(bus)
    addresses = of(result, "address")
    assert [a.value for a in addresses] == [0x2A5, 0x2A5]
    assert [a.text for a in addresses] == ["Address: 0x2A5 W (10 bit)", "Address: 0x2A5 R (10 bit)"]
    assert values(result) == [0x11, 0x99]


def test_i2c_reserved_address():
    bus = I2c()
    bus.transfer(0x00, [0x06])
    assert "general call" in of(i2c(bus), "address")[0].text


def test_i2c_clock_stretching():
    bus = I2c()
    bus.start()
    bus.byte(0xA0)
    bus.byte(0x55, stretch=100e-6)
    bus.byte(0xAA)
    bus.stop()
    result = i2c(bus)
    assert values(result) == [0x55, 0xAA] and not errors(result) and not of(result, "stretch")
    (pause,) = of(i2c(bus, stretch=True), "stretch")
    assert pause.detail["duration"] == pytest.approx(100e-6, rel=0.03)


def test_i2c_stop_in_the_middle_of_a_byte():
    bus = I2c()
    bus.start()
    bus.byte(0xA0)
    for b in (1, 0, 1):
        bus.bit(b)
    bus.stop()
    bus.transfer(0xA0, [1])
    result = i2c(bus)
    (error,) = of(result, "bus_error")
    assert error.value == 3 and "3 of 9" in error.text
    assert values(result) == [1]


def test_i2c_record_starts_inside_a_transfer():
    """Bytes are aligned backwards from the STOP; what is cut off is left out."""
    bus = I2c()
    bus.transfer(0xA0, [0x10, 0x20, 0x30, 0x40])
    bus.transfer(0xA2, [0x50])
    traces = bus.traces(20 / (4 * bus.q))
    settings = DecoderSettings(protocol="i2c", sources={"scl": "CH1", "sda": "CH2"})
    period = 20
    for skip_bits in (9 + 9 + 4, 9 + 9 + 9):  # inside byte 0x20 and right at its end
        n = int(20e-6 / traces["CH1"].dt) + period // 4 + skip_bits * period + 3
        cut = {k: Trace(k, t.y[n:], t.dt) for k, t in traces.items()}
        result = run_decoder(settings, cut)
        assert values(result) == [0x30, 0x40, 0x50]
        assert values(result, "address") == [0x51]
        assert not errors(result)


def test_i2c_record_ends_inside_a_transfer():
    bus = I2c()
    bus.transfer(0xA0, [0x10, 0x20, 0x30])
    traces = bus.traces(20 / (4 * bus.q))
    settings = DecoderSettings(protocol="i2c", sources={"scl": "CH1", "sda": "CH2"})
    for n in range(300, len(traces["CH1"].y), 17):
        result = run_decoder(settings, {k: Trace(k, t.y[:n], t.dt) for k, t in traces.items()})
        assert not errors(result)
        assert values(result) == [0x10, 0x20, 0x30][: len(values(result))]


def test_i2c_without_start_condition():
    bus = I2c()
    bus.set(scl=0)
    for _ in range(20):
        bus.bit(1)
        bus.bit(0)
    result = i2c(bus)
    assert [a.kind for a in result if a.row != "bits"] == ["no_start"]


def test_i2c_slow_rising_edges():
    """Pull-up time constant of a fifth of the clock period on both lines."""
    data = np.random.default_rng(5).integers(0, 256, 30).tolist()
    bus = I2c(400e3)
    bus.transfer(0x34, data)
    result = decode("i2c", bus, 24e6, I2C_LINES, trace_options={"tau": 0.4e-6})
    assert values(result) == data and not errors(result)


def test_i2c_dense_traffic_at_400_khz():
    """CPU time, because the test machine may be busy; far below the length of the record."""
    data = np.random.default_rng(1).integers(0, 256, 88).tolist()
    bus = I2c()
    n = 0
    while bus.now < 0.4:
        bus.transfer(0xA0, data)
        n += 1
    signals = bus.logic()
    start = time.process_time()
    result = REGISTRY["i2c"]().decode(signals)
    assert time.process_time() - start < 0.8  # 0.1 s on an idle machine
    assert len(of(result, "data")) == n * 88 and not errors(result)


# ---------------------------------------------------------------- SPI master


class Spi(Wires):
    def __init__(self, mode=0, clock=1e6, msb=True, bits=8, cs_active=0, idle=20e-6):
        self.cpol, self.cpha = mode >> 1, mode & 1
        super().__init__(clk=self.cpol, mosi=0, miso=0, cs=1 - cs_active)
        self.half, self.msb, self.bits, self.cs_active = 0.5 / clock, msb, bits, cs_active
        self.wait(idle)

    def shift(self, out, back=0, bits=None):
        bits = self.bits if bits is None else bits
        for i in range(bits):
            k = self.bits - 1 - i if self.msb else i
            levels = {"mosi": out >> k & 1, "miso": back >> k & 1}
            if self.cpha:
                self.set(clk=1 - self.cpol, **levels)
                self.wait(self.half)
                self.set(clk=self.cpol)
                self.wait(self.half)
            else:
                self.set(**levels)
                self.wait(self.half)
                self.set(clk=1 - self.cpol)
                self.wait(self.half)
                self.set(clk=self.cpol)

    def frame(self, words, back=None, gap=0.0, last_bits=None):
        self.set(cs=self.cs_active)
        self.wait(self.half)
        for i, v in enumerate(words):
            partial = last_bits if last_bits is not None and i == len(words) - 1 else None
            self.shift(v, back[i] if back else 0, partial)
            self.wait(gap)
        self.wait(self.half)
        self.set(cs=1 - self.cs_active, mosi=0, miso=0)
        self.wait(20 * self.half)


def spi(bus, sps=10, sources=None, **options):
    """Decode at ``sps`` samples per clock period."""
    sources = sources or {"clk": "clk", "mosi": "mosi", "miso": "miso", "cs": "cs"}
    return decode("spi", bus, sps / (2 * bus.half), sources, **options)


TWO_WIRE = {"clk": "clk", "mosi": "mosi"}


@pytest.mark.parametrize("mode", [0, 1, 2, 3])
@pytest.mark.parametrize("sps", [4, 4.7, 16])
def test_spi_modes(mode, sps):
    rng = np.random.default_rng(mode)
    out, back = rng.integers(0, 256, 30).tolist(), rng.integers(0, 256, 30).tolist()
    bus = Spi(mode)
    bus.frame(out[:20], back[:20])
    bus.frame(out[20:], back[20:])
    result = spi(bus, sps, mode=mode)
    assert values(result) == out
    assert values(result, row="data/miso") == back
    assert [a.detail["mosi"] for a in of(result, "frame")] == [out[:20], out[20:]]
    assert not errors(result)


@pytest.mark.parametrize("bits", [4, 9, 16, 24, 32])
@pytest.mark.parametrize("msb", [True, False])
def test_spi_word_sizes(bits, msb):
    words = np.random.default_rng(bits).integers(0, 1 << bits, 12).tolist()
    bus = Spi(msb=msb, bits=bits)
    bus.frame(words)
    result = spi(bus, word_size=bits, bit_order="msb" if msb else "lsb")
    assert values(result) == words
    assert of(result, "data")[0].text == f"0x{words[0]:0{(bits + 3) // 4}X}"


def test_spi_cs_active_high():
    bus = Spi(cs_active=1)
    bus.frame([1, 2])
    assert values(spi(bus, cs_active="high")) == [1, 2]
    assert values(spi(bus, cs_active="low")) == []


@pytest.mark.parametrize("mode", [0, 3])
def test_spi_two_wires_framed_by_clock_pause(mode):
    bus = Spi(mode)
    bus.frame([0x9F, 0x01], gap=1.5e-6)  # a pause between bytes does not end the frame
    bus.frame([0x05])
    result = spi(bus, sources=TWO_WIRE, mode=mode)
    assert [a.detail["mosi"] for a in of(result, "frame")] == [[0x9F, 0x01], [0x05]]
    assert of(result, "frame")[0].text == "9F 01" and of(result, "frame")[0].value == 0x9F
    result = spi(bus, sources=TWO_WIRE, mode=mode, timeout=2.0)
    assert [a.detail["mosi"] for a in of(result, "frame")] == [[0x9F], [0x01], [0x05]]


def test_spi_exact_times():
    bus = Spi(0, clock=100e3)
    bus.frame([0xA5])
    result = decode("spi", bus, 20e6, {"clk": "clk", "mosi": "mosi", "cs": "cs"}, trace_options={"noise": 0})
    first_edge = 20e-6 + 2 * bus.half
    (word,), (frame,) = of(result, "data"), of(result, "frame")
    assert word.t_start == pytest.approx(first_edge - bus.half, abs=1e-7)
    assert word.t_stop == pytest.approx(first_edge + 15 * bus.half, abs=1e-7)
    assert frame.t_start == pytest.approx(20e-6, abs=1e-7)
    assert [a.value for a in of(result, "bit")] == [1, 0, 1, 0, 0, 1, 0, 1]


def test_spi_incomplete_word():
    bus = Spi()
    bus.frame([0x12, 0xFF], last_bits=5)
    bus.frame([0x34])
    for sources in (None, TWO_WIRE):
        result = spi(bus, sources=sources)
        assert values(result) == [0x12, 0x34]
        (warning,) = of(result, "incomplete")
        assert warning.value == 5 and warning.error


@pytest.mark.parametrize("sources", [None, TWO_WIRE])
def test_spi_record_starts_and_ends_inside_a_frame(sources):
    words = list(range(1, 11))
    bus = Spi()
    bus.frame(words)
    bus.frame(words)
    traces = bus.traces(10e6)
    lines = sources or {"clk": "clk", "mosi": "mosi", "cs": "cs"}
    names = dict(zip(bus.edges, traces, strict=True))
    settings = DecoderSettings(protocol="spi", sources={k: names[v] for k, v in lines.items()})
    first = 200 + 5 + 10 * (8 * 3 + 5)  # five bits into the fourth word
    cut = {k: Trace(k, t.y[first:-600], t.dt) for k, t in traces.items()}
    result = run_decoder(settings, cut)
    assert values(result)[:6] == words[4:]
    assert values(result)[6:] == words[: len(values(result)) - 6]
    assert not errors(result)


def test_spi_needs_clock_and_data():
    assert REGISTRY["spi"]().decode({}) == []
    clock = LogicSignal(False, np.arange(10.0), 0, 10, 0.1)
    assert REGISTRY["spi"]().decode({"clk": clock}) == []


def test_spi_dense_traffic():
    clock = 2.4e6  # the fastest usable at 12 MS/s
    n = 480_000
    edges = np.arange(2 * n) * 0.5 / clock
    data = (np.sort(np.random.default_rng(0).choice(n, n // 2, replace=False)) - 0.25) / clock
    signals = {
        "clk": LogicSignal(False, edges, -1e-3, 0.2, 1e-8),
        "mosi": LogicSignal(False, data, -1e-3, 0.2, 1e-8),
    }
    start = time.process_time()
    result = REGISTRY["spi"]().decode(signals)
    assert time.process_time() - start < 1.0  # 0.12 s on an idle machine
    assert len(of(result, "data")) == n // 8


# ---------------------------------------------------------------- robustness


@pytest.mark.parametrize("protocol", ["i2c", "spi"])
def test_garbage_never_raises(protocol):
    cls = REGISTRY[protocol]
    rng = np.random.default_rng(13)
    for i in range(300):
        scale = 10 ** rng.uniform(-7, -4)
        signals = {}
        for line in cls.lines:
            if line.optional and rng.random() < 0.4:
                continue
            n = int(rng.integers(0, 200))
            steps = rng.exponential(2, n) if i % 2 else rng.integers(0, 4, n)
            edges = rng.uniform(-1, 1) * scale + np.cumsum(steps * scale)
            start = float(edges[0]) if n else 0.0
            stop = (float(edges[-1]) if n else 0.0) + scale * rng.uniform(0, 5)
            signals[line.key] = LogicSignal(bool(rng.integers(2)), edges, start, stop, scale / 4)
        options = {}
        for option in cls.options:
            if option.choices:
                options[option.key] = option.choices[rng.integers(len(option.choices))]
            elif isinstance(option.default, bool):
                options[option.key] = bool(rng.integers(2))
            else:
                options[option.key] = rng.choice([0, 5, 32, 1e12, "x", np.nan])
        check_rows(cls(**options).decode(signals))


@pytest.mark.parametrize("protocol", ["i2c", "spi"])
def test_noise_gives_nothing(protocol):
    rng = np.random.default_rng(2)
    traces = {k: Trace(k, rng.normal(3.3, 0.05, 20000), 1e-6) for k in ("CH1", "CH2")}
    assert run_decoder(DecoderSettings(protocol=protocol), traces) == []
