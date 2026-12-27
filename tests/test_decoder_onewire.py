# SPDX-License-Identifier: GPL-3.0-or-later
"""1-Wire decoder against an independently written bus master and device model."""

import time

import numpy as np
import pytest

from scopestudio.core.types import DecoderSettings, Trace
from scopestudio.decoders import REGISTRY, run_decoder
from scopestudio.decoders.base import LogicSignal
from scopestudio.decoders.onewire import crc8, temperature

US = 1e-6


def crc_reference(data):
    """Bit-serial Dallas CRC as drawn in the DS18B20 data sheet (x^8 + x^5 + x^4 + 1)."""
    crc = 0
    for byte in data:
        for i in range(8):
            mix = (crc ^ byte >> i) & 1
            crc >>= 1
            if mix:
                crc ^= 0x8C
    return crc


class Bus:
    """Low pulses of a master and one device, in microseconds."""

    def __init__(self, idle=300.0):
        self.now = idle
        self.edges = []
        self.fast = False

    def low(self, width, then):
        self.edges += [self.now, self.now + width]
        self.now += width + then

    def reset(self, presence=True):
        if self.fast:
            self.low(60, 4)
            if presence:
                self.low(12, 0)
            self.now += 40
        else:
            self.low(500, 30)
            if presence:
                self.low(120, 0)
            self.now += 400

    def bit(self, value, device=False):
        """A slot; ``device`` means that the device sends the bit in a read slot."""
        if self.fast:
            low = 1.2 if value else (4.5 if device else 8)
            self.low(low, 11 - low)
        else:
            low = 6 if value else (30 if device else 62)
            self.low(low, 72 - low)

    def write(self, *data):
        for v in data:
            for i in range(8):
                self.bit(v >> i & 1)
            self.now += 0 if self.fast else 25

    def read(self, *data):
        for v in data:
            for i in range(8):
                self.bit(v >> i & 1, device=True)

    def logic(self, tail=1000.0):
        return LogicSignal(True, np.array(self.edges) * US, 0.0, (self.now + tail) * US, 0.05 * US)

    def trace(self, rate, *, tail=1000.0, noise=0.05, phase=0.3):
        edges = np.array(self.edges) * US
        when = (np.arange(int((self.now + tail) * US * rate)) + phase) / rate
        y = np.where(np.searchsorted(edges, when, side="right") % 2 == 0, 3.3, 0.1)
        y = y + np.random.default_rng(0).normal(0, noise, when.size)
        return Trace("CH1", y.astype(np.float32), 1 / rate)


def rom_code(family, serial):
    body = [family, *serial.to_bytes(6, "little")]
    return [*body, crc_reference(body)]


def scratchpad(raw, config=0x7F):
    body = [raw & 0xFF, raw >> 8 & 0xFF, 0x4B, 0x46, config, 0xFF, 0x0C, 0x10]
    return [*body, crc_reference(body)]


def decode(trace, **options):
    result = run_decoder(DecoderSettings(protocol="onewire", options=options), {"CH1": trace})
    check_rows(result)
    return result


def of(annotations, *kinds):
    return [a for a in annotations if a.kind in kinds]


def errors(annotations):
    return [a for a in annotations if a.error]


def check_rows(annotations):
    assert [a.t_start for a in annotations] == sorted(a.t_start for a in annotations)
    end = {}
    for a in annotations:
        assert np.isfinite([a.t_start, a.t_stop]).all() and a.t_stop >= a.t_start - 1e-12, a
        assert a.t_start >= end.get(a.row, -np.inf) - 1e-12, a
        assert a.value is None or type(a.value) is int, a
        end[a.row] = a.t_stop


ROM = rom_code(0x28, 0x0000_0123_4567)


def test_crc8_published_example():
    # ROM code from Maxim application note 27: family 02, serial 1C B8 01 00 00 00, CRC A2.
    code = [0x02, 0x1C, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xA2]
    assert crc_reference(code[:7]) == 0xA2
    assert crc8(code[:7]) == 0xA2 and crc8(code) == 0
    assert crc8(list(b"123456789")) == 0xA1  # CRC-8/MAXIM in the CRC RevEng catalogue


@pytest.mark.parametrize(
    ("raw", "celsius"),
    # DS18B20 data sheet, table 1.
    [(0x07D0, 125.0), (0x0550, 85.0), (0x0191, 25.0625), (0x0008, 0.5), (0xFFF8, -0.5), (0xFC90, -55.0)],
)
def test_ds18b20_temperatures(raw, celsius):
    assert temperature(scratchpad(raw), 0x28) == celsius
    assert temperature(scratchpad(raw), None) == celsius


def test_ds18s20_temperature():
    # 25.0 C in half degrees, count remain 12 of 16: 25 - 0.25 + 4/16 = 25.0
    assert temperature([0x32, 0, 0, 0, 0xFF, 0xFF, 12, 16, 0], None) == 25.0
    assert temperature([0x32, 0, 0, 0, 0xFF, 0xFF, 12, 16, 0], 0x10) == 25.0
    assert temperature([0x32, 0, 0, 0, 0xFF, 0xFF, 12, 16, 0], 0x01) is None


@pytest.mark.parametrize("rate", [250e3, 1e6, 5e6])
def test_complete_measurement(rate):
    bus = Bus()
    bus.reset()
    bus.write(0xCC, 0x44)
    bus.bit(0, device=True)
    bus.bit(0, device=True)
    bus.bit(1, device=True)
    bus.now += 500
    bus.reset()
    bus.write(0x55, *ROM, 0xBE)
    bus.read(*scratchpad(0x0191))
    result = decode(bus.trace(rate))
    assert not errors(result)
    assert len(of(result, "reset")) == 2 and len(of(result, "presence")) == 2
    assert [a.text for a in of(result, "rom_command")] == ["Skip ROM (0xCC)", "Match ROM (0x55)"]
    assert [a.value for a in of(result, "function")] == [0x44, 0xBE]
    assert of(result, "status")[0].text == "Done"
    assert [a.value for a in of(result, "data")] == scratchpad(0x0191)[:8]
    (rom,), (serial,) = of(result, "rom"), of(result, "serial")
    assert rom.value == 0x28 and "DS18B20" in rom.text and serial.short == "000001234567"
    first, second = of(result, "transfer")
    assert first.text == "Skip ROM: Convert Temperature, done"
    assert second.text == "DS18B20 28-000001234567: Read Scratchpad: 25.06 \N{DEGREE SIGN}C"
    assert second.detail["temperature"] == 25.0625


def test_exact_times():
    bus = Bus()
    bus.reset()
    first_slot = bus.now * US
    bus.write(0xCC)
    result = decode(bus.trace(10e6, noise=0))
    (reset,), (presence,), (command,) = (of(result, k) for k in ("reset", "presence", "rom_command"))
    assert (reset.t_start, reset.t_stop) == pytest.approx((300 * US, 800 * US), abs=0.1 * US)
    assert (presence.t_start, presence.t_stop) == pytest.approx((830 * US, 950 * US), abs=0.1 * US)
    assert command.t_start == pytest.approx(first_slot, abs=0.1 * US)
    assert [b.value for b in of(result, "bit")] == [0, 0, 1, 1, 0, 0, 1, 1]


def test_read_rom_with_crc_error():
    bus = Bus()
    bus.reset()
    bus.write(0x33)
    bus.read(*ROM[:7], ROM[7] ^ 1)
    result = decode(bus.trace(1e6))
    (error,) = of(result, "crc_error")
    assert f"expected 0x{ROM[7]:02X}" in error.text
    assert of(result, "transfer")[0].error


def test_scratchpad_crc_error():
    bus = Bus()
    bus.reset()
    bus.write(0xCC, 0xBE)
    data = scratchpad(0x0191)
    bus.read(data[0] ^ 2, *data[1:])
    result = decode(bus.trace(1e6))
    assert len(of(result, "crc_error")) == 1
    assert "temperature" not in of(result, "transfer")[0].detail


def test_partial_scratchpad_read_is_legal():
    bus = Bus()
    bus.reset()
    bus.write(0xCC, 0xBE)
    bus.read(0x91, 0x01)
    bus.now += 100
    bus.reset()
    result = decode(bus.trace(1e6))
    assert [a.value for a in of(result, "data")] == [0x91, 0x01] and not errors(result)


def test_search_rom():
    """Two devices whose codes differ in some bits: both bits read 0 there."""
    other = rom_code(0x28, 0x0000_0123_4566)
    a = [v >> i & 1 for v in ROM for i in range(8)]
    b = [v >> i & 1 for v in other for i in range(8)]
    bus = Bus()
    bus.reset()
    bus.write(0xF0)
    alive = True
    for x, y in zip(a, b, strict=True):
        present = {x, y} if alive else {x}
        bus.bit(min(present), device=True)
        bus.bit(min(1 - v for v in present), device=True)
        bus.bit(x)
        alive = alive and x == y
    result = decode(bus.trace(1e6))
    (rom,), (transfer,) = of(result, "rom"), of(result, "transfer")
    assert transfer.detail["rom"] == "28-000001234567"
    assert transfer.detail["conflicts"] == [8]  # the lowest serial bit
    assert rom.text.endswith("1 conflicts") and not errors(result)


def test_search_without_answer():
    bus = Bus()
    bus.reset()
    bus.write(0xEC)
    bus.bit(1)
    bus.bit(1)
    result = decode(bus.trace(1e6))
    assert len(of(result, "no_device")) == 1


def test_missing_presence():
    bus = Bus()
    bus.reset(presence=False)
    bus.write(0xCC)
    result = decode(bus.trace(1e6))
    assert len(of(result, "no_presence")) == 1 and not of(result, "presence")
    assert of(result, "rom_command")[0].value == 0xCC


@pytest.mark.parametrize("command", [0x3C, 0x69])
def test_overdrive(command):
    bus = Bus()
    bus.reset()
    bus.write(command)
    bus.fast = True
    if command == 0x69:
        bus.write(*ROM)
    bus.write(0xBE)
    bus.read(*scratchpad(0x00A2))
    bus.now += 50
    bus.reset()
    bus.write(0xCC, 0x44)
    bus.fast = False
    bus.now += 100
    bus.reset()
    bus.write(0xCC, 0x48)
    result = decode(bus.trace(8e6))
    assert not errors(result)
    assert [a.text.split(" ")[0] for a in of(result, "reset")] == ["Reset", "Overdrive", "Reset"]
    assert [a.value for a in of(result, "function")] == [0xBE, 0x44, 0x48]
    assert of(result, "transfer")[0].detail["temperature"] == 10.125


def test_forced_overdrive():
    bus = Bus()
    bus.fast = True
    bus.reset()
    bus.write(0xCC, 0x44)
    assert of(decode(bus.trace(8e6), speed="overdrive"), "function")[0].value == 0x44
    assert of(decode(bus.trace(8e6)), "function")[0].value == 0x44  # recognised by the slot spacing


def test_incomplete_byte():
    bus = Bus()
    bus.reset()
    bus.write(0xCC, 0x4E)
    for _ in range(3):
        bus.bit(1)
    bus.now += 100
    bus.reset()
    (warning,) = of(decode(bus.trace(1e6)), "incomplete")
    assert "3 of 8" in warning.text


def test_truncated_records():
    bus = Bus()
    bus.reset()
    bus.write(0x55, *ROM, 0xBE)
    bus.read(*scratchpad(0x0191))
    bus.now += 200
    bus.reset()
    bus.write(0xCC, 0x44)
    trace = bus.trace(1e6)
    for n in range(400, len(trace.y), 397):
        assert not errors(decode(Trace("CH1", trace.y[:n], trace.dt)))
    result = decode(Trace("CH1", trace.y[3000:], trace.dt))
    assert [a.value for a in of(result, "function")] == [0x44]
    assert [a.kind for a in decode(Trace("CH1", trace.y[3000:6000], trace.dt)) if a.kind != "bit"] == [
        "no_reset"
    ]


def test_garbage_never_raises():
    cls = REGISTRY["onewire"]
    rng = np.random.default_rng(17)
    for i in range(300):
        n = int(rng.integers(0, 500))
        width = rng.choice([1, 6, 30, 62, 120, 60, 500], n) * rng.uniform(0.8, 1.2, n)
        if i % 3 == 0:
            width = 10 ** rng.uniform(-1, 3, n)
        edges = np.cumsum(width) * US
        stop = (float(edges[-1]) if n else 0) + rng.uniform(0, 1e-3)
        signal = LogicSignal(bool(rng.integers(2)), edges, 0.0, stop, 1e-7)
        options = {
            "speed": rng.choice(["auto", "standard", "overdrive", "?"]),
            "format": rng.choice(["hex", 5]),
        }
        check_rows(cls(**options).decode({"dq": signal}))
    assert cls().decode({}) == []


def test_noise_gives_nothing():
    y = np.random.default_rng(2).normal(3.3, 0.05, 20000)
    assert decode(Trace("CH1", y, 1e-6)) == []


def test_ten_seconds_of_dense_traffic():
    bus = Bus()
    while bus.now < 10e6:
        bus.reset()
        bus.write(0x55, *ROM, 0xBE)
        bus.read(*scratchpad(0x0191))
    signal = bus.logic()
    start = time.process_time()
    result = REGISTRY["onewire"]().decode({"dq": signal})
    assert time.process_time() - start < 2.0  # 0.3 s on an idle machine
    assert not errors(result) and len(of(result, "transfer")) > 600
