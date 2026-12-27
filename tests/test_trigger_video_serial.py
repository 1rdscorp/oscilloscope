# SPDX-License-Identifier: GPL-3.0-or-later
"""Video trigger on synthetic composite signals, serial trigger through the decoder registry."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import scopestudio
from scopestudio.core.types import (
    SerialTriggerSettings,
    TriggerCoupling,
    TriggerSettings,
    TriggerType,
)
from scopestudio.decoders import base
from scopestudio.trigger.engine import TriggerInput, find_triggers

US = 1e-6

# --------------------------------------------------------------------------------------
# Composite video, built from the pulse tables of ITU-R BT.470-6
# --------------------------------------------------------------------------------------


class Composite:
    """One or more frames; every half line ``h`` (0 = start of line 1) has its sync pulse."""

    def __init__(self, standard, rate, first_line=1, lines=1250, *, picture="bars", progressive=False):
        pal = standard == "PAL"
        self.rate = rate
        self.half = 32e-6 if pal else 0.5 * 1.001 / 15750
        self.lines_per_frame = 625 if pal else 525
        total = 2 * self.lines_per_frame
        h = 2 * (first_line - 1) + np.arange(2 * lines)
        frame_h = h % total
        if pal:
            broad = {*range(0, 5), *range(625, 630)}
            narrow = {*range(5, 10), *range(1245, 1250), *range(620, 625), *range(630, 635)}
        else:
            broad = {*range(6, 12), *range(531, 537)}
            narrow = {*range(0, 6), *range(12, 18), *range(525, 531), *range(537, 543)}
        if progressive:  # 312 lines, always the first field
            total = 624
            frame_h = h % total
            broad, narrow = set(range(0, 5)), {*range(5, 10), *range(619, 624)}
        width = np.where(h % 2 == 0, 4.7e-6, 0.0)
        width[np.isin(frame_h, list(broad))] = 27.3e-6 if pal else 27.1e-6
        width[np.isin(frame_h, list(narrow))] = 2.35e-6 if pal else 2.3e-6
        self.picture_line = (width > 4e-6) & (width < 5e-6)
        self.h, self.frame_h, self.width = h, frame_h, width
        self.offset = 7.3e-6  # the record starts a little before the first pulse
        self.y = self._render(picture, 4.43361875e6 if pal else 3.579545e6)

    def _render(self, picture, subcarrier):
        n = int((len(self.h) * self.half + 2 * self.offset) * self.rate)
        t = np.arange(n) / self.rate - self.offset
        k = np.clip(np.floor((t + 1e-6) / self.half).astype(int), 0, len(self.h) - 1)
        since = t - k * self.half
        rise = 0.25e-6
        edge = np.clip(since / rise + 0.5, 0, 1) - np.clip((since - self.width[k]) / rise + 0.5, 0, 1)
        y = -0.3 * np.where(self.width[k] > 0, edge, 0.0)
        line_k = k - (self.h[k] % 2)
        x = t - line_k * self.half  # time in the line
        active = (x > 10.5e-6) & (x < 2 * self.half - 1.65e-6) & self.picture_line[np.maximum(line_k, 0)]
        active &= (self.width[k] == 0) | (self.h[k] % 2 == 0)
        burst = (x > 5.6e-6) & (x < 7.85e-6) & self.picture_line[np.maximum(line_k, 0)]
        carrier = np.sin(2 * np.pi * subcarrier * t)
        y = y + 0.15 * burst * carrier
        if picture == "bars":
            level = 0.7 * (1 - np.floor((x - 10.5e-6) / 6.5e-6) / 7).clip(0, 1)
            y = y + active * (level + 0.15 * carrier)
        elif picture == "white":
            y = y + 0.7 * active
        return y

    def positions(self, mask):
        return (np.flatnonzero(mask) * self.half + self.offset) * self.rate

    def line(self, number):
        return self.positions(self.frame_h == 2 * (number - 1))

    def all_lines(self):
        return self.positions(self.h % 2 == 0)


def video_hits(y, rate, line=0, standard="PAL", **kw):
    s = TriggerSettings(type=TriggerType.VIDEO, video_standard=standard, video_line=line)
    s.coupling = kw.pop("coupling", TriggerCoupling.DC)
    return find_triggers(TriggerInput({"CH1": y}, 1 / rate, {"CH1": 0.2}), s, **kw)


@pytest.fixture(scope="module")
def pal():
    return Composite("PAL", 8e6, first_line=600, lines=1300)


@pytest.fixture(scope="module")
def ntsc():
    return Composite("NTSC", 8e6, first_line=500, lines=1100)


def test_video_fields(pal, ntsc):
    # Vertical sync: PAL half lines 0 and 625, NTSC half lines 6 and 531 (line 266.5).
    for video, standard, odd, even in ((pal, "PAL", 0, 625), (ntsc, "NTSC", 6, 531)):
        hits = video_hits(video.y, video.rate, -1, standard)
        np.testing.assert_allclose(hits, video.positions(video.frame_h == odd), atol=0.1)
        assert len(hits) >= 2
        hits = video_hits(video.y, video.rate, -2, standard)
        np.testing.assert_allclose(hits, video.positions(video.frame_h == even), atol=0.1)
        assert len(hits) >= 2


@pytest.mark.parametrize("line", [1, 2, 3, 5, 6, 23, 310, 311, 313, 314, 318, 319, 335, 622, 623, 624, 625])
def test_video_line_pal(pal, line):
    hits = video_hits(pal.y, pal.rate, line)
    np.testing.assert_allclose(hits, pal.line(line), atol=0.1)
    assert len(hits) >= 2


@pytest.mark.parametrize("line", [1, 3, 4, 7, 10, 21, 262, 263, 264, 266, 267, 272, 273, 284, 525])
def test_video_line_ntsc(ntsc, line):
    hits = video_hits(ntsc.y, ntsc.rate, line, "NTSC")
    np.testing.assert_allclose(hits, ntsc.line(line), atol=0.1)
    assert len(hits) >= 2


def test_video_any_line(pal):
    hits = video_hits(pal.y, pal.rate)
    np.testing.assert_allclose(hits, pal.all_lines(), atol=0.1)


def test_video_impossible_line(pal):
    assert video_hits(pal.y, pal.rate, 626).size == 0
    assert video_hits(pal.y, pal.rate, 526, "NTSC").size == 0


@pytest.mark.parametrize("rate", [1.5e6, 4e6, 24e6])
@pytest.mark.parametrize("picture", ["bars", "white", "black"])
def test_video_sample_rates_and_pictures(rate, picture):
    video = Composite("PAL", rate, first_line=300, lines=60, picture=picture)
    tolerance = max(0.1, 0.05e-6 * rate)
    np.testing.assert_allclose(video_hits(video.y, rate), video.all_lines(), atol=tolerance)
    np.testing.assert_allclose(video_hits(video.y, rate, 320), video.line(320), atol=tolerance)
    np.testing.assert_allclose(
        video_hits(video.y, rate, -2), video.positions(video.frame_h == 625), atol=tolerance
    )


def test_video_with_noise_hum_and_other_polarity(pal):
    rng = np.random.default_rng(1)
    t = np.arange(len(pal.y)) / pal.rate
    noisy = pal.y + rng.normal(0, 0.03, len(t))  # 27 dB
    hum = 2.0 * noisy + 1.0 * np.sin(2 * np.pi * 50 * t) + 4.0
    for y in (noisy, hum, -noisy, -hum):
        for line in (100, 400):
            np.testing.assert_allclose(video_hits(y, pal.rate, line), pal.line(line), atol=1.0)
        assert len(video_hits(y, pal.rate, -1)) == len(video_hits(pal.y, pal.rate, -1))


def test_video_tolerates_a_wrong_line_frequency(pal):
    """Consumer sources are off by up to a percent."""
    y, rate = pal.y, pal.rate * 1.01
    np.testing.assert_allclose(video_hits(y, rate, 200), pal.line(200), atol=0.1)


def test_video_progressive():
    video = Composite("PAL", 4e6, first_line=1, lines=900, progressive=True)
    odd = video_hits(video.y, video.rate, -1)
    # The very first broad pulse has no predecessor, so it cannot be told from a later one.
    np.testing.assert_allclose(odd, video.positions(video.frame_h == 0)[1:], atol=0.1)
    assert video_hits(video.y, video.rate, -2).size == 0
    hits = video_hits(video.y, video.rate, 100)
    np.testing.assert_allclose(hits[-2:], video.line(100)[-2:], atol=0.1)


def test_video_windows(pal):
    line = pal.line(50)
    rng = np.random.default_rng(3)
    for _ in range(12):
        start, stop = sorted(rng.integers(0, len(pal.y), 2).tolist())
        for number, expected in ((50, line), (0, pal.all_lines()), (-1, pal.positions(pal.frame_h == 0))):
            inside = expected[(expected > start + 1) & (expected < stop - 1)]
            hits = video_hits(pal.y, pal.rate, number, start=start, stop=stop)
            hits = hits[(hits > start + 1) & (hits < stop - 1)]
            np.testing.assert_allclose(hits, inside, atol=0.15)
            first = video_hits(pal.y, pal.rate, number, start=start, stop=stop, max_hits=1)
            assert len(first) <= 1
    first = video_hits(pal.y, pal.rate, 50, max_hits=1)
    np.testing.assert_allclose(first, line[:1], atol=0.1)


def test_video_rejects_other_signals():
    rng = np.random.default_rng(2)
    x = np.arange(400_000)
    signals = [
        np.sin(x / 50.0),
        np.sin(x / 1000.0),
        np.where(x % 1000 < 500, 1.0, 0.0),
        rng.normal(size=len(x)),
        np.zeros(len(x)),
        np.full(len(x), np.nan),
        # 5 us pulses at random times, like a slow serial bus
        np.isin(x // 40, np.cumsum(rng.integers(5, 400, 60))) * 1.0,
    ]
    for y in signals:
        for line in (0, -1, -2, 20):
            assert video_hits(y, 8e6, line).size == 0
    assert video_hits(signals[0], 100e3).size == 0  # sampled far too slowly
    assert video_hits(signals[0][:100], 8e6).size == 0


# --------------------------------------------------------------------------------------
# Serial, with a stub decoder: every high pulse is a data word, its width in samples the value
# --------------------------------------------------------------------------------------


class PulseWidthStub(base.Decoder):
    id = "test_pulse_stub"
    name = "Stub"
    lines = (base.Line("clk", "Clock"), base.Line("data", "Data"), base.Line("cs", "CS", True))
    options = (base.Option("scale", "Scale", 1),)

    def decode(self, signals):
        data = signals["data"]
        result = []
        for a, b in zip(data.rising.tolist(), data.falling.tolist(), strict=False):
            value = round((b - a) / US) * self.opt["scale"]
            error = value > 90
            result.append(base.Annotation(a, a + US, "start", "S"))
            result.append(base.Annotation(a, b, "data", str(value), value=value, error=error))
        return result


def pulses(widths, first=100, distance=200, high=3.3):
    y = np.zeros(first + distance * len(widths))
    for k, w in enumerate(widths):
        y[first + k * distance : first + k * distance + w] = high
    return y


def serial_hits(signals, serial, source="CH1", **kw):
    s = TriggerSettings(type=TriggerType.SERIAL, source=source, serial=serial)
    s.coupling = kw.pop("coupling", TriggerCoupling.DC)
    return find_triggers(TriggerInput(signals, US, {k: 1.0 for k in signals}), s, **kw)


WIDTHS = [10, 0x25, 0x35, 95]
STUB = {"CH1": np.zeros(900), "CH2": pulses(WIDTHS)}


@pytest.fixture(scope="module", autouse=True)
def _stub_is_temporary():
    base.register(PulseWidthStub)
    yield
    base.REGISTRY.pop(PulseWidthStub.id, None)


def stub(**kw):
    return SerialTriggerSettings(protocol=PulseWidthStub.id, **kw)


def test_serial_event_value_and_mask():
    ends = [100 + 200 * k + w - 0.5 for k, w in enumerate(WIDTHS)]
    np.testing.assert_allclose(serial_hits(STUB, stub()), ends)  # data known at the end of the word
    np.testing.assert_allclose(serial_hits(STUB, stub(event="start")), [99.5, 299.5, 499.5, 699.5])
    np.testing.assert_allclose(serial_hits(STUB, stub(value=0x25)), ends[1:2])
    np.testing.assert_allclose(serial_hits(STUB, stub(value=0x05, mask=0x0F)), ends[1:3])
    np.testing.assert_allclose(serial_hits(STUB, stub(event="error")), ends[3:])
    assert serial_hits(STUB, stub(value=0x26)).size == 0
    assert serial_hits(STUB, stub(event="start", value=1)).size == 0  # has no value
    assert serial_hits(STUB, stub(event="nonsense")).size == 0


def test_serial_wiring_and_thresholds():
    ends = [100 + 200 * k + w - 0.5 for k, w in enumerate(WIDTHS)]
    swapped = {"CH1": STUB["CH2"], "CH2": STUB["CH1"]}
    # The trigger source is the first line of the decoder (clk), the other channel the second.
    np.testing.assert_allclose(serial_hits(swapped, stub(), source="CH2"), ends)
    assert serial_hits(swapped, stub()).size == 0
    wired = stub(sources={"clk": "CH2", "data": "CH1"})
    np.testing.assert_allclose(serial_hits(swapped, wired), ends)
    ramped = {"CH1": STUB["CH1"], "CH2": np.interp(np.arange(900), [0, 100, 110, 200, 210], [0, 0, 1, 1, 0])}
    options = {"scale": 2}
    hits = serial_hits(ramped, stub(options=options, thresholds={"CH2": 0.2}, value=212))
    np.testing.assert_allclose(hits, [208.0], atol=1e-6)  # high from 102 to 208
    assert options == {"scale": 2}  # not modified


def test_serial_start_stop_and_max_hits():
    everything = serial_hits(STUB, stub())
    np.testing.assert_allclose(serial_hits(STUB, stub(), start=200, max_hits=2), everything[1:3])
    np.testing.assert_allclose(serial_hits(STUB, stub(), stop=400), everything[:2])


def test_serial_problems_are_no_errors():
    assert serial_hits(STUB, SerialTriggerSettings(protocol="no such bus")).size == 0
    assert serial_hits({"CH2": STUB["CH2"]}, stub()).size == 0  # second line has no channel
    assert serial_hits(STUB, stub(thresholds={"CH2": "high", "CH1": np.nan})).size == 4
    assert serial_hits({"CH1": np.empty(0), "CH2": np.empty(0)}, stub()).size == 0


def uart(data, baud=9600, rate=1e6, idle=2e-3):
    """8N1 frames with one idle bit between them; returns the signal and the frame starts, s."""
    bits, starts, t = [1], [], [0.0]
    now = idle
    for byte in data:
        starts.append(now)
        for bit in [0, *((byte >> k) & 1 for k in range(8)), 1, 1]:
            t.append(now)
            bits.append(bit)
            now += 1 / baud
    index = np.searchsorted(t, np.arange(int((now + idle) * rate)) / rate, side="right") - 1
    return 3.3 * np.array(bits)[index], np.array(starts)


def test_serial_with_the_real_uart_decoder():
    from scopestudio.decoders import REGISTRY

    if "uart" not in REGISTRY:
        pytest.skip("the UART decoder is not there yet")
    data = b"\x00Hello, World\xff\x55"
    y, starts = uart(data)
    y = y + np.random.default_rng(0).normal(0, 0.05, len(y))
    options = {"baud": 9600.0}
    hits = serial_hits({"CH1": y}, SerialTriggerSettings("uart", options, "data", ord("o")))
    # The value is known at the end of the eighth data bit.
    expected = (starts[[5, 9]] + 9 / 9600) * 1e6
    np.testing.assert_allclose(hits, expected, atol=15)
    hits = serial_hits({"CH1": y}, SerialTriggerSettings("uart", options, "start"), max_hits=3)
    np.testing.assert_allclose(hits, starts[:3] * 1e6, atol=1.5)
    hits = serial_hits({"CH1": y}, SerialTriggerSettings("uart", options, "data", 0x40, 0xF0))
    assert len(hits) == sum(byte & 0xF0 == 0x40 for byte in data)


def i2c(transfers, half=5, idle=60):
    """SCL and SDA at 1 sample per microsecond; every byte is followed by an ACK."""
    scl, sda = [1] * idle, [1] * idle
    starts, ends = [], []
    for data in transfers:
        starts.append(len(sda) - 0.5)
        scl += [1] * half
        sda += [0] * half
        for byte in data:
            for k, bit in enumerate([*((byte >> i) & 1 for i in range(7, -1, -1)), 0]):
                sda += [bit] * (2 * half)
                scl += [0] * half + [1] * half
                if k == 7:
                    ends.append(len(scl) - 0.5)  # SCL falls after the eighth bit
        scl += [0] * half + [1] * (half + idle)
        sda += [0] * (2 * half) + [1] * idle
    return 3.3 * np.array(scl, float), 3.3 * np.array(sda, float), starts, ends


def test_serial_with_the_real_i2c_decoder():
    from scopestudio.decoders import REGISTRY

    if "i2c" not in REGISTRY:
        pytest.skip("the I2C decoder is not there yet")
    scl, sda, starts, ends = i2c([(0xA0, 0x12), (0x90, 0x34, 0x12)])
    signals = {"CH1": sda, "CH2": scl}
    # The source is the clock line.
    hits = serial_hits(signals, SerialTriggerSettings("i2c", {}, "start"), source="CH2")
    np.testing.assert_allclose(hits, starts, atol=0.1)
    hits = serial_hits(signals, SerialTriggerSettings("i2c", {}, "address", 0x48), source="CH2")
    np.testing.assert_allclose(hits, ends[2:3], atol=0.1)
    hits = serial_hits(signals, SerialTriggerSettings("i2c", {}, "data", 0x12), source="CH2")
    np.testing.assert_allclose(hits, [ends[1], ends[4]], atol=0.1)


def test_decoders_are_only_loaded_for_a_serial_trigger():
    code = (
        "import sys, numpy as np\n"
        "from scopestudio.core.types import TriggerSettings\n"
        "from scopestudio.trigger.engine import TriggerInput, find_triggers\n"
        "find_triggers(TriggerInput({'CH1': np.sin(np.arange(1000.0))}, 1e-6, {'CH1': 1.0}), TriggerSettings())\n"
        "assert 'scopestudio.decoders.uart' not in sys.modules\n"
    )
    root = str(Path(scopestudio.__file__).parents[1])
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "PYTHONPATH": root})
