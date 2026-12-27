# SPDX-License-Identifier: GPL-3.0-or-later
"""UART, MIDI, DMX512, Modbus RTU and LIN against independently written transmitters."""

import time

import numpy as np
import pytest

from scopestudio.core.types import DecoderSettings, Trace
from scopestudio.decoders import REGISTRY, run_decoder
from scopestudio.decoders.base import LogicSignal
from scopestudio.decoders.lin import checksum as lin_checksum
from scopestudio.decoders.modbus import crc16

# ---------------------------------------------------------------- transmitter model


def char(value, bits=8, parity="none", stop=1.0, msb=False):
    """One character as (level, bit times) segments."""
    data = [value >> i & 1 for i in range(bits)]
    if msb:
        data.reverse()
    out = [(0, 1.0)] + [(b, 1.0) for b in data]
    if parity != "none":
        odd = sum(data) & 1
        out.append(({"even": odd, "odd": 1 - odd, "mark": 1, "space": 0}[parity], 1.0))
    return [*out, (1, stop)]


def stream(data, gap=0.0, **options):
    out = []
    for v in data:
        out += [*char(v, **options), (1, gap)]
    return out


def edges_of(segments, bit, idle):
    """(times, levels) of a segment list that is surrounded by idle-high time."""
    segments = [(1, idle), *segments, (1, idle)]
    ends = np.cumsum([d for _, d in segments]) * bit
    return ends, np.array([level for level, _ in segments])


def render(
    segments, baud, sps, *, idle=30.0, noise=0.05, high=3.3, low=0.0, phase=0.3, seed=0, name="CH1", t0=0.0
):
    bit = 1 / baud
    ends, level = edges_of(segments, bit, idle)
    rate = sps * baud
    when = (np.arange(int(ends[-1] * rate)) + phase) / rate
    index = np.minimum(np.searchsorted(ends, when, side="right"), level.size - 1)
    y = np.where(level[index] == 1, high, low) + np.random.default_rng(seed).normal(0, noise, when.size)
    return Trace(name, y.astype(np.float32), 1 / rate, t0)


def logic_signal(segments, baud, idle=30.0):
    """The same without sampling, for long records."""
    ends, level = edges_of(segments, 1 / baud, idle)
    changed = level[1:] != level[:-1]
    return LogicSignal(True, ends[:-1][changed], 0.0, float(ends[-1]), 0.1 / baud)


def decode(protocol, trace, line=None, **options):
    sources = {line: trace.name} if line else {}
    settings = DecoderSettings(protocol=protocol, options=options, sources=sources)
    return run_decoder(settings, {trace.name: trace})


def of(annotations, *kinds):
    return [a for a in annotations if a.kind in kinds]


def values(annotations, kind="data", row=None):
    return [a.value for a in annotations if a.kind == kind and (row is None or a.row == row)]


def check_rows(annotations):
    assert [a.t_start for a in annotations] == sorted(a.t_start for a in annotations)
    end = {}
    for a in annotations:
        assert np.isfinite([a.t_start, a.t_stop]).all() and a.t_stop >= a.t_start - 1e-12, a
        assert a.t_start >= end.get(a.row, -np.inf) - 1e-12, a
        assert a.value is None or type(a.value) is int, a
        assert type(a.error) is bool and type(a.t_start) is float, a
        end[a.row] = a.t_stop


def errors(annotations):
    return [a for a in annotations if a.error]


# ---------------------------------------------------------------- UART


@pytest.mark.parametrize("sps", [4, 4.5, 5, 13.7])
@pytest.mark.parametrize("baud", [0, 115200])
def test_uart_random_data(sps, baud):
    data = np.random.default_rng(1).integers(0, 256, 300).tolist()
    result = decode("uart", render(stream(data), 115200, sps), baud=baud)
    check_rows(result)
    assert values(result) == data
    assert not errors(result)
    (packet,) = of(result, "packet")
    assert packet.detail["data"] == data and packet.detail["baud"] == pytest.approx(115200)


@pytest.mark.parametrize("bits", [5, 6, 7, 8, 9])
@pytest.mark.parametrize("parity", ["none", "even", "odd", "mark", "space"])
@pytest.mark.parametrize("stop", [1.0, 1.5, 2.0])
def test_uart_formats(bits, parity, stop):
    data = np.random.default_rng(bits).integers(0, 1 << bits, 60).tolist()
    trace = render(stream(data, bits=bits, parity=parity, stop=stop), 9600, 8)
    result = decode("uart", trace, data_bits=bits, parity=parity, stop_bits=stop)
    assert values(result) == data
    assert not errors(result)
    check_rows(result)


def test_uart_msb_first_and_inverted_rs232():
    data = list(b"Hello")
    trace = render(stream(data, msb=True), 19200, 10, high=-9.0, low=9.0)
    result = decode("uart", trace, inverted=True, bit_order="msb")
    assert values(result) == data and not errors(result)
    assert of(result, "packet")[0].text == "Hello (5 bytes)"


def test_uart_exact_times():
    trace = render(stream([0x35]), 9600, 200, idle=20, noise=0, t0=-1e-3)
    result = decode("uart", trace, baud=9600)
    bit = 1 / 9600
    begin = -1e-3 + 20 * bit
    tolerance = 0.01 * bit
    (start,), (data,), (stop,), (packet,) = (of(result, k) for k in ("start", "data", "stop", "packet"))
    assert (start.t_start, start.t_stop) == pytest.approx((begin, begin + bit), abs=tolerance)
    assert (data.t_start, data.t_stop) == pytest.approx((begin + bit, begin + 9 * bit), abs=tolerance)
    assert (stop.t_start, stop.t_stop) == pytest.approx((begin + 9 * bit, begin + 10 * bit), abs=tolerance)
    assert (packet.t_start, packet.t_stop) == pytest.approx((begin, begin + 10 * bit), abs=tolerance)
    assert [a.value for a in of(result, "bit")] == [1, 0, 1, 0, 1, 1, 0, 0]


@pytest.mark.parametrize(
    ("fmt", "text"), [("ascii", "A"), ("hex", "0x41"), ("dec", "65"), ("bin", "0b01000001")]
)
def test_uart_display_formats(fmt, text):
    assert of(decode("uart", render(stream([0x41]), 9600, 8), baud=9600, format=fmt), "data")[0].text == text


def test_uart_parity_and_frame_errors():
    segments = stream([0x10, 0x20], parity="even")
    bad_parity = char(0x31, parity="even")
    bad_parity[9] = (1 - bad_parity[9][0], 1.0)
    bad_stop = char(0x42, parity="even")
    bad_stop[-1] = (0, 1.0)
    segments += [*bad_parity, (1, 3.0), *bad_stop, (1, 15.0), *stream([0x55], parity="even")]
    result = decode("uart", render(segments, 9600, 10), baud=9600, parity="even")
    check_rows(result)
    assert values(result) == [0x10, 0x20, 0x31, 0x42, 0x55]
    assert [a.error for a in of(result, "data")] == [False, False, True, True, False]
    assert len(of(result, "parity_error")) == 1 and len(of(result, "frame_error")) == 1


def test_uart_break():
    segments = [*stream(b"a"), (0, 25.0), (1, 5.0), *stream(b"b")]
    result = decode("uart", render(segments, 9600, 10), baud=9600)
    assert values(result) == list(b"ab")
    (mark,) = of(result, "break")
    assert mark.detail["duration"] == pytest.approx(25 / 9600, rel=0.01)
    assert not errors(result)


def test_uart_packets_are_split_at_gaps():
    segments = [*stream(b"abc"), (1, 50.0), *stream(b"de"), (1, 25.0), *stream(b"f")]
    trace = render(segments, 9600, 10)
    assert [a.value for a in of(decode("uart", trace), "packet")] == [ord("a"), ord("d")]
    texts = [a.text for a in of(decode("uart", trace, packet_gap=2.0), "packet")]
    assert texts == ["abc (3 bytes)", "de (2 bytes)", "f (1 byte)"]
    assert not of(decode("uart", trace, packet_gap=0), "packet")


@pytest.mark.parametrize("error", [-0.035, 0.035])
def test_uart_tolerates_a_wrong_baud_rate(error):
    data = list(range(0, 256, 7))
    result = decode("uart", render(stream(data), 9600, 16), baud=9600 * (1 + error))
    assert values(result) == data and not errors(result)


def test_uart_record_starts_and_ends_inside_a_character():
    data = np.random.default_rng(9).integers(0, 256, 80).tolist()
    trace = render(stream(data), 115200, 8)
    for cut in (30, 47, 63, 71):  # bits into the first characters, 30 of them idle
        y = trace.y[cut * 8 : -(30 * 8 + 45)]
        result = decode("uart", Trace("CH1", y, trace.dt), baud=115200)
        got = values(result)
        assert len(got) >= 70
        assert bytes(got[5:]) in bytes(data)
        assert len(errors(result)) <= 2


def test_uart_tx_and_rx_are_independent():
    tx = render(stream(b"request"), 9600, 40)
    rx = render(stream(b"reply"), 38400, 10, idle=60, name="CH2")
    settings = DecoderSettings(sources={"tx": "CH1", "rx": "CH2"})
    result = run_decoder(settings, {"CH1": tx, "CH2": rx})
    check_rows(result)
    assert bytes(values(result, row="data")) == b"request"
    assert bytes(values(result, row="data/rx")) == b"reply"
    assert {a.detail["line"] for a in of(result, "data")} == {"tx", "rx"}
    bauds = {a.row: a.detail["baud"] for a in of(result, "packet")}
    assert bauds == pytest.approx({"frame": 9600, "frame/rx": 38400})


def test_uart_auto_baud_without_single_bit_pulses():
    """0xF0 repeated has only pulses of five bits; 1920 baud is not a standard rate."""
    result = decode("uart", render(stream([0xF0] * 20), 9600, 10))
    assert values(result) == [0xF0] * 20


def test_uart_hides_bits_of_long_records():
    signal = logic_signal(stream([0x55] * 3000), 9600)
    uart = REGISTRY["uart"]
    assert not of(uart(baud=9600).decode({"tx": signal}), "bit")
    assert len(of(uart(baud=9600).decode({"tx": signal}), "start")) == 3000
    assert len(of(uart(baud=9600, bits="on").decode({"tx": signal}), "bit")) == 24000
    assert not of(uart(baud=9600, bits="off").decode({"tx": signal}), "bit", "stop")


# ---------------------------------------------------------------- MIDI


def midi(data, **options):
    segments = data if isinstance(data[0], tuple) else stream(data)
    return decode("midi", render(segments, 31250, 32), **options)


def test_midi_messages():
    result = midi([0x90, 60, 100, 0x82, 61, 64, 0xB0, 7, 127, 0xC5, 9, 0xD1, 33, 0xE0, 0, 0x40, 0xA0, 62, 5])
    check_rows(result)
    frames = [a for a in result if a.row == "frame"]
    assert [a.kind for a in frames] == [
        "note_on",
        "note_off",
        "control_change",
        "program_change",
        "channel_pressure",
        "pitch_bend",
        "poly_pressure",
    ]
    assert frames[0].text == "Note On: C4 100 ch 1" and frames[0].value == 60
    assert frames[1].text == "Note Off: C#4 64 ch 3"
    assert frames[2].text == "Volume = 127 ch 1"
    assert frames[3].text == "Program Change: 10 ch 6" and frames[3].value == 9
    assert frames[5].detail["bend"] == 0
    assert not errors(result)


def test_midi_running_status_with_realtime_inside():
    result = midi([0x90, 60, 100, 64, 0xF8, 101, 67, 0])
    notes = of(result, "note_on")
    assert [(a.detail["note"], a.detail["velocity"]) for a in notes] == [(60, 100), (64, 101), (67, 0)]
    assert "Off" in notes[2].text
    assert [a.text for a in of(result, "realtime")] == ["Timing Clock"]
    assert not errors(result)
    byte = 10 / 31250
    assert notes[1].t_start - notes[0].t_start == pytest.approx(3 * byte, rel=0.02)


def test_midi_sysex_and_common():
    result = midi([0xF0, 0x43, 1, 2, 3, 0xF7, 0xF2, 0x10, 0x01, 0xF6])
    (sysex,) = of(result, "sysex")
    assert sysex.detail["data"] == [0x43, 1, 2, 3] and sysex.value == 0x43 and not sysex.error
    assert [a.text for a in of(result, "system_common")] == ["Song Position: 144", "Tune Request"]
    assert not errors(result)


def test_midi_protocol_errors():
    result = midi([0x90, 60, 0xB0, 7, 1, 0xF6, 5])
    assert [a.text for a in of(result, "protocol_error")] == [
        "Message is incomplete",
        "Data byte without status",
    ]
    assert [a.kind for a in result if a.row == "frame"] == ["control_change", "system_common"]


def test_midi_octave_names_and_inversion():
    trace = render(stream([0x90, 60, 1]), 31250, 32, high=0.0, low=5.0)
    result = decode("midi", trace, inverted=True, middle_c="C3")
    assert of(result, "note_on")[0].short == "C3"


# ---------------------------------------------------------------- DMX512


def dmx_packet(slots, code=0, brk=100, mab=12):
    """In units of 4 us bits."""
    return [(0, brk / 4), (1, mab / 4), *stream([code, *slots], stop=2.0)]


@pytest.mark.parametrize("sps", [4, 10])
def test_dmx_packets(sps):
    a = np.random.default_rng(0).integers(0, 256, 512).tolist()
    b = [255, 0, 128]
    segments = [*dmx_packet(a), (1, 20.0), *dmx_packet(b), (1, 5.0)]
    result = decode("dmx512", render(segments, 250e3, sps))
    check_rows(result)
    frames = of(result, "frame")
    assert [f.detail["slots"] for f in frames] == [a, b]
    assert [f.text for f in frames] == ["DMX dimmer levels: 512 slots", "DMX dimmer levels: 3 slots"]
    assert not errors(result)
    assert of(result, "break")[0].detail["duration"] == pytest.approx(100e-6, abs=1.1e-6)
    assert of(result, "mab")[0].detail["duration"] == pytest.approx(12e-6, abs=1.1e-6)
    assert [s.detail["slot"] for s in of(result, "slot")][:512] == list(range(1, 513))


def test_dmx_percent_and_timing_errors():
    segments = [*dmx_packet([255, 51], brk=70, mab=4), *dmx_packet([0])]
    result = decode("dmx512", render(segments, 250e3, 20), values="percent")
    assert [a.short for a in of(result, "slot")] == ["100 %", "20 %", "0 %"]
    assert len(of(result, "timing_error")) == 2


def test_dmx_spike_in_the_break_and_break_at_the_record_end():
    segments = [
        *dmx_packet([1, 2]),
        (1, 4.0),
        (0, 10.0),
        (1, 0.1),
        (0, 15.0),
        (1, 3.0),
        *stream([0, 7], stop=2.0),
    ]
    trace = render([*segments, (0, 25.0)], 250e3, 40)
    result = decode("dmx512", Trace("CH1", trace.y[: -(30 + 7) * 40], trace.dt))
    assert [f.detail["slots"] for f in of(result, "frame")] == [[1, 2], [7]]
    assert len(of(result, "break")) == 3 and not errors(result)


def test_dmx_all_zero_slots_are_not_breaks():
    result = decode("dmx512", render(dmx_packet([0] * 100), 250e3, 10))
    assert len(of(result, "break")) == 1 and len(of(result, "slot")) == 100 and not errors(result)


def test_dmx_record_starting_inside_a_packet():
    trace = render([*dmx_packet(range(200)), *dmx_packet([1, 2, 3])], 250e3, 10)
    result = decode("dmx512", Trace("CH1", trace.y[9000:], trace.dt))
    assert [f.detail["slots"] for f in of(result, "frame")] == [[1, 2, 3]]
    assert not errors(result)


def test_rdm_message():
    """GET DEVICE_INFO: sub-start 01, length 24, destination, source, TN, port, count, sub-device,
    CC 0x20, PID 0x0060, PDL 0."""
    message = [0x01, 24, *bytes.fromhex("48500000AABB"), *bytes.fromhex("7FF012345678"), 5, 1, 0, 0, 0]
    message += [0x20, 0x00, 0x60, 0]
    total = 0xCC + sum(message)
    good = [*message, total >> 8, total & 0xFF]
    result = decode("dmx512", render([*dmx_packet(good, 0xCC), (1, 100.0)], 250e3, 10))
    (frame,) = of(result, "frame")
    assert frame.text.startswith("RDM GET DEVICE_INFO 7FF0:12345678")
    assert frame.detail["destination"] == "4850:0000AABB" and not frame.error
    good[-1] ^= 1
    result = decode("dmx512", render([*dmx_packet(good, 0xCC), (1, 200.0)], 250e3, 10))
    assert len(of(result, "checksum_error")) == 1


# ---------------------------------------------------------------- Modbus RTU


def crc16_reference(data):
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def rtu(*data):
    crc = crc16_reference(data)
    return [*data, crc & 0xFF, crc >> 8]


def modbus(frames, baud=19200, parity="even", sps=8, line_parity=None, **options):
    segments = []
    for f in frames:
        segments += [*stream(f, parity=line_parity or parity), (1, 60.0)]
    return decode("modbus", render(segments, baud, sps, idle=80), parity=parity, **options)


def test_checksums_match_published_check_values():
    assert crc16(list(b"123456789")) == 0x4B37  # CRC-16/MODBUS in the CRC RevEng catalogue
    assert lin_checksum([0x4A, 0x55, 0x93, 0xE5]) == 0xE6  # example of the LIN specification


def test_modbus_known_frame():
    # Example from the Modicon protocol guide: read holding registers, unit 17, CRC 76 87.
    assert rtu(0x11, 0x03, 0x00, 0x6B, 0x00, 0x03) == [0x11, 0x03, 0x00, 0x6B, 0x00, 0x03, 0x76, 0x87]
    result = modbus([[0x11, 0x03, 0x00, 0x6B, 0x00, 0x03, 0x76, 0x87]])
    check_rows(result)
    (frame,) = of(result, "frame")
    assert frame.detail["role"] == "request" and frame.detail["crc_ok"] and frame.value == 17
    assert "Read Holding Registers: 3 from 107" in frame.text


def test_modbus_request_and_response():
    frames = [
        rtu(17, 3, 0, 107, 0, 2),
        rtu(17, 3, 4, 0x02, 0x2B, 0x00, 0x64),
        rtu(1, 6, 0, 1, 0, 3),
        rtu(1, 6, 0, 1, 0, 3),
        rtu(1, 16, 0, 1, 0, 2, 4, 0, 10, 1, 2),
        rtu(1, 16, 0, 1, 0, 2),
        rtu(1, 5, 0, 0xAC, 0xFF, 0),
        rtu(2, 0x83, 2),
    ]
    result = modbus(frames)
    check_rows(result)
    roles = [a.detail["role"] for a in of(result, "frame")]
    assert roles == [
        "request",
        "response",
        "request",
        "response",
        "request",
        "response",
        "request",
        "exception",
    ]
    texts = [a.text for a in of(result, "value")]
    assert texts[:2] == ["Register 107: 555", "Register 108: 100"]
    assert "172 = ON" in of(result, "frame")[6].text
    (exception,) = of(result, "exception")
    assert exception.text == "Exception: Illegal Data Address"
    assert [a for a in errors(result) if a.row == "warning"] == []


def test_modbus_ambiguous_coil_response():
    """Three data bytes make a response as long as a request; the context decides."""
    request, response = rtu(1, 1, 0, 0, 0, 20), rtu(1, 1, 3, 0x0F, 0x01, 0x02)
    roles = [a.detail["role"] for a in of(modbus([request, response]), "frame")]
    assert roles == ["request", "response"]
    assert of(modbus([rtu(1, 1, 3, 0x0F, 0, 5)]), "frame")[0].detail["role"] == "request"


def test_modbus_crc_error_and_short_frame():
    bad = rtu(1, 3, 0, 0, 0, 1)
    bad[3] ^= 4
    result = modbus([bad, [1, 2], rtu(1, 7)], parity="none")
    assert len(of(result, "crc_error")) == 1 and len(of(result, "short_frame")) == 1
    assert [a.detail["crc_ok"] for a in of(result, "frame")] == [False, True]


@pytest.mark.parametrize("parity", ["none", "even", "odd"])
def test_modbus_automatic_parity(parity):
    frames = [rtu(17, 3, 0, 107, 0, 2), rtu(17, 3, 4, 0x02, 0x2B, 0x00, 0x64)]
    result = modbus(frames, parity="auto", line_parity=parity)
    assert [a.detail["crc_ok"] for a in of(result, "frame")] == [True, True]
    assert not errors(result)


def test_modbus_two_lines():
    request, response = rtu(9, 4, 0, 8, 0, 1), rtu(9, 4, 2, 0x12, 0x34)
    tx = render([*stream(request), (1, 200.0)], 9600, 10, idle=60)
    rx = render([(1, 120.0), *stream(response), (1, 10.0)], 9600, 10, idle=60, name="CH2")
    settings = DecoderSettings(
        protocol="modbus", options={"parity": "none"}, sources={"bus": "CH1", "rx": "CH2"}
    )
    result = run_decoder(settings, {"CH1": tx, "CH2": rx})
    frames = of(result, "frame")
    assert [(a.row, a.detail["role"]) for a in frames] == [("frame", "request"), ("frame/rx", "response")]
    assert of(result, "value")[0].text == f"Register 8: {0x1234}"


def test_modbus_truncated_record():
    frames = [rtu(1, 3, 0, 0, 0, 1), rtu(1, 3, 2, 0, 5), rtu(2, 3, 0, 0, 0, 1)]
    segments = []
    for f in frames:
        segments += [*stream(f), (1, 60.0)]
    trace = render(segments, 9600, 10, idle=60)
    cut = Trace("CH1", trace.y[850:-1350], trace.dt)
    result = decode("modbus", cut, parity="none", baud=9600)
    assert [a.detail["role"] for a in of(result, "frame")] == ["response"]
    assert not of(result, "crc_error", "short_frame")


# ---------------------------------------------------------------- LIN


def lin_pid(identifier):
    bit = [identifier >> i & 1 for i in range(6)]
    return (
        identifier | (bit[0] ^ bit[1] ^ bit[2] ^ bit[4]) << 6 | (1 - (bit[1] ^ bit[3] ^ bit[4] ^ bit[5])) << 7
    )


def lin_sum(data):
    total = 0
    for v in data:
        total += v
        if total > 255:
            total -= 255
    return 255 - total


def lin_frame(identifier, data, enhanced=True, pid=None, checksum=None, brk=13.0):
    pid = lin_pid(identifier) if pid is None else pid
    out = [(0, brk), (1, 1.0), *stream([0x55, pid]), (1, 2.0)]
    if data is None:
        return [*out, (1, 60.0)]
    if checksum is None:
        checksum = lin_sum([pid, *data] if enhanced else data)
    return [*out, *stream([*data, checksum], gap=0.5), (1, 30.0)]


def test_lin_published_identifiers():
    # Protected identifiers from the LIN 2.1 specification, table 2.4.
    assert [lin_pid(i) for i in (0x00, 0x01, 0x3C, 0x3D)] == [0x80, 0xC1, 0x3C, 0x7D]


@pytest.mark.parametrize("sps", [4.5, 20])
@pytest.mark.parametrize("baud", [9600, 19200, 10417])
def test_lin_frames(sps, baud):
    frames = [(0x12, [1, 2, 3, 4], True), (0x3C, list(range(8)), False), (0x05, [0xFF, 0x00], False)]
    segments = []
    for identifier, data, enhanced in frames:
        segments += lin_frame(identifier, data, enhanced)
    result = decode("lin", render(segments, baud, sps, high=12, low=0.8, noise=0.2))
    check_rows(result)
    got = of(result, "frame")
    assert [(a.value, a.detail["data"], a.detail["checksum"] == "enhanced") for a in got] == frames
    assert all(a.detail["checksum_ok"] for a in got) and not errors(result)
    assert got[0].detail["baud"] == pytest.approx(baud, rel=0.03)
    assert len(of(result, "break")) == 3


def test_lin_errors():
    segments = [
        *lin_frame(0x10, [1, 2], checksum=0x00),
        *lin_frame(0x11, [1, 2], pid=lin_pid(0x11) ^ 0x80),
        *lin_frame(0x12, None),
        *lin_frame(0x13, [7]),
    ]
    result = decode("lin", render(segments, 19200, 20))
    check_rows(result)
    assert [a.value for a in of(result, "id")] == [0x10, 0x11, 0x12, 0x13]
    for kind in ("checksum_error", "parity_error", "no_response"):
        assert len(of(result, kind)) == 1, kind
    assert len(errors(of(result, "frame"))) == 2


def test_lin_fixed_length_and_model():
    segments = [*lin_frame(0x20, [1, 2]), *lin_frame(0x21, [1, 2, 3, 4])]
    trace = render(segments, 19200, 20)
    result = decode("lin", trace, length=2)
    assert [a.detail["checksum_ok"] for a in of(result, "frame")] == [True, False]
    result = decode("lin", trace, checksum="classic")
    assert len(of(result, "checksum_error")) == 2


def test_lin_damaged_sync_needs_the_baud_rate():
    broken = [(0, 13.0), (1, 1.0), *stream([0x57, 0x80]), (1, 30.0)]
    trace = render([*broken, *lin_frame(0x20, [1, 2])], 19200, 20)
    for options in ({}, {"baud": 19200}):
        result = decode("lin", trace, **options)
        assert len(of(result, "sync_error")) == 1 and len(of(result, "frame")) == 1


def test_lin_truncated_record_is_not_an_error():
    trace = render(lin_frame(0x12, list(range(8))), 19200, 20)
    for cut in (1300, 1500, 1900, 2300):
        result = decode("lin", Trace("CH1", trace.y[:cut], trace.dt))
        assert not errors(result), cut


# ---------------------------------------------------------------- robustness and speed


@pytest.mark.parametrize("protocol", ["uart", "midi", "dmx512", "modbus", "lin"])
def test_garbage_never_raises(protocol):
    cls = REGISTRY[protocol]
    rng = np.random.default_rng(11)
    for i in range(150):
        n = int(rng.integers(0, 300))
        scale = 10 ** rng.uniform(-6.5, -3)
        steps = rng.exponential(3, n) if i % 2 else rng.integers(1, 12, n)
        edges = rng.uniform(-1, 1) + np.cumsum(steps * scale)
        stop = float(edges[-1] if n else 0) + scale * rng.uniform(0, 30)
        signals = {
            line.key: LogicSignal(
                bool(rng.integers(2)), edges, float(edges[0] if n else 0) - scale, stop, scale / 8
            )
            for line in cls.lines
        }
        options = {}
        for option in cls.options:
            if option.choices:
                options[option.key] = option.choices[rng.integers(len(option.choices))]
            elif option.key == "baud":
                options[option.key] = rng.choice([0.0, 1 / scale, 1e9, -3, np.nan])
            elif isinstance(option.default, bool):
                options[option.key] = bool(rng.integers(2))
            else:
                options[option.key] = rng.choice([0, 1, 5, 1e12, "x"])
        result = cls(**options).decode(signals)
        check_rows(result)
    assert cls().decode({}) == []


@pytest.mark.parametrize("protocol", ["uart", "midi", "dmx512", "modbus", "lin"])
def test_noise_gives_nothing(protocol):
    y = np.random.default_rng(2).normal(3.3, 0.05, 20000)
    assert decode(protocol, Trace("CH1", y, 1e-6)) == []


@pytest.mark.parametrize(
    ("protocol", "baud", "count"), [("uart", 921600, 46080), ("dmx512", 250e3, 11000), ("midi", 31250, 1560)]
)
def test_half_a_second_of_dense_traffic(protocol, baud, count):
    rng = np.random.default_rng(3)
    if protocol == "uart":
        segments = stream(rng.integers(0, 256, count).tolist())
    elif protocol == "midi":
        segments = stream([0x90, *rng.integers(1, 128, count - 1).tolist()])
    else:
        segments = [s for _ in range(count // 513) for s in dmx_packet(rng.integers(0, 256, 512).tolist())]
    signal = logic_signal(segments, baud)
    decoder = REGISTRY[protocol]()
    start = time.process_time()  # the machine may be busy
    result = decoder.decode({decoder.lines[0].key: signal})
    assert time.process_time() - start < 1.0  # 0.2 s on an idle machine for the fastest case
    assert len(result) > count and not errors(result)
