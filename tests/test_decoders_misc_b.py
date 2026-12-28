# SPDX-License-Identifier: GPL-3.0-or-later
"""SENT, DCC, PS/2, PWM, quadrature and two-line state decoders.

The encoders below are written from the protocol definitions and know nothing about the
decoders.  A signal is described as a list of (level, seconds) pieces.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import time

import numpy as np
import pytest

from scopestudio.decoders.base import REGISTRY, Annotation, LogicSignal
from scopestudio.decoders.dcc import DccDecoder, explain_packet
from scopestudio.decoders.parallel2 import Parallel2Decoder
from scopestudio.decoders.ps2 import EXTENDED_CODES, SCAN_CODES, Ps2Decoder
from scopestudio.decoders.pwm import PwmDecoder
from scopestudio.decoders.quadrature import QuadratureDecoder
from scopestudio.decoders.sent import (
    SentDecoder,
    crc4_legacy,
    crc4_recommended,
    crc4_with_status,
    crc6_enhanced,
)
from timing import budget

US = 1e-6
ALL = (SentDecoder, DccDecoder, Ps2Decoder, PwmDecoder, QuadratureDecoder, Parallel2Decoder)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def logic(pieces, *, scale=1.0, jitter=0.0, seed=1, dt=1e-8) -> LogicSignal:
    """Pieces of (level, seconds) -> LogicSignal.  ``jitter`` moves every edge by up to +-jitter s."""
    rng = random.Random(seed)
    merged: list[list] = []
    for level, seconds in pieces:
        if merged and merged[-1][0] == bool(level):
            merged[-1][1] += seconds
        elif seconds > 0:
            merged.append([bool(level), seconds])
    edges, now = [], 0.0
    for _, seconds in merged[:-1]:
        now += seconds * scale
        edges.append(now + rng.uniform(-jitter, jitter))
    stop = now + merged[-1][1] * scale
    return LogicSignal(merged[0][0], np.array(edges, dtype=float), 0.0, stop, dt)


def cut(signal: LogicSignal, a: float, b: float) -> LogicSignal:
    """The part of a record between two instants."""
    inside = signal.edges[(signal.edges > a) & (signal.edges < b)]
    return LogicSignal(bool(signal.level_at(a)), inside, a, b, signal.dt)


def inverted(signal: LogicSignal) -> LogicSignal:
    return LogicSignal(not signal.initial, signal.edges, signal.t_start, signal.t_stop, signal.dt)


def of(annotations: list[Annotation], *kinds: str) -> list[Annotation]:
    return [a for a in annotations if a.kind in kinds]


def values(annotations: list[Annotation], *kinds: str) -> list[int | None]:
    return [a.value for a in of(annotations, *kinds)]


def texts(annotations: list[Annotation], *kinds: str) -> list[str]:
    return [a.text for a in of(annotations, *kinds)]


def check(annotations: list[Annotation]) -> None:
    """What every decoder promises: order, known rows, no overlap inside a row, plain Python values."""
    assert all(a.t_start <= b.t_start for a, b in itertools.pairwise(annotations))
    ends: dict[str, float] = {}
    for a in annotations:
        assert a.row in ("bits", "data", "frame", "warning")
        assert math.isfinite(a.t_start) and math.isfinite(a.t_stop) and a.t_stop >= a.t_start
        assert a.t_start >= ends.get(a.row, -math.inf) - 1e-9, f"overlap in row {a.row}: {a}"
        ends[a.row] = a.t_stop
        assert a.value is None or type(a.value) is int
        assert type(a.t_start) is float and type(a.t_stop) is float
        assert a.kind and a.text
        assert a.kind != "error" or a.error
        json.dumps(a.detail, allow_nan=False)


# --------------------------------------------------------------------------------------
# SENT
# --------------------------------------------------------------------------------------


def polynomial_crc(bits, poly, width, seed):
    """Remainder of the message, with ``seed`` in front of it, modulo ``poly``: schoolbook long division."""
    register = [seed >> k & 1 for k in reversed(range(width))]
    for bit in bits:
        carry = register.pop(0)
        register.append(bit)
        if carry:
            register = [r ^ (poly >> k & 1) for r, k in zip(register, reversed(range(width)), strict=True)]
    return int("".join(map(str, register)), 2)


def nibble_bits(nibbles):
    return [n >> k & 1 for n in nibbles for k in (3, 2, 1, 0)]


def test_crc4_against_the_polynomial():
    rng = random.Random(1)
    for _ in range(300):
        data = [rng.randrange(16) for _ in range(rng.randrange(1, 8))]
        # x^4 + x^3 + x^2 + 1, seed 5; the revision of 2010 appends four zero bits
        assert crc4_legacy(data) == polynomial_crc(nibble_bits(data), 0b1101, 4, 5)
        assert crc4_recommended(data) == polynomial_crc(nibble_bits([*data, 0]), 0b1101, 4, 5)


def test_crc4_of_infineon():
    # TLE4998S: the seed is combined with the status nibble before the division.
    for status, data in ((0, [1, 2, 3, 4, 5, 6]), (9, [15, 0, 15, 0, 7, 8])):
        message = nibble_bits([status ^ 5, *data, 0])
        assert crc4_with_status(status, data) == polynomial_crc(message, 0b1101, 4, 0)


def test_crc6_with_published_values():
    """US patent 8,694,879 lists data words of message ID 0x01 whose CRC is 0x1B."""
    words = "000 83E 867 88C 8D5 903 95A 9B1 9E8 A1D A44 AAF AF6 B20 B79 B92 BCB C21 C78 C93 CCA D1C D45 DAE"
    for word in [*words.split(), "DF7", "E02", "E5B", "EB0", "EE9", "F3F", "F66", "F8D", "FD4"]:
        data = [int(word, 16) >> k & 1 for k in reversed(range(12))]
        side = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]  # 0, C, ID 7-4, 0, ID 3-0, 0
        assert crc6_enhanced([b for pair in zip(data, side, strict=True) for b in pair]) == 0x1B


def sent_frame(status, data, tick, *, crc=crc4_recommended, pause=0, low=5):
    """Every pulse is 5 ticks low, then high; its value is its length."""
    lengths = [56, 12 + status, *(12 + d for d in data), 12 + crc(data)] + ([pause] if pause else [])
    return [piece for n in lengths for piece in ((0, low * tick), (1, (n - low) * tick))]


def sent_line(frames, tick):
    """Frames, then the falling edge that ends the last pulse."""
    return [(1, 200 * tick), *frames, (0, 5 * tick), (1, 200 * tick)]


SENT_DATA = [[1, 2, 3, 4, 5, 6], [0] * 6, [15] * 6, [15, 0, 0, 0, 15, 0], [8, 7, 0, 15, 3, 12]] * 3


@pytest.mark.parametrize("tick", [3e-6, 90e-6])
@pytest.mark.parametrize("scale", [0.95, 1.05])
@pytest.mark.parametrize("pause", [False, True])
@pytest.mark.parametrize(
    ("mode", "crc"),
    [("Recommended (2010)", crc4_recommended), ("Legacy (2008)", crc4_legacy)],
)
def test_sent_everything_automatic(tick, scale, pause, mode, crc):
    pieces = []
    for data in SENT_DATA:
        used = 56 + 12 * 8 + 5 + sum(data) + crc(data)
        # With a pause pulse all frames have the same length.
        pieces += sent_frame(5, data, tick, crc=crc, pause=330 - used if pause else 0)
    signal = logic(sent_line(pieces, tick), scale=scale, jitter=0.12 * tick)
    out = SentDecoder().decode({"data": signal})
    check(out)
    assert values(out, "data") == [int("".join(f"{d:X}" for d in data), 16) for data in SENT_DATA]
    assert not of(out, "error") and set(values(out, "status")) == {5}
    assert bool(of(out, "pause")) is pause
    first = of(out, "data")[0]
    assert first.detail["crc_mode"] == mode and first.detail["tick"] == pytest.approx(tick * scale, rel=0.01)
    assert first.detail["signal1"] == 0x123 and first.detail["signal2"] == 0x654
    assert first.t_start == pytest.approx((200 + 56 + 17) * tick * scale, abs=0.2 * tick)
    assert first.t_stop == pytest.approx((200 + 56 + 17 + 72 + 21) * tick * scale, abs=0.2 * tick)
    plain = SentDecoder(signal2_reversed=False).decode({"data": signal})
    assert of(plain, "data")[0].detail["signal2"] == 0x456


@pytest.mark.parametrize("size", [1, 3, 4, 5, 8])
def test_sent_other_lengths_and_inverted_line(size):
    rng = random.Random(size)
    frames = [[rng.randrange(16) for _ in range(size)] for _ in range(20)]
    pieces = [p for data in frames for p in sent_frame(0, data, 5e-6)]
    signal = inverted(logic(sent_line(pieces, 5e-6), jitter=0.3e-6))
    out = SentDecoder(invert=True).decode({"data": signal})
    check(out)
    assert [a.detail["nibbles"] for a in of(out, "data")] == frames and not of(out, "error")


def test_sent_repeating_worst_case_for_the_tick_time():
    """F, 0, 0, 0 looks like a calibration pulse of 27 ticks followed by valid nibbles."""
    pieces = [p for _ in range(10) for p in sent_frame(0, [15, 0, 0, 0, 0, 0], 3e-6)]
    out = SentDecoder().decode({"data": logic(sent_line(pieces, 3e-6))})
    assert values(out, "data") == [0xF00000] * 10 and not of(out, "error")


def test_sent_errors():
    good = [1, 2, 3, 4, 5, 6]
    frames = [sent_frame(0, good, 3e-6) for _ in range(6)]
    wrong = sent_frame(0, good, 3e-6, crc=lambda d: crc4_recommended(d) ^ 1)
    short = sent_frame(0, good[:4], 3e-6)
    long_nibble = sent_frame(0, good, 3e-6)
    long_nibble[5] = (1, 30 * 3e-6)
    order = [*frames[:2], wrong, frames[2], short, frames[3], long_nibble, *frames[4:]]
    out = SentDecoder().decode({"data": logic(sent_line([p for f in order for p in f], 3e-6))})
    check(out)
    assert len(of(out, "error")) == 3
    assert [a.error for a in of(out, "data")] == [False, False, True, False, False, False, False]
    found = " ".join(texts(out, "error"))
    assert "CRC error" in found and "instead of 8" in found and "35.0 ticks" in found
    assert not of(
        SentDecoder(crc="Do not check", nibbles=6).decode({"data": logic(sent_line(wrong * 2, 3e-6))}),
        "error",
    )
    # The clock of the sensor jumps by 10 %: more than the 1/64 that J2716 allows.
    out = SentDecoder().decode(
        {"data": logic(sent_line(frames[0] * 3 + sent_frame(0, good, 3.3e-6) * 3, 3e-6))}
    )
    assert len(of(out, "error")) == 1 and "+10" in of(out, "error")[0].text


def short_serial(identifier, value):
    """16 status nibbles: bit 3 marks the first frame, bit 2 carries ID, data and CRC."""
    nibbles = [identifier, value >> 4, value & 15]
    data = nibble_bits([*nibbles, crc4_recommended(nibbles)])
    return [(8 if k == 0 else 0) | bit << 2 for k, bit in enumerate(data)]


def enhanced_serial(identifier, value, wide=False):
    """18 status nibbles.  Bit 3: 1111110 C IIII 0 IIII 0; bit 2: CRC-6, then 12 data bits."""

    def split(number, n):
        return [number >> k & 1 for k in reversed(range(n))]

    if wide:
        tail = [0, 1, *split(identifier, 4), 0, *split(value >> 12, 4), 0]
    else:
        tail = [0, 0, *split(identifier >> 4, 4), 0, *split(identifier & 15, 4), 0]
    low = split(value & 0xFFF, 12)
    # Message bits of frames 7-18 (bit 2 first) and six zeros, divided by x^6 + x^4 + x^3 + 1
    message = [b for pair in zip(low, tail, strict=True) for b in pair] + [0] * 6
    crc = polynomial_crc(message, 0b011001, 6, 0b010101)
    side = [1] * 6 + tail
    data = split(crc, 6) + low
    return [s << 3 | d << 2 for s, d in zip(side, data, strict=True)]


def test_sent_serial_messages():
    tick = 3e-6
    statuses = short_serial(3, 0xA7) * 2 + [0] + short_serial(15, 0x01)
    pieces = [p for s in statuses for p in sent_frame(s, [1, 2, 3, 4, 5, 6], tick)]
    out = SentDecoder().decode({"data": logic(sent_line(pieces, tick))})
    check(out)
    messages = of(out, "serial")
    assert [(m.detail["id"], m.value, m.error) for m in messages] == [
        (3, 0xA7, False),
        (3, 0xA7, False),
        (15, 1, False),
    ]
    assert messages[0].detail["format"] == "short" and messages[0].row == "frame"

    statuses = (
        enhanced_serial(0x01, 0x83E) + enhanced_serial(0xC5, 0x123) + enhanced_serial(9, 0xBEEF, wide=True)
    )
    pieces = [p for s in statuses for p in sent_frame(s, [6, 5, 4], tick)]
    signal = logic(sent_line(pieces, tick))
    out = SentDecoder().decode({"data": signal})
    check(out)
    got = [(m.detail["id"], m.value, m.error) for m in of(out, "serial")]
    assert got == [(1, 0x83E, False), (0xC5, 0x123, False), (9, 0xBEEF, False)]
    assert not of(SentDecoder(serial="Off").decode({"data": signal}), "serial")

    # One flipped data bit makes the message, not the frames, wrong.
    statuses[10] ^= 4
    pieces = [p for s in statuses for p in sent_frame(s, [6, 5, 4], tick)]
    out = SentDecoder().decode({"data": logic(sent_line(pieces, tick))})
    assert [m.error for m in of(out, "serial")] == [True, False, False] and not of(out, "error")


def test_sent_single_frame_and_lost_frame():
    data = [1, 2, 3, 4]
    out = SentDecoder().decode({"data": logic(sent_line(sent_frame(0, data, 3e-6), 3e-6))})
    assert values(out, "data") == [0x1234] and not of(out, "error")
    # A calibration pulse in the middle of a serial message is destroyed: the message would have
    # a shifted bit, so it must not be shown.
    pieces = [sent_frame(s, data, 3e-6) for s in [*short_serial(3, 0xA7), 0, *short_serial(3, 0xA8)]]
    pieces[5][1] = (1, 40 * 3e-6)
    out = SentDecoder().decode({"data": logic(sent_line([p for frame in pieces for p in frame], 3e-6))})
    check(out)
    assert values(out, "serial") == [0xA8] and of(out, "error")


def test_sent_cut_record_is_not_an_error():
    pieces = [p for data in SENT_DATA for p in sent_frame(0, data, 3e-6)]
    whole = logic(sent_line(pieces, 3e-6))
    out = SentDecoder().decode({"data": cut(whole, 200 * 3e-6 + 100e-6, whole.t_stop - 1.1e-3)})
    check(out)
    sent = [int("".join(f"{d:X}" for d in data), 16) for data in SENT_DATA]
    got = values(out, "data")
    assert got == sent[1 : 1 + len(got)] and len(got) >= 11 and not of(out, "error")


# --------------------------------------------------------------------------------------
# DCC
# --------------------------------------------------------------------------------------


def dcc_bits(bits, level=0, zero=100 * US):
    out = []
    for bit in bits:
        half = 58 * US if bit else zero
        out += [(level, half), (1 - level, half)]
    return out


def dcc_packet(*data, preamble=14, checksum=None):
    """Preamble, 0 before every byte, exclusive-or of all bytes, 1 at the end."""
    check_byte = 0
    for byte in data:
        check_byte ^= byte
    bits = [1] * preamble
    for byte in (*data, check_byte if checksum is None else checksum):
        bits += [0, *(byte >> k & 1 for k in reversed(range(8)))]
    return [*bits, 1]


def decode_dcc(*packets, scale=1.0, jitter=0.0, level=0, **options):
    bits = [b for p in packets for b in p] + [1] * 6
    signal = logic(dcc_bits(bits, level), scale=scale, jitter=jitter)
    out = DccDecoder(**options).decode({"data": signal})
    check(out)
    return out


@pytest.mark.parametrize("scale", [0.95, 1.0, 1.05])
@pytest.mark.parametrize("level", [0, 1])  # either track polarity
def test_dcc_packets(scale, level):
    out = decode_dcc(
        dcc_packet(3, 0b01101000),  # loco 3 forward, C = 0, code 8 -> step 13 of 28
        dcc_packet(0xFF, 0x00),  # idle
        dcc_packet(0xC4, 0xD2, 0x3F, 0x80 | 101),  # loco 1234, 126 steps
        dcc_packet(0x00, 0x00),  # reset
        dcc_packet(3, 0b10010001),  # FL and F1
        dcc_packet(0x81, 0xF9),  # accessory 1
        dcc_packet(3, 0xEC, 0x00, 0x07),  # write CV1 = 7
        scale=scale,
        jitter=3 * US,
        level=level,
    )
    assert not of(out, "error") and len(of(out, "preamble")) == 7
    assert texts(out, "frame") == [
        "Loco 3: Speed 13/28, forward",
        "Idle",
        "Loco 1234 (long): Speed 100/126, forward",
        "Reset all decoders",
        "Loco 3: Light on, F1-F4: F1 on",
        "Accessory 1: straight/green on",
        "Loco 3: Write CV1 = 7",
    ]
    assert values(out, "address") == [3, 1234, 3, 3]
    assert values(out, "speed") == [13, 100] and values(out, "accessory") == [1] and values(out, "cv") == [1]
    speed = of(out, "speed")[0]
    # 14 ones, the 0, 8 address bits, the next 0; loco 3 has 6 zeros and 2 ones
    begin = 14 * 116 + 200 + 6 * 200 + 2 * 116 + 200
    assert speed.t_start == pytest.approx(begin * US * scale, abs=4 * US)
    assert speed.t_stop == pytest.approx((begin + 5 * 200 + 3 * 116) * US * scale, abs=4 * US)
    assert of(out, "frame")[0].detail["bytes"] == [3, 0x68, 0x6B]


@pytest.mark.parametrize(
    ("data", "steps", "expected"),
    [
        ([3, 0b01000000], 28, "Stop, reverse"),
        ([3, 0b01110001], 28, "Emergency stop, forward"),
        ([3, 0b01100010], 28, "Speed 1/28, forward"),  # table of S-9.2: 00010 = 1, 10010 = 2, 11111 = 28
        ([3, 0b01110010], 28, "Speed 2/28, forward"),
        ([3, 0b01001111], 28, "Speed 27/28, reverse"),
        ([3, 0b01111111], 28, "Speed 28/28, forward"),
        ([3, 0b01111111], 14, "Speed 14/14, forward, light on"),
        ([3, 0x3F, 0x00], 28, "Stop, reverse"),
        ([3, 0x3F, 0x81], 28, "Emergency stop, forward"),
        ([3, 0x3F, 0xFF], 28, "Speed 126/126, forward"),
        ([3, 0b10110101], 28, "F5-F8: F5 F7 on"),
        ([3, 0b10101000], 28, "F9-F12: F12 on"),
        ([3, 0xDE, 0x01], 28, "F13-F20: F13 on"),
        ([3, 0xDF, 0x80], 28, "F21-F28: F28 on"),
        ([3, 0xD8, 0x00], 28, "F29-F36: all off"),
        ([3, 0xDC, 0xC0], 28, "F61-F68: F67 F68 on"),
        ([3, 0xDD, 0x85], 28, "Binary state 5 on"),
        ([3, 0xC0, 0x80, 0x01], 28, "Binary state 128 on"),
        ([3, 0x12, 0x37], 28, "Consist 55"),
        ([3, 0x13, 0x37], 28, "Consist 55 reversed"),
        ([3, 0x12, 0x00], 28, "Consist off"),
        ([3, 0b11100111, 0xFF, 1], 28, "Verify CV1024 = 1"),
        ([3, 0b11101000, 0x1C, 0b11111101], 28, "Write CV29 bit 5 = 1"),
        ([3, 0xF2, 20], 28, "Acceleration CV23 = 20"),
        ([0, 0xC1, 30, 0b01001110, 1], 28, "Clock Wed 14:30, rate 1"),
        ([0, 0xC1, 0x40 | 24, 0xC7, 0xE8], 28, "Date 2024-12-24"),
        ([0, 0xC2, 0x01, 0x00], 28, "System time 256 ms"),
        ([3, 0x3D, 1, 99], 28, "Analog output 1 = 99"),
    ],
)
def test_dcc_instructions(data, steps, expected):
    parts = explain_packet(data, steps)
    assert parts[1].text == expected
    assert sum(p.count for p in parts) == len(data)


def test_dcc_two_instructions_in_one_packet():
    parts = explain_packet([10, 0b01100010, 0b10000000])
    assert [p.kind for p in parts] == ["address", "speed", "function"]


@pytest.mark.parametrize(
    ("first", "second", "user"),
    [  # table 2.2 of S-9.2.1 (linear addressing)
        (0b10000001, 0b11110000, 1),
        (0b10111111, 0b11110110, 252),
        (0b10000000, 0b11100000, 253),
        (0b10000000, 0b11100110, 256),
        (0b10000001, 0b11100000, 257),
        (0b10000001, 0b11010000, 513),
        (0b10111111, 0b10000110, 2044),
        (0b10000000, 0b11110000, 2045),
        (0b10000000, 0b11110110, 2048),
    ],
)
def test_dcc_accessory_addresses(first, second, user):
    (part,) = explain_packet([first, second | 8 | 1])
    assert part.value == user and part.detail["active"] is True and part.detail["output"] == 1
    (part,) = explain_packet([first, second & 0x7F | 1, 5])  # the same address as a signal
    assert part.value == user and part.text == f"Signal {user}: aspect 5"
    address, access = explain_packet([first, second | 8, 0b11101111, 0, 9])
    assert address.value == user and access.text == "Write CV769 = 9"


def test_dcc_service_mode():
    parts = explain_packet([0b01111100, 0x07, 0x55], service_mode=True)
    assert parts[0].text == "Write CV8 = 85"
    assert explain_packet([0b01111001, 6], service_mode=True)[0].text == "Write register 2 = 6"
    out = decode_dcc(dcc_packet(0b01110100, 0x1C, 6, preamble=20), service_mode=True)
    assert texts(out, "frame") == ["Verify CV29 = 6"]


def test_dcc_errors_and_limits():
    out = decode_dcc(dcc_packet(3, 0x68, checksum=0x6A), dcc_packet(3, 0x68))
    assert len(of(out, "error")) == 1 and [f.error for f in of(out, "frame")] == [True, False]
    assert "expected 0x6B" in of(out, "crc")[0].text
    assert not of(decode_dcc(dcc_packet(3, 0x68, preamble=9)), "frame")
    assert "only 2 bytes" in of(decode_dcc(dcc_packet(3)), "error")[0].text
    # One bit has halves of different kind.
    pieces = dcc_bits(dcc_packet(3, 0x68))
    pieces[60] = (pieces[60][0], 170 * US if pieces[60][1] < 80 * US else 58 * US)
    out = DccDecoder().decode({"data": logic([*pieces, *dcc_bits(dcc_packet(3, 0x68)), *dcc_bits([1] * 4)])})
    check(out)
    assert of(out, "error") and texts(out, "frame")[-1] == "Loco 3: Speed 13/28, forward"
    # Half bits of 70 us are neither 1 nor 0 for the standard, but they are readable.
    signal = logic(dcc_bits(dcc_packet(3, 0x68)), scale=1.2)
    assert texts(DccDecoder().decode({"data": signal}), "frame")
    strict = DccDecoder(strict=True).decode({"data": signal})
    check(strict)
    assert len(of(strict, "timing")) > 20
    assert not of(DccDecoder(strict=True).decode({"data": logic(dcc_bits(dcc_packet(3, 0x68)))}), "timing")


def test_dcc_cut_record_stretched_zero_and_feedback_gap():
    bits = dcc_packet(3, 0x68)
    whole = logic(dcc_bits(bits * 3 + [1] * 5))
    out = DccDecoder().decode({"data": cut(whole, 3e-3, whole.t_stop - 5e-3)})
    check(out)
    assert not of(out, "error") and len(of(out, "frame")) == 1
    # A stretched zero has halves of different length (analog locos on address 0).
    pieces = dcc_bits(bits + [1] * 4)
    zero = 2 * 14
    pieces[zero] = (pieces[zero][0], 4000 * US)
    assert texts(DccDecoder().decode({"data": logic(pieces)}), "frame") == ["Loco 3: Speed 13/28, forward"]
    # RailCom: the station shorts the track for 450 us shortly after the end bit.
    pause = [(0, 480 * US)]
    pieces = [*dcc_bits(bits), (0, 29 * US), *pause, *dcc_bits([1, *bits, 1, 1])]
    assert len(of(DccDecoder().decode({"data": logic(pieces)}), "frame")) == 2


# --------------------------------------------------------------------------------------
# PS/2
# --------------------------------------------------------------------------------------


class Ps2Bus:
    """Both lines as change lists; times in microseconds."""

    def __init__(self, half=40.0, jitter=0.0):
        self.now = 1000.0
        self.half = half
        self.jitter = jitter
        self.rng = random.Random(4)
        self.changes = {"clk": [], "data": []}

    def set(self, line, level, delay=0.0):
        self.changes[line].append((self.now + delay + self.rng.uniform(-self.jitter, self.jitter), level))

    def wait(self, us):
        self.now += us
        return self

    def device(self, byte, parity=None, stop=1, bits=11, gap=1000.0):
        """The device changes data 10 us before it pulls the clock low."""
        parity = 1 - byte.bit_count() % 2 if parity is None else parity
        frame = [0, *(byte >> k & 1 for k in range(8)), parity, stop]
        for bit in frame[:bits]:
            self.set("data", bit, -10)
            self.set("clk", 0)
            self.set("clk", 1, self.half)
            self.wait(2 * self.half)
        self.set("data", 1)
        return self.wait(gap)

    def host(self, byte, acknowledge=True, gap=1000.0):
        """Clock low for 120 us, data low, release; the device clocks 11 times."""
        self.set("clk", 0)
        self.set("data", 0, 110)
        self.set("clk", 1, 120)
        self.wait(300)
        for bit in [*(byte >> k & 1 for k in range(8)), 1 - byte.bit_count() % 2, 1]:
            self.set("clk", 0)
            self.set("data", bit, 8)
            self.set("clk", 1, self.half)
            self.wait(2 * self.half)
        self.set("data", 0 if acknowledge else 1, -10)
        self.set("clk", 0)
        self.set("clk", 1, self.half)
        self.wait(2 * self.half)
        self.set("data", 1)
        return self.wait(gap)

    def signals(self):
        out = {}
        for line, changes in self.changes.items():
            level, edges = 1, []
            for t, new in sorted(changes, key=lambda c: c[0]):
                if new != level:
                    edges.append(t * US)
                    level = new
            out[line] = LogicSignal(True, np.array(edges), 0.0, self.now * US, 1e-7)
        return out


@pytest.mark.parametrize("half", [30.0, 50.0])  # 10 - 16.7 kHz
def test_ps2_keys(half):
    bus = Ps2Bus(half, jitter=3.0)
    for byte in (0x1C, 0xF0, 0x1C, 0xE0, 0x75, 0xE0, 0xF0, 0x75, 0x12, 0x5A):
        bus.device(byte)
    out = Ps2Decoder().decode(bus.signals())
    check(out)
    assert not of(out, "error")
    assert values(out, "data") == [0x1C, 0xF0, 0x1C, 0xE0, 0x75, 0xE0, 0xF0, 0x75, 0x12, 0x5A]
    assert texts(out, "key", "release") == [
        "Press A", "Release A", "Press Up", "Release Up", "Press Left Shift", "Press Enter",
    ]  # fmt: skip
    assert values(out, "key") == [0x1C, 0xE075, 0x12, 0x5A]
    first = of(out, "data")[0]
    assert first.t_start == pytest.approx((1000 + 2 * half) * US, abs=5 * US)
    assert first.t_stop == pytest.approx((1000 + 18 * half) * US, abs=5 * US)
    assert [a.value for a in of(out, "bit")][:8] == [0, 0, 1, 1, 1, 0, 0, 0]


def test_ps2_host_to_device():
    bus = Ps2Bus(jitter=2.0)
    bus.host(0xED).device(0xFA).host(0x02).device(0xFA).host(0xFF, acknowledge=False)
    out = Ps2Decoder().decode(bus.signals())
    check(out)
    assert values(out, "command") == [0xED, 0x02, 0xFF] and values(out, "data") == [0xFA, 0xFA]
    assert texts(out, "host") == ["Host command: Set LEDs", "Set LEDs: Num", "Host command: Reset"]
    assert texts(out, "reply") == ["Acknowledge", "Acknowledge"]
    assert texts(out, "error") == ["Device did not acknowledge"]
    assert [a.value for a in of(out, "ack")] == [0, 0, 1]
    assert len(of(out, "request")) == 3


def test_ps2_errors():
    bus = Ps2Bus().device(0x1C, parity=1).device(0x1C, stop=0).device(0x32, bits=6).device(0x32)
    out = Ps2Decoder(device="Bytes only").decode(bus.signals())
    check(out)
    assert texts(out, "error") == ["Parity error", "Stop bit is low", "Frame ends after 6 bits"]
    assert values(out, "data") == [0x1C, 0x1C, 0x32] and [a.error for a in of(out, "data")] == [
        True,
        False,
        False,
    ]


def test_ps2_pause_id_and_mouse():
    bus = Ps2Bus()
    for byte in (0xE1, 0x14, 0x77, 0xE1, 0xF0, 0x14, 0xF0, 0x77):
        bus.device(byte)
    bus.host(0xF2).device(0xFA).device(0xAB).device(0x83).device(0x83)
    out = Ps2Decoder().decode(bus.signals())
    check(out)
    assert texts(out, "key") == ["Press Pause", "Press F7"]
    assert texts(out, "reply") == ["Acknowledge", "Keyboard ID AB 83"]

    bus = Ps2Bus()
    bus.host(0xFF).device(0xFA).device(0xAA).device(0x00).host(0xF3).device(0xFA).host(200).device(0xFA)
    for packet in ((0b00101001, 5, 0xFE), (0b00011100, 0x00, 0x10)):  # Y negative + left, X negative + middle
        for byte in packet:
            bus.device(byte, gap=300)
        bus.wait(9000)
    out = Ps2Decoder(device="Mouse").decode(bus.signals())
    check(out)
    assert texts(out, "host") == ["Host command: Reset", "Host command: Sample rate", "Sample rate: 200/s"]
    assert texts(out, "reply")[:3] == ["Acknowledge", "Self test passed", "Reply 0x00"]
    assert [a.detail for a in of(out, "mouse")] == [
        {"dx": 5, "dy": -2, "buttons": 1},
        {"dx": -256, "dy": 16, "buttons": 4},
    ]


def test_ps2_cut_record():
    bus = Ps2Bus()
    for byte in (0x55, 0x1C, 0x32, 0x21):
        bus.device(byte)
    signals = bus.signals()
    frame = 1880.0  # 11 clocks of 80 us and the gap
    part = {k: cut(s, 1000 * US + 330 * US, (1000 + 3 * frame + 500) * US) for k, s in signals.items()}
    out = Ps2Decoder().decode(part)
    check(out)
    assert values(out, "data") == [0x1C, 0x32] and not of(out, "error")


def test_scan_codes_against_the_keyboard_controller():
    """The 8042 translates set 2 to set 1, in which the keys are numbered row by row.

    The first 0x59 set 1 codes are a second, independent source for the key names.
    """
    set1 = (
        "Esc|1|2|3|4|5|6|7|8|9|0|-|=|Backspace|Tab|Q|W|E|R|T|Y|U|I|O|P|[|]|Enter|Left Ctrl|A|S|D|F|G|H|J|K|L|;|'|`|"
        "Left Shift|\\|Z|X|C|V|B|N|M|,|.|/|Right Shift|Keypad *|Left Alt|Space|Caps Lock|F1|F2|F3|F4|F5|F6|F7|F8|"
        "F9|F10|Num Lock|Scroll Lock|Keypad 7|Keypad 8|Keypad 9|Keypad -|Keypad 4|Keypad 5|Keypad 6|Keypad +|"
        "Keypad 1|Keypad 2|Keypad 3|Keypad 0|Keypad .|SysRq"
    ).split("|")
    # Translation table of the controller for 0x00-0x7F (A. Brouwer, "Keyboard scancodes", 10.3)
    table = bytes.fromhex(
        "ff43413f3d3b3c5864444240 3e0f2959 65382a701d10025a66712c1f1e11035b 672e2d201205045c68392f211413065d"
        "693130232215075e6a7232241608095f 6b33251718 0b0a606c3435262719 0c61 6d7328741a0d626e3a361c1b752b6376"
        "555677 78797a0e7b7c4f7d4b477e7f6f 5253504c4d480145574e514a37494654".replace(" ", "")
    )
    assert len(table) == 128
    to_set1 = {code: table[code] for code in range(1, 128)} | {0x83: 0x41, 0x84: 0x54}
    names = {to_set1[code]: name for code, name in SCAN_CODES.items()}
    for number, name in enumerate(set1, 1):
        assert names[number] == name, hex(number)
    assert names[0x56] == "<" and names[0x57] == "F11" and names[0x58] == "F12"
    # Extended keys share the code of the keypad key that had their function on the XT keyboard.
    pairs = {"Home": "7", "Up": "8", "Page Up": "9", "Left": "4", "Right": "6", "End": "1", "Down": "2"}
    pairs |= {"Page Down": "3", "Insert": "0", "Delete": "."}
    codes = {name: code for code, name in SCAN_CODES.items()}
    for name, key in pairs.items():
        assert EXTENDED_CODES[codes[f"Keypad {key}"]] == name


# --------------------------------------------------------------------------------------
# PWM
# --------------------------------------------------------------------------------------


def test_pwm_cycles():
    cycles = [(100 * US, 0.25), (100 * US, 0.5), (200 * US, 0.99), (50 * US, 0.01)]
    pieces = [(0, 30 * US)]
    for period, duty in cycles:
        pieces += [(1, period * duty), (0, period * (1 - duty))]
    signal = logic([*pieces, (1, 5 * US), (0, 5 * US)])
    out = PwmDecoder().decode({"data": signal})
    check(out)
    assert values(out, "duty") == [25, 50, 99, 1]
    for a, p, (period, duty) in zip(of(out, "duty"), of(out, "period"), cycles, strict=True):
        assert a.detail["duty"] == pytest.approx(100 * duty) and a.detail["width"] == pytest.approx(
            period * duty
        )
        assert p.detail["period"] == pytest.approx(period) and a.t_stop - a.t_start == pytest.approx(period)
    assert of(out, "duty")[0].text == "25.0 % (25.00 \N{MICRO SIGN}s)"
    assert texts(out, "period")[:3] == ["10.00 kHz", "10.00 kHz", "5.000 kHz"]
    low = PwmDecoder(polarity="Low").decode({"data": inverted(signal)})
    assert values(low, "duty") == [25, 50, 99, 1]
    assert values(PwmDecoder(polarity="Low").decode({"data": signal}), "duty")[0] == pytest.approx(60, abs=1)


def test_pwm_groups_and_static_levels():
    pieces = [(0, 1e-5)] + [(1, 2e-5), (0, 6e-5), (1, 6e-5), (0, 2e-5)] * 10 + [(1, 1e-5), (0, 1e-5)]
    out = PwmDecoder(group=2).decode({"data": logic(pieces)})
    check(out)
    assert values(out, "duty") == [50] * 10 and of(out, "period")[0].detail["period"] == pytest.approx(8e-5)
    out = PwmDecoder(group=8).decode({"data": logic(pieces)})
    assert len(of(out, "duty")) == 3 and of(out, "duty")[2].t_stop == pytest.approx(1e-5 + 20 * 8e-5)
    for level, duty in ((True, 100), (False, 0)):
        (a,) = PwmDecoder().decode({"data": LogicSignal(level, np.empty(0), 0.0, 1.0, 1e-6)})
        assert a.kind == "static" and a.value == duty and (a.t_start, a.t_stop) == (0.0, 1.0)


def test_pwm_servo():
    pieces = [(0, 5e-3)]
    for width in (1000, 1500, 2000, 1250, 3000):
        pieces += [(1, width * US), (0, 20e-3 - width * US)]
    signal = logic(pieces)
    out = PwmDecoder(mode="Servo").decode({"data": signal})
    check(out)
    assert [a.detail["angle"] for a in of(out, "servo")] == pytest.approx([0, 90, 180, 45, 360])
    assert values(out, "servo") == [1000, 1500, 2000, 1250, 3000]
    assert len(of(out, "error")) == 1 and "3000" in of(out, "error")[0].text
    out = PwmDecoder(mode="Servo", servo_min_us=500, servo_max_us=2500, servo_min_deg=-90, servo_max_deg=90)
    angles = [a.detail["angle"] for a in of(out.decode({"data": signal}), "servo")]
    assert angles == pytest.approx([-45, 0, 45, -22.5, 135])


# --------------------------------------------------------------------------------------
# Quadrature
# --------------------------------------------------------------------------------------


def encoder(angle, t):
    """A and B of an ideal encoder: ``angle`` in cycles at the times ``t``.  A leads with rising angle."""
    a = np.floor(angle * 2) % 2 == 0  # high in the first half of every cycle
    b = np.floor(angle * 2 - 0.5) % 2 == 0

    def line(y):
        k = np.flatnonzero(y[1:] != y[:-1]) + 1
        return LogicSignal(bool(y[0]), (t[k] + t[k - 1]) / 2, float(t[0]), float(t[-1]), float(t[1] - t[0]))

    return {"a": line(a), "b": line(b)}


def test_quadrature_direction_and_modes():
    t = np.linspace(0, 1, 100_001)
    signals = encoder(-0.1 + 10.05 * t, t)  # A rises for the first time at angle 0
    for mode, per_cycle in (("x4", 4), ("x2", 2), ("x1", 1)):
        out = QuadratureDecoder(mode=mode, lines_per_rev=10).decode(signals)
        check(out)
        expected = {4: 40, 2: 20, 1: 10}[per_cycle]
        assert values(out, "position") == list(range(1, expected + 1))
        (run,) = of(out, "forward")
        assert run.value == expected and run.detail["rpm"] == pytest.approx(60.3, rel=1e-3)
        assert of(out, "position")[0].t_start == pytest.approx(0.1 / 10.05, abs=2e-5)
        assert of(out, "position")[-1].text.startswith(f"Position {expected} (360.00")
        back = QuadratureDecoder(mode=mode, invert=True).decode(signals)
        assert values(back, "position") == [-v for v in range(1, expected + 1)]
        assert values(back, "reverse") == [-expected]


@pytest.mark.parametrize("mode", ["x1", "x2", "x4"])
@pytest.mark.parametrize("invert", [False, True])
def test_quadrature_returns_to_zero(mode, invert):
    """Whatever the counting mode, going back to the start gives the start position."""
    t = np.linspace(0, 1, 200_001)
    out = QuadratureDecoder(mode=mode, invert=invert).decode(encoder(0.3 + 7.3 * np.sin(2 * np.pi * t), t))
    check(out)
    assert values(out, "position")[-1] == 0
    peak = max(abs(v) for v in values(out, "position"))
    assert peak == pytest.approx(7.3 * int(mode[1]), abs=1)
    assert len(of(out, "forward", "reverse")) == 3


def test_quadrature_chatter_does_not_count():
    """The encoder rests exactly at an edge of A, which bounces."""
    a = LogicSignal(False, np.arange(1, 1002) * 1e-3, 0.0, 2.0, 1e-6)
    b = LogicSignal(False, np.empty(0), 0.0, 2.0, 1e-6)
    out = QuadratureDecoder().decode({"a": a, "b": b})
    assert set(values(out, "position")) == {0, 1} and values(out, "position")[-1] == 1


def test_quadrature_illegal_transition():
    a = LogicSignal(False, np.array([1.0, 3.0, 5.0, 7.0]) * 1e-3, 0.0, 0.01, 1e-6)
    b = LogicSignal(False, np.array([2.0, 4.0, 5.0 + 2e-4, 8.0]) * 1e-3, 0.0, 0.01, 1e-6)
    out = QuadratureDecoder().decode({"a": a, "b": b})  # third pair is only 0.2 us apart
    check(out)
    assert len(of(out, "error")) == 1 and of(out, "error")[0].t_start == pytest.approx(5e-3)
    assert values(out, "position")[-1] == 8  # the missed step continues in the same direction
    assert not of(QuadratureDecoder().decode({"a": a, "b": LogicSignal(False, b.edges, 0.0, 0.01, 1e-8)} | {
        "a": LogicSignal(False, a.edges, 0.0, 0.01, 1e-8)}), "error")  # fmt: skip


def test_quadrature_standstill_splits_movements():
    move = np.arange(8) * 1e-3
    a = LogicSignal(False, np.concatenate((move[::2], 1 + move[::2])), -0.1, 2.0, 1e-6)
    b = LogicSignal(False, np.concatenate((move[1::2], 1 + move[1::2])), -0.1, 2.0, 1e-6)
    out = QuadratureDecoder().decode({"a": a, "b": b})
    assert values(out, "forward") == [8, 8]
    assert of(out, "forward")[0].detail["counts_per_s"] == pytest.approx(1000)
    assert values(QuadratureDecoder(pause_ms=2000).decode({"a": a, "b": b}), "forward") == [16]


# --------------------------------------------------------------------------------------
# Two-line state
# --------------------------------------------------------------------------------------


def two_lines(states):
    """states: (value, seconds)"""
    return {k: logic([(v >> k_bit & 1, s) for v, s in states]) for k_bit, k in enumerate(("d0", "d1"))}


def test_two_line_states():
    states = [(0, 1e-3), (1, 2e-3), (3, 1e-3), (2, 5e-4), (0, 1e-3)]
    out = Parallel2Decoder().decode(two_lines(states))
    check(out)
    assert values(out, "state") == [0, 1, 3, 2, 0]
    assert [a.t_stop - a.t_start for a in out] == pytest.approx([s for _, s in states])
    assert out[0].t_start == 0.0 and out[2].text == "3 (11)"
    out = Parallel2Decoder(names="Idle, Run,,Fault", invert=True).decode(two_lines(states))
    assert [a.text for a in out] == ["Fault (11)", "2 (10)", "Idle (00)", "Run (01)", "Fault (11)"]


def test_two_line_minimum_duration():
    # 1 -> 2 with 3 us of skew, and a short dip inside state 2
    states = [(1, 1e-3), (3, 3 * US), (2, 1e-3), (0, 4 * US), (2, 1e-3), (0, 1e-3)]
    out = Parallel2Decoder(min_us=10).decode(two_lines(states))
    check(out)
    assert values(out, "state") == [1, 2, 0] and values(out, "glitch") == [3, 0]
    state = of(out, "state")[1]
    assert state.t_start == pytest.approx(1.003e-3) and state.t_stop == pytest.approx(3.007e-3)
    assert not of(Parallel2Decoder(min_us=10, show_glitches=False).decode(two_lines(states)), "glitch")
    assert values(Parallel2Decoder().decode(two_lines(states)), "state") == [1, 3, 2, 0, 2, 0]
    # Skew below one sample interval cannot be told from a simultaneous change.
    signals = two_lines([(1, 1e-3), (3, 4e-9), (2, 1e-3)])
    out = Parallel2Decoder().decode(signals)
    assert values(out, "state") == [1, 2] and not of(out, "glitch")


# --------------------------------------------------------------------------------------
# All decoders of this file
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("cls", ALL)
def test_metadata(cls):
    assert REGISTRY[cls.id] is cls
    assert cls.name and cls.description and cls.lines
    keys = [o.key for o in cls.options]
    assert len(set(keys)) == len(keys)
    for option in cls.options:
        assert option.label and type(option.default) in (bool, int, float, str)
        assert not option.choices or option.default in option.choices
        if type(option.default) in (int, float) and not option.choices:
            assert option.minimum is not None and option.maximum is not None
            assert option.minimum <= option.default <= option.maximum


def random_options(cls, rng):
    junk = [None, "", "x", -1, 0, 1, 3.7, 1e300, float("nan"), float("inf"), -5e9, True, [1], "0x", 10**400]
    options = {}
    for option in cls.options:
        roll = rng.random()
        if roll < 0.3:
            options[option.key] = rng.choice(junk)
        elif roll < 0.7 and option.choices:
            options[option.key] = rng.choice(option.choices)
        elif roll < 0.7 and option.minimum is not None:
            options[option.key] = rng.uniform(option.minimum, option.maximum)
    return options


def random_line(rng):
    np_rng = np.random.default_rng(rng.randrange(1 << 30))
    n = rng.choice([0, 1, 2, 3, 5, 30, 300, 2000])
    step = 10 ** rng.uniform(-7, -2)
    shape = rng.randrange(4)
    if shape == 0:
        widths = np_rng.exponential(step, n)
    elif shape == 1:
        widths = np_rng.integers(1, 4, n) * step
    elif shape == 2:
        widths = np_rng.choice([step, 2 * step, 10 * step, 0.0], n)
    else:
        widths = 10 ** np_rng.uniform(-8, -2, n)
    edges = rng.uniform(-1, 1) + np.cumsum(widths)
    start = (edges[0] if n else 0.0) - rng.choice([0.0, 1e-3])
    stop = (edges[-1] if n else start) + rng.choice([0.0, 1e-3, 1.0])
    return LogicSignal(rng.random() < 0.5, edges, float(start), float(stop), rng.choice([0.0, 1e-8, 1e-6]))


@pytest.mark.parametrize("cls", ALL)
def test_fuzz(cls):
    rng = random.Random(cls.id)
    assert cls().decode({}) == []
    for _ in range(250):
        signals = {line.key: random_line(rng) for line in cls.lines}
        check(cls(**random_options(cls, rng)).decode(signals))


def _sent_examples():
    statuses = [*short_serial(3, 0xA7), 0]
    pieces = [p for s in statuses for p in sent_frame(s, [1, 2, 3], 3e-6)]
    pieces += sent_frame(0, [1, 2, 3], 3e-6, crc=lambda d: 0 if crc4_recommended(d) else 1)
    yield {"data": logic(sent_line(pieces, 3e-6))}, {}


def _dcc_examples():
    packets = ((3, 0x68), (3, 0x90), (0x81, 0xF9), (3, 0xEC, 0, 7))
    bits = [b for p in packets for b in dcc_packet(*p)] + dcc_packet(3, 0x68, checksum=0)
    yield {"data": logic(dcc_bits([*bits, 1, 1]))}, {}


def _ps2_examples():
    yield (
        Ps2Bus()
        .host(0xF4)
        .device(0xFA)
        .device(0x1C)
        .device(0xF0)
        .device(0x1C, parity=0)
        .device(0, 0)
        .signals(),
        {},
    )


def _pwm_examples():
    yield {"data": logic([(0, 1e-3), (1, 1e-3), (0, 1e-3), (1, 1e-3), (0, 1e-3)])}, {}
    yield {"data": logic([(0, 1e-3), (1, 5e-3), (0, 1e-3)])}, {"mode": "Servo"}
    yield {"data": LogicSignal(True, np.empty(0), 0.0, 1.0, 1e-6)}, {}


def _quadrature_examples():
    t = np.linspace(0, 1, 10_001)
    yield encoder(3 * np.sin(2 * np.pi * t), t), {}
    both = LogicSignal(False, np.array([0.5]), 0.0, 1.0, 1e-6)
    yield {"a": both, "b": both}, {}


def _parallel_examples():
    yield two_lines([(1, 1e-3), (3, 3 * US), (2, 1e-3)]), {"min_us": 10.0}


EXAMPLES = {
    "sent": _sent_examples,
    "dcc": _dcc_examples,
    "ps2": _ps2_examples,
    "pwm": _pwm_examples,
    "quadrature": _quadrature_examples,
    "parallel2": _parallel_examples,
}


@pytest.mark.parametrize("cls", ALL)
def test_input_is_not_modified_and_events_exist(cls):
    """Every trigger event is a kind the decoder can really produce."""
    found: set[str] = set()
    for signals, options in EXAMPLES[cls.id]():
        before = {k: s.edges.copy() for k, s in signals.items()}
        out = cls(**options).decode(signals)
        check(out)
        found |= {a.kind for a in out}
        assert all(np.array_equal(before[k], s.edges) for k, s in signals.items())
    assert set(cls.trigger_events) <= found


def damaged(signal: LogicSignal, rng: random.Random) -> LogicSignal:
    """``signal`` with a few edges lost, moved or added, and possibly cut at both ends."""
    edges = signal.edges.copy()
    for _ in range(rng.choice([1, 2, 5, 30])):
        if len(edges) < 3:
            break
        k = rng.randrange(1, len(edges) - 1)
        action = rng.randrange(5)
        if action == 0:
            edges = np.delete(edges, k)
        elif action == 1:
            edges = np.delete(edges, slice(k, k + rng.randrange(2, 40)))
        elif action == 2:
            edges[k] = rng.uniform(edges[k - 1], edges[k + 1])
        else:
            t = rng.uniform(edges[0], edges[-1])
            pulse = [t] if action == 3 else [t, t + 10 ** rng.uniform(-7, -3.5)]
            edges = np.sort(np.append(edges, pulse))
    a = rng.uniform(signal.t_start, signal.t_stop) if rng.random() < 0.5 else signal.t_start
    b = rng.uniform(a, signal.t_stop) if rng.random() < 0.5 else signal.t_stop
    edges = edges[(edges > a) & (edges < b)]
    return LogicSignal(rng.random() < 0.5, edges, float(a), float(b), signal.dt)


@pytest.mark.parametrize("cls", ALL)
def test_fuzz_with_damaged_signals(cls):
    """Random edges rarely get past the first check of a protocol; almost valid ones do."""
    rng = random.Random(cls.id)
    examples = list(EXAMPLES[cls.id]())
    for _ in range(100):
        signals, options = rng.choice(examples)
        options = random_options(cls, rng) if rng.random() < 0.3 else options
        check(cls(**options).decode({k: damaged(s, rng) for k, s in signals.items()}))


# --------------------------------------------------------------------------------------
# Speed and the whole path from volts to annotations
# --------------------------------------------------------------------------------------


def timed(cls, signals, limit, **options):
    """Decode within ``limit`` seconds of processor time, which other programs do not lengthen much."""
    begin = time.process_time()
    out = cls(**options).decode(signals)
    assert time.process_time() - begin < budget(limit)
    return out


def test_one_second_of_dense_traffic():
    # PWM at 1 MHz: 20 cycles share a value.
    start = np.arange(1_000_000) * 1e-6
    edges = np.column_stack((start, start + 0.3e-6)).ravel()
    out = timed(PwmDecoder, {"data": LogicSignal(False, edges, -1e-6, 1.0, 1e-8)}, 2.0)
    assert len(of(out, "duty")) == 50_000 and set(values(out, "duty")) == {30}
    # Encoder with 500 000 counts per second
    a = LogicSignal(False, np.arange(250_000) * 4e-6, -1e-6, 1.0, 1e-8)
    b = LogicSignal(False, np.arange(250_000) * 4e-6 + 2e-6, -1e-6, 1.0, 1e-8)
    out = timed(QuadratureDecoder, {"a": a, "b": b}, 1.0)
    assert values(out, "position")[-1] == 500_000 and len(of(out, "position")) == 50_000
    out = timed(Parallel2Decoder, {"d0": a, "d1": b}, 2.0)
    assert len(out) == 500_001
    # SENT with the shortest tick, 1 s
    frame = sent_frame(0, [1, 2, 3, 4, 5, 6], 3e-6)
    signal = logic(sent_line(frame * int(1 / sum(s for _, s in frame)), 3e-6))
    out = timed(SentDecoder, {"data": signal}, 1.0)
    assert len(of(out, "data")) > 1500 and not of(out, "error")


def test_noise_is_fast():
    edges = np.cumsum(np.random.default_rng(6).exponential(1e-6, 500_000))
    signal = LogicSignal(False, edges, 0.0, float(edges[-1]), 1e-8)
    other = LogicSignal(True, edges[::3] + 1e-7, 0.0, float(edges[-1]), 1e-8)
    timed(SentDecoder, {"data": signal}, 6.0)
    timed(DccDecoder, {"data": signal}, 3.0)
    timed(Ps2Decoder, {"clk": signal, "data": other}, 6.0)
    timed(QuadratureDecoder, {"a": signal, "b": other}, 6.0)


def test_from_volts_to_annotations():
    decoders = pytest.importorskip("scopestudio.decoders")
    if not hasattr(decoders, "run_decoder"):
        pytest.skip("decoder package is not complete")
    from scopestudio.core.types import DecoderSettings, Trace

    def analog(signal, rate, low, high):
        n = int((signal.t_stop - signal.t_start) * rate)
        y = np.asarray(signal.level_at(signal.t_start + np.arange(n) / rate), dtype=float)
        y = np.convolve(y, [0.25, 0.5, 0.25], "same") * (high - low) + low
        y += np.random.default_rng(1).normal(0, 0.02 * (high - low), n)
        return Trace("CH1", y.astype(np.float32), 1 / rate)

    track = analog(logic(dcc_bits(dcc_packet(3, 0x68) * 3 + [1] * 4)), 500e3, -15.0, 15.0)
    out = decoders.run_decoder(DecoderSettings(protocol="dcc", sources={"data": "CH1"}), {"CH1": track})
    assert texts(out, "frame") == ["Loco 3: Speed 13/28, forward"] * 3
    signals = Ps2Bus().device(0x1C).host(0xF4).device(0xFA).signals()
    traces = {"CH1": analog(signals["clk"], 1e6, 0.1, 4.9), "CH2": analog(signals["data"], 1e6, 0.1, 4.9)}
    settings = DecoderSettings(protocol="ps2", sources={"clk": "CH1", "data": "CH2"})
    out = decoders.run_decoder(settings, traces)
    assert values(out, "data", "command") == [0x1C, 0xF4, 0xFA] and not of(out, "error")
