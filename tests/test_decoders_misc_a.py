# SPDX-License-Identifier: GPL-3.0-or-later
"""Self-clocked line codes and LEDs: Manchester, DALI, infrared, I2S and WS2812.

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
from scopestudio.decoders.dali import DaliDecoder, address_name, command_name, level_text
from scopestudio.decoders.i2s import I2sDecoder
from scopestudio.decoders.ir import NecDecoder, Rc5Decoder
from scopestudio.decoders.manchester import ManchesterDecoder, parse_bits
from scopestudio.decoders.ws2812 import Ws2812Decoder

US = 1e-6
ALL = (ManchesterDecoder, DaliDecoder, NecDecoder, Rc5Decoder, I2sDecoder, Ws2812Decoder)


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


def biphase(bits, half, one=(0, 1)):
    """Manchester halves; ``one`` is the pair of levels of a 1 (IEEE 802.3: low, high)."""
    out = []
    for bit in bits:
        pair = one if bit else (one[1], one[0])
        out += [(pair[0], half), (pair[1], half)]
    return out


def bits_msb(value, n):
    return [value >> k & 1 for k in reversed(range(n))]


# --------------------------------------------------------------------------------------
# Manchester
# --------------------------------------------------------------------------------------

PAYLOAD = [0x55, 0xD5, 0x01, 0x80, 0xA5, 0xFF, 0x00, 0x3C, 0xC3, 0x12]


def payload_bits():
    return [b for byte in PAYLOAD for b in bits_msb(byte, 8)]


def transition_code(bits, bit_time, mark: bool, level=0):
    """Biphase mark/space by definition: toggle at every bit start, once more in the middle of
    a 1 (mark) or a 0 (space)."""
    out = []
    for bit in bits:
        level ^= 1
        out.append((level, bit_time / 2))
        if bool(bit) == mark:
            level ^= 1
        out.append((level, bit_time / 2))
    return out


def differential_code(bits, bit_time, level=0):
    """IEEE 802.5: toggle in the middle of every bit, and at the start of a 0."""
    out = []
    for bit in bits:
        if not bit:
            level ^= 1
        out.append((level, bit_time / 2))
        level ^= 1
        out.append((level, bit_time / 2))
    return out


@pytest.mark.parametrize("bitrate", [2400.0, 1e6])
@pytest.mark.parametrize("scale", [0.95, 1.0, 1.05])
@pytest.mark.parametrize(("code", "one"), [("IEEE 802.3", (0, 1)), ("G.E. Thomas", (1, 0))])
def test_manchester_words(bitrate, scale, code, one):
    half = 0.5 / bitrate
    signal = logic(
        [(0, 20 * half), *biphase(payload_bits(), half, one), (0, 30 * half)], scale=scale, jitter=0.1 * half
    )
    out = ManchesterDecoder(code=code).decode({"data": signal})
    check(out)
    assert values(out, "data") == PAYLOAD
    assert not of(out, "error")
    first = of(out, "data")[0]
    assert first.t_start == pytest.approx(20 * half * scale, abs=0.3 * half)
    assert first.t_stop == pytest.approx(36 * half * scale, abs=0.3 * half)
    frame = of(out, "frame")[0]
    assert frame.detail["bits"] == 80
    assert frame.detail["bitrate"] == pytest.approx(bitrate / scale, rel=0.01)
    # A fixed bit rate that is 5 % wrong still works.
    assert values(ManchesterDecoder(code=code, bitrate=bitrate).decode({"data": signal}), "data") == PAYLOAD


@pytest.mark.parametrize("idle", [0, 1])
def test_manchester_two_bursts_with_either_idle_level(idle):
    half = 5e-6
    burst = biphase(payload_bits(), half)
    signal = logic([(idle, 1e-4), *burst, (idle, 1e-3), *burst, (idle, 1e-4)])
    out = ManchesterDecoder().decode({"data": signal})
    check(out)
    assert values(out, "data") == PAYLOAD * 2
    assert len(of(out, "frame")) == 2


@pytest.mark.parametrize(
    ("code", "encode"),
    [
        ("Biphase mark", lambda b, t: transition_code(b, t, True)),
        ("Biphase space", lambda b, t: transition_code(b, t, False)),
        ("Differential", differential_code),
    ],
)
@pytest.mark.parametrize("flip", [False, True])
def test_transition_codes_do_not_depend_on_polarity(code, encode, flip):
    bit_time = 1e-5
    # The closing edge of the last bit is the start of one more bit; the first bit of the
    # differential code has no reference and is lost, so send some zeros around the payload.
    bits = [0] * 8 + payload_bits() + [0] * 8
    signal = logic([(0, 1e-4), *encode(bits, bit_time), (1, 1e-3)], jitter=0.4e-6)
    signal = inverted(signal) if flip else signal
    out = ManchesterDecoder(code=code, sync="0xAA").decode({"data": signal})
    check(out)
    assert not of(out, "error")
    got = "".join(str(v) for v in values(out, "bit"))
    assert "".join(map(str, payload_bits())) in got


def test_bmc_exact_cells_and_all_ones():
    """Biphase mark: cells run from clock edge to clock edge; a run of ones has only half bits."""
    bits = [1] * 16
    signal = logic([(0, 1e-4), *transition_code([*bits, 1], 1e-5, True), (1, 1e-3)])
    out = ManchesterDecoder(code="Biphase mark", bitrate=1e5).decode({"data": signal})
    cells = of(out, "bit")
    assert [c.value for c in cells][:16] == bits
    assert cells[3].t_start == pytest.approx(1e-4 + 3e-5) and cells[3].t_stop == pytest.approx(1e-4 + 4e-5)


def test_manchester_sync_lsb_and_width():
    bits = [1, 0] * 12 + [1, 1] + bits_msb(0x5A3, 12) + bits_msb(0x00F, 12) + [1, 0, 1]
    signal = logic([(0, 1e-3), *biphase(bits, 1e-5), (0, 1e-3)])
    out = ManchesterDecoder(sync="1011", word_bits=12).decode({"data": signal})
    check(out)
    assert values(out, "data") == [0x5A3, 0x00F]
    sync = of(out, "sync")[0]
    assert sync.t_stop == pytest.approx(of(out, "data")[0].t_start)
    assert of(out, "partial")[0].detail == {} and "3 of 12" in of(out, "partial")[0].text
    out = ManchesterDecoder(sync="1011", word_bits=12, order="LSB first").decode({"data": signal})
    assert values(out, "data") == [int(f"{0x5A3:012b}"[::-1], 2), int(f"{0x00F:012b}"[::-1], 2)]
    assert not of(ManchesterDecoder(sync="111111111").decode({"data": signal}), "data")


def test_manchester_frames_with_sync_inside_a_continuous_stream():
    stream = []
    for n in range(20):
        stream += [0, 0, 0, 1, 1, 1, 0, 1, *bits_msb(n, 8), *bits_msb(255 - n, 8)]
    signal = logic([(0, 1e-3), *biphase(stream, 1e-6), (0, 1e-3)])
    out = ManchesterDecoder(sync="00011101", frame_words=2).decode({"data": signal})
    assert values(out, "data") == [v for n in range(20) for v in (n, 255 - n)]
    assert len(of(out, "sync")) == 20
    out = ManchesterDecoder(skip=8, word_bits=16).decode({"data": signal})
    assert values(out, "data")[0] == 0x00FF


def test_manchester_violation_is_reported_and_decoding_goes_on():
    half = 1e-5
    good = biphase(bits_msb(0xA53C, 16), half)
    # A 1 after a 0 has the level "low" for two halves; a third one breaks the code.
    signal = logic([(0, 1e-3), *good, (1, 2 * half), (0, half), (1, half), (0, 2 * half), *good, (0, 1e-3)])
    out = ManchesterDecoder().decode({"data": signal})
    check(out)
    assert of(out, "error")
    assert values(out, "data")[0] == 0xA5 and values(out, "data")[1] == 0x3C


def test_manchester_survives_glitches_and_cut_records():
    half = 1e-5
    signal = logic([(0, 1e-3), *biphase(payload_bits(), half), (0, 1e-3)])
    spikes = np.array(
        [1e-3 + 7.3 * half, 1e-3 + 7.3 * half + 1e-7, 1e-3 + 50.4 * half, 1e-3 + 50.4 * half + 2e-7]
    )
    noisy = LogicSignal(False, np.sort(np.concatenate((signal.edges, spikes))), 0.0, signal.t_stop, 1e-8)
    assert values(ManchesterDecoder().decode({"data": noisy}), "data") == PAYLOAD
    text = "".join(map(str, payload_bits()))
    part = cut(signal, 1e-3 + 17.2 * half, 1e-3 + 121.7 * half)
    out = ManchesterDecoder().decode({"data": part})
    check(out)
    got = "".join(str(v) for v in values(out, "bit"))
    assert len(got) >= 50 and got in text


def test_parse_bits():
    assert parse_bits("1010 11") == bytes([1, 0, 1, 0, 1, 1])
    assert parse_bits("0xD5") == bytes([1, 1, 0, 1, 0, 1, 0, 1])
    assert parse_bits("0b01") == b"\0\1"
    assert (
        parse_bits("")
        == parse_bits("hello")
        == parse_bits("0xZZ")
        == parse_bits("0b")
        == parse_bits(None)
        == b""
    )


# --------------------------------------------------------------------------------------
# DALI
# --------------------------------------------------------------------------------------

TE = 416.67 * US


def dali_frame(value, n):
    """Start bit 1, then n bits, MSB first; 1 = low then high."""
    return biphase([1, *bits_msb(value, n)], TE, (0, 1))


def dali_bus(*items):
    """items: (value, bits, idle time after the frame)"""
    pieces = [(1, 20e-3)]
    for value, n, idle in items:
        pieces += [*dali_frame(value, n), (1, idle)]
    return pieces


@pytest.mark.parametrize("scale", [0.91, 1.0, 1.1])  # transmitter tolerance is +-10 %
@pytest.mark.parametrize("flip", [False, True])
def test_dali_forward_and_backward_frames(scale, flip):
    pieces = dali_bus(
        (0x0A80, 16, 20e-3),  # address 5, level 128
        (0x0BA0, 16, 7e-3),  # address 5, QUERY ACTUAL LEVEL
        (0x80, 8, 20e-3),
        (0xFF00, 16, 20e-3),  # broadcast OFF
        (0x8F13, 16, 20e-3),  # group 7, GO TO SCENE 3
        (0x0793, 16, 7e-3),  # address 3, QUERY LAMP POWER ON
        (0xFF, 8, 20e-3),
        (0xA342, 16, 20e-3),  # DTR0 = 0x42
        (0xC106FE, 24, 20e-3),
    )
    signal = logic(pieces, scale=scale, jitter=20 * US)
    signal = inverted(signal) if flip else signal
    out = DaliDecoder().decode({"data": signal})
    check(out)
    assert not of(out, "error")
    assert values(out, "frame") == [0x0A80, 0x0BA0, 0x80, 0xFF00, 0x8F13, 0x0793, 0xFF, 0xA342, 0xC106FE]
    texts = [a.text for a in of(out, "frame")]
    assert texts[0].startswith("Address 5: Level 128 (")
    assert texts[1] == "Address 5: QUERY ACTUAL LEVEL"
    assert texts[2] == "Address 5: QUERY ACTUAL LEVEL -> 0x80 (128)"
    assert texts[3] == "Broadcast: OFF"
    assert texts[4] == "Group 7: GO TO SCENE 3"
    assert texts[6].endswith("-> YES")
    assert texts[7] == "DTR0: 0x42 (66)"
    assert "control device" in texts[8]
    assert values(out, "level") == [128] and values(out, "reply") == [0x80, 0xFF]
    assert 0xA0 in values(out, "command") and 0x0B in values(out, "address")
    start = of(out, "start")[0]
    assert start.t_start == pytest.approx(20e-3 * scale, abs=30 * US)
    assert of(out, "frame")[0].t_stop == pytest.approx((20e-3 + 34 * TE) * scale, abs=100 * US)


def test_dali_text_tables():
    assert level_text(254) == "Level 254 (100 %)"  # the dimming curve ends at 100 %
    assert level_text(1) == "Level 1 (0.1 %)"
    assert level_text(0) == "OFF" and level_text(255).startswith("MASK")
    assert address_name(0x7F) == "Address 63" and address_name(0x81) == "Group 0"
    assert address_name(0xFE) == "Broadcast" and address_name(0xFD) == "Broadcast unaddressed"
    assert command_name(0x6F) == "ADD TO GROUP 15" and command_name(0x42) == "SET SCENE (DTR0) 2"
    assert "COLOUR TEMPERATURE" in command_name(0xE7, 8) and "EXTENDED" in command_name(0xE7, 6)
    assert command_name(0x0F).startswith("RESERVED")


def test_dali_send_twice_rule():
    def warnings(*items):
        out = DaliDecoder().decode({"data": logic(dali_bus(*items))})
        check(out)
        return [a.text for a in of(out, "error")]

    assert not warnings((0xFF20, 16, 20e-3), (0xFF20, 16, 0.2))  # RESET, sent twice
    assert len(warnings((0xFF20, 16, 0.2))) == 1  # only once
    assert len(warnings((0xFF20, 16, 0.15), (0xFF20, 16, 0.2))) == 2  # twice, but too far apart
    assert len(warnings((0xFF20, 16, 20e-3), (0xFF05, 16, 0.2))) == 1  # another command between
    assert not warnings((0xFF20, 16, 20e-3))  # the record ends too early to tell
    assert not warnings((0xA500, 16, 20e-3), (0xA500, 16, 0.2))  # INITIALISE
    out = DaliDecoder(check_twice=False).decode({"data": logic(dali_bus((0xFF20, 16, 0.2)))})
    assert not of(out, "error")


def test_dali_errors_and_cut_frames():
    # 15 instead of 16 bits
    out = DaliDecoder().decode({"data": logic(dali_bus((0x1234, 15, 20e-3)))})
    assert "15 data bits" in of(out, "error")[0].text
    # The bus is shorted for 5 ms.
    out = DaliDecoder().decode({"data": logic([(1, 20e-3), (0, 5e-3), (1, 20e-3)])})
    assert len(of(out, "error")) == 1
    # The record begins inside one frame and ends inside another: neither is an error.  The
    # second half of the first one must not be taken for an 8-bit answer.
    whole = logic(dali_bus((0x0A80, 16, 20e-3), (0x0B05, 16, 20e-3), (0x0A81, 16, 20e-3)))
    f = 34 * TE
    out = DaliDecoder().decode({"data": cut(whole, 20e-3 + 16 * TE, 60e-3 + 2 * f + 9.3 * TE)})
    check(out)
    assert not of(out, "error") and values(out, "frame") == [0x0B05]
    assert len(of(out, "partial")) == 2


# --------------------------------------------------------------------------------------
# Infrared
# --------------------------------------------------------------------------------------


def nec_pieces(raw32=None, unit=562.5 * US, leader=(16, 8)):
    """Mark/space list.  ``raw32`` is sent least significant bit first; None = repeat code."""
    if raw32 is None:
        return [(1, 16 * unit), (0, 4 * unit), (1, unit)]
    out = [(1, leader[0] * unit), (0, leader[1] * unit)]
    for k in range(32):
        out += [(1, unit), (0, 3 * unit if raw32 >> k & 1 else unit)]
    return [*out, (1, unit)]


def nec_raw(address, command):
    return address | (address ^ 0xFF) << 8 | command << 16 | (command ^ 0xFF) << 24


def nec_key(address, command, repeats=1, lead=20e-3):
    """One key press: the frame, then a repeat code every 108 ms."""
    pieces = [(0, lead)]
    for body in [nec_pieces(nec_raw(address, command))] + [nec_pieces()] * repeats:
        pieces += [*body, (0, 108e-3 - sum(s for _, s in body))]
    return pieces


def modulate(pieces, carrier=38e3, duty=1 / 3):
    """Replace every mark by whole carrier cycles."""
    out = []
    period = 1 / carrier
    for level, seconds in pieces:
        if not level:
            out.append((0, seconds))
            continue
        n = round(seconds / period)
        out += [(1, duty * period), (0, (1 - duty) * period)] * n
        out.append((0, max(0.0, seconds - n * period)))
    return out


@pytest.mark.parametrize("form", ["active high", "active low", "carrier", "inverted carrier"])
@pytest.mark.parametrize("scale", [0.95, 1.05])
def test_nec_all_signal_forms(form, scale):
    pieces = nec_key(0x04, 0x08, repeats=2)
    if "carrier" in form:
        signal = logic(modulate(pieces), scale=scale, jitter=0.5 * US)
    else:
        signal = logic(pieces, scale=scale, jitter=25 * US)
    if form in ("active low", "inverted carrier"):
        signal = inverted(signal)
    out = NecDecoder().decode({"data": signal})
    check(out)
    assert not of(out, "error")
    assert values(out, "address") == [4] and values(out, "command") == [8]
    assert values(out, "frame") == [0xF708FB04]
    assert values(out, "repeat") == [8, 8]
    assert of(out, "repeat")[1].detail["count"] == 2
    frame = of(out, "frame")[0]
    assert frame.t_start == pytest.approx(20e-3 * scale, abs=40 * US)
    # 9 ms + 4.5 ms + 32 bits (16 of each kind) + stop
    assert frame.t_stop == pytest.approx(
        (20 + 13.5 + 16 * 1.125 + 16 * 2.25 + 0.5625) * 1e-3 * scale, abs=80 * US
    )
    assert "".join(str(v) for v in values(out, "bit")) == f"{0xF708FB04:032b}"[::-1]


def test_nec_receiver_stretches_marks():
    pieces = [(lv, s + (110 * US if lv else -110 * US)) for lv, s in nec_key(0x12, 0x99)]
    out = NecDecoder().decode({"data": inverted(logic(pieces))})
    assert values(out, "command") == [0x99] and not of(out, "error")


def test_nec_extended_address_and_check():
    raw = 0xEA41 | 0x12 << 16 | 0xED << 24
    out = NecDecoder().decode({"data": logic([(0, 20e-3), *nec_pieces(raw), (0, 50e-3)])})
    assert values(out, "address") == [0xEA41] and of(out, "frame")[0].detail["extended"] is True
    raw = 0xEA41 | 0x12 << 16 | 0x34 << 24
    signal = logic([(0, 20e-3), *nec_pieces(raw), (0, 50e-3)])
    out = NecDecoder().decode({"data": signal})
    check(out)
    assert len(of(out, "error")) == 1 and of(out, "frame")[0].error
    assert not of(NecDecoder(check=False).decode({"data": signal}), "error")


def test_samsung_leader():
    raw = 0x07 | 0x07 << 8 | 0x02 << 16 | 0xFD << 24
    signal = logic([(0, 20e-3), *nec_pieces(raw, 560 * US, leader=(8, 8)), (0, 50e-3)])
    out = NecDecoder(leader="Samsung (4.5 ms)").decode({"data": signal})
    assert values(out, "address") == [7] and values(out, "command") == [2] and not of(out, "error")
    assert not NecDecoder().decode({"data": signal})


def test_nec_cut_and_broken_frames():
    whole = logic([(0, 20e-3), *nec_pieces(nec_raw(1, 2)), (0, 40e-3)])
    # The record starts after the leader or ends inside the frame: no error, no data.
    assert not of(NecDecoder().decode({"data": cut(whole, 30e-3, 100e-3)}), "error", "frame")
    out = NecDecoder().decode({"data": cut(whole, 0.0, 50e-3)})
    assert not of(out, "error", "frame") and len(of(out, "bit")) > 5
    # Only the frame, no idle time around it: the long leader must not be taken for idle.
    out = NecDecoder().decode({"data": cut(whole, 19.9e-3, 88.2e-3)})
    assert values(out, "command") == [2]
    # The transmitter stops after 10 bits.
    out = NecDecoder().decode({"data": logic([(0, 20e-3), *nec_pieces(nec_raw(1, 2))[:23], (0, 40e-3)])})
    check(out)
    assert "after 10 bits" in of(out, "error")[0].text


def rc5_pieces(system, command, toggle, half=889 * US):
    """S1 = 1, S2 = inverted bit 6, toggle, 5 address and 6 command bits; 1 = space then mark."""
    bits = [1, 1 - (command >> 6 & 1), toggle, *bits_msb(system, 5), *bits_msb(command & 63, 6)]
    return biphase(bits, half, (0, 1))


@pytest.mark.parametrize("form", ["active high", "active low", "carrier"])
@pytest.mark.parametrize("scale", [0.95, 1.05])
@pytest.mark.parametrize(
    ("system", "command"), [(0, 16), (5, 53), (31, 63), (0, 0), (7, 100), (21, 64), (31, 127)]
)
def test_rc5(form, scale, system, command):
    pieces = [(0, 20e-3)]
    for toggle in (0, 1):
        pieces += [*rc5_pieces(system, command, toggle), (0, 89e-3)]
    if form == "carrier":
        signal = logic(modulate(pieces, 36e3, 0.25), scale=scale)
    else:
        signal = logic(pieces, scale=scale, jitter=60 * US)
    signal = inverted(signal) if form == "active low" else signal
    out = Rc5Decoder().decode({"data": signal})
    check(out)
    assert not of(out, "error")
    assert values(out, "address") == [system] * 2 and values(out, "command") == [command] * 2
    assert values(out, "toggle") == [0, 1]
    frame = of(out, "frame")[0]
    assert frame.detail["extended"] is (command > 63)
    assert frame.t_start == pytest.approx(20e-3 * scale, abs=0.15 * 889 * US)
    assert frame.t_stop - frame.t_start == pytest.approx(28 * 889 * US * scale, rel=0.02)


def test_rc5_names_errors_and_cut_records():
    whole = logic([(0, 20e-3), *rc5_pieces(0, 16, 1), (0, 89e-3), *rc5_pieces(0, 17, 1), (0, 20e-3)])
    out = Rc5Decoder().decode({"data": whole})
    assert "Volume up" in of(out, "frame")[0].text and "TV 1" in of(out, "address")[0].text
    assert "Volume" not in of(Rc5Decoder(names=False).decode({"data": whole}), "frame")[0].text
    out = Rc5Decoder().decode({"data": cut(whole, 28e-3, 140e-3)})
    assert not of(out, "error", "frame")
    # NEC is not RC-5.
    out = Rc5Decoder().decode({"data": logic(nec_key(1, 2))})
    check(out)
    assert of(out, "error") and not of(out, "frame")


# --------------------------------------------------------------------------------------
# I2S
# --------------------------------------------------------------------------------------


def i2s_bus(left, right, width, slot, *, delay=1, left_level=0, right_justified=False, rate=48000.0, seed=0):
    """Edge arrays of SCK, SD and WS.  Everything changes at the falling clock edge."""
    clock = rate * 2 * slot
    n = 2 * slot * len(left)
    data = np.zeros(n + 1, dtype=int)
    ws = np.zeros(n + 1, dtype=int)
    for k, (a, b) in enumerate(zip(left, right, strict=True)):
        for side, sample in enumerate((a, b)):
            base = (2 * k + side) * slot
            ws[base : base + slot] = left_level if side == 0 else 1 - left_level
            first = base + (slot - width if right_justified else delay)
            for i, bit in enumerate(bits_msb(sample % (1 << width), width)):
                if first + i <= n:
                    data[first + i] = bit
    period = 1 / clock
    falls = np.arange(n) * period + 1e-6
    rises = falls + period / 2
    rng = np.random.default_rng(seed)

    def line(bits):
        changes = np.flatnonzero(np.diff(bits[:n]) != 0) + 1
        return LogicSignal(
            bool(bits[0]), falls[changes] + rng.uniform(0, 0.1 * period, len(changes)), 0.0, end, 1e-9
        )

    end = float(falls[-1] + period)
    sck = LogicSignal(True, np.sort(np.concatenate((falls, rises))), 0.0, end, 1e-9)
    return {"sck": sck, "sd": line(data), "ws": line(ws)}


def tone(n, amplitude, width, frequency=1000.0, rate=48000.0, phase=0.0):
    full = (1 << (width - 1)) - 1
    return (
        np.rint(amplitude * full * np.sin(2 * np.pi * frequency / rate * np.arange(n) + phase))
        .astype(int)
        .tolist()
    )


@pytest.mark.parametrize(
    ("name", "bus", "width", "slot"),
    [
        ("I2S (Philips)", {}, 16, 16),
        ("I2S (Philips)", {}, 24, 32),
        ("Left justified", {"delay": 0, "left_level": 1}, 24, 32),
        ("Right justified", {"right_justified": True, "left_level": 1}, 16, 32),
    ],
)
def test_i2s_with_word_select(name, bus, width, slot):
    left, right = tone(50, 0.9, width), tone(50, 0.3, width, 3000.0)
    signals = i2s_bus(left, right, width, slot, **bus)
    out = I2sDecoder(format=name, word_bits=width).decode(signals)
    check(out)
    assert not of(out, "error")
    got_left = [a.detail["signed"] for a in of(out, "left")]
    got_right = [a.detail["signed"] for a in of(out, "right")]
    # The first word select change is the start of the first right sample.
    assert got_right == right[: len(got_right)] and got_left == left[1 : 1 + len(got_left)]
    assert len(got_right) >= 48 and len(got_left) >= 48
    stream = of(out, "stream")[0]
    assert stream.detail["sample_rate"] == pytest.approx(48000, rel=1e-3) and stream.detail["slot"] == slot
    assert of(out, "right")[0].value == right[0] % (1 << width)
    swapped = I2sDecoder(format=name, word_bits=width, ws_invert=True).decode(signals)
    assert [a.detail["signed"] for a in of(swapped, "left")] == got_right


def test_i2s_exact_times():
    signals = i2s_bus([1, 2, 3], [4, 5, 6], 16, 16)
    out = I2sDecoder().decode(signals)
    period = 1 / (48000 * 32)
    word = of(out, "right")[0]  # bits 17 .. 32 of the stream
    assert word.t_start == pytest.approx(1e-6 + 17 * period, abs=1e-9)
    assert word.t_stop == pytest.approx(1e-6 + 33 * period, abs=1e-9)
    bit = of(out, "bit")[5]
    assert bit.t_stop - bit.t_start == pytest.approx(period, rel=1e-6)


@pytest.mark.parametrize(("width", "slot"), [(16, 16), (24, 24), (24, 32), (16, 32), (32, 32)])
@pytest.mark.parametrize("amplitude", [0.02, 0.9])
def test_i2s_without_word_select_finds_the_words(width, slot, amplitude):
    n = 400
    rng = np.random.default_rng(3)
    noise = rng.integers(-3, 4, (2, n))
    left = (np.array(tone(n, amplitude, width)) + noise[0]).tolist()
    right = (np.array(tone(n, amplitude * 0.7, width, 700.0, phase=1.0)) + noise[1]).tolist()
    signals = i2s_bus(left, right, width, slot)
    start = 1e-6 + 777.3 / (48000 * 2 * slot)  # somewhere inside a word
    part = {k: cut(signals[k], start, signals[k].t_stop) for k in ("sck", "sd")}
    out = I2sDecoder().decode(part)
    check(out)
    got = [a.value for a in of(out, "data")]
    sent = [v % (1 << width) << (slot - width) for pair in zip(left, right, strict=True) for v in pair]
    first = math.ceil((777.3 - 1) / slot)
    assert got[:700] == sent[first : first + len(got[:700])]
    assert of(out, "stream")[0].detail["slot"] == slot
    assert "unknown" not in of(out, "stream")[0].text


def test_i2s_manual_layout_and_formats():
    signals = i2s_bus([0x1234, 0x7FFF] * 3, [0x4000, 0] * 3, 16, 16, delay=0)
    two = {k: signals[k] for k in ("sck", "sd")}
    out = I2sDecoder(offset=0, word_bits=16, slot=16, number_format="Hexadecimal").decode(two)
    assert [a.text for a in of(out, "data")][:4] == ["0x1234", "0x4000", "0x7FFF", "0x0000"]
    out = I2sDecoder(offset=0, word_bits=16, slot=16, number_format="Volume (dBFS)").decode(two)
    assert [a.text for a in of(out, "data")][1:4] == ["-6.0 dBFS", "0.0 dBFS", "silence"]
    out = I2sDecoder(offset=16, word_bits=8, slot=16).decode(two)
    assert values(out, "data")[:2] == [0x40, 0x7F]


def test_i2s_bad_slot_is_reported():
    signals = i2s_bus([5] * 20, [9] * 20, 16, 16)
    sck = signals["sck"].edges
    # Two clock pulses are missing in the middle of the record.
    signals["sck"] = LogicSignal(True, np.delete(sck, slice(400, 404)), 0.0, signals["sck"].t_stop, 1e-9)
    out = I2sDecoder().decode(signals)
    check(out)
    assert len(of(out, "error")) == 1 and "14 clocks" in of(out, "error")[0].text


# --------------------------------------------------------------------------------------
# WS2812
# --------------------------------------------------------------------------------------

LED_TIMES = {  # high time of a 0, high time of a 1, bit period
    "WS2812B": (0.4 * US, 0.8 * US, 1.25 * US),
    "SK6812": (0.3 * US, 0.6 * US, 1.25 * US),
    "WS2811 slow": (0.5 * US, 1.2 * US, 2.5 * US),
}


def led_bits(data, times, tail=None):
    """High pulses for the bytes ``data``; the low time after the last bit is ``tail``."""
    zero, one, period = times
    out = []
    for byte in data:
        for bit in bits_msb(byte, 8):
            high = one if bit else zero
            out += [(1, high), (0, period - high)]
    if tail is not None:
        out.append((0, tail))
    return out


COLOURS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (18, 52, 86), (0, 0, 0), (255, 255, 255)]


def grb(colours):
    return [v for r, g, b in colours for v in (g, r, b)]


@pytest.mark.parametrize("chip", LED_TIMES)
@pytest.mark.parametrize("scale", [0.95, 1.05])
@pytest.mark.parametrize("flip", [False, True])
def test_ws2812_pixels(chip, scale, flip):
    pieces = [(0, 300 * US)]
    for _ in range(2):
        pieces += led_bits(grb(COLOURS), LED_TIMES[chip], 300 * US)
    signal = logic(pieces, scale=scale, jitter=0.05 * US)
    signal = inverted(signal) if flip else signal
    out = Ws2812Decoder(invert=flip).decode({"data": signal})
    check(out)
    assert values(out, "data") == [r << 16 | g << 8 | b for r, g, b in COLOURS] * 2
    assert not of(out, "error") and len(of(out, "reset")) == 2
    assert [f.detail for f in of(out, "frame")] == [{"pixels": 6, "complete": True}] * 2
    third = of(out, "data")[2]
    assert third.detail == {"index": 2, "color": "#0000FF"} and third.text == "LED 2: #0000FF"
    period = LED_TIMES[chip][2] * scale
    assert third.t_start == pytest.approx(300 * US * scale + 48 * period, abs=0.1 * US)
    assert third.t_stop == pytest.approx(300 * US * scale + 72 * period, abs=0.1 * US)


def test_ws2812_orders_and_white():
    signal = logic([(0, 1e-4), *led_bits([1, 2, 3, 4], LED_TIMES["SK6812"], 1e-4)])
    decode = lambda order: values(Ws2812Decoder(order=order).decode({"data": signal}), "data")  # noqa: E731
    assert (
        decode("GRBW") == [0x04020103] and decode("RGBW") == [0x04010203] and decode("WRGB") == [0x01020304]
    )
    signal = logic([(0, 1e-4), *led_bits([1, 2, 3], LED_TIMES["SK6812"], 1e-4)])
    assert decode("BRG") == [0x020301] and decode("RGB") == [0x010203] and decode("GBR") == [0x030102]


def test_ws2812_uniform_data_and_threshold():
    for byte in (0x00, 0xFF):
        for times in LED_TIMES.values():
            signal = logic([(0, 1e-4), *led_bits([byte] * 9, times, 1e-4)])
            assert values(Ws2812Decoder().decode({"data": signal}), "data") == [byte * 0x010101] * 3
    signal = logic([(0, 1e-4), *led_bits([0x00] * 3, LED_TIMES["WS2812B"], 1e-4)])
    assert values(Ws2812Decoder(threshold_ns=300).decode({"data": signal}), "data") == [0xFFFFFF]


def test_ws2812_partial_frames():
    times = LED_TIMES["WS2812B"]
    # 13 bits too much: reported.
    extra = led_bits([0xAA, 0xAA], times)[:26]
    signal = logic([(0, 1e-4), *led_bits(grb(COLOURS), times), *extra, (0, 1e-4)])
    out = Ws2812Decoder().decode({"data": signal})
    check(out)
    assert len(values(out, "data")) == 6 and "13 of 24" in of(out, "error")[0].text
    # The record begins inside the frame: pixels are counted from the end, their number is unknown.
    whole = logic([(0, 1e-4), *led_bits(grb(COLOURS), times, 1e-4)])
    begin = 1e-4 + 30.5 * times[2]
    out = Ws2812Decoder().decode({"data": cut(whole, begin, whole.t_stop)})
    check(out)
    assert values(out, "data") == [0x0000FF, 0x123456, 0x000000, 0xFFFFFF]
    assert of(out, "data")[0].detail["index"] is None and not of(out, "error")
    # The record ends inside the frame.
    out = Ws2812Decoder().decode({"data": cut(whole, 0.0, 1e-4 + 60.2 * times[2])})
    assert values(out, "data") == [0xFF0000, 0x00FF00] and not of(out, "error")
    assert of(out, "frame")[0].detail["complete"] is False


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
        signals = {
            line.key: random_line(rng) for line in cls.lines if not line.optional or rng.random() < 0.5
        }
        check(cls(**random_options(cls, rng)).decode(signals))


@pytest.mark.parametrize("cls", ALL)
def test_input_is_not_modified_and_events_exist(cls):
    """Every trigger event is a kind the decoder can really produce."""
    found: set[str] = set()
    for signals, options in EXAMPLES[cls.id]():
        before = {k: s.edges.copy() for k, s in signals.items()}
        found |= {a.kind for a in cls(**options).decode(signals)}
        assert all(np.array_equal(before[k], s.edges) for k, s in signals.items())
    assert set(cls.trigger_events) <= found


def _manchester_examples():
    half = 1e-5
    bits = biphase(payload_bits(), half)
    yield (
        {
            "data": logic(
                [(0, 1e-3), *bits, (1, 2 * half), (0, half), (1, half), (0, 2 * half), *bits, (0, 1e-3)]
            )
        },
        {"sync": "0xD5"},
    )


def _dali_examples():
    yield (
        {"data": logic(dali_bus((0x0A80, 16, 0.02), (0xFF20, 16, 0.2), (0x0BA0, 16, 7e-3), (0x80, 8, 0.02)))},
        {},
    )


def _nec_examples():
    yield {"data": logic(nec_key(1, 2))}, {}
    yield {"data": logic([(0, 0.02), *nec_pieces(0), (0, 0.05)])}, {}


def _rc5_examples():
    yield {"data": logic([(0, 0.02), *rc5_pieces(1, 2, 0), (0, 0.05), (1, 0.01), (0, 0.05)])}, {}


def _i2s_examples():
    signals = i2s_bus([5] * 20, [9] * 20, 16, 16)
    yield {"sck": signals["sck"], "sd": signals["sd"]}, {}
    sck = signals["sck"]
    yield (
        signals | {"sck": LogicSignal(True, np.delete(sck.edges, slice(400, 404)), 0.0, sck.t_stop, 1e-9)},
        {},
    )


def _ws2812_examples():
    yield {"data": logic([(0, 1e-4), *led_bits([1, 2, 3, 4], LED_TIMES["SK6812"], 1e-4)])}, {}


EXAMPLES = {
    "manchester": _manchester_examples,
    "dali": _dali_examples,
    "ir_nec": _nec_examples,
    "ir_rc5": _rc5_examples,
    "i2s": _i2s_examples,
    "ws2812": _ws2812_examples,
}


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
    assert time.process_time() - begin < limit
    return out


def test_one_second_of_dense_traffic():
    rng = np.random.default_rng(5)
    # Manchester at 1 Mbit/s
    bits = rng.integers(0, 2, 1_000_000)
    halves = np.empty(2_000_000, dtype=int)
    halves[0::2], halves[1::2] = 1 - bits, bits
    edges = (np.flatnonzero(np.diff(halves)) + 1) * 0.5e-6
    out = timed(ManchesterDecoder, {"data": LogicSignal(bool(halves[0]), edges, 0.0, 1.0, 1e-7)}, 2.0)
    assert len(of(out, "data")) == 125_000
    # WS2812 without a pause except one reset per 1000 LEDs
    data = rng.integers(0, 2, 792_000)
    high = np.where(data, 0.8e-6, 0.4e-6)
    begin = np.arange(len(data)) * 1.25e-6 + np.arange(len(data)) // 24_000 * 300e-6
    edges = np.column_stack((begin, begin + high)).ravel()
    out = timed(Ws2812Decoder, {"data": LogicSignal(False, edges, -1e-3, 1.0, 1e-7)}, 1.5)
    assert len(of(out, "data")) == 33_000
    # I2S, 48 kHz with 32 clocks per slot
    clock = np.arange(2 * 3_072_000) / (2 * 3_072_000)
    data = np.flatnonzero(rng.integers(0, 2, 3_072_000)) / 3_072_000
    signals = {
        "sck": LogicSignal(True, clock, 0.0, 1.0, 1e-7),
        "sd": LogicSignal(False, data, 0.0, 1.0, 1e-7),
    }
    out = timed(I2sDecoder, signals, 2.5, word_bits=32, slot=32, offset=0)
    assert len(of(out, "data")) == 96_000


def test_noise_is_fast():
    edges = np.cumsum(np.random.default_rng(6).exponential(1e-6, 1_000_000))
    signal = LogicSignal(False, edges, 0.0, float(edges[-1]), 1e-8)
    for cls in (ManchesterDecoder, DaliDecoder, NecDecoder, Rc5Decoder, Ws2812Decoder):
        timed(cls, {"data": signal}, 6.0)


def analog(signal: LogicSignal, rate: float, low=0.1, high=3.2, noise=0.05):
    """Sampled voltage with 8-bit steps, noise and slightly slow edges."""
    from scopestudio.core.types import Trace

    n = int((signal.t_stop - signal.t_start) * rate)
    y = np.asarray(signal.level_at(signal.t_start + np.arange(n) / rate), dtype=float)
    y = np.convolve(y, [0.25, 0.5, 0.25], "same") * (high - low) + low
    y += np.random.default_rng(1).normal(0, noise, n)
    return Trace("CH1", np.rint(y / 0.04) * 0.04, 1 / rate, 0.0, lsb=0.04)


def test_from_volts_to_annotations():
    decoders = pytest.importorskip("scopestudio.decoders")
    if not hasattr(decoders, "run_decoder"):
        pytest.skip("decoder package is not complete")
    from scopestudio.core.types import DecoderSettings

    leds = analog(logic([(0, 300 * US), *led_bits(grb(COLOURS), LED_TIMES["WS2812B"], 300 * US)]), 12e6)
    out = decoders.run_decoder(DecoderSettings(protocol="ws2812", sources={"data": "CH1"}), {"CH1": leds})
    assert values(out, "data") == [r << 16 | g << 8 | b for r, g, b in COLOURS]
    remote = analog(logic(modulate(nec_key(0x20, 0x55))), 1e6)
    out = decoders.run_decoder(DecoderSettings(protocol="ir_nec", sources={"data": "CH1"}), {"CH1": remote})
    assert values(out, "command") == [0x55] and values(out, "repeat") == [0x55]
    bus = analog(logic(dali_bus((0x0A80, 16, 0.02))), 100e3, low=0.0, high=16.0, noise=0.2)
    out = decoders.run_decoder(DecoderSettings(protocol="dali", sources={"data": "CH1"}), {"CH1": bus})
    assert values(out, "frame") == [0x0A80]
