# SPDX-License-Identifier: GPL-3.0-or-later
"""CAN decoder against an independently written transmitter model."""

import time

import numpy as np
import pytest

from scopestudio.core.types import DecoderSettings, Trace
from scopestudio.decoders import REGISTRY, run_decoder, to_logic
from scopestudio.decoders.base import LogicSignal
from scopestudio.decoders.can import crc_bits

CAN = REGISTRY["can"]


# ---------------------------------------------------------------- transmitter model


def lfsr(bits, width, poly, init=0):
    """Textbook shift register, one bit at a time."""
    reg = init
    for b in bits:
        carry = (reg >> (width - 1)) & 1
        reg = (reg << 1) & ((1 << width) - 1)
        if carry ^ b:
            reg ^= poly
    return reg


def num(value, width):
    return [(value >> (width - 1 - i)) & 1 for i in range(width)]


def stuff(bits):
    out, count, prev = [], 0, None
    for b in bits:
        count = count + 1 if b == prev else 1
        prev = b
        out.append(b)
        if count == 5:
            prev = 1 - b
            out.append(prev)
            count = 1
    return out


def header(ident, extended, remote=False):
    if extended:
        return [0, *num(ident >> 18, 11), 1, 1, *num(ident & 0x3FFFF, 18), int(remote)]
    return [0, *num(ident, 11), int(remote), 0]


def classic(ident, data=(), extended=False, remote=False, dlc=None, ack=True, crc_xor=0):
    """Bus levels of one frame including three intermission bits."""
    bits = header(ident, extended, remote) + ([0, 0] if extended else [0])
    bits += num(len(data) if dlc is None else dlc, 4)
    for b in data:
        bits += num(b, 8)
    bits += num(lfsr(bits, 15, 0x4599) ^ crc_xor, 15)
    return stuff(bits) + [1, 0 if ack else 1, 1] + [1] * 7 + [1] * 3


FD_DLC = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    6: 6,
    7: 7,
    8: 8,
    12: 9,
    16: 10,
    20: 11,
    24: 12,
    32: 13,
    48: 14,
    64: 15,
}


def fd_frame(
    ident, data, t, td, *, extended=False, brs=True, iso=True, sp=0.8, spd=0.8, esi=0, ack=True, crc_xor=0
):
    """List of (level, duration) including intermission."""
    head = [*header(ident, extended), 1, 0, int(brs)]
    fast = [esi, *num(FD_DLC[len(data)], 4)]
    for b in data:
        fast += num(b, 8)
    whole = stuff(head + fast)
    n_plain = len(head) + len(fast)
    n_stuff = len(whole) - n_plain
    if whole[-6:-1] == [1 - whole[-1]] * 5:
        # A stuff bit due right after the data field is replaced by the first fixed stuff bit.
        # stuff() only appends after five equal bits, so a trailing one is recognisable.
        plain_end = stuff(head + fast[:-1])
        if len(whole) - len(plain_end) == 2:
            whole.pop()
            n_stuff -= 1
    width, poly = (17, 0x1685B) if len(data) <= 16 else (21, 0x102899)
    if iso:
        gray = {0: "000", 1: "001", 2: "011", 3: "010", 4: "110", 5: "111", 6: "101", 7: "100"}[n_stuff % 8]
        count = [int(c) for c in gray]
        count.append(sum(count) % 2)
        crc = lfsr(whole + count, width, poly, 1 << (width - 1))
    else:
        count = []
        crc = lfsr(whole, width, poly)
    tail = count + num(crc ^ crc_xor, width)
    field = []
    for i, b in enumerate(tail):
        if i % 4 == 0:
            field.append(1 - (field[-1] if field else whole[-1]))
        field.append(b)
    head_len = len(stuff(head))  # BRS never creates a stuff bit: res before it is dominant
    out = [(b, t) for b in whole[: head_len - 1]]
    fast_t = td if brs else t
    out.append((whole[head_len - 1], sp * t + (1 - spd) * fast_t if brs else t))
    out += [(b, fast_t) for b in whole[head_len:] + field]
    out.append((1, spd * fast_t + (1 - sp) * t if brs else t))
    out += [(0 if ack else 1, t)] + [(1, t)] * 11
    return out


def render(
    segments, rate, *, high=2.5, low=1.0, noise=0.03, seed=0, phase=0.3, tau=0.0, idle=(15, 15), t=2e-6
):
    """Sample (level, duration) segments; ``tau`` slows the recessive (rising) edges only."""
    segments = [(1, idle[0] * t), *segments, (1, idle[1] * t)]
    level = np.array([s[0] for s in segments])
    ends = np.cumsum([s[1] for s in segments])
    n = int(ends[-1] * rate)
    when = (np.arange(n) + phase) / rate
    index = np.minimum(np.searchsorted(ends, when, side="right"), len(level) - 1)
    y = np.where(level[index] == 1, high, low).astype(float)
    if tau:
        a = 1 - np.exp(-1 / (rate * tau))
        for i in range(1, n):
            y[i] = y[i] if y[i] < y[i - 1] else y[i - 1] + a * (y[i] - y[i - 1])
    y += np.random.default_rng(seed).normal(0, noise, n)
    return Trace("CH1", y.astype(np.float32), 1 / rate)


def bus(bits, t=2e-6):
    return [(b, t) for b in bits]


def decode(trace, **options):
    return run_decoder(DecoderSettings(protocol="can", options=options), {"CH1": trace})


def of(annotations, *kinds):
    return [a for a in annotations if a.kind in kinds]


def check_rows(annotations):
    """Sorted, finite, and no overlap within a row."""
    assert [a.t_start for a in annotations] == sorted(a.t_start for a in annotations)
    end = {}
    for a in annotations:
        assert np.isfinite([a.t_start, a.t_stop]).all() and a.t_stop >= a.t_start - 1e-12
        assert a.t_start >= end.get(a.row, -np.inf) - 1e-10, a
        assert a.value is None or type(a.value) is int
        end[a.row] = a.t_stop


# ---------------------------------------------------------------- CRC


def test_crc_matches_published_check_values():
    # Check values of "123456789" from the CRC RevEng catalogue.
    text = "".join(f"{b:08b}" for b in b"123456789")
    assert crc_bits(text, 15, 0x4599) == 0x059E
    assert crc_bits(text, 17, 0x1685B) == 0x04F03
    assert crc_bits(text, 21, 0x102899) == 0x0ED841


@pytest.mark.parametrize("n", [1, 7, 8, 9, 83])
def test_crc_of_any_length_matches_shift_register(n):
    bits = np.random.default_rng(n).integers(0, 2, n).tolist()
    text = "".join(map(str, bits))
    for width, poly, init in ((15, 0x4599, 0), (17, 0x1685B, 1 << 16), (21, 0x102899, 1 << 20)):
        assert crc_bits(text, width, poly, init) == lfsr(bits, width, poly, init)


# ---------------------------------------------------------------- classic CAN


@pytest.mark.parametrize("samples_per_bit", [4, 4.7, 10, 48])
@pytest.mark.parametrize("bitrate", [125e3, 500e3])
def test_standard_and_extended_frames(samples_per_bit, bitrate):
    t = 1 / bitrate
    frames = [
        (0x123, [0x11, 0x22, 0x33], False),
        (0x7FF, [0xFF] * 8, False),
        (0x000, [0x00] * 8, False),
        (0x18DAF110, [0x02, 0x10, 0x03], True),
        (0x1FFFFFFF, [], True),
    ]
    bits = []
    for ident, data, extended in frames:
        bits += classic(ident, data, extended)
    trace = render(bus(bits, t), samples_per_bit * bitrate, t=t)
    result = decode(trace)
    check_rows(result)
    got = [(a.value, a.detail["data"], a.detail["extended"]) for a in of(result, "frame")]
    assert got == frames
    assert all(a.detail["crc_ok"] and a.detail["ack"] and not a.error for a in of(result, "frame"))
    assert all(a.detail["bitrate"] == bitrate for a in of(result, "frame"))
    assert not [a for a in result if a.error]
    assert [a.value for a in of(result, "data")] == [b for f in frames for b in f[1]]


def test_field_times():
    t = 2e-6
    bits = classic(0x2AB, [0x5A] * 4)  # no stuff bit up to the DLC: 0 01010101011 0 0 0 0100
    trace = render(bus(bits, t), 50e6, noise=0, phase=0.0, t=t)
    result = decode(trace)
    sof = 15 * t
    by_kind = {a.kind: a for a in result if a.row == "data"}
    tolerance = 0.6 / 50e6
    for kind, first, last in (
        ("sof", 0, 1),
        ("id", 1, 12),
        ("rtr", 12, 13),
        ("ide", 13, 14),
        ("dlc", 15, 19),
    ):
        assert by_kind[kind].t_start == pytest.approx(sof + first * t, abs=tolerance), kind
        assert by_kind[kind].t_stop == pytest.approx(sof + last * t, abs=tolerance), kind
    frame = of(result, "frame")[0]
    assert frame.t_start == pytest.approx(sof, abs=tolerance)
    assert frame.t_stop == pytest.approx(sof + (len(bits) - 3) * t, abs=tolerance)


def test_remote_frame_and_dlc_above_eight():
    bits = classic(0x321, [], remote=True, dlc=4) + classic(0x322, list(range(8)), dlc=12)
    result = decode(render(bus(bits), 5e6))
    (remote,), (frame,) = of(result, "remote"), of(result, "frame")
    assert remote.value == 0x321 and remote.detail["dlc"] == 4 and remote.detail["data"] == []
    assert remote.text == "0x321 RTR [4]"
    assert frame.detail["data"] == list(range(8)) and frame.detail["dlc"] == 12
    assert not [a for a in result if a.error]


@pytest.mark.parametrize("polarity", ["auto", "CAN_H", "differential"])
def test_dominant_high_signals(polarity):
    trace = render(bus(classic(0x55, [1, 2, 3])), 10e6, high=0.0, low=2.0)
    frames = of(decode(trace, polarity=polarity), "frame")
    assert [f.value for f in frames] == [0x55]


def test_wrong_polarity_finds_no_valid_frame():
    trace = render(bus(classic(0x55, [1, 2, 3])), 10e6, high=0.0, low=2.0)
    assert not [f for f in of(decode(trace, polarity="RX/TX"), "frame") if f.detail["crc_ok"]]


def test_slow_recessive_edges():
    """An RC of 0.3 bit moves recessive edges by about 0.2 bit."""
    bits = classic(0x3A5, [0xAA, 0x55, 0x00, 0xFF], ack=True) * 4
    result = decode(render(bus(bits), 10e6, tau=0.6e-6))
    assert len(of(result, "frame")) == 4 and not [a for a in result if a.error]


def test_clock_tolerance():
    """The transmitter is 1.5 % off the configured rate."""
    bits = classic(0x3A5, list(range(8))) * 3
    result = decode(render(bus(bits, 2e-6 * 1.015), 8e6), bitrate=500e3)
    assert len(of(result, "frame")) == 3 and not [a for a in result if a.error]


def test_crc_error():
    result = decode(render(bus(classic(0x100, [1, 2]) + classic(0x100, [1, 2], crc_xor=0x10)), 5e6))
    assert [f.detail["crc_ok"] for f in of(result, "frame")] == [True, False]
    (error,) = of(result, "crc_error")
    assert error.error and error.row == "warning"


def test_missing_ack():
    result = decode(render(bus(classic(0x100, [1, 2], ack=False)), 5e6))
    assert len(of(result, "no_ack")) == 1 and of(result, "ack")[0].value == 1
    assert of(result, "frame")[0].detail["ack"] is False


def test_error_flag_in_the_middle_of_a_frame():
    good = classic(0x123, [0x55, 0xAA])
    bits = good[:40]
    bits += [0] * 9 + [1] * 8 + [1] * 3 + good
    result = decode(render(bus(bits), 5e6))
    check_rows(result)
    assert len(of(result, "error_frame")) == 1
    assert [f.detail["data"] for f in of(result, "frame")] == [[0x55, 0xAA]]


def test_passive_error_is_a_stuff_error():
    good = classic(0x123, [0x55, 0xAA])
    bits = good[:40] + [1] * 14 + good
    result = decode(render(bus(bits), 5e6))
    assert len(of(result, "stuff_error")) == 1
    assert len(of(result, "frame")) == 1


def test_error_flag_after_crc_error_and_overload():
    bad = classic(0x100, [1, 2], crc_xor=1)
    # Receivers start the error flag at the bit after the ACK delimiter.
    bits = bad[:-10] + [0] * 6 + [1] * 8 + [1] * 3
    good = classic(0x101, [3])
    # Overload flag in the first intermission bit.
    bits += good[:-3] + [0] * 6 + [1] * 8 + [1] * 3 + classic(0x102, [4])
    result = decode(render(bus(bits), 5e6))
    check_rows(result)
    assert len(of(result, "error_frame")) == 1 and len(of(result, "overload")) == 1
    assert [f.value for f in of(result, "frame")] == [0x100, 0x101, 0x102]


def test_form_error():
    bits = classic(0x100, [1, 2])
    bits[-6] = 0  # inside the end-of-frame field
    result = decode(render(bus(bits), 5e6))
    assert len(of(result, "form_error")) == 1


def test_truncated_record():
    """Starts and ends inside a frame: only the complete frame counts, and nothing is an error."""
    bits = classic(0x111, [1, 2, 3]) + classic(0x222, [4, 5, 6]) + classic(0x333, [7, 8, 9])
    trace = render(bus(bits), 5e6)
    cut = Trace("CH1", trace.y[500:2200], trace.dt, t0=-1e-4)
    result = decode(cut)
    assert [f.value for f in of(result, "frame")] == [0x222]
    assert not [a for a in result if a.error]


def test_stuff_bits_are_marked():
    result = decode(render(bus(classic(0x000, [0])), 5e6), bits="on")
    plain = [*header(0, False), 0, *num(1, 4), *num(0, 8)]
    plain += num(lfsr(plain, 15, 0x4599), 15)
    assert len(of(result, "stuff_bit")) == len(stuff(plain)) - len(plain)
    assert not of(decode(render(bus(classic(0x000, [0])), 5e6), bits="off"), "bit", "stuff_bit")


# ---------------------------------------------------------------- CAN FD


@pytest.mark.parametrize("size", [0, 1, 8, 12, 16, 20, 64])
@pytest.mark.parametrize("iso", [True, False])
def test_fd_with_bit_rate_switch(size, iso):
    rng = np.random.default_rng(size)
    t, td = 2e-6, 0.5e-6
    payloads = [rng.integers(0, 256, size).tolist(), [0] * size, [0xFF] * size]
    segments = []
    for i, data in enumerate(payloads):
        segments += fd_frame(0x100 + i, data, t, td, iso=iso)
    result = decode(render(segments, 24e6))
    check_rows(result)
    frames = of(result, "frame")
    assert [f.detail["data"] for f in frames] == payloads
    assert [f.value for f in frames] == [0x100, 0x101, 0x102]
    assert all(f.detail["crc_ok"] and f.detail["fd"] and f.detail["brs"] for f in frames)
    assert all(f.detail["iso"] is iso for f in frames)
    assert frames[0].detail["data_bitrate"] == 2e6 and frames[0].detail["bitrate"] == 500e3
    assert not [a for a in result if a.error]


def test_fd_extended_without_switch_mixed_with_classic():
    t = 2e-6
    segments = fd_frame(0x1ABCDEF0, list(range(24)), t, t, extended=True, brs=False)
    segments += bus(classic(0x77, [9, 8, 7]), t)
    result = decode(render(segments, 5e6))
    check_rows(result)
    frames = of(result, "frame")
    assert [(f.value, f.detail["fd"]) for f in frames] == [(0x1ABCDEF0, True), (0x77, False)]
    assert frames[0].detail["data"] == list(range(24)) and frames[0].detail["crc_ok"]


@pytest.mark.parametrize(("sp", "spd"), [(0.7, 0.7), (0.875, 0.6), (0.75, 0.8)])
def test_fd_with_other_sample_points(sp, spd):
    """The decoder assumes 80 % but has to cope with what the network uses."""
    segments = fd_frame(0x10, list(range(32)), 2e-6, 0.25e-6, sp=sp, spd=spd)
    frames = of(decode(render(segments, 24e6)), "frame")
    assert [f.detail["crc_ok"] for f in frames] == [True]


def test_fd_crc_error_and_missing_ack():
    segments = fd_frame(0x10, [1, 2, 3], 2e-6, 0.5e-6, crc_xor=4) + fd_frame(
        0x11, [4], 2e-6, 0.5e-6, ack=False
    )
    result = decode(render(segments, 24e6), bitrate=500e3, data_bitrate=2e6)
    assert [f.detail["crc_ok"] for f in of(result, "frame")] == [False, True]
    assert len(of(result, "crc_error")) == 1 and len(of(result, "no_ack")) == 1


def test_fd_error_flag_in_data_phase():
    frame = fd_frame(0x10, [0x5A] * 16, 2e-6, 0.5e-6)
    segments = [*frame[:60], (0, 12e-6), (1, 22e-6), *frame]
    result = decode(render(segments, 24e6))
    check_rows(result)
    assert len(of(result, "error_frame")) == 1
    assert [f.detail["crc_ok"] for f in of(result, "frame")] == [True]


# ---------------------------------------------------------------- robustness


def test_no_signal():
    rng = np.random.default_rng(0)
    assert decode(Trace("CH1", rng.normal(2.5, 0.02, 10000), 1e-7)) == []
    assert decode(Trace("CH1", np.empty(0), 1e-7)) == []


def test_random_garbage_never_raises():
    rng = np.random.default_rng(5)
    for i in range(150):
        n = int(rng.integers(0, 400))
        scale = 10 ** rng.uniform(-7, -4)
        edges = np.sort(rng.uniform(0, n * scale, n)) if i % 2 else np.cumsum(rng.integers(1, 9, n) * scale)
        stop = float(edges[-1] if n else 0) + scale
        signal = LogicSignal(bool(i % 3), edges, 0.0, stop, scale / 5)
        options = {
            "bitrate": rng.choice([0, 1 / scale, 500e3, -1, float("nan")]),
            "polarity": rng.choice(["auto", "CAN_H", "RX/TX", "nonsense"]),
            "data_bitrate": rng.choice([0, 3 / scale, 1e7]),
            "sample_point": rng.choice([0, 80, 1000]),
            "bits": rng.choice(["auto", "on", "off"]),
        }
        check_rows(CAN(**options).decode({"can": signal}))


def test_corrupted_frames_never_raise():
    """Real frames with some bits flipped reach deeper into the parser than random edges."""
    rng = np.random.default_rng(6)
    t, td = 2e-6, 0.5e-6
    for i in range(60):
        segments = []
        for k in range(4):
            if k % 2:
                segments += fd_frame(int(rng.integers(0, 2048)), rng.integers(0, 256, 12).tolist(), t, td)
            else:
                segments += bus(classic(int(rng.integers(0, 1 << 29)), [1, 2, 3, 4], extended=True), t)
        for j in rng.integers(0, len(segments), rng.integers(0, 6)):
            level, width = segments[j]
            segments[j] = (1 - level, width * rng.choice([1, 0.3, 3]))
        ends = np.cumsum([w for _, w in segments])
        level = np.array([b for b, _ in segments])
        edges = 40e-6 + ends[:-1][level[1:] != level[:-1]]
        edges = np.concatenate(([40e-6], edges)) if level[0] == 0 else edges
        signal = LogicSignal(True, edges, 0.0, 40e-6 + ends[int(rng.integers(1, len(ends)))], 2e-8)
        signal.edges = signal.edges[signal.edges < signal.t_stop]
        check_rows(CAN(bits="on", bitrate=[0, 500e3][i % 2]).decode({"can": signal}))


def test_half_a_second_of_dense_traffic():
    rng = np.random.default_rng(7)
    bits, n = [], 0
    while len(bits) < 500_000:
        bits += classic(int(rng.integers(0, 2048)), rng.integers(0, 256, 8).tolist())
        n += 1
    bits = np.array([1] * 20 + bits + [1] * 20)
    edges = (np.flatnonzero(np.diff(bits)) + 1) * 1e-6
    signal = LogicSignal(True, edges, 0.0, len(bits) * 1e-6, 1e-7)
    start = time.process_time()  # the machine may be busy
    result = CAN().decode({"can": signal})
    assert time.process_time() - start < 1.5  # 0.35 s on an idle machine
    assert len(of(result, "frame")) == n


def test_explicit_threshold_is_used():
    trace = render(bus(classic(0x123, [1])), 5e6)
    settings = DecoderSettings(protocol="can", thresholds={"CH1": 5.0})
    assert run_decoder(settings, {"CH1": trace}) == []
    assert to_logic(trace, 1.75).edges.size > 10
