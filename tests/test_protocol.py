# SPDX-License-Identifier: GPL-3.0-or-later
"""Protocol tables and coding, checked against the firmware source and hand-made data."""

from __future__ import annotations

import hashlib
import math
from importlib import resources

import numpy as np
import pytest

from scopestudio.device import protocol
from scopestudio.device.base import COUNTS_PER_VOLT, Calibration


def image_of(records) -> dict[int, int]:
    return {address + i: byte for address, data in records for i, byte in enumerate(data)}


# -- Intel HEX -------------------------------------------------------------------------


def test_parse_ihex_known_records():
    # The first line is the classic example of the Intel specification.
    text = ":10010000214601360121470136007EFE09D2190140\n\n:0201F0000A0BF8\r\n:00000001FF\n"
    records = protocol.parse_ihex(text)
    assert records == [
        (0x0100, bytes.fromhex("214601360121470136007EFE09D21901")),
        (0x01F0, b"\x0a\x0b"),
    ]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (":0201F0000A0BF9\n:00000001FF", "checksum"),
        (":0201F0000A0B\n:00000001FF", "length"),
        (":0201F0000A0BF8\n", "truncated"),
        ("", "truncated"),
        ("0201F0000A0BF8\n:00000001FF", "not an Intel HEX"),
        (":0201F0000A0GF8\n:00000001FF", "hex digits"),
        (":\n:00000001FF", "length"),
        (":020000040800F2\n:00000001FF", "type 4"),
    ],
)
def test_parse_ihex_rejects_damaged_files(text, message):
    with pytest.raises(ValueError, match=message):
        protocol.parse_ihex(text)


@pytest.mark.parametrize("model", protocol.MODELS, ids=lambda m: m.name)
def test_shipped_firmware_identity(model):
    image = image_of(protocol.load_firmware(model))
    # Device descriptor at 0x3D00: length, type, USB 2.0, vendor class, EP0 size, IDs, version.
    descriptor = bytes(image[0x3D00 + i] for i in range(14))
    vid, pid = model.running_id
    assert descriptor[:8] == bytes([18, 1, 0x00, 0x02, 0xFF, 0xFF, 0xFF, 64])
    assert descriptor[8:12] == bytes([vid & 0xFF, vid >> 8, pid & 0xFF, pid >> 8])
    assert descriptor[12:14] == bytes([0x10, 0x02])
    raw = resources.files("scopestudio.device").joinpath("firmware", model.firmware).read_bytes()
    assert hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == model.sha256


def test_be_firmware_size_matches_the_upstream_listing():
    records = protocol.load_firmware(protocol.DSO_6022BE)
    assert len(records) == 283
    assert sum(len(data) for _, data in records) == 6924


def test_damaged_firmware_file_is_refused():
    fake = protocol.ScopeModel("x", (1, 2), (3, 4), "dso6022be-firmware.hex", "0" * 64)
    with pytest.raises(ValueError, match="damaged"):
        protocol.load_firmware(fake)


# -- upload plan -----------------------------------------------------------------------


@pytest.mark.parametrize("max_chunk", [1, 64, 1023])
def test_upload_plan_writes_the_same_image(max_chunk):
    records = protocol.load_firmware(protocol.DSO_6022BE)
    plan = protocol.upload_plan(records, max_chunk)
    assert plan[0] == (0xE600, b"\x01")
    assert plan[-1] == (0xE600, b"\x00")
    assert max(len(data) for _, data in plan) <= max_chunk
    assert image_of(plan[1:-1]) == image_of(records)


def test_upload_plan_merges_and_splits():
    records = [(0x100, b"abc"), (0x103, b"de"), (0x200, b"0123456789")]
    assert protocol.upload_plan(records, 4)[1:-1] == [
        (0x100, b"abc"),
        (0x103, b"de"),
        (0x200, b"0123"),
        (0x204, b"4567"),
        (0x208, b"89"),
    ]
    assert protocol.upload_plan(records)[1:-1] == [(0x100, b"abcde"), (0x200, b"0123456789")]


@pytest.mark.parametrize("address", [0x3FFF, 0x8000, 0xE600, 0xE1FF])
def test_upload_plan_rejects_addresses_outside_the_ram(address):
    with pytest.raises(ValueError, match="outside"):
        protocol.upload_plan([(address, b"\x00\x00")])


def test_upload_plan_accepts_the_edges_of_the_ram():
    plan = protocol.upload_plan([(0x3FFE, b"\x00\x00"), (0xE1FE, b"\x00\x00")])
    assert [a for a, _ in plan] == [0xE600, 0x3FFE, 0xE1FE, 0xE600]


def test_upload_plan_rejects_nonsense():
    with pytest.raises(ValueError):
        protocol.upload_plan([])
    with pytest.raises(ValueError):
        protocol.upload_plan([(0, b"x")], 0)


# -- identification --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ids", "name", "state"),
    [
        ((0x04B4, 0x6022, 0x0000), "DSO-6022BE", "none"),
        ((0x04B5, 0x6022, 0x0210), "DSO-6022BE", "ready"),
        ((0x04B5, 0x6022, 0x0000), "DSO-6022BE", "foreign"),
        ((0x04B5, 0x6022, 0x0209), "DSO-6022BE", "foreign"),
        ((0x04B4, 0x602A, 0x0000), "DSO-6022BL", "none"),
        ((0x04B5, 0x602A, 0x0210), "DSO-6022BL", "ready"),
        ((0x04B4, 0x2020, 0x0000), "Voltcraft DSO-2020", "none"),
    ],
)
def test_identify(ids, name, state):
    model, firmware = protocol.identify(*ids)
    assert (model.name, firmware) == (name, state)


def test_identify_unknown():
    assert protocol.identify(0x046D, 0xC52B, 0x0210) is None
    assert protocol.identify(*protocol.BLANK_FX2_ID, 0) is None


# -- sample rates ----------------------------------------------------------------------


def test_rate_codes_match_the_waveform_table():
    # code: (GPIF clock in MHz, cycles per sample), from waveforms.inc of the firmware.
    waveforms = {
        48: (48, 1), 30: (30, 1), 24: (48, 2), 16: (48, 3), 15: (30, 2), 12: (48, 4), 10: (30, 3),
        8: (48, 6), 6: (30, 5), 5: (30, 6), 4: (48, 12), 3: (30, 10), 2: (30, 15), 1: (30, 30),
        150: (30, 60), 140: (30, 75), 120: (30, 150), 113: (48, 375), 110: (30, 300), 106: (48, 750),
        105: (30, 600), 104: (30, 750), 103: (48, 1500), 102: (30, 1500),
    }  # fmt: skip
    assert {code: clock * 1e6 / cycles for code, (clock, cycles) in waveforms.items()} == {
        code: rate for rate, code in protocol.RATE_CODES.items()
    }
    assert 164 not in protocol.RATE_CODES.values()
    assert list(protocol.RATE_CODES) == sorted(protocol.RATE_CODES)


def test_rate_limits():
    assert max(protocol.stream_rates(1)) == 24e6
    assert max(protocol.stream_rates(2)) == 12e6
    assert protocol.burst_rates(1) == (30e6,)
    assert protocol.burst_rates(2) == (15e6,)
    assert min(protocol.stream_rates(1)) == 20e3


def test_nearest_rate():
    rates = protocol.stream_rates(2)
    assert protocol.nearest_rate(1.1e6, rates) == 1e6
    assert protocol.nearest_rate(1.0, rates) == 20e3
    assert protocol.nearest_rate(1e12, rates) == 12e6
    for bad in (0.0, -1e6, math.nan, math.inf):
        with pytest.raises(ValueError):
            protocol.nearest_rate(bad, rates)


def test_coupling_byte():
    assert protocol.encode_coupling(False, False) == 0x11
    assert protocol.encode_coupling(True, False) == 0x10
    assert protocol.encode_coupling(False, True) == 0x01
    assert protocol.encode_coupling(True, True) == 0x00


# -- calibration output ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "hz"),
    [
        (0, 100),
        (1, 1000),
        (20, 20e3),
        (100, 100e3),
        (103, 32),
        (104, 40),
        (105, 50),
        (216, 1600),
        (255, 5509.64),
    ],
)
def test_decode_cal_frequency(code, hz):
    assert protocol.decode_cal_frequency(code) == pytest.approx(hz, rel=1e-5)


@pytest.mark.parametrize("code", [101, 102, -1, 256])
def test_rejected_cal_codes(code):
    assert protocol.decode_cal_frequency(code) is None


@pytest.mark.parametrize(
    ("request_hz", "real"),
    [
        (1000, 1000), (440, 2e6 / 4545), (3000, 2e6 / 666), (6000, 2e6 / 333), (60e3, 2e6 / 33),
        (95e3, 2e6 / 21), (99e3, 100e3), (32, 32), (0, 32), (-5, 32), (1e9, 100e3), (math.inf, 100e3),
    ],
)  # fmt: skip
def test_encode_cal_frequency(request_hz, real):
    code, frequency = protocol.encode_cal_frequency(request_hz)
    assert frequency == pytest.approx(real, rel=1e-12)
    assert protocol.decode_cal_frequency(code) == frequency


def test_encode_cal_frequency_is_always_the_nearest():
    possible = [f for f in map(protocol.decode_cal_frequency, range(256)) if f is not None]
    for hz in np.geomspace(32, 100e3, 500):
        _, frequency = protocol.encode_cal_frequency(float(hz))
        assert abs(frequency - hz) == pytest.approx(min(abs(f - hz) for f in possible), abs=1e-9)


def test_cal_frequency_list():
    frequencies = protocol.cal_frequencies()
    assert len(frequencies) == 207
    assert list(frequencies) == sorted(set(frequencies))
    assert (frequencies[0], frequencies[-1]) == (32.0, 100e3)
    with pytest.raises(ValueError):
        protocol.encode_cal_frequency(math.nan)


# -- calibration EEPROM ----------------------------------------------------------------

BOOT = bytes.fromhex("C0B4042260000000")


def blank_eeprom() -> bytearray:
    return bytearray(BOOT + b"\xff" * 248)


def test_decode_blank_and_damaged_eeprom():
    neutral = Calibration()
    assert protocol.decode_calibration(bytes(blank_eeprom())) == neutral
    assert protocol.decode_calibration(BOOT + bytes(248)) == neutral
    assert protocol.decode_calibration(b"") == neutral
    assert protocol.decode_calibration(bytes(256)) == neutral
    # A failed I2C read must not turn into a calibration.
    assert protocol.decode_calibration(b"\x90" * 256) == neutral


def test_decode_factory_calibration_without_fine_bytes():
    image = blank_eeprom()
    image[8 + 2 * 3 + 0] = 0x85  # CH1, 200 mV/div = gain 5: +5 counts
    image[8 + 2 * 7 + 1] = 0x7C  # CH2, 5 V/div = gain 1: -4 counts
    cal = protocol.decode_calibration(bytes(image))
    assert cal.source == "eeprom"
    assert cal.offset["CH1"] == {1: 0.0, 2: 0.0, 5: 5.0, 10: 0.0}
    assert cal.offset["CH2"] == {1: -4.0, 2: 0.0, 5: 0.0, 10: 0.0}
    assert cal.offset_hs == {}
    assert cal.zero("CH1", 5, 1e6) == cal.zero("CH1", 5, 30e6) == 133.0


def test_decode_fine_high_speed_and_gain_bytes():
    image = blank_eeprom()
    image[8 + 2 * 4], image[56 + 2 * 4] = 0x83, 128 + 50  # CH1 gain 2: 3 + 50/250
    image[24 + 2 * 4], image[72 + 2 * 4] = 0x81, 128 - 25  # 30 MS/s: 1 - 25/250
    image[40 + 2 * 4] = 128 + 15  # gain factor 1.03
    image[56 + 2 * 3] = 0x90  # fine byte without a coarse byte means nothing
    cal = protocol.decode_calibration(bytes(image))
    assert cal.zero("CH1", 2, 24e6) == pytest.approx(131.2)
    assert cal.zero("CH1", 2, 30e6) == pytest.approx(128.9)
    assert cal.volts_per_count("CH1", 2) == pytest.approx(1.03 / 49.5)
    assert cal.offset["CH1"][5] == 0.0
    # The other gains have no high-speed value and fall back to the normal one.
    assert cal.zero("CH1", 1, 30e6) == cal.zero("CH1", 1, 1e6)
    assert "CH2" not in cal.offset_hs


def test_decode_uses_any_index_of_a_shared_gain():
    image = blank_eeprom()
    image[8 + 2 * 2] = 0x86  # only 100 mV/div of the three ranges with gain 10
    image[8 + 2 * 5 + 1] = 0x7E  # only 1 V/div of the three ranges with gain 1
    cal = protocol.decode_calibration(bytes(image))
    assert cal.offset["CH1"][10] == 6.0
    assert cal.offset["CH2"][1] == -2.0


def random_calibration(rng: np.random.Generator, high_speed: bool) -> Calibration:
    def offsets() -> dict[int, float]:
        return {g: float(rng.uniform(-60, 60)) for g in COUNTS_PER_VOLT}

    return Calibration(
        offset={"CH1": offsets(), "CH2": offsets()},
        offset_hs={"CH1": offsets()} if high_speed else {},
        gain={ch: {g: float(rng.uniform(0.75, 1.25)) for g in COUNTS_PER_VOLT} for ch in ("CH1", "CH2")},
    )


@pytest.mark.parametrize("high_speed", [False, True])
def test_encode_calibration_round_trip(high_speed):
    rng = np.random.default_rng(1)
    for _ in range(50):
        before = BOOT + rng.integers(0, 256, 248, dtype=np.uint8).tobytes()
        cal = random_calibration(rng, high_speed)
        image = protocol.encode_calibration(cal, before)
        assert len(image) == 256
        assert image[:8] == before[:8]
        assert image[88:] == before[88:]
        decoded = protocol.decode_calibration(image)
        for channel in ("CH1", "CH2"):
            for gain in COUNTS_PER_VOLT:
                for rate in (1e6, 30e6):
                    expected = cal.zero(channel, gain, rate)
                    assert decoded.zero(channel, gain, rate) == pytest.approx(expected, abs=0.0021)
                assert decoded.gain[channel][gain] == pytest.approx(cal.gain[channel][gain], abs=0.00101)


def test_encode_calibration_fills_every_copy_of_a_gain():
    cal = Calibration()
    cal.offset["CH2"][10] = 4.5
    image = protocol.encode_calibration(cal, bytes(blank_eeprom()))
    # round(4.5) = 4 with the rest in the fine byte: 0.5 * 250 = 125 steps
    assert [image[8 + 2 * i + 1] for i in range(8)] == [132, 132, 132, 128, 128, 128, 128, 128]
    assert [image[56 + 2 * i + 1] for i in range(8)] == [253, 253, 253, 128, 128, 128, 128, 128]
    assert set(image[8:88]) <= {128, 132, 253}


@pytest.mark.parametrize("offset", [-128.0, 127.0, math.nan, math.inf])
def test_encode_rejects_impossible_offsets(offset):
    cal = Calibration()
    cal.offset["CH1"][1] = offset
    with pytest.raises(ValueError, match="CH1 offset"):
        protocol.encode_calibration(cal, bytes(blank_eeprom()))


def test_encode_accepts_the_extreme_offsets():
    cal = Calibration()
    cal.offset["CH1"] = {1: -127.4, 2: 126.4, 5: 0.0, 10: 0.0}
    decoded = protocol.decode_calibration(protocol.encode_calibration(cal, bytes(blank_eeprom())))
    assert decoded.offset["CH1"][1] == pytest.approx(-127.4)
    assert decoded.offset["CH1"][2] == pytest.approx(126.4)


@pytest.mark.parametrize("factor", [0.7, 1.3, math.nan])
def test_encode_rejects_impossible_gains(factor):
    cal = Calibration()
    cal.gain["CH2"][5] = factor
    with pytest.raises(ValueError, match="CH2 gain"):
        protocol.encode_calibration(cal, bytes(blank_eeprom()))


def test_encode_needs_a_complete_image():
    with pytest.raises(ValueError):
        protocol.encode_calibration(Calibration(), bytes(40))
