# SPDX-License-Identifier: GPL-3.0-or-later
"""USB protocol of the 6022 family with the open firmware 0x0210: tables and pure functions.

Nothing here touches USB.  The facts come from the firmware source and the EEPROM
documentation of Hantek6022API (Jochen Hoenicke, Martin Homuth-Rosemann and others,
https://github.com/Ho-Ro/Hantek6022API, LGPL-2.1+/GPL-3) and from OpenHantek6022
(https://github.com/OpenHantek/OpenHantek6022, GPL-2+).
"""

from __future__ import annotations

import enum
import functools
import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib import resources

from scopestudio.device.base import RANGES, Calibration

FIRMWARE_BCD = 0x0210  # bcdDevice of the shipped firmware
BULK_ENDPOINT = 0x86
PACKET_SIZE = 512  # bulk packets at high speed; losses happen in units of this
FIFO_BYTES = 2048  # quad-buffered endpoint, the only sample memory in the scope
SETTLE_BYTES = 4096  # of the interleaved stream; unusable after each start
EEPROM_SIZE = 256
EEPROM_PROTECTED = 8  # bytes 0-7 are the USB boot record (IDs)
CPUCS = 0xE600  # FX2 register that holds the CPU in reset

VENDOR_OUT = 0x40  # bmRequestType: vendor request to the device
VENDOR_IN = 0xC0


class Request(enum.IntEnum):
    """Vendor requests.  Every one of them except ``MEMORY`` stops sampling."""

    MEMORY = 0xA0  # RAM and CPUCS access, implemented in silicon
    EEPROM = 0xA2
    GAIN_CH1 = 0xE0
    GAIN_CH2 = 0xE1
    SAMPLE_RATE = 0xE2
    START = 0xE3  # 1 = clear the FIFO and start, anything else = stop
    CHANNELS = 0xE4  # 1 = CH1, 2 = CH1 and CH2
    COUPLING = 0xE5  # bit 0: CH1 DC, bit 4: CH2 DC; only wired on modified units
    CAL_FREQUENCY = 0xE6


# --------------------------------------------------------------------------------------
# Device identification
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScopeModel:
    name: str
    loader_id: tuple[int, int]  # (VID, PID) after power-up
    running_id: tuple[int, int]  # (VID, PID) with firmware
    firmware: str  # file in device/firmware
    sha256: str


_BE_HEX = ("dso6022be-firmware.hex", "7773d886de861e2a95b159f103135b06391a6433adf0727d3d1e23aec9e65cfd")
_BL_HEX = ("dso6022bl-firmware.hex", "9f00b3e26fb4abd2cbd75ed96431ea449f6ce21f7ae3704266c624a60eb35da6")

DSO_6022BE = ScopeModel("DSO-6022BE", (0x04B4, 0x6022), (0x04B5, 0x6022), *_BE_HEX)
DSO_6022BL = ScopeModel("DSO-6022BL", (0x04B4, 0x602A), (0x04B5, 0x602A), *_BL_HEX)
DSO_2020 = ScopeModel("Voltcraft DSO-2020", (0x04B4, 0x2020), (0x04B5, 0x6022), *_BE_HEX)
MODELS: tuple[ScopeModel, ...] = (DSO_6022BE, DSO_6022BL, DSO_2020)

#: A bare FX2 chip: what a scope with an erased EEPROM reports.  Any other board with this
#: chip reports it too, so the user has to confirm that it is a scope.
BLANK_FX2_ID = (0x04B4, 0x8613)

SCOPE_IDS: frozenset[tuple[int, int]] = frozenset(i for m in MODELS for i in (m.loader_id, m.running_id))


class FirmwareState(enum.StrEnum):
    NONE = "none"  # power-up state, needs an upload
    FOREIGN = "foreign"  # stock or other firmware; can be replaced by an upload
    READY = "ready"


def identify(vid: int, pid: int, bcd: int) -> tuple[ScopeModel, FirmwareState] | None:
    """Which scope a device descriptor belongs to, or None if it is not a known scope.

    The stock Hantek firmware uses the same IDs as ours, only ``bcdDevice`` tells them
    apart.  A DSO-2020 cannot be told from a 6022BE once the firmware runs.
    """
    for model in MODELS:
        if (vid, pid) == model.loader_id:
            return model, FirmwareState.NONE
        if (vid, pid) == model.running_id:
            return model, FirmwareState.READY if bcd == FIRMWARE_BCD else FirmwareState.FOREIGN
    return None


# --------------------------------------------------------------------------------------
# Firmware image
# --------------------------------------------------------------------------------------


def parse_ihex(text: str) -> list[tuple[int, bytes]]:
    """Parse an Intel HEX file into ``(address, data)`` records, in file order.

    Strict on purpose, a damaged image must never reach the device: every checksum is
    verified, only record types 00 and 01 are accepted and the end record is required.
    """
    records: list[tuple[int, bytes]] = []
    for number, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        if not line.startswith(":"):
            raise ValueError(f"line {number}: not an Intel HEX record")
        try:
            record = bytes.fromhex(line[1:])
        except ValueError:
            raise ValueError(f"line {number}: invalid hex digits") from None
        if len(record) < 5 or len(record) != record[0] + 5:
            raise ValueError(f"line {number}: wrong record length")
        if sum(record) & 0xFF:
            raise ValueError(f"line {number}: checksum error")
        address, kind, data = record[1] << 8 | record[2], record[3], record[4:-1]
        if kind == 1:
            return records
        if kind != 0:
            raise ValueError(f"line {number}: unsupported record type {kind}")
        if data:
            records.append((address, data))
    raise ValueError("no end-of-file record, the file is truncated")


def _is_writable_ram(address: int, length: int) -> bool:
    end = address + length
    return end <= 0x4000 or (0xE000 <= address and end <= 0xE200)


def upload_plan(records: Iterable[tuple[int, bytes]], max_chunk: int = 1023) -> list[tuple[int, bytes]]:
    """Control writes ``(wValue, data)`` for request 0xA0 that load and start a firmware.

    The first write holds the CPU in reset, the last one releases it; contiguous records
    are merged up to ``max_chunk`` bytes, as OpenHantek's ezusb.c does.  The last write may
    fail because the device leaves the bus while it is being acknowledged.
    """
    if max_chunk < 1:
        raise ValueError("max_chunk must be positive")
    chunks: list[tuple[int, bytearray]] = []
    for address, data in records:
        if not _is_writable_ram(address, len(data)):
            raise ValueError(f"segment 0x{address:04X}+{len(data)} is outside the on-chip RAM")
        for i in range(0, len(data), max_chunk):
            part = data[i : i + max_chunk]
            if chunks:
                start, last = chunks[-1]
                if start + len(last) == address + i and len(last) + len(part) <= max_chunk:
                    last.extend(part)
                    continue
            chunks.append((address + i, bytearray(part)))
    if not chunks:
        raise ValueError("the firmware image is empty")
    return [(CPUCS, b"\x01"), *((a, bytes(d)) for a, d in chunks), (CPUCS, b"\x00")]


@functools.cache
def load_firmware(model: ScopeModel) -> tuple[tuple[int, bytes], ...]:
    """Records of the shipped firmware for ``model``, checked against its known SHA-256."""
    raw = resources.files("scopestudio.device").joinpath("firmware", model.firmware).read_bytes()
    raw = raw.replace(b"\r\n", b"\n")  # a Windows checkout may have converted the line ends
    if hashlib.sha256(raw).hexdigest() != model.sha256:
        raise ValueError(f"{model.firmware} is damaged (SHA-256 mismatch)")
    return tuple(parse_ihex(raw.decode("ascii")))


# --------------------------------------------------------------------------------------
# Sample rates
# --------------------------------------------------------------------------------------

#: Samples/s -> request code.  Code 164, documented as 640 kS/s, is missing on purpose:
#: its waveform table entry is identical to that of 400 kS/s.
RATE_CODES: dict[float, int] = {
    20e3: 102, 32e3: 103, 40e3: 104, 50e3: 105, 64e3: 106, 100e3: 110, 128e3: 113, 200e3: 120,
    400e3: 140, 500e3: 150, 1e6: 1, 2e6: 2, 3e6: 3, 4e6: 4, 5e6: 5, 6e6: 6, 8e6: 8, 10e6: 10,
    12e6: 12, 15e6: 15, 16e6: 16, 24e6: 24, 30e6: 30, 48e6: 48,
}  # fmt: skip

STREAM_LIMIT = 24e6  # bytes/s that can be streamed without gaps
BURST_LIMIT = 30e6  # bytes/s that are only reliable in re-armed blocks
EXPERIMENTAL_RATE = 48e6  # beyond what USB 2.0 can carry; one channel only


def stream_rates(channels: int, limit: float = STREAM_LIMIT) -> tuple[float, ...]:
    """Ascending rates whose data stream stays within ``limit`` bytes/s."""
    return tuple(r for r in RATE_CODES if r * channels <= limit)


def burst_rates(channels: int) -> tuple[float, ...]:
    """Rates that need block mode.  16 MS/s on two channels is already over the USB budget."""
    return tuple(r for r in RATE_CODES if STREAM_LIMIT < r * channels <= BURST_LIMIT)


def nearest_rate(rate: float, allowed: Sequence[float]) -> float:
    """The allowed rate with the smallest ratio to ``rate``."""
    if not (math.isfinite(rate) and rate > 0):
        raise ValueError(f"invalid sample rate {rate!r}")
    return min(allowed, key=lambda r: abs(math.log(r / rate)))


def encode_coupling(ac_ch1: bool, ac_ch2: bool) -> int:
    """Data byte of request 0xE5: a set bit means DC."""
    return (0x00 if ac_ch1 else 0x01) | (0x00 if ac_ch2 else 0x10)


# --------------------------------------------------------------------------------------
# Calibration output
# --------------------------------------------------------------------------------------


def decode_cal_frequency(code: int) -> float | None:
    """Real output frequency in Hz for a data byte of request 0xE6, None if it is rejected.

    The firmware toggles the pin in a timer interrupt with a 4 MHz clock, so only integer
    divisors of 2 MHz are possible.
    """
    if not 0 <= code <= 255:
        return None
    if code == 0:
        coded = 100
    elif code <= 100:
        coded = code * 1000
    elif code == 103:
        coded = 32
    elif code <= 200:
        coded = (code - 100) * 10
    else:
        coded = (code - 200) * 100
    return 2e6 / (2_000_000 // coded) if coded >= 32 else None


@functools.cache
def _cal_table() -> tuple[tuple[float, int], ...]:
    """(real frequency, byte) sorted by frequency, one byte for each distinct frequency."""
    table: dict[float, int] = {}
    for code in range(1, 256):
        frequency = decode_cal_frequency(code)
        if frequency is not None:
            table.setdefault(frequency, code)
    return tuple(sorted(table.items()))


def cal_frequencies() -> tuple[float, ...]:
    """All frequencies the calibration output can really produce, ascending, in Hz."""
    return tuple(f for f, _ in _cal_table())


def encode_cal_frequency(hz: float) -> tuple[int, float]:
    """Data byte whose real output is nearest to ``hz``, and that real frequency.

    Requests outside 32 Hz .. 100 kHz give the nearest end of the range.
    """
    if math.isnan(hz):
        raise ValueError("the calibration frequency is not a number")
    hz = min(max(hz, 32.0), 100e3)
    frequency, code = min(_cal_table(), key=lambda item: abs(item[0] - hz))
    return code, frequency


# --------------------------------------------------------------------------------------
# Calibration EEPROM
# --------------------------------------------------------------------------------------
# Every block holds 16 bytes: CH1 and CH2 alternating for the eight ranges 20 mV .. 5 V/div.

_OFFSET, _OFFSET_HS, _GAIN, _FINE, _FINE_HS = 8, 24, 40, 56, 72
EEPROM_CAL_END = 88

#: V/div indices that share a gain code.  The first one is what the Python tools read.
_INDICES: dict[int, tuple[int, ...]] = {10: (0, 1, 2), 5: (3,), 2: (4,), 1: (7, 6, 5)}
_CHANNELS = ("CH1", "CH2")
_FINE_STEPS = 250.0  # fine offset steps per count
_GAIN_STEPS = 500.0  # gain steps per 1.0


def _is_set(value: int) -> bool:
    return value not in (0x00, 0xFF)


def _decode_offset(eeprom: bytes, coarse: int, fine: int, channel: int, gain: int) -> float | None:
    for index in _INDICES[gain]:
        c, f = eeprom[coarse + 2 * index + channel], eeprom[fine + 2 * index + channel]
        if _is_set(c):
            # Factory EEPROMs hold only the coarse byte; it is valid on its own.
            return c - 128 + ((f - 128) / _FINE_STEPS if _is_set(f) else 0.0)
    return None


def decode_calibration(eeprom: bytes) -> Calibration:
    """Calibration stored in an EEPROM image that starts at address 0.

    Each byte is judged on its own: 0x00 and 0xFF mean "not set".  If the boot record is
    damaged the read is not trusted (the firmware does not report a failed I2C read) and
    the neutral calibration is returned.
    """
    cal = Calibration()
    if len(eeprom) < EEPROM_CAL_END or eeprom[0] != 0xC0:
        return cal
    found = False
    for c, channel in enumerate(_CHANNELS):
        high_speed: dict[int, float] = {}
        for gain in RANGES:
            offset = _decode_offset(eeprom, _OFFSET, _FINE, c, gain)
            if offset is not None:
                cal.offset[channel][gain] = offset
                found = True
            offset_hs = _decode_offset(eeprom, _OFFSET_HS, _FINE_HS, c, gain)
            if offset_hs is not None:
                high_speed[gain] = offset_hs
            for index in _INDICES[gain]:
                value = eeprom[_GAIN + 2 * index + c]
                if _is_set(value):
                    cal.gain[channel][gain] = 1.0 + (value - 128) / _GAIN_STEPS
                    found = True
                    break
        if high_speed:
            cal.offset_hs[channel] = {g: high_speed.get(g, cal.offset[channel][g]) for g in RANGES}
            found = True
    if found:
        cal.source = "eeprom"
    return cal


def encode_calibration(cal: Calibration, eeprom: bytes) -> bytes:
    """A copy of the EEPROM image ``eeprom`` with ``cal`` stored in it.

    Bytes 0-7 and everything after the calibration area are never changed.  All V/div
    entries that share a gain get the same value.  Offsets are stored in steps of 1/250
    count, gains in steps of 0.002; values that do not fit raise ValueError.
    """
    if len(eeprom) < EEPROM_CAL_END:
        raise ValueError(f"the EEPROM image needs at least {EEPROM_CAL_END} bytes")
    image = bytearray(eeprom)
    for c, channel in enumerate(_CHANNELS):
        low_speed = cal.offset[channel]
        high_speed = cal.offset_hs.get(channel) or low_speed
        for gain, indices in _INDICES.items():
            ls = _encode_offset(low_speed.get(gain, 0.0), channel, gain)
            hs = _encode_offset(high_speed.get(gain, 0.0), channel, gain)
            factor = _encode_gain(cal.gain[channel].get(gain, 1.0), channel, gain)
            for index in indices:
                at = 2 * index + c
                image[_OFFSET + at], image[_FINE + at] = ls
                image[_OFFSET_HS + at], image[_FINE_HS + at] = hs
                image[_GAIN + at] = factor
    return bytes(image)


def _encode_offset(offset: float, channel: str, gain: int) -> tuple[int, int]:
    if not (math.isfinite(offset) and -127 <= round(offset) <= 126):
        raise ValueError(f"{channel} offset {offset!r} at gain x{gain} cannot be stored")
    coarse = round(offset)
    return 128 + coarse, 128 + round((offset - coarse) * _FINE_STEPS)


def _encode_gain(factor: float, channel: str, gain: int) -> int:
    if not (math.isfinite(factor) and 0.75 <= factor <= 1.25):
        raise ValueError(f"{channel} gain correction {factor!r} at gain x{gain} is outside 0.75 .. 1.25")
    return 128 + round((factor - 1.0) * _GAIN_STEPS)
