# SPDX-License-Identifier: GPL-3.0-or-later
"""Abstract oscilloscope device and calibration model."""

from __future__ import annotations

import abc
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from scopestudio.core.types import DeviceSettings

#: Gain codes understood by the front end -> nominal full scale (+-V at the BNC).
RANGES: dict[int, float] = {1: 5.0, 2: 2.5, 5: 1.0, 10: 0.5}

#: ADC counts per volt at the BNC, from the front-end resistor values.
COUNTS_PER_VOLT: dict[int, float] = {1: 24.75, 2: 49.5, 5: 126.25, 10: 250.0}


class DeviceError(Exception):
    """A device problem with a message that can be shown to the user as it is."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.hint = hint


class DeviceNotFound(DeviceError):
    pass


class DeviceDriverMissing(DeviceError):
    """The device is plugged in but Windows has no WinUSB driver bound to it."""


class DeviceDisconnected(DeviceError):
    pass


@dataclass
class Calibration:
    """Zero offset (ADC counts) and gain correction per channel and gain code.

    ``volts = (raw - 128 - offset) * gain / COUNTS_PER_VOLT[gain_code]``
    """

    offset: dict[str, dict[int, float]] = field(
        default_factory=lambda: {ch: {g: 0.0 for g in RANGES} for ch in ("CH1", "CH2")}
    )
    #: Offsets that apply at sample rates of 30 MS/s and above; empty = same as ``offset``.
    offset_hs: dict[str, dict[int, float]] = field(default_factory=dict)
    gain: dict[str, dict[int, float]] = field(
        default_factory=lambda: {ch: {g: 1.0 for g in RANGES} for ch in ("CH1", "CH2")}
    )
    source: str = "default"  # default | eeprom | file | user

    def volts_per_count(self, channel: str, gain_code: int) -> float:
        return self.gain[channel][gain_code] / COUNTS_PER_VOLT[gain_code]

    def zero(self, channel: str, gain_code: int, sample_rate: float) -> float:
        table = self.offset_hs if sample_rate >= 30e6 and self.offset_hs.get(channel) else self.offset
        return 128.0 + table[channel].get(gain_code, 0.0)


@dataclass(frozen=True)
class Capabilities:
    sample_rates_1ch: tuple[float, ...]  # ascending; rates that stream without gaps
    sample_rates_2ch: tuple[float, ...]
    burst_rates_1ch: tuple[float, ...] = ()  # only gapless in blocks, see DeviceConfig.block
    burst_rates_2ch: tuple[float, ...] = ()
    experimental_rates_1ch: tuple[float, ...] = ()  # 48 MS/s: ~2k contiguous samples at best
    ac_coupling: bool = False
    cal_output: bool = True
    eeprom: bool = True

    def rates(self, n_channels: int, burst: bool = True) -> tuple[float, ...]:
        if n_channels <= 1:
            return tuple(sorted(self.sample_rates_1ch + (self.burst_rates_1ch if burst else ())))
        return tuple(sorted(self.sample_rates_2ch + (self.burst_rates_2ch if burst else ())))


@dataclass(frozen=True)
class DeviceInfo:
    model: str
    serial: str = ""
    firmware: str = ""
    location: str = ""  # bus/port path, unique among attached devices
    is_demo: bool = False


@dataclass
class DeviceConfig:
    """What the front end is asked to do.  Changing anything restarts the stream."""

    sample_rate: float = 1e6
    channels: tuple[str, ...] = ("CH1", "CH2")  # ("CH1",) or ("CH1", "CH2")
    range_ch1: int = 1
    range_ch2: int = 1
    ac_ch1: bool = False
    ac_ch2: bool = False
    #: 0 = continuous streaming.  n > 0 = burst mode: the device is re-armed after every
    #: n samples per channel, which is the only reliable way to use the burst rates.
    block: int = 0

    def range_of(self, channel: str) -> int:
        return self.range_ch1 if channel == "CH1" else self.range_ch2


#: ``on_data(samples, discontinuity)``.  ``samples`` is a uint8 array of shape
#: (n_samples, n_channels), columns in the order of ``DeviceConfig.channels``; it is only
#: valid during the call.  ``discontinuity`` is True if the first sample does not follow
#: the previous call's last sample in time: at stream start, at each new burst block and
#: after a detected loss.  Called on the device's reader thread.
StreamCallback = Callable[[np.ndarray, bool], None]


class ScopeDevice(abc.ABC):
    """A streaming 8-bit front end.  All methods are called from one thread at a time.

    The 6022BE has no hardware trigger: it streams samples, everything else is software.
    The hardware can only sample CH1 alone or CH1 + CH2 together.
    """

    info: DeviceInfo
    capabilities: Capabilities  # this and the calibration are valid after open()
    calibration: Calibration

    @abc.abstractmethod
    def open(self) -> None:
        """Claim the device (uploading firmware if needed) and read its calibration."""

    @abc.abstractmethod
    def close(self) -> None:
        """Stop streaming and release everything.  Safe to call twice."""

    def apply_settings(self, settings: DeviceSettings) -> None:  # noqa: B027 - optional hook
        """Take over driver options (AC modification, transfer sizes).  Call before ``configure``."""

    @abc.abstractmethod
    def configure(self, config: DeviceConfig) -> DeviceConfig:
        """Apply ``config`` (stopping a running stream) and return what was applied."""

    @abc.abstractmethod
    def start(self, on_data: StreamCallback, on_error: Callable[[DeviceError], None]) -> None:
        """Start sampling as configured.  Start-up transient samples are already removed."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Stop streaming.  No callback runs after this returns."""

    @property
    def connected(self) -> bool:
        """Whether the opened device is still there.  Must not disturb a stream."""
        return True

    @property
    @abc.abstractmethod
    def streaming(self) -> bool: ...

    @property
    def throughput(self) -> float:
        """Received / nominal sample rate over the last seconds (1.0 = nothing lost), 0 = unknown.

        The hardware does not report FIFO overflow, so this ratio is the only loss indicator.
        It stays unknown for short blocks in burst mode.
        """
        return 0.0

    def set_cal_frequency(self, hz: float) -> float:
        """Set the probe compensation output; returns the frequency really produced."""
        raise DeviceError("This device has no adjustable calibration output.")

    def read_eeprom(self, offset: int, length: int) -> bytes:
        raise DeviceError("This device has no EEPROM.")

    def write_eeprom(self, offset: int, data: bytes) -> None:
        raise DeviceError("This device has no EEPROM.")
