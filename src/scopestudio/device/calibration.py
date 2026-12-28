# SPDX-License-Identifier: GPL-3.0-or-later
"""Offset and gain calibration: measuring it, keeping it in files and in the EEPROM.

The measuring procedure follows ``calibrate_6022.py`` of the Hantek6022API project
(https://github.com/Ho-Ro/Hantek6022API, GPL-3.0): averages over 100 ms at 100 kS/s cancel
50 Hz and 60 Hz hum.  Added are checks for noise and overload, a second measurement that
proves the result, and separate offsets for 30 MS/s.

A calibrator uses the device alone: stop the acquisition first, and configure the device
again afterwards.  Nothing is applied automatically; the reports only build a new
:class:`~scopestudio.device.base.Calibration`.
"""

from __future__ import annotations

import configparser
import copy
import json
import logging
import math
import os
import re
import shutil
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import protocol
from .base import COUNTS_PER_VOLT, RANGES, Calibration, DeviceConfig, DeviceError, ScopeDevice

_log = logging.getLogger(__name__)

CHANNELS = ("CH1", "CH2")
#: Offsets beyond this many counts are not a zero error but a voltage at the input.
MAX_OFFSET = 25.0
#: Accepted gain corrections; the EEPROM cannot store others.
GAIN_LIMITS = (0.75, 1.25)
#: Reference voltages in volts at the BNC that use about 80 % of each range.
REFERENCE_VOLTS: dict[int, float] = {10: 0.4, 5: 0.8, 2: 2.0, 1: 4.0}

_LOW_SPEED = 100e3
_HIGH_SPEED = 30e6
_WINDOW_SECONDS = 0.1  # five periods of 50 Hz, six of 60 Hz
_SETTLE_SECONDS = 0.1  # after a change of the range
_HIGH_SPEED_BLOCK = 16384
_MAX_SPREAD = 10.0  # counts, for 99.8 % of the samples
_MAX_DRIFT = 1.0  # counts between the 100 ms averages, and between the two measurements
_MIN_REFERENCE_COUNTS = 40.0
_NO_DATA_SECONDS = 3.0

Progress = Callable[[float, str], None]


class CalibrationCancelled(Exception):
    """The user stopped a running calibration."""


# --------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------

_FORMAT = "scopestudio-calibration"


def _table_to_json(table: dict[str, dict[int, float]]) -> dict[str, dict[str, float]]:
    return {channel: {str(g): float(v) for g, v in row.items()} for channel, row in table.items()}


def _table_from_json(data: Any, low: float, high: float) -> dict[str, dict[int, float]]:
    """Checked copy of an offset or gain table; raises ValueError if anything is wrong."""
    if not isinstance(data, dict):
        raise ValueError("table expected")
    table: dict[str, dict[int, float]] = {}
    for channel in CHANNELS:
        if channel not in data:
            continue
        row = {gain: float(data[channel][str(gain)]) for gain in RANGES}
        if not all(low <= v <= high for v in row.values()):
            raise ValueError(f"{channel}: value out of range")
        table[channel] = row
    return table


def calibration_to_json(calibration: Calibration, serial: str = "") -> dict[str, Any]:
    return {
        "format": _FORMAT,
        "version": 1,
        "serial": serial,
        "saved": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": calibration.source,
        "offset": _table_to_json(calibration.offset),
        "offset_hs": _table_to_json(calibration.offset_hs),
        "gain": _table_to_json(calibration.gain),
    }


def calibration_from_json(data: Any) -> Calibration:
    """Inverse of :func:`calibration_to_json`.  Raises ValueError for damaged or foreign data."""
    if not isinstance(data, dict) or data.get("format") != _FORMAT:
        raise ValueError("not a Scope Studio calibration file")
    try:
        offset = _table_from_json(data["offset"], -128.0, 128.0)
        offset_hs = _table_from_json(data.get("offset_hs", {}), -128.0, 128.0)
        gain = _table_from_json(data["gain"], *GAIN_LIMITS)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"damaged calibration file ({exc})") from exc
    if set(offset) != set(CHANNELS) or set(gain) != set(CHANNELS):
        raise ValueError("damaged calibration file (a channel is missing)")
    return Calibration(offset, offset_hs, gain, str(data.get("source", "file")))


class CalibrationStore:
    """One JSON file per scope, named after its serial number, in ``directory``."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.directory = Path(directory)

    def path(self, serial: str) -> Path:
        return self.directory / f"{_file_stem(serial)}.json"

    def load(self, serial: str) -> Calibration | None:
        """The stored calibration, or None if there is none or it cannot be used."""
        path = self.path(serial)
        try:
            calibration = calibration_from_json(json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            _log.warning("calibration %s is ignored: %s", path, exc)
            return None
        calibration.source = "file"
        return calibration

    def save(self, serial: str, calibration: Calibration) -> Path:
        """Store ``calibration``; the previous file is kept as ``*.bak`` for :meth:`undo`."""
        path = self.path(serial)
        text = json.dumps(calibration_to_json(calibration, serial), indent=2)
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        if path.exists():
            shutil.copyfile(path, path.with_suffix(".bak"))
        os.replace(temporary, path)
        return path

    def undo(self, serial: str) -> Calibration | None:
        """Swap the stored calibration with the one before it and return what is stored now."""
        path = self.path(serial)
        backup = path.with_suffix(".bak")
        if backup.exists():
            spare = path.with_suffix(".tmp")
            if path.exists():
                os.replace(path, spare)
            os.replace(backup, path)
            if spare.exists():
                os.replace(spare, backup)
        return self.load(serial)

    def delete(self, serial: str) -> None:
        """Forget the scope, so that its EEPROM values are used again.  EEPROM backups stay."""
        path = self.path(serial)
        path.unlink(missing_ok=True)
        path.with_suffix(".bak").unlink(missing_ok=True)

    def serials(self) -> list[str]:
        """File name stems of all scopes with a stored calibration."""
        return sorted(p.stem for p in self.directory.glob("*.json"))

    def backup_eeprom(self, serial: str, image: bytes) -> Path:
        """Save an EEPROM image.  Never overwrites an older backup."""
        self.directory.mkdir(parents=True, exist_ok=True)
        stem = f"{_file_stem(serial)}_eeprom_{datetime.now():%Y%m%d-%H%M%S}"
        for number in range(1000):
            path = self.directory / f"{stem}{f'-{number}' if number else ''}.bin"
            try:
                with path.open("xb") as file:
                    file.write(image)
            except FileExistsError:
                continue
            return path
        raise OSError(f"cannot find a free file name for {stem}")

    def eeprom_backups(self, serial: str) -> list[Path]:
        """All EEPROM backups of a scope, oldest first."""
        return sorted(
            self.directory.glob(f"{_file_stem(serial)}_eeprom_*.bin"),
            key=lambda p: (p.stat().st_mtime, p.name),
        )


def _file_stem(serial: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]", "_", serial).strip(".") or "unknown"


# --------------------------------------------------------------------------------------
# OpenHantek6022 files
# --------------------------------------------------------------------------------------

#: V/div entries (in millivolts) of the OpenHantek file and the gain code behind each.
_INI_RANGES = {20: 10, 50: 10, 100: 10, 200: 5, 500: 2, 1000: 1, 2000: 1, 5000: 1}


def openhantek_file_name(serial: str, model: str = "DSO-6022BE") -> str:
    """Name under which OpenHantek looks in %APPDATA%\\OpenHantek or ~/.config/OpenHantek."""
    return f"{model}_{serial}_calibration.ini"


def to_openhantek_ini(calibration: Calibration) -> str:
    """Text of an OpenHantek6022 calibration file.

    The format has no separate offsets for 30 MS/s; they are left out.
    """
    lines = ["; OpenHantek6022 calibration, written by Scope Studio 6022"]
    for section, table in (("offset", calibration.offset), ("gain", calibration.gain)):
        lines += ["", f"[{section}]"]
        for index, channel in enumerate(CHANNELS):
            for millivolts, gain in _INI_RANGES.items():
                lines.append(f"ch{index}\\{millivolts}mV={table[channel][gain]:.4f}")
    lines += ["", "[eeprom]", "replace_eeprom=true", ""]
    return "\n".join(lines)


def from_openhantek_ini(text: str, eeprom: Calibration | None = None) -> Calibration:
    """Read an OpenHantek6022 calibration file.

    Files with ``replace_eeprom=false`` contain only a correction to the values in the
    EEPROM, so ``eeprom`` must be the calibration that was decoded from it; without it the
    correction is applied to the neutral calibration.  Entries of several V/div settings
    with the same hardware gain are averaged.  Raises ValueError with a readable message.
    """
    parser = configparser.ConfigParser(
        delimiters=("=",),
        comment_prefixes=(";", "#"),
        inline_comment_prefixes=(";",),
        interpolation=None,
        strict=False,
    )
    parser.optionxform = str  # type: ignore[assignment,method-assign]
    try:
        parser.read_string(text.lstrip("\ufeff"))
    except configparser.Error as exc:
        raise ValueError("This is not an OpenHantek calibration file.") from exc
    if not (parser.has_section("offset") or parser.has_section("gain")):
        raise ValueError("This is not an OpenHantek calibration file: it has no [offset] and no [gain] part.")

    replace_eeprom = parser.get("eeprom", "replace_eeprom", fallback="false").strip().lower() in ("true", "1")
    base = Calibration() if replace_eeprom or eeprom is None else copy.deepcopy(eeprom)
    for index, channel in enumerate(CHANNELS):
        for gain in RANGES:
            offset = _ini_mean(parser, "offset", index, gain, 0.0)
            factor = _ini_mean(parser, "gain", index, gain, 1.0) * base.gain[channel][gain]
            if not GAIN_LIMITS[0] <= factor <= GAIN_LIMITS[1]:
                raise ValueError(f"{channel}: the gain factor {factor:g} is not plausible.")
            base.offset[channel][gain] += offset
            if not abs(base.offset[channel][gain]) < 128:
                raise ValueError(f"{channel}: the offset {base.offset[channel][gain]:g} is not plausible.")
            base.gain[channel][gain] = factor
            if gain in base.offset_hs.get(channel, {}):
                base.offset_hs[channel][gain] += offset
    base.source = "file"
    return base


def _ini_mean(
    parser: configparser.ConfigParser, section: str, index: int, gain: int, default: float
) -> float:
    values = []
    for millivolts, code in _INI_RANGES.items():
        name = f"ch{index}\\{millivolts}mV"
        text = parser.get(section, name, fallback=None) if code == gain else None
        if text is not None:
            try:
                value = float(text.strip().strip('"').replace(",", "."))
            except ValueError:
                value = math.nan
            if not math.isfinite(value):
                raise ValueError(f"[{section}] {name}: {text!r} is not a number.")
            values.append(value)
    return sum(values) / len(values) if values else default


# --------------------------------------------------------------------------------------
# Measuring
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Reading:
    """One channel with a constant input; everything in ADC counts."""

    mean: float
    noise: float  # RMS
    spread: float  # width that contains 99.8 % of the samples
    drift: float  # between the averages of the single windows
    clipped: bool

    @classmethod
    def from_histograms(cls, windows: np.ndarray) -> _Reading:
        """``windows`` has one 256-bin histogram per row."""
        code = np.arange(256)
        means = windows @ code / windows.sum(axis=1)
        total = windows.sum(axis=0)
        count = int(total.sum())
        mean = float(total @ code) / count
        cumulated = np.cumsum(total)
        low = int(np.searchsorted(cumulated, 0.001 * count))
        high = int(np.searchsorted(cumulated, 0.999 * count))
        return cls(
            mean=mean,
            noise=math.sqrt(float(total @ (code - mean) ** 2) / count),
            spread=float(high - low),
            drift=float(means.max() - means.min()),
            clipped=bool(total[0] + total[255] > 1e-4 * count),
        )


class _Collector:
    """Stream callback that sorts gapless windows of samples into histograms."""

    def __init__(self, channels: int, window: int, count: int, skip: int) -> None:
        self.histograms = np.zeros((channels, count, 256), dtype=np.int64)
        self.done = threading.Event()
        self.error: DeviceError | None = None
        self.last_data = time.monotonic()
        self._window, self._count, self._skip = window, count, skip
        self._index = self._filled = 0

    def on_data(self, samples: np.ndarray, discontinuity: bool) -> None:
        self.last_data = time.monotonic()
        if self.done.is_set():
            return
        if discontinuity and self._filled:
            self.histograms[:, self._index] = 0
            self._filled = 0
        if self._skip:
            n = min(self._skip, len(samples))
            self._skip -= n
            samples = samples[n:]
        while len(samples) and self._index < self._count:
            part = samples[: self._window - self._filled]
            samples = samples[len(part) :]
            for channel, histogram in enumerate(self.histograms):
                histogram[self._index] += np.bincount(part[:, channel], minlength=256)
            self._filled += len(part)
            if self._filled == self._window:
                self._index += 1
                self._filled = 0
        if self._index == self._count:
            self.done.set()

    def on_error(self, error: DeviceError) -> None:
        self.error = error
        self.done.set()


class _Calibrator:
    """Shared measuring code of the two calibrators."""

    def __init__(self, device: ScopeDevice, progress: Progress | None) -> None:
        self._device = device
        self._progress = progress
        self._cancel = threading.Event()

    def cancel(self) -> None:
        """Stop the running measurement (from any thread); it raises CalibrationCancelled.

        A measurement that is about to start is stopped as well.
        """
        self._cancel.set()

    def _report(self, fraction: float, message: str) -> None:
        if self._progress is not None:
            self._progress(fraction, message)

    def _measure(self, config: DeviceConfig, windows: int, settle: float) -> dict[str, _Reading]:
        """Average ``windows`` windows of 100 ms, or of one block in block mode."""
        self._check_cancel()
        applied = self._device.configure(config)
        size = applied.block or max(1, round(_WINDOW_SECONDS * applied.sample_rate))
        collector = _Collector(len(applied.channels), size, windows, round(settle * applied.sample_rate))
        self._device.start(collector.on_data, collector.on_error)
        try:
            while not collector.done.wait(0.05):
                self._check_cancel()
                if time.monotonic() - collector.last_data > _NO_DATA_SECONDS:
                    raise DeviceError("The scope delivers no data.", "Unplug it, plug it in and try again.")
        finally:
            self._device.stop()
        if collector.error is not None:
            raise collector.error
        self._check_cancel()
        return {
            channel: _Reading.from_histograms(histogram)
            for channel, histogram in zip(applied.channels, collector.histograms, strict=True)
        }

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            self._cancel.clear()
            raise CalibrationCancelled


def _range_text(gain: int) -> str:
    return f"±{RANGES[gain]:g} V range"


@dataclass(frozen=True)
class OffsetResult:
    """Zero error of one channel in one range.  Offsets, noise and spread in ADC counts."""

    channel: str
    gain_code: int
    high_speed: bool  # valid for 30 MS/s and more
    previous: float  # offset that was in use before
    offset: float  # measured now
    noise: float  # RMS
    spread: float  # 99.8 % of the samples lie within this many counts
    residual: float = math.nan  # what the second measurement still found with the new offset
    problem: str = ""  # why the result must not be used

    @property
    def accepted(self) -> bool:
        return not self.problem

    @property
    def error_before(self) -> float:
        """Zero error in volts at the BNC with the old calibration."""
        return (self.offset - self.previous) / COUNTS_PER_VOLT[self.gain_code]

    @property
    def error_after(self) -> float:
        """Zero error in volts at the BNC with the new calibration, NaN if it was not checked."""
        return self.residual / COUNTS_PER_VOLT[self.gain_code]


@dataclass
class OffsetReport:
    results: list[OffsetResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """All ranges were measured and accepted."""
        return bool(self.results) and all(r.accepted for r in self.results)

    @property
    def problems(self) -> list[str]:
        return list(dict.fromkeys(r.problem for r in self.results if r.problem))

    def connected_voltage(self, channel: str) -> float:
        """Input voltage that explains the changes in all ranges, 0 if there is no such value.

        A forgotten signal shifts every range by the same voltage; a real zero error does
        not.  Anything but 0 is a reason to ask the user whether the input is shorted.
        """
        rows = [r for r in self.results if r.channel == channel and not r.high_speed]
        if len(rows) < 3:
            return 0.0
        scale = np.array([COUNTS_PER_VOLT[r.gain_code] for r in rows])
        shift = np.array([r.offset - r.previous for r in rows])
        volts = float(scale @ shift / (scale @ scale))
        unexplained = np.abs(shift - volts * scale)
        return volts if abs(volts) >= 0.005 and np.all(unexplained < 0.25 + 0.1 * np.abs(shift)) else 0.0

    def merged(self, base: Calibration) -> Calibration:
        """``base`` with all accepted offsets replaced."""
        result = copy.deepcopy(base)
        accepted = [r for r in self.results if r.accepted]
        for r in accepted:
            if not r.high_speed:
                result.offset[r.channel][r.gain_code] = r.offset
        for r in accepted:
            if r.high_speed:
                table = result.offset_hs.get(r.channel) or dict(result.offset[r.channel])
                table[r.gain_code] = r.offset
                result.offset_hs[r.channel] = table
        if accepted:
            result.source = "user"
        return result


class OffsetCalibrator(_Calibrator):
    """Measures the zero offsets of both channels while the inputs are connected to ground.

    :meth:`run` blocks for about eight seconds, so call it from a worker thread.
    ``progress(fraction, message)`` is called on that thread.  ``averages`` is the number of
    100 ms windows per range.
    """

    def __init__(
        self,
        device: ScopeDevice,
        *,
        averages: int = 10,
        high_speed: bool = True,
        verify: bool = True,
        progress: Progress | None = None,
    ) -> None:
        super().__init__(device, progress)
        self._averages = max(1, averages)
        self._verify = verify
        rates = device.capabilities.rates(1)
        self._high_speed = high_speed and _HIGH_SPEED in rates

    def run(self) -> OffsetReport:
        """Measure all ranges.  Ranges that fail a check are reported but not accepted.

        With ``verify`` (constructor) all ranges are measured once more at the end.  A channel
        whose input does not look the same then is not accepted at all.

        Raises DeviceError if the device fails and CalibrationCancelled after :meth:`cancel`.
        """
        calibration = copy.deepcopy(self._device.calibration)
        speeds = (False, True) if self._high_speed else (False,)
        steps = [(gain, fast) for gain in sorted(RANGES, reverse=True) for fast in speeds]
        total = len(steps) * (2 if self._verify else 1)
        results: list[OffsetResult] = []
        for i, (gain, fast) in enumerate(steps):
            self._report(i / total, f"Measuring the {_range_text(gain)}{_speed_text(fast)}")
            readings = self._read(gain, fast, self._averages)
            for channel, reading in readings.items():
                zero = calibration.zero(channel, gain, _HIGH_SPEED if fast else _LOW_SPEED) - 128.0
                results.append(
                    OffsetResult(
                        channel,
                        gain,
                        fast,
                        previous=zero,
                        offset=reading.mean - 128.0,
                        noise=reading.noise,
                        spread=reading.spread,
                        problem=_zero_problem(channel, gain, reading),
                    )
                )
        if self._verify:
            repeated: list[_Reading] = []  # in the order of ``results``
            for i, (gain, fast) in enumerate(steps, len(steps)):
                self._report(i / total, f"Checking the {_range_text(gain)}{_speed_text(fast)}")
                repeated += self._read(gain, fast, min(3, self._averages)).values()
            results = _verified(results, repeated)
        self._report(1.0, "Finished")
        return OffsetReport(sorted(results, key=lambda r: (r.channel, r.high_speed, r.gain_code)))

    def _read(self, gain: int, fast: bool, averages: int) -> dict[str, _Reading]:
        if not fast:
            config = DeviceConfig(_LOW_SPEED, CHANNELS, range_ch1=gain, range_ch2=gain)
            return self._measure(config, averages, _SETTLE_SECONDS)
        # Only CH1 reaches 30 MS/s.  Many short blocks spread over the hum period; the range
        # was already in use in the step before, so only the start of the clock has to settle.
        config = DeviceConfig(_HIGH_SPEED, ("CH1",), range_ch1=gain, range_ch2=gain, block=_HIGH_SPEED_BLOCK)
        return self._measure(config, 5 * averages, _HIGH_SPEED_BLOCK / _HIGH_SPEED)


def _speed_text(fast: bool) -> str:
    return " at 30 MS/s" if fast else ""


def _zero_problem(channel: str, gain: int, reading: _Reading) -> str:
    where = f"{channel}, {_range_text(gain)}"
    if reading.clipped:
        return f"{where}: the input is overloaded. Connect it to ground."
    if reading.spread > _MAX_SPREAD or reading.drift > _MAX_DRIFT:
        return (
            f"{where}: the input is not quiet ({reading.spread:.0f} counts peak-peak). Connect it to ground."
        )
    if abs(reading.mean - 128.0) > MAX_OFFSET:
        volts = (reading.mean - 128.0) / COUNTS_PER_VOLT[gain]
        return f"{where}: there is a voltage of about {volts:.3g} V at the input. Connect it to ground."
    return ""


def _verified(results: list[OffsetResult], repeated: list[_Reading]) -> list[OffsetResult]:
    """``results`` judged by a second reading of each of them.

    If a range that looked good does not give the same again, something was connected or
    disconnected meanwhile.  Nobody knows which of the two states was the grounded one, and other
    ranges may have been measured twice in the wrong one, so this spoils the whole channel.
    """
    results = [
        replace(r, residual=again.mean - 128.0 - r.offset) for r, again in zip(results, repeated, strict=True)
    ]
    changed = {
        r.channel
        for r, again in zip(results, repeated, strict=True)
        if r.accepted and (abs(r.residual) > _MAX_DRIFT or _zero_problem(r.channel, r.gain_code, again))
    }
    text = "{}: the input changed during the measurement. Connect it to ground and measure again."
    return [
        replace(r, problem=text.format(r.channel)) if r.accepted and r.channel in changed else r
        for r in results
    ]


@dataclass(frozen=True)
class GainResult:
    """Gain correction of one channel in one range."""

    channel: str
    gain_code: int
    reference: float  # volts at the BNC
    previous: float  # factor that was in use before
    gain: float  # factor that makes the reading right; NaN if it cannot be determined
    reading: float  # volts shown with the old factor
    noise: float  # RMS, ADC counts
    problem: str = ""

    @property
    def accepted(self) -> bool:
        return not self.problem


class GainCalibrator(_Calibrator):
    """Measures gain corrections with a known DC voltage, one range at a time.

    ``calibration`` supplies the offsets and should come from a fresh offset calibration;
    by default the device's own is used.  Call :meth:`measure` for each range after the user
    has applied the reference (see :data:`REFERENCE_VOLTS`), then :meth:`merged`.
    """

    def __init__(
        self,
        device: ScopeDevice,
        calibration: Calibration | None = None,
        *,
        averages: int = 10,
        progress: Progress | None = None,
    ) -> None:
        super().__init__(device, progress)
        self._averages = max(1, averages)
        self._base = copy.deepcopy(calibration if calibration is not None else device.calibration)
        self.results: dict[tuple[str, int], GainResult] = {}

    def measure(
        self, gain_code: int, reference_volts: float, channels: Iterable[str] = CHANNELS
    ) -> list[GainResult]:
        """Measure ``channels`` with ``reference_volts`` at their BNC.  Blocks for about a second.

        A new measurement of a range replaces the old one.  Raises ValueError for an
        impossible reference, DeviceError and CalibrationCancelled like the offset calibration.
        """
        if gain_code not in RANGES:
            raise ValueError(f"There is no range with gain {gain_code}.")
        if not math.isfinite(reference_volts) or reference_volts == 0:
            raise ValueError("The reference voltage must not be zero.")
        self._report(0.0, f"Measuring the {_range_text(gain_code)}")
        config = DeviceConfig(_LOW_SPEED, CHANNELS, range_ch1=gain_code, range_ch2=gain_code)
        readings = self._measure(config, self._averages, _SETTLE_SECONDS)
        results = [self._evaluate(ch, gain_code, reference_volts, readings[ch]) for ch in channels]
        for result in results:
            self.results[result.channel, gain_code] = result
        self._report(1.0, "Finished")
        return results

    def _evaluate(self, channel: str, gain: int, reference: float, reading: _Reading) -> GainResult:
        counts = reading.mean - self._base.zero(channel, gain, _LOW_SPEED)
        nominal = counts / COUNTS_PER_VOLT[gain]
        factor = reference / nominal if counts else math.nan
        where = f"{channel}, {_range_text(gain)}"
        problem = ""
        if reading.clipped:
            problem = f"{where}: the voltage is too high for this range."
        elif reading.spread > _MAX_SPREAD or reading.drift > _MAX_DRIFT:
            problem = f"{where}: the voltage is not stable ({reading.spread:.0f} counts peak-peak)."
        elif abs(reference) * COUNTS_PER_VOLT[gain] < _MIN_REFERENCE_COUNTS:
            problem = f"{where}: {reference:g} V is too small, use about {REFERENCE_VOLTS[gain]:g} V."
        elif not GAIN_LIMITS[0] <= factor <= GAIN_LIMITS[1]:
            problem = f"{where}: {nominal:.3g} V were measured instead of {reference:g} V. Is the reference connected?"
        previous = self._base.gain[channel][gain]
        return GainResult(
            channel, gain, reference, previous, factor, nominal * previous, reading.noise, problem
        )

    def merged(self, base: Calibration | None = None) -> Calibration:
        """``base`` (default: the calibration given to the constructor) with all accepted factors."""
        result = copy.deepcopy(base if base is not None else self._base)
        for (channel, gain), measured in self.results.items():
            if measured.accepted:
                result.gain[channel][gain] = measured.gain
                result.source = "user"
        return result


# --------------------------------------------------------------------------------------
# EEPROM
# --------------------------------------------------------------------------------------


def write_to_eeprom(device: ScopeDevice, calibration: Calibration, store: CalibrationStore) -> Path:
    """Store ``calibration`` in the scope and return the path of the backup made before.

    The backup holds all 256 bytes; :func:`restore_eeprom` writes it back.  The device must
    not be streaming.  Raises DeviceError if the content does not look like the EEPROM of a
    scope, if a value cannot be stored, or if the data read back differ.
    """
    image = _read_image(device)
    try:
        wanted = protocol.encode_calibration(calibration, image)
    except ValueError as exc:
        raise DeviceError(f"This calibration cannot be stored in the scope: {exc}.") from exc
    backup = store.backup_eeprom(device.info.serial, image)
    _write_image(device, wanted, f"The previous content is saved in {backup}.")
    return backup


def restore_eeprom(device: ScopeDevice, backup: str | os.PathLike[str]) -> Calibration:
    """Write the calibration area of a backup file to the scope and return what it contains."""
    image = Path(backup).read_bytes()
    if len(image) != protocol.EEPROM_SIZE or image[0] != 0xC0:
        raise DeviceError(f"{Path(backup).name} is not an EEPROM backup.")
    current = _read_image(device)
    first, last = protocol.EEPROM_PROTECTED, protocol.EEPROM_CAL_END
    _write_image(device, current[:first] + image[first:last] + current[last:], "Try again.")
    return protocol.decode_calibration(image)


def _read_image(device: ScopeDevice) -> bytes:
    image = device.read_eeprom(0, protocol.EEPROM_SIZE)
    if len(image) != protocol.EEPROM_SIZE or image[0] != 0xC0:
        raise DeviceError(
            "The memory of the scope could not be read correctly.",
            "Nothing was written. Unplug the scope, plug it in and try again.",
        )
    return image


def _write_image(device: ScopeDevice, wanted: bytes, hint: str) -> None:
    first, last = protocol.EEPROM_PROTECTED, protocol.EEPROM_CAL_END
    device.write_eeprom(first, wanted[first:last])
    if device.read_eeprom(0, protocol.EEPROM_SIZE) != wanted:
        raise DeviceError("The scope did not store the calibration correctly.", hint)
