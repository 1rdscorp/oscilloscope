# SPDX-License-Identifier: GPL-3.0-or-later
"""Named set-ups, and the state that is restored at the next start.

A preset is a *patch*: a nested dictionary with the settings it changes, in the layout of
``to_dict(ScopeSettings())``.  Built-in presets first put the signal-related sections back to
their defaults, so that the result does not depend on what was set before, but they leave
alone what belongs to the user's bench: probe factor, transducer scale, zero correction,
names and colours of the channels, display and device settings.  Presets saved by the user
hold complete settings.

Two notations make patches independent of the probe:

* ``units_per_div`` in a channel section is the scale on the screen.  It is converted to the
  ``volts_per_div`` of the attached probe, rounded up to a step of the instrument;
* in ``math`` a dictionary ``{"0": {...}}`` changes single entries of the list.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import APP_NAME, __version__
from ..core.types import VOLTS_PER_DIV, ScopeSettings, to_dict
from .paths import FileError, config_dir, make_dir, preset_dir, read_error, safe_filename, write_text
from .session import dump_json, local_time, settings_from_json

log = logging.getLogger(__name__)

SUFFIX = ".s6preset"
_PRESET_FORMAT = "scopestudio-presets"
_STATE_FORMAT = "scopestudio-state"
#: Settings files are a few kilobytes; larger ones are something else.
_MAX_BYTES = 16 * 1024**2

#: Sections that a built-in preset resets before it is applied.
_RESET = (
    "ch1", "ch2", "timebase", "trigger", "acquisition", "spectrum", "analysis", "mask", "math",
    "measurements", "decoders",
)  # fmt: skip
#: Channel settings that describe the user's bench, not the signal.
_KEEP = ("probe", "unit", "unit_per_volt", "unit_offset", "user_offset_v", "deskew_s", "label", "color")


@dataclass(frozen=True)
class Preset:
    name: str
    patch: Mapping[str, Any] = field(repr=False)
    description: str = ""
    group: str = "User"
    builtin: bool = False
    path: Path | None = None  # file of a user preset

    def apply(self, settings: ScopeSettings) -> ScopeSettings:
        """A copy of ``settings`` with this preset applied."""
        data = to_dict(settings)
        if self.builtin:
            defaults = to_dict(ScopeSettings())
            for section in _RESET:
                old, data[section] = data[section], defaults[section]
                if section in ("ch1", "ch2"):
                    data[section].update({key: old[key] for key in _KEEP})
        patch = copy.deepcopy(dict(self.patch))
        for section in ("ch1", "ch2"):
            channel = patch.get(section)
            if isinstance(channel, dict) and "units_per_div" in channel:
                channel["volts_per_div"] = _volts_per_div(channel.pop("units_per_div"), data[section])
        return settings_from_json(_merge(data, patch))


def _volts_per_div(units_per_div: float, channel: Mapping[str, Any]) -> float:
    """Knob position that shows at least ``units_per_div`` with the present probe."""
    probe = _units_per_volt(channel)
    wanted = units_per_div / probe if probe > 0 else units_per_div
    return next((step for step in VOLTS_PER_DIV if step >= wanted * 0.999), VOLTS_PER_DIV[-1])


def _units_per_volt(channel: Mapping[str, Any]) -> float:
    """Channel units per volt at the BNC."""
    return abs(float(channel["probe"]) * float(channel["unit_per_volt"]))


def _merge(base: Any, patch: Any) -> Any:
    """``patch`` over ``base``: dictionaries entry by entry, everything else replaces."""
    if isinstance(patch, Mapping) and isinstance(base, dict):
        merged = dict(base)
        for key, value in patch.items():
            merged[key] = _merge(base[key], value) if key in base else copy.deepcopy(value)
        return merged
    if isinstance(patch, Mapping) and isinstance(base, list):
        items = list(base)
        for key, value in patch.items():
            if str(key).isdigit() and int(key) < len(items):
                items[int(key)] = _merge(items[int(key)], value)
        return items
    return copy.deepcopy(patch)


# --------------------------------------------------------------------------------------
# Built-in presets
# --------------------------------------------------------------------------------------


def _measure(*names: str) -> list[dict[str, Any]]:
    """``"freq CH1"`` or ``"delay_rr CH1 CH2"`` -> measurement requests."""
    requests = []
    for name in names:
        kind, source, *second = name.split()
        requests.append(
            {"kind": kind, "source": source, "source2": second[0] if second else "", "enabled": True}
        )
    return requests


def _logic(high: float, seconds_per_div: float, *measurements: str) -> dict[str, Any]:
    """Two logic signals above each other, triggered at the middle of the swing."""
    scale = {5.0: 2.0, 3.3: 1.0, 1.8: 0.5}[high]
    return {
        "ch1": {"units_per_div": scale, "position_div": 0.5},
        "ch2": {"units_per_div": scale, "position_div": -3.5},
        "timebase": {"seconds_per_div": seconds_per_div},
        "trigger": {"level": high / 2, "position": 0.2, "level_ch1": high / 2, "level_ch2": high / 2},
        "measurements": _measure(*measurements),
    }


def _bus(
    protocol: str,
    sources: dict[str, str],
    high: float,
    seconds_per_div: float,
    *,
    slope: str = "falling",
    source: str = "CH1",
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A serial bus with decoder; triggers in normal mode on the edge that starts a message."""
    patch = _logic(high, seconds_per_div)
    patch["trigger"].update(mode="normal", slope=slope, source=source, position=0.1)
    patch["ch2"]["enabled"] = "CH2" in sources.values()
    if not patch["ch2"]["enabled"]:
        patch["ch1"]["position_div"] = -1.0
    patch["decoders"] = [
        {
            "enabled": True,
            "protocol": protocol,
            "options": options or {},
            "sources": sources,
            "thresholds": {},
        }
    ]
    return patch


def _builtin(group: str, name: str, description: str, patch: dict[str, Any]) -> Preset:
    return Preset(name, patch, description, group, builtin=True)


BUILTIN: tuple[Preset, ...] = (
    _builtin(
        "General", "Default", "Factory settings of all functions, two channels at 1 V/div and 1 ms/div.", {}
    ),
    _builtin(
        "General",
        "Probe compensation",
        "Probe on the calibration output (2 V square wave, 1 kHz): turn the trimmer until the top is flat.",
        {
            "ch1": {"units_per_div": 0.5, "position_div": -2.0},
            "ch2": {"enabled": False},
            "timebase": {"seconds_per_div": 2e-4},
            "trigger": {"level": 1.0},
            "acquisition": {"mode": "average", "average_count": 16},
            "device": {"cal_frequency_hz": 1000.0},
            "measurements": _measure("freq CH1", "vtop CH1", "overshoot_pos CH1", "rise_time CH1"),
        },
    ),
    _builtin(
        "Analog",
        "Audio",
        "Line level audio on both channels with spectrum up to 20 kHz, level and distortion.",
        {
            "ch1": {"units_per_div": 0.5, "coupling": "AC", "position_div": 2.0},
            "ch2": {"units_per_div": 0.5, "coupling": "AC", "position_div": -2.0},
            "timebase": {"seconds_per_div": 1e-3},
            "trigger": {"level": 0.0, "coupling": "HF reject"},
            "acquisition": {"mode": "hires"},
            "spectrum": {
                "enabled": True, "sources": ["CH1"], "window": "blackman-harris", "units": "dBV",
                "start_hz": 20.0, "stop_hz": 20_000.0, "log_frequency": True,
            },
            "measurements": _measure("freq CH1", "vrms_ac CH1", "vrms_ac CH2", "thdn CH1", "phase_fft CH1 CH2"),
        },
    ),
    _builtin(
        "Analog",
        "Mains",
        "50/60 Hz mains, 230 V or 120 V. Only with an isolated differential probe set up in the channel menu:"
        " the ground of the scope is mains earth.",
        {
            "ch1": {"units_per_div": 100.0},
            "ch2": {"enabled": False},
            "timebase": {"seconds_per_div": 5e-3},
            "trigger": {"level": 0.0, "coupling": "HF reject"},
            "acquisition": {"mode": "hires"},
            "measurements": _measure("freq CH1", "cycle_rms CH1", "vpp CH1", "crest_factor CH1", "thd CH1"),
        },
    ),
    _builtin(
        "Analog",
        "Power supply ripple",
        "AC part of a supply rail at high gain, triggered on the ripple; use a short ground spring at the probe.",
        {
            "ch1": {
                "units_per_div": 0.02, "coupling": "AC", "filter": {"kind": "lowpass", "high_hz": 5e6},
            },
            "ch2": {"enabled": False},
            "timebase": {"seconds_per_div": 1e-5},
            "trigger": {"level": 0.0, "coupling": "AC", "hysteresis_div": 0.5},
            "acquisition": {"mode": "peak"},
            "measurements": _measure("vpp CH1", "vrms_ac CH1", "freq CH1"),
        },
    ),
    _builtin(
        "Analog",
        "Sensor, slow (roll)",
        "Slowly changing voltage without trigger, 10 s across the screen, reduced noise.",
        {
            "ch1": {"units_per_div": 1.0, "position_div": -2.0},
            "timebase": {"seconds_per_div": 1.0, "roll": "on"},
            "trigger": {"mode": "auto"},
            "acquisition": {"mode": "hires"},
            "measurements": _measure("vavg CH1", "vmin CH1", "vmax CH1", "vavg CH2"),
        },
    ),
    _builtin(
        "Analog",
        "Inrush, single shot",
        "Waits for one event on CH1 and stops, with 20 % of the record before it.",
        {
            "ch1": {"units_per_div": 1.0, "position_div": -2.0},
            "ch2": {"units_per_div": 1.0, "position_div": -3.0},
            "timebase": {"seconds_per_div": 1e-2},
            "trigger": {"mode": "single", "level": 0.5, "position": 0.2},
            "acquisition": {"mode": "peak"},
            "measurements": _measure("vmax CH1", "rise_time CH1", "vmax CH2"),
        },
    ),
    _builtin(
        "Digital",
        "Digital 5 V",
        "Two 5 V logic signals (TTL, CMOS), level 2.5 V.",
        _logic(5.0, 1e-5, "freq CH1", "duty_pos CH1", "width_pos CH1", "rise_time CH1", "delay_rr CH1 CH2"),
    ),
    _builtin(
        "Digital",
        "Digital 3.3 V",
        "Two 3.3 V logic signals, level 1.65 V.",
        _logic(3.3, 1e-5, "freq CH1", "duty_pos CH1", "width_pos CH1", "rise_time CH1", "delay_rr CH1 CH2"),
    ),
    _builtin(
        "Digital",
        "Digital 1.8 V",
        "Two 1.8 V logic signals, level 0.9 V.",
        _logic(1.8, 1e-5, "freq CH1", "duty_pos CH1", "width_pos CH1", "rise_time CH1", "delay_rr CH1 CH2"),
    ),
    _builtin(
        "Digital",
        "Clock jitter",
        "Period and cycle-to-cycle jitter of a clock on CH1 over the whole record.",
        {
            "ch1": {"units_per_div": 1.0, "position_div": -2.0},
            "ch2": {"enabled": False},
            "timebase": {"seconds_per_div": 1e-4},
            "trigger": {"level": 1.65},
            "analysis": {"gate": "record"},
            "measurements": _measure("freq CH1", "period_jitter CH1", "cycle_jitter CH1", "duty_pos CH1"),
        },
    ),
    _builtin(
        "Digital",
        "PWM and motor drive",
        "PWM on CH1 with frequency, duty cycle and mean value.",
        {
            **_logic(5.0, 5e-5, "freq CH1", "duty_pos CH1", "width_pos CH1", "vavg CH1"),
            "decoders": [{"enabled": True, "protocol": "pwm", "options": {}, "sources": {"data": "CH1"}}],
        },
    ),
    _builtin(
        "Serial bus",
        "UART",
        "Serial port at logic level: TX on CH1, RX on CH2, baud rate detected.",
        _bus("uart", {"tx": "CH1", "rx": "CH2"}, 3.3, 2e-4),
    ),
    _builtin(
        "Serial bus",
        "RS-232",
        "Serial port with inverted RS-232 levels; needs a x10 probe for more than 5 V.",
        {
            **_bus("uart", {"tx": "CH1"}, 3.3, 2e-4, slope="rising", options={"inverted": True}),
            "ch1": {"units_per_div": 5.0, "position_div": 0.0},
            "trigger": {"mode": "normal", "slope": "rising", "level": 1.5, "position": 0.1},
        },
    ),
    _builtin(
        "Serial bus",
        "I2C",
        "SCL on CH1 and SDA on CH2, up to 400 kbit/s; triggers when SDA falls.",
        _bus("i2c", {"scl": "CH1", "sda": "CH2"}, 3.3, 5e-5, source="CH2"),
    ),
    _builtin(
        "Serial bus",
        "SPI, clock and data",
        "Clock on CH1 and data on CH2, mode 0; words are separated by pauses of the clock.",
        _bus("spi", {"clk": "CH1", "mosi": "CH2"}, 3.3, 1e-5, slope="rising"),
    ),
    _builtin(
        "Serial bus",
        "CAN",
        "CAN_L or the TX pin of the transceiver on CH1, up to 500 kbit/s, bit rate detected.",
        {
            **_bus("can", {"can": "CH1"}, 5.0, 5e-5),
            "ch1": {"units_per_div": 1.0, "position_div": -2.0},
            "trigger": {"mode": "normal", "slope": "falling", "level": 2.0, "position": 0.1},
        },
    ),
    _builtin(
        "Serial bus",
        "LIN",
        "LIN bus of a 12 V system on CH1; needs a x10 probe.",
        {
            **_bus("lin", {"lin": "CH1"}, 5.0, 1e-3),
            "ch1": {"units_per_div": 5.0, "position_div": -2.0},
            "trigger": {"mode": "normal", "slope": "falling", "level": 6.0, "position": 0.1},
        },
    ),
    _builtin(
        "Serial bus",
        "1-Wire",
        "1-Wire bus at 5 V on CH1; triggers on the reset pulse.",
        {
            **_bus("onewire", {"dq": "CH1"}, 5.0, 5e-4),
            "trigger": {
                "type": "pulse", "mode": "normal", "slope": "falling", "level": 2.0, "condition": ">",
                "time_min": 4e-4, "position": 0.1,
            },
        },
    ),
    _builtin(
        "Serial bus",
        "Infrared remote (NEC)",
        "Demodulated output of an infrared receiver on CH1.",
        _bus("ir_nec", {"data": "CH1"}, 3.3, 1e-2),
    ),
    _builtin(
        "Serial bus",
        "WS2812 LEDs",
        "Data line of addressable LEDs on CH1.",
        _bus("ws2812", {"data": "CH1"}, 5.0, 1e-5, slope="rising"),
    ),
)  # fmt: skip


# --------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    """Raises FileError if the file cannot be read and ValueError if it holds no JSON."""
    try:
        if path.stat().st_size > _MAX_BYTES:
            raise ValueError("the file is too large")
        text = path.read_text(encoding="utf-8-sig")
    except OSError as error:
        raise read_error(path, error) from error
    try:
        return json.loads(text)
    except RecursionError as error:
        raise ValueError("nested too deeply") from error


def _parse_presets(data: Any) -> list[Preset]:
    """Presets from untrusted JSON; raises ValueError if it is something else."""
    if not isinstance(data, dict) or data.get("format") != _PRESET_FORMAT:
        raise ValueError("no preset file")
    entries = data.get("presets")
    presets = []
    for entry in entries if isinstance(entries, list) else []:
        if isinstance(entry, dict) and isinstance(entry.get("settings"), dict) and entry.get("name"):
            presets.append(
                Preset(str(entry["name"])[:100], entry["settings"], str(entry.get("description") or ""))
            )
    if not presets:
        raise ValueError("no presets")
    return presets


def _presets_text(presets: Sequence[Preset]) -> str:
    return dump_json(
        {
            "format": _PRESET_FORMAT,
            "version": 1,
            "app": f"{APP_NAME} {__version__}",
            "presets": [{"name": p.name, "description": p.description, "settings": p.patch} for p in presets],
        },
        indent=1,
    )


class PresetStore:
    """Built-in presets and those of the user, one file each in ``directory``.  Names ignore case."""

    def __init__(self, directory: str | os.PathLike[str] | None = None) -> None:
        self.directory = Path(directory) if directory is not None else preset_dir()

    def presets(self) -> list[Preset]:
        """Built-in presets first, then the user's in alphabetical order."""
        return [*BUILTIN, *self.user_presets()]

    def user_presets(self) -> list[Preset]:
        found = {}
        try:
            files = sorted(self.directory.glob(f"*{SUFFIX}"))
        except OSError as error:
            raise read_error(self.directory, error) from error
        for path in files:
            try:
                preset = _parse_presets(_read_json(path))[0]
            except (FileError, ValueError) as error:
                log.warning("preset %s was ignored: %s", path.name, error)
                continue
            found[preset.name.lower()] = Preset(preset.name, preset.patch, preset.description, path=path)
        return [found[key] for key in sorted(found)]

    def get(self, name: str) -> Preset:
        """Raises KeyError if there is no such preset."""
        for preset in self.presets():
            if preset.name.lower() == name.strip().lower():
                return preset
        raise KeyError(name)

    def save(
        self, name: str, settings: ScopeSettings, description: str = "", *, overwrite: bool = False
    ) -> Preset:
        """Store the complete ``settings`` under ``name``.  Raises FileError if the name is taken."""
        return self._add(Preset(name, to_dict(settings), description), overwrite)

    def _add(self, preset: Preset, overwrite: bool) -> Preset:
        name = " ".join(preset.name.split())[:100]
        if not name:
            raise FileError("A preset needs a name.")
        existing = next((p for p in self.presets() if p.name.lower() == name.lower()), None)
        if existing is not None and existing.builtin:
            raise FileError(f"{existing.name!r} is a built-in preset.", "Choose another name.")
        if existing is not None and not overwrite:
            raise FileError(
                f"There is already a preset {existing.name!r}.", "Overwrite it or choose another name."
            )
        path = existing.path if existing is not None else self._free_path(name)
        stored = Preset(name, preset.patch, preset.description, path=path)
        make_dir(self.directory)
        write_text(path, _presets_text([stored]))
        return stored

    def _free_path(self, name: str) -> Path:
        """Different names can give the same file name, e.g. ``a/b`` and ``a:b``."""
        stem, number = safe_filename(name, "preset"), 1
        path = self.directory / f"{stem}{SUFFIX}"
        while path.exists():
            number += 1
            path = self.directory / f"{stem} {number}{SUFFIX}"
        return path

    def delete(self, name: str) -> None:
        """Raises KeyError for an unknown and FileError for a built-in preset."""
        preset = self.get(name)
        if preset.path is None:
            raise FileError(f"{preset.name!r} is built in and cannot be deleted.")
        try:
            preset.path.unlink(missing_ok=True)
        except OSError as error:
            raise FileError(f"The preset cannot be deleted: {error.strerror}.") from error

    def rename(self, name: str, new_name: str) -> Preset:
        preset = self.get(name)
        if preset.path is None:
            raise FileError(f"{preset.name!r} is built in and cannot be renamed.")
        if new_name.strip().lower() == preset.name.lower():
            return self._add(Preset(new_name, preset.patch, preset.description), overwrite=True)
        renamed = self._add(Preset(new_name, preset.patch, preset.description), overwrite=False)
        self.delete(name)
        return renamed

    def export_file(self, path: str | os.PathLike[str], names: Sequence[str] | None = None) -> Path:
        """Write presets to one file for another computer: ``names``, or all of the user's."""
        chosen = self.user_presets() if names is None else [self.get(name) for name in names]
        if not chosen:
            raise FileError("There are no presets to export.")
        path = Path(path)
        path = path if path.suffix else path.with_suffix(SUFFIX)
        # A built-in patch relies on the reset of the other sections, so its result is stored.
        full = [
            Preset(p.name, to_dict(p.apply(ScopeSettings())), p.description) if p.builtin else p
            for p in chosen
        ]
        write_text(path, _presets_text(full))
        return path

    def import_file(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> list[Preset]:
        """Add the presets of a file.  A name that is taken gets a number unless ``overwrite``."""
        path = Path(path)
        try:
            incoming = _parse_presets(_read_json(path))
        except ValueError as error:
            raise FileError(f"{path.name} is not a preset file of {APP_NAME}.") from error
        added = []
        for preset in incoming:
            taken = {p.name.lower(): p for p in self.presets()}
            name, number = preset.name, 1
            while name.lower() in taken and not (overwrite and not taken[name.lower()].builtin):
                number += 1
                name = f"{preset.name} {number}"
            added.append(self._add(Preset(name, preset.patch, preset.description), overwrite))
        return added


# --------------------------------------------------------------------------------------
# State of the last session
# --------------------------------------------------------------------------------------


@dataclass
class SavedState:
    settings: ScopeSettings = field(default_factory=ScopeSettings)
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. window layout, last folders
    saved: float = 0.0  # Unix time, 0 = nothing was restored
    source: str = "default"  # file | backup | default


class StateStore:
    """Keeps the last state in ``state.json`` and the one before in ``state.bak.json``.

    :meth:`load` never raises: a damaged file is set aside as ``state.damaged.json`` and the
    backup, or finally the defaults, are used.
    """

    def __init__(self, directory: str | os.PathLike[str] | None = None) -> None:
        self.directory = Path(directory) if directory is not None else config_dir()
        self.path = self.directory / "state.json"
        self.backup = self.directory / "state.bak.json"
        self.damaged = self.directory / "state.damaged.json"

    def save(self, settings: ScopeSettings, extra: Mapping[str, Any] | None = None) -> None:
        """Raises FileError if the file cannot be written; the old one is then still there."""
        now = time.time()
        text = dump_json(
            {
                "format": _STATE_FORMAT,
                "version": 1,
                "app_version": __version__,
                "saved": local_time(now),
                "saved_unix": now,
                "settings": to_dict(settings),
                "extra": extra or {},
            },
            indent=1,
        )
        make_dir(self.directory)
        try:
            _, previous = self._read(self.path)
        except (FileError, ValueError):
            previous = ""  # there is none, or none worth keeping
        if previous:
            write_text(self.backup, previous)
        write_text(self.path, text)

    def load(self) -> SavedState:
        for path, source in ((self.path, "file"), (self.backup, "backup")):
            try:
                data, _ = self._read_patiently(path)
            except (
                FileError
            ) as error:  # it is missing or cannot be read, which says nothing about its content
                log.debug("no saved state: %s", error)
                continue
            except ValueError:
                if source == "file":
                    log.warning("%s is damaged; the backup is used", path)
                    try:
                        os.replace(path, self.damaged)
                    except OSError as error:
                        log.warning("the damaged state cannot be set aside: %s", error)
                continue
            extra, saved = data.get("extra"), data.get("saved_unix")
            return SavedState(
                settings_from_json(data.get("settings")),
                extra if isinstance(extra, dict) else {},
                float(saved) if isinstance(saved, (int, float)) else 0.0,
                source,
            )
        return SavedState()

    def _read_patiently(self, path: Path) -> tuple[dict[str, Any], str]:
        """Like :meth:`_read`, but a virus scanner may hold the file for a moment."""
        for _ in range(4):
            try:
                return self._read(path)
            except FileError:
                if not path.exists():
                    raise
                time.sleep(0.05)
        return self._read(path)

    @staticmethod
    def _read(path: Path) -> tuple[dict[str, Any], str]:
        """Content of a state file as (JSON, text).

        Raises FileError if it is missing or cannot be read, and ValueError if it is damaged.
        """
        data = _read_json(path)
        if not isinstance(data, dict) or data.get("format") != _STATE_FORMAT:
            raise ValueError("no state file")
        return data, dump_json(data, indent=1)
