# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared data model.

This module is the contract between every subsystem.  It has no dependency on Qt, USB
or SciPy, so that the whole signal path can be used and tested headless.

Conventions
-----------
* Times are seconds (float), frequencies hertz, voltages volts *at the probe tip*.
* ``t = 0`` is the trigger instant.  Sample ``i`` of a trace is at ``t0 + i * dt``.
* Channel keys are the strings ``"CH1"``, ``"CH2"``; derived traces use
  ``"MATH1".."MATH4"`` and ``"REF1".."REF4"``.
* Settings objects are plain dataclasses that round-trip through JSON with
  :func:`to_dict` / :func:`from_dict`.  Unknown keys are ignored and missing keys take
  their default, so old session files keep loading.  :data:`LIMITS` and :data:`CHOICES` say
  which values make sense; nothing else gets through :func:`from_dict`.
"""

from __future__ import annotations

import dataclasses
import enum
import math
import time
import types as _pytypes
import typing
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

CHANNELS = ("CH1", "CH2")
MATH_KEYS = ("MATH1", "MATH2", "MATH3", "MATH4")
REFERENCE_KEYS = ("REF1", "REF2", "REF3", "REF4")
#: Every trace name there is.
TRACES = (*CHANNELS, *MATH_KEYS, *REFERENCE_KEYS)
H_DIVS = 10
V_DIVS = 8

#: 1-2-5 volts/div steps at a x1 probe.  5 mV and 10 mV are software magnification.
VOLTS_PER_DIV = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)

#: 1-2-5 seconds/div steps, 5 ns .. 1000 s.
SECONDS_PER_DIV = tuple(
    float(f"{m}e{e}") for e in range(-9, 4) for m in (1, 2, 5) if 5e-9 <= float(f"{m}e{e}") <= 1000.0
)

PROBE_FACTORS = (0.1, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0)


class Coupling(enum.StrEnum):
    DC = "DC"
    AC = "AC"  # hardware AC if the unit has the relay/opto mod, else software DC removal
    GND = "GND"  # software: shows the zero line


class RunState(enum.StrEnum):
    DISCONNECTED = "disconnected"
    STOPPED = "stopped"
    ARMED = "armed"  # running, waiting for a trigger
    TRIGGERED = "triggered"  # running, frames are being delivered
    AUTO = "auto"  # running, no trigger found, free-running frames are delivered
    ROLL = "roll"  # running in roll mode
    ERROR = "error"


class TriggerMode(enum.StrEnum):
    AUTO = "auto"
    NORMAL = "normal"
    SINGLE = "single"
    FREE = "free"  # untriggered


class TriggerType(enum.StrEnum):
    EDGE = "edge"
    PULSE = "pulse"  # pulse width
    RUNT = "runt"
    WINDOW = "window"  # enter / leave a level window
    SLOPE = "slope"  # rise / fall time between two levels
    TIMEOUT = "timeout"  # no edge for longer than ``time_min``
    INTERVAL = "interval"  # time between two like edges
    NTH_EDGE = "nth_edge"  # Nth edge after an idle time
    PATTERN = "pattern"  # logic pattern over CH1/CH2
    SERIAL = "serial"  # protocol trigger, see TriggerSettings.serial
    VIDEO = "video"  # composite sync, line / field


class Slope(enum.StrEnum):
    RISING = "rising"
    FALLING = "falling"
    EITHER = "either"


class TriggerCoupling(enum.StrEnum):
    DC = "DC"
    AC = "AC"
    LF_REJECT = "LF reject"  # ~50 kHz high pass
    HF_REJECT = "HF reject"  # ~50 kHz low pass
    NOISE_REJECT = "Noise reject"  # doubled hysteresis


class TimeCondition(enum.StrEnum):
    LESS = "<"
    GREATER = ">"
    EQUAL = "="  # within +-5 %, never tighter than +-1 sample
    INSIDE = "in"  # time_min <= t <= time_max
    OUTSIDE = "out"


class AcqMode(enum.StrEnum):
    SAMPLE = "sample"
    PEAK = "peak"  # min/max per display bucket, from the full-rate stream
    HIRES = "hires"  # boxcar oversampling, gains 0.5 bit per octave
    AVERAGE = "average"  # over triggered frames
    ENVELOPE = "envelope"  # running min/max over triggered frames
    ETS = "ets"  # random equivalent-time sampling for repetitive signals


class Interpolation(enum.StrEnum):
    LINEAR = "linear"
    SINC = "sinc"
    STEP = "step"
    DOTS = "dots"


class FilterKind(enum.StrEnum):
    NONE = "none"
    LOWPASS = "lowpass"
    HIGHPASS = "highpass"
    BANDPASS = "bandpass"
    BANDSTOP = "bandstop"


@dataclass
class FilterSettings:
    kind: FilterKind = FilterKind.NONE
    low_hz: float = 1_000.0  # corner of the high pass / lower band edge
    high_hz: float = 1_000_000.0  # corner of the low pass / upper band edge
    order: int = 4
    design: str = "butterworth"  # butterworth | bessel | chebyshev1 | elliptic
    zero_phase: bool = True


@dataclass
class ChannelSettings:
    enabled: bool = True
    label: str = ""
    volts_per_div: float = 1.0  # at the probe tip divided by ``probe`` (i.e. the x1 knob value)
    position_div: float = 0.0  # vertical position of the zero line, +up, in divisions
    coupling: Coupling = Coupling.DC
    probe: float = 1.0  # attenuation factor, x10 probe -> 10.0
    unit: str = "V"  # "V", "A" or free text for transducers
    unit_per_volt: float = 1.0  # transducer scale, applied after the probe factor
    unit_offset: float = 0.0  # transducer offset in ``unit``
    invert: bool = False
    filter: FilterSettings = field(default_factory=FilterSettings)
    deskew_s: float = 0.0  # positive = draw later
    hw_range: int = 0  # 0 = automatic from volts_per_div, else gain code 1, 2, 5, 10
    color: str = ""  # "" = theme colour
    user_offset_v: float = 0.0  # added to the reading, volts at the BNC

    @property
    def scale(self) -> float:
        """Multiply volts at the BNC by this to get channel units."""
        s = self.probe * self.unit_per_volt
        return -s if self.invert else s

    @property
    def units_per_div(self) -> float:
        """What one vertical division means on screen, in channel units."""
        return self.volts_per_div * self.probe * abs(self.unit_per_volt)


@dataclass
class SerialTriggerSettings:
    """``protocol`` names a decoder id; ``options`` are that decoder's options.

    The trigger fires on the first annotation whose ``kind`` equals ``event`` and whose
    integer ``value`` equals ``value`` under ``mask`` (value < 0 means "any").
    """

    protocol: str = "uart"
    options: dict[str, Any] = field(default_factory=dict)
    event: str = "data"
    value: int = -1
    mask: int = 0xFFFFFFFF
    sources: dict[str, str] = field(default_factory=dict)  # decoder line -> channel; empty = automatic
    thresholds: dict[str, float] = field(default_factory=dict)  # channel -> logic level; absent = automatic


@dataclass
class TriggerSettings:
    type: TriggerType = TriggerType.EDGE
    mode: TriggerMode = TriggerMode.AUTO
    source: str = "CH1"
    slope: Slope = Slope.RISING  # edge slope; polarity for pulse/runt/timeout (RISING = positive pulse)
    level: float = 0.0  # channel units (upper level for two-level triggers)
    level2: float = -0.5  # lower level for runt / window / slope
    hysteresis_div: float = 0.3  # total hysteresis in vertical divisions
    coupling: TriggerCoupling = TriggerCoupling.DC
    position: float = 0.5  # trigger point on the record, 0 = left edge, 1 = right edge
    delay_s: float = 0.0  # additional delay between trigger event and t = 0
    holdoff_s: float = 0.0
    #: "<", ">" and "=" use ``time_min`` only.  "No condition" for runt and pattern exit is "> 0".
    #: A pattern entry ignores the condition.
    condition: TimeCondition = TimeCondition.GREATER
    time_min: float = 1e-6
    time_max: float = 1e-3
    window_enter: bool = True  # window trigger: fire on entering (True) or leaving (False)
    nth: int = 1
    pattern_ch1: str = "X"  # "H", "L", "X", "R", "F"
    pattern_ch2: str = "X"
    pattern_entry: bool = True  # fire when the pattern becomes true (False = becomes false)
    level_ch1: float = 0.0  # logic thresholds for pattern triggers
    level_ch2: float = 0.0
    video_standard: str = "PAL"  # PAL | NTSC
    video_line: int = 0  # 0 = any line, -1 = odd field, -2 = even field, n = line n
    serial: SerialTriggerSettings = field(default_factory=SerialTriggerSettings)
    auto_timeout_s: float = 0.1


@dataclass
class TimebaseSettings:
    seconds_per_div: float = 1e-3
    sample_rate: float = 0.0  # 0 = automatic
    record_length: int = 0  # samples per channel, 0 = automatic (fits the screen)
    roll: str = "auto"  # auto (roll at >= 200 ms/div) | on | off
    #: How far the screen has been moved along a stopped record, in seconds; 0 = around the trigger.
    #: The next acquisition sets it back.
    view_offset_s: float = 0.0
    zoom_enabled: bool = False
    zoom_center: float = 0.0  # seconds relative to trigger
    zoom_seconds_per_div: float = 1e-4


@dataclass
class AcquisitionSettings:
    mode: AcqMode = AcqMode.SAMPLE
    average_count: int = 16
    hires_bits: float = 0.0  # 0 = automatic from the oversampling available
    envelope_count: int = 0  # 0 = infinite
    segments: int = 1  # > 1: fill N segments, then stop (segmented memory)
    history_depth: int = 200  # number of past frames kept for the waveform history


@dataclass
class DisplaySettings:
    interpolation: Interpolation = Interpolation.SINC
    persistence: str = "off"  # off | phosphor | infinite
    persistence_seconds: float = 1.0
    intensity: float = 0.8
    line_width: float = 1.5
    dots: bool = False
    grid: str = "full"  # full | half | cross | none
    grid_intensity: float = 0.5
    theme: str = "dark"  # dark | light | contrast | print
    color_grade: str = "heat"  # palette of the infinite persistence map
    xy_mode: bool = False
    show_measurements: bool = True
    show_trigger_marker: bool = True
    antialias: bool = True


@dataclass
class CursorSettings:
    mode: str = "off"  # off | time | voltage | both | track
    source: str = "CH1"
    t1: float = -1e-3
    t2: float = 1e-3
    y1: float = -1.0  # source units
    y2: float = 1.0


@dataclass
class MathSettings:
    enabled: bool = False
    expression: str = "CH1 + CH2"  # see dsp.math_channels
    label: str = ""
    unit: str = ""  # "" = worked out from the expression
    units_per_div: float = 1.0
    position_div: float = 0.0
    color: str = ""


@dataclass
class MeasurementRequest:
    kind: str = "vpp"  # a key of dsp.measurements.REGISTRY
    source: str = "CH1"
    source2: str = ""  # second source of two-channel measurements
    enabled: bool = True


@dataclass
class DecoderSettings:
    enabled: bool = True
    protocol: str = "uart"  # a key of decoders.REGISTRY
    options: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)  # decoder line -> channel key
    thresholds: dict[str, float] = field(default_factory=dict)  # channel key -> logic level; absent = auto
    label: str = ""


@dataclass
class SpectrumSettings:
    enabled: bool = False
    sources: list[str] = field(default_factory=lambda: ["CH1"])
    window: str = "hann"
    remove_dc: bool = True
    units: str = "dBV"  # dBV | dBu | dBm | dBc | Vrms | Vpk | dBV/rtHz | V/rtHz
    average: str = "off"  # off | rms | peak_hold | exponential
    average_count: int = 8
    fft_size: int = 0  # 0 = whole record
    start_hz: float = 0.0
    stop_hz: float = 0.0  # 0 = Nyquist
    log_frequency: bool = False
    ref_level_db: float = 10.0
    db_per_div: float = 10.0
    dbm_ohms: float = 50.0
    peak_count: int = 5
    peak_threshold_db: float = -80.0


@dataclass
class DeviceSettings:
    cal_frequency_hz: float = 1000.0
    has_ac_mod: bool = False  # the AC/DC hardware modification is fitted
    stream_mode: str = "auto"  # auto | continuous | burst
    allow_experimental_rates: bool = False  # 48 MS/s
    transfer_size: int = 0  # bytes per USB transfer, 0 = automatic
    transfer_count: int = 0  # queued USB transfers, 0 = automatic


@dataclass
class AnalysisSettings:
    gate: str = "screen"  # measurements look at: screen | zoom | cursors | record
    threshold_low: float = 0.1  # fractions of (top - base) for rise time, width, period
    threshold_mid: float = 0.5
    threshold_high: float = 0.9
    statistics: bool = True


@dataclass
class MaskSettings:
    enabled: bool = False
    source: str = "CH1"
    x_div: float = 0.2  # tolerance of an automatic mask
    y_div: float = 0.4
    stop_on_fail: bool = False
    beep_on_fail: bool = False
    save_on_fail: bool = False


@dataclass
class XySettings:
    x: str = "CH1"
    y: str = "CH2"
    component_test: bool = False  # Y is the voltage across a series resistor: show a current
    series_ohm: float = 1000.0
    circuit: str = "low"  # where it sits: low (to ground) | high (to the source) | direct (Y is its drop)


@dataclass
class PowerSettings:
    voltage: str = "CH1"
    current: str = "CH2"
    frequency_hz: float = 0.0  # 0 = automatic; set it for PWM-driven loads
    iec_class: str = "A"
    rated_power_w: float = 0.0
    on_resistance_ohm: float = 0.0  # conduction loss of a switch from its R_DS(on)


@dataclass
class JitterSettings:
    source: str = "CH1"
    kind: str = "tie"  # period | cycle | half | tie | eye
    unit_interval_s: float = 0.0  # 0 = recovered from the edges
    loop_hz: float = 0.0  # the ideal clock follows slower changes than this; 0 = constant frequency
    eye_mask: bool = False  # count the samples inside a hexagon in the middle of the eye
    eye_mask_width: float = 0.5  # of the unit interval
    eye_mask_height: float = 0.5  # of the amplitude


@dataclass
class BodeSettings:
    reference: str = "CH1"
    output: str = "CH2"
    start_hz: float = 20.0
    stop_hz: float = 20_000.0
    points: int = 60
    logarithmic: bool = True
    amplitude: float = 0.5  # of the sound card's full scale
    sound_device: str = ""  # "" = system default
    external_source: bool = False  # the user's generator supplies the signal


@dataclass
class ReferenceSettings:
    visible: bool = True
    units_per_div: float = 0.0  # 0 = as recorded
    position_div: float = 0.0
    time_offset_s: float = 0.0
    label: str = ""


@dataclass
class ScopeSettings:
    """Complete instrument state; this is what presets and session files store."""

    ch1: ChannelSettings = field(default_factory=ChannelSettings)
    ch2: ChannelSettings = field(default_factory=ChannelSettings)
    timebase: TimebaseSettings = field(default_factory=TimebaseSettings)
    trigger: TriggerSettings = field(default_factory=TriggerSettings)
    acquisition: AcquisitionSettings = field(default_factory=AcquisitionSettings)
    display: DisplaySettings = field(default_factory=DisplaySettings)
    cursors: CursorSettings = field(default_factory=CursorSettings)
    spectrum: SpectrumSettings = field(default_factory=SpectrumSettings)
    device: DeviceSettings = field(default_factory=DeviceSettings)
    analysis: AnalysisSettings = field(default_factory=AnalysisSettings)
    mask: MaskSettings = field(default_factory=MaskSettings)
    xy: XySettings = field(default_factory=XySettings)
    power: PowerSettings = field(default_factory=PowerSettings)
    jitter: JitterSettings = field(default_factory=JitterSettings)
    bode: BodeSettings = field(default_factory=BodeSettings)
    math: list[MathSettings] = field(default_factory=lambda: [MathSettings() for _ in range(4)])
    references: list[ReferenceSettings] = field(
        default_factory=lambda: [ReferenceSettings() for _ in range(4)]
    )
    measurements: list[MeasurementRequest] = field(default_factory=list)
    decoders: list[DecoderSettings] = field(default_factory=list)

    def channel(self, key: str) -> ChannelSettings:
        if key == "CH1":
            return self.ch1
        if key == "CH2":
            return self.ch2
        raise KeyError(key)

    @property
    def enabled_channels(self) -> tuple[str, ...]:
        return tuple(k for k in CHANNELS if self.channel(k).enabled)

    def copy(self) -> ScopeSettings:
        return from_dict(ScopeSettings, to_dict(self))


# --------------------------------------------------------------------------------------
# What settings may be
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Limits:
    """Range of a numeric setting."""

    low: float
    high: float
    zero: bool = False  # 0 is allowed as well: it stands for "automatic" or "off"
    both_signs: bool = False  # the range is that of the magnitude

    def clamp(self, value: float) -> float:
        """The nearest allowed value, of the type of ``value``.  ``value`` must not be NaN."""
        if self.zero and (value == 0 or (value < 0 and not self.both_signs)):
            return type(value)(0)
        size = min(max(abs(value) if self.both_signs else value, self.low), self.high)
        return type(value)(-size if self.both_signs and value < 0 else size)


_LEVEL = Limits(-1e15, 1e15)  # in units of a trace
_SCALE = Limits(1e-15, 1e15)  # units per division
_SCREENS = Limits(-100.0, 100.0)  # divisions
_SHARE = Limits(0.0, 1.0)
_MOMENT = Limits(-1e6, 1e6)  # seconds relative to the trigger
_WAIT = Limits(0.0, 1000.0)
_FREQUENCY = Limits(1e-3, 50e6)
_DECIBEL = Limits(-300.0, 300.0)
_CODE = 2**64 - 1

#: Range of every numeric setting.  They are at least as wide as those of the controls and of SCPI and
#: keep out what no part of the program could work with: a time per division of 0, a count that does
#: not fit into a control, a level beyond the range of float32.
LIMITS: dict[type, dict[str, Limits]] = {
    FilterSettings: {"low_hz": _FREQUENCY, "high_hz": _FREQUENCY, "order": Limits(1, 12)},
    ChannelSettings: {
        "volts_per_div": Limits(1e-3, 50.0),
        "position_div": _SCREENS,
        "probe": Limits(1e-6, 1e6),
        "unit_per_volt": Limits(1e-9, 1e9, both_signs=True),
        "unit_offset": Limits(-1e9, 1e9),
        "deskew_s": Limits(-1.0, 1.0),
        "hw_range": Limits(0, 10),
        "user_offset_v": Limits(-100.0, 100.0),
    },
    SerialTriggerSettings: {"value": Limits(-1, _CODE), "mask": Limits(0, _CODE), "thresholds": _LEVEL},
    TriggerSettings: {
        "level": _LEVEL,
        "level2": _LEVEL,
        "level_ch1": _LEVEL,
        "level_ch2": _LEVEL,
        "hysteresis_div": Limits(0.0, 8.0),
        "position": _SHARE,
        "delay_s": Limits(-1e4, 1e4),
        "holdoff_s": _WAIT,
        "time_min": _WAIT,
        "time_max": _WAIT,
        "nth": Limits(1, 1_000_000),
        "video_line": Limits(-2, 625),
        "auto_timeout_s": Limits(1e-3, 1000.0),
    },
    TimebaseSettings: {
        "seconds_per_div": Limits(SECONDS_PER_DIV[0], SECONDS_PER_DIV[-1]),
        "sample_rate": Limits(1.0, 100e6, zero=True),
        "record_length": Limits(16, 16 * 1024 * 1024, zero=True),
        "view_offset_s": _MOMENT,
        "zoom_center": _MOMENT,
        "zoom_seconds_per_div": Limits(1e-12, 1000.0),
    },
    AcquisitionSettings: {
        "average_count": Limits(1, 65_536),
        "hires_bits": Limits(0.0, 12.0),
        "envelope_count": Limits(0, 65_536),
        "segments": Limits(1, 10_000),
        "history_depth": Limits(0, 100_000),
    },
    DisplaySettings: {
        "persistence_seconds": Limits(0.01, 3600.0),
        "intensity": _SHARE,
        "line_width": Limits(0.5, 10.0),
        "grid_intensity": _SHARE,
    },
    CursorSettings: {"t1": _MOMENT, "t2": _MOMENT, "y1": _LEVEL, "y2": _LEVEL},
    MathSettings: {"units_per_div": _SCALE, "position_div": _SCREENS},
    DecoderSettings: {"thresholds": _LEVEL},
    SpectrumSettings: {
        "average_count": Limits(1, 10_000),
        "fft_size": Limits(16, 16 * 1024 * 1024, zero=True),
        "start_hz": Limits(0.0, 50e6),
        "stop_hz": Limits(0.0, 50e6),
        "ref_level_db": _DECIBEL,
        "db_per_div": Limits(0.1, 100.0),
        "dbm_ohms": Limits(1e-3, 1e9),
        "peak_count": Limits(0, 100),
        "peak_threshold_db": _DECIBEL,
    },
    DeviceSettings: {
        "cal_frequency_hz": Limits(32.0, 100e3),
        "transfer_size": Limits(512, 16 * 1024 * 1024, zero=True),
        "transfer_count": Limits(1, 256, zero=True),
    },
    AnalysisSettings: {"threshold_low": _SHARE, "threshold_mid": _SHARE, "threshold_high": _SHARE},
    MaskSettings: {"x_div": Limits(0.0, 100.0), "y_div": Limits(0.0, 100.0)},
    XySettings: {"series_ohm": Limits(1e-3, 1e9)},
    PowerSettings: {
        "frequency_hz": Limits(0.01, 1e6, zero=True),
        "rated_power_w": Limits(0.0, 1e6),
        "on_resistance_ohm": Limits(0.0, 1e6),
    },
    JitterSettings: {
        "unit_interval_s": Limits(1e-9, 1000.0, zero=True),
        "loop_hz": Limits(1e-3, 1e6, zero=True),
        "eye_mask_width": Limits(0.05, 1.0),
        "eye_mask_height": Limits(0.05, 1.0),
    },
    BodeSettings: {
        "start_hz": _FREQUENCY,
        "stop_hz": _FREQUENCY,
        "points": Limits(2, 2000),
        "amplitude": _SHARE,
    },
    ReferenceSettings: {
        "units_per_div": Limits(1e-15, 1e15, zero=True),
        "position_div": _SCREENS,
        "time_offset_s": _MOMENT,
    },
}

_PATTERN = ("X", "H", "L", "R", "F")
#: The words that are allowed where a setting is not an enum but has only certain values.  Names of
#: decoders, measurements, windows, palettes and themes are left to the parts that know them.
CHOICES: dict[type, dict[str, tuple[Any, ...]]] = {
    FilterSettings: {"design": ("butterworth", "bessel", "chebyshev1", "elliptic")},
    ChannelSettings: {"hw_range": (0, 1, 2, 5, 10)},
    TriggerSettings: {
        "source": (*CHANNELS, *MATH_KEYS),
        "pattern_ch1": _PATTERN,
        "pattern_ch2": _PATTERN,
        "video_standard": ("PAL", "NTSC"),
    },
    TimebaseSettings: {"roll": ("auto", "on", "off")},
    DisplaySettings: {
        "persistence": ("off", "phosphor", "infinite"),
        "grid": ("full", "half", "cross", "none"),
    },
    CursorSettings: {"mode": ("off", "time", "voltage", "both", "track"), "source": TRACES},
    MeasurementRequest: {"source": TRACES, "source2": ("", *TRACES)},
    SpectrumSettings: {
        "sources": TRACES,
        "units": ("dBV", "dBu", "dBm", "dBc", "Vrms", "Vpk", "dBV/rtHz", "V/rtHz"),
        "average": ("off", "rms", "peak_hold", "exponential"),
    },
    DeviceSettings: {"stream_mode": ("auto", "continuous", "burst")},
    AnalysisSettings: {"gate": ("screen", "zoom", "cursors", "record")},
    MaskSettings: {"source": TRACES},
    XySettings: {"x": TRACES, "y": TRACES, "circuit": ("low", "high", "direct")},
    PowerSettings: {"voltage": TRACES, "current": TRACES, "iec_class": ("", "A", "B", "C", "D")},
    JitterSettings: {"source": TRACES, "kind": ("period", "cycle", "half", "tie", "eye")},
    BodeSettings: {"reference": TRACES, "output": TRACES},
}
#: A window may be this many times its width away from the trigger; beyond that the times of its
#: borders could no longer be told apart.
_FARTHEST = 1e12


def _within_limits(obj: Any) -> None:
    """Bring the own values of a settings object into :data:`LIMITS` and :data:`CHOICES`, in place.

    Numbers are moved to the nearest limit, unknown words become the default.
    """
    for name, limits in LIMITS.get(type(obj), {}).items():
        value = getattr(obj, name)
        if isinstance(value, dict):
            value = {key: limits.clamp(item) for key, item in value.items()}
        else:
            value = limits.clamp(value)
        setattr(obj, name, value)
    for name, choices in CHOICES.get(type(obj), {}).items():
        value = getattr(obj, name)
        if isinstance(value, list):
            setattr(obj, name, [item for item in value if item in choices])
        elif value not in choices:
            setattr(obj, name, getattr(type(obj)(), name))
    if isinstance(obj, TimebaseSettings):
        for name, scale in (
            ("view_offset_s", obj.seconds_per_div),
            ("zoom_center", obj.zoom_seconds_per_div),
        ):
            farthest = Limits(-_FARTHEST * scale, _FARTHEST * scale)
            setattr(obj, name, farthest.clamp(getattr(obj, name)))


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------


@dataclass
class Trace:
    """One sampled waveform in channel units."""

    name: str
    y: np.ndarray
    dt: float
    t0: float = 0.0
    unit: str = "V"
    label: str = ""
    y_min: np.ndarray | None = None  # per-sample envelope (peak detect / envelope mode)
    y_max: np.ndarray | None = None
    lsb: float = 0.0  # channel units per ADC count, 0 if unknown
    clipped_low: bool = False
    clipped_high: bool = False
    enob_gain: float = 0.0  # extra bits gained by hires/averaging

    @property
    def sample_rate(self) -> float:
        return 1.0 / self.dt if self.dt else 0.0

    @property
    def duration(self) -> float:
        return len(self.y) * self.dt

    @property
    def t(self) -> np.ndarray:
        return self.t0 + np.arange(len(self.y)) * self.dt

    def slice(self, t_start: float, t_stop: float) -> Trace:
        """The part of the trace inside ``[t_start, t_stop]`` (views, not copies)."""
        i0 = max(0, math.ceil((t_start - self.t0) / self.dt - 1e-9))
        i1 = min(len(self.y), math.floor((t_stop - self.t0) / self.dt + 1e-9) + 1)
        i1 = max(i0, i1)
        return dataclasses.replace(
            self,
            y=self.y[i0:i1],
            t0=self.t0 + i0 * self.dt,
            y_min=None if self.y_min is None else self.y_min[i0:i1],
            y_max=None if self.y_max is None else self.y_max[i0:i1],
        )


@dataclass
class Frame:
    """One acquisition: every trace shares the trigger instant t = 0."""

    seq: int
    traces: dict[str, Trace]
    sample_rate: float
    triggered: bool = False
    wall_time: float = field(default_factory=time.time)  # Unix time of the trigger
    stream_time: float = 0.0  # seconds since the stream started, sample accurate
    roll: bool = False
    segment: int = 0
    segments: int = 1
    averages: int = 1  # frames accumulated so far (average/envelope/ETS)
    overrun: bool = False  # samples were lost inside or just before this frame
    settings: ScopeSettings | None = None

    def __getitem__(self, key: str) -> Trace:
        return self.traces[key]

    def get(self, key: str) -> Trace | None:
        return self.traces.get(key)


# --------------------------------------------------------------------------------------
# JSON round trip
# --------------------------------------------------------------------------------------


def to_dict(obj: Any) -> Any:
    """Convert (nested) settings dataclasses to JSON-compatible values."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _coerce(tp: Any, value: Any, default: Any) -> Any:
    origin = typing.get_origin(tp)
    if origin in (typing.Union, _pytypes.UnionType):
        if value is None:
            return None
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return _coerce(args[0], value, default)
    if origin is list:
        (item_tp,) = typing.get_args(tp)
        if not isinstance(value, list):
            return default
        return [_coerce(item_tp, v, None) for v in value]
    if origin is dict:
        if not isinstance(value, dict):
            return default
        _, item_tp = typing.get_args(tp)
        items = {str(k): _coerce(item_tp, v, None) for k, v in value.items()}
        return items if item_tp is Any else {k: v for k, v in items.items() if v is not None}
    if tp is Any:
        return value
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return from_dict(tp, value) if isinstance(value, dict) else default
    try:
        if isinstance(tp, type) and issubclass(tp, enum.Enum):
            return tp(value)
        if tp is bool:
            return value if isinstance(value, bool) else default
        if tp is float:
            f = float(value)
            return f if math.isfinite(f) else default
        if tp is int:
            return int(value)
        if tp is str:
            return str(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return value


_type_hints = lru_cache(maxsize=None)(typing.get_type_hints)


def from_dict(cls: type, data: dict[str, Any]) -> Any:
    """Build ``cls`` from :func:`to_dict` output.

    Unknown keys are ignored; wrong types and unknown words fall back to the default, and numbers
    are moved into :data:`LIMITS`.  So a damaged, foreign or newer file never prevents the program
    from starting, and no part of the program has to cope with values that make no sense.
    """
    obj = cls()
    hints = _type_hints(cls)
    for f in dataclasses.fields(cls):
        if isinstance(data, dict) and f.name in data:
            setattr(obj, f.name, _coerce(hints[f.name], data[f.name], getattr(obj, f.name)))
    _within_limits(obj)
    if isinstance(obj, ScopeSettings):
        obj.math = _exactly_four(obj.math, MathSettings)
        obj.references = _exactly_four(obj.references, ReferenceSettings)
        obj.measurements = [m for m in obj.measurements if m is not None]
        obj.decoders = [d for d in obj.decoders if d is not None]
    return obj


def _exactly_four(items: list, cls: type) -> list:
    return [item if isinstance(item, cls) else cls() for item in items[:4]] + [
        cls() for _ in range(4 - len(items))
    ]
