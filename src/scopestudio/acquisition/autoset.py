# SPDX-License-Identifier: GPL-3.0-or-later
"""Auto-set: look at both inputs and choose settings that show their signals.

The routine takes two or three short captures of its own.  The first, at the least
sensitive range, tells how large the signals are; the second, at the right ranges, gives
level and frequency; a third one at another sample rate unmasks signals above the Nyquist
frequency, which would otherwise be shown at a wrong, lower frequency.
"""

from __future__ import annotations

import copy
import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from ..core.types import (
    CHANNELS,
    H_DIVS,
    SECONDS_PER_DIV,
    VOLTS_PER_DIV,
    AcqMode,
    ChannelSettings,
    Coupling,
    ScopeSettings,
    Slope,
    TriggerCoupling,
    TriggerMode,
    TriggerType,
)
from ..device.base import RANGES, DeviceConfig, DeviceError, ScopeDevice
from .engine import AcquisitionEngine
from .planner import next_lower_gain
from .processing import ChannelScale

#: Upper limit of the whole measurement in seconds.
TIME_LIMIT = 1.7
#: Periods of the trigger source that the screen should show.
PERIODS = 3.0
#: Timebase without a signal, and for signals too slow to be measured.
IDLE_SECONDS_PER_DIV, SLOW_SECONDS_PER_DIV = 1e-3, 0.1

_FIRST_LOOK, _LONG_LOOK, _ALIAS_LOOK = 0.12, 0.25, 0.002  # seconds
#: ADC codes peak to peak that are more than noise, and with a clear tone the same.
_CERTAIN_CODES, _TONE_CODES = 14, 3
#: Share of the AC power in one spectral line that makes a signal a tone.
_CLEAR_TONE = 0.25
#: Lowest bin of a spectrum in which a line means something: the main lobe of the window is
#: two bins wide on either side.
_RESOLVED_BIN = 3.5
_MIN_DC_VOLTS = 0.05


@dataclass
class ChannelFinding:
    """What was found at one input; voltages are at the BNC."""

    kind: str = "none"  # signal | dc | none
    low: float = 0.0
    high: float = 0.0
    frequency: float = 0.0  # Hz, 0 = none or below about 8 Hz

    @property
    def active(self) -> bool:
        return self.kind != "none"

    @property
    def middle(self) -> float:
        return 0.5 * (self.low + self.high)


@dataclass
class AutosetResult:
    settings: ScopeSettings
    signal_found: bool
    channels: dict[str, ChannelFinding] = field(default_factory=dict)


def autoset(source: AcquisitionEngine | ScopeDevice, settings: ScopeSettings) -> ScopeSettings:
    """Settings that show the present input signals; see :func:`run_autoset`."""
    return run_autoset(source, settings).settings


def run_autoset(source: AcquisitionEngine | ScopeDevice, settings: ScopeSettings) -> AutosetResult:
    """Measure the inputs and return new settings together with what was found.

    ``source`` is an engine, whose stream is paused meanwhile, or an open device that is not
    streaming.  Nothing is applied and ``settings`` is not changed.  Probe factors, units,
    labels, filters and AC coupling are kept.  Without any signal the result has
    ``signal_found`` False and plain default settings.  Takes less than two seconds.
    """
    if isinstance(source, AcquisitionEngine):
        findings = source.call_device(examine_inputs)
    else:
        findings = examine_inputs(source)
    return AutosetResult(
        choose_settings(settings, findings), any(f.active for f in findings.values()), findings
    )


# --------------------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------------------


def examine_inputs(device: ScopeDevice) -> dict[str, ChannelFinding]:
    """Capture both inputs and find kind, levels and frequency of their signals."""
    deadline = time.monotonic() + TIME_LIMIT
    rates = device.capabilities.sample_rates_2ch
    gains = dict.fromkeys(CHANNELS, min(RANGES))
    raw, config = _capture(device, _config(rates[-1], gains), _FIRST_LOOK, deadline)
    for _ in range(len(RANGES)):
        wanted = {c: _better_gain(raw[:, i], device, config, c) for i, c in enumerate(CHANNELS)}
        slow = len(raw) < 0.9 * _LONG_LOOK * config.sample_rate and any(
            _is_large(raw[:, i]) and _frequency(raw[:, i], config.sample_rate) < 2.5 / _FIRST_LOOK
            for i in range(len(CHANNELS))
        )
        if (wanted == gains and not slow) or time.monotonic() > deadline - _LONG_LOOK:
            break
        gains = wanted
        seconds = _LONG_LOOK if slow else _FIRST_LOOK
        raw, config = _capture(device, _config(rates[-1], gains), seconds, deadline)

    findings = {}
    for i, channel in enumerate(CHANNELS):
        scale = ChannelScale.of(device.calibration, channel, config.range_of(channel), config.sample_rate)
        findings[channel] = _classify(raw[:, i], scale, config.sample_rate)
    _resolve_aliases(device, findings, config, deadline)
    return findings


def _config(rate: float, gains: dict[str, int]) -> DeviceConfig:
    return DeviceConfig(rate, CHANNELS, gains["CH1"], gains["CH2"])


def _capture(
    device: ScopeDevice, config: DeviceConfig, seconds: float, deadline: float
) -> tuple[np.ndarray, DeviceConfig]:
    """The longest gap-free piece out of about ``seconds`` of raw data, and the applied config."""
    applied = device.configure(config)
    wanted = math.ceil(seconds * applied.sample_rate)
    pieces: list[list[np.ndarray]] = [[]]
    count = 0
    done = threading.Event()
    failure: list[DeviceError] = []

    def on_data(samples: np.ndarray, discontinuity: bool) -> None:
        nonlocal count
        if done.is_set():
            return
        if discontinuity and count:
            pieces.append([])
            count = 0
        pieces[-1].append(samples.copy())
        count += len(samples)
        if count >= wanted:
            done.set()

    def on_error(error: DeviceError) -> None:
        failure.append(error)
        done.set()

    device.start(on_data, on_error)
    try:
        done.wait(max(0.05, min(3 * seconds + 0.3, deadline - time.monotonic())))
    finally:
        device.stop()
    if failure:
        raise failure[0]
    best = max(pieces, key=lambda piece: sum(map(len, piece)))
    if not best:
        raise DeviceError("The oscilloscope sends no data.", "Unplug it, plug it in again and retry.")
    return np.concatenate(best)[:wanted], applied


def _code_range(raw: np.ndarray) -> tuple[int, int]:
    """Lowest and highest ADC code, not counting single stray samples."""
    count = np.bincount(raw, minlength=256)
    enough = 1 + len(raw) // 100_000
    codes = np.flatnonzero(np.cumsum(count) >= enough)
    tail = np.flatnonzero(np.cumsum(count[::-1]) >= enough)
    return int(codes[0]), 255 - int(tail[0])


def _is_large(raw: np.ndarray) -> bool:
    low, high = _code_range(raw)
    return high - low >= _CERTAIN_CODES


def _better_gain(raw: np.ndarray, device: ScopeDevice, config: DeviceConfig, channel: str) -> int:
    """The most sensitive range that the signal just captured would fit into."""
    gain = config.range_of(channel)
    if raw.min() == 0 or raw.max() == 255:
        return next_lower_gain(gain)
    scale = ChannelScale.of(device.calibration, channel, gain, config.sample_rate)
    # One code of uncertainty on top; offsets of other ranges are not known any better.
    volts = [(code - scale.zero) * scale.volts_per_count for code in (int(raw.min()) - 1, int(raw.max()) + 1)]
    peak = max(abs(v) for v in volts)
    return max(
        [g for g, full_scale in RANGES.items() if peak < 0.95 * full_scale and g >= gain], default=gain
    )


def _rising_edges(y: np.ndarray, low: float, high: float) -> np.ndarray:
    """Sample indices of rising edges through the middle, with 30 % hysteresis."""
    middle, half = 0.5 * (low + high), 0.15 * (high - low)
    above = y > middle + half
    decided = np.flatnonzero(above | (y < middle - half))
    state = above[decided]
    return decided[1:][state[1:] & ~state[:-1]]


def _edge_rate(y: np.ndarray, rate: float, low: float, high: float) -> float:
    edges = _rising_edges(y, low, high)
    return (len(edges) - 1) * rate / float(edges[-1] - edges[0]) if len(edges) > 1 else 0.0


def _spectral_peak(raw: np.ndarray, rate: float) -> tuple[float, float]:
    """Frequency of the strongest line and its share (0..1) of the AC power.

    A line in the lowest bins is not resolved: with less than some periods in the record its
    frequency is a matter of chance.  Then both are 0.
    """
    n = 1 << min(17, int(math.log2(max(len(raw), 2))))
    if n < 64:
        return 0.0, 0.0
    x = raw[:n].astype(np.float64)
    x -= x.mean()
    power = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    power[0] = 0.0
    total = float(power.sum())
    k = int(np.argmax(power))
    if total <= 0 or not 0 < k < len(power) - 1:
        return 0.0, 0.0
    near = slice(max(k - 2, 1), k + 3)
    line = float(
        np.dot(np.arange(near.start, near.start + len(power[near])), power[near]) / power[near].sum()
    )
    if line < _RESOLVED_BIN:
        return 0.0, 0.0
    return line * rate / n, float(power[near].sum()) / total


def _tone(raw: np.ndarray, rate: float) -> tuple[float, float]:
    """Strongest line as in :func:`_spectral_peak`, looked for at the full and at a reduced rate."""
    best = _spectral_peak(raw, rate)
    step = len(raw) >> 13
    if step > 1:
        slow = raw[: len(raw) // step * step].reshape(-1, step).mean(axis=1)
        frequency, share = _spectral_peak(slow, rate / step)
        # Averaging took away most of the noise, but the tone is judged by the original power.
        share *= float(slow.var()) / max(float(raw.var()), 1e-12)
        best = max(best, (frequency, share), key=lambda item: item[1])
    return best


def _frequency(raw: np.ndarray, rate: float) -> float:
    """Repetition frequency, 0 if fewer than two periods are there."""
    low, high = _code_range(raw)
    counted = _edge_rate(raw, rate, low, high)
    if counted == 0:
        return 0.0
    tone, share = _tone(raw, rate)
    if share < _CLEAR_TONE:
        return counted
    n = int(rate / (64 * tone))
    if n > 1:
        # Average within a small part of a period, so that noise makes no extra edges.
        y = raw[: len(raw) // n * n].reshape(-1, n).mean(axis=1)
        counted = _edge_rate(y, rate / n, float(y.min()), float(y.max())) or tone
    # With few samples per period some edges stay below the hysteresis.
    return counted if abs(counted - tone) < 0.05 * tone else tone


def _classify(raw: np.ndarray, scale: ChannelScale, rate: float) -> ChannelFinding:
    low, high = _code_range(raw)

    def volts(code: float) -> float:
        return (code - scale.zero) * scale.volts_per_count

    size = high - low
    if size >= _CERTAIN_CODES or (size >= _TONE_CODES and _tone(raw, rate)[1] > _CLEAR_TONE):
        return ChannelFinding("signal", volts(low), volts(high), _frequency(raw, rate))
    mean = volts(float(raw.mean()))
    if abs(mean) > max(_MIN_DC_VOLTS, 4 * scale.volts_per_count):
        return ChannelFinding("dc", mean, mean)
    return ChannelFinding("none", mean, mean)


def _resolve_aliases(
    device: ScopeDevice, findings: dict[str, ChannelFinding], config: DeviceConfig, deadline: float
) -> None:
    """Correct the frequency of signals above half the sample rate."""
    suspects = [c for c, f in findings.items() if f.frequency > 0]
    other = [r for r in device.capabilities.sample_rates_2ch if r < config.sample_rate]
    if not suspects or not other or time.monotonic() > deadline - 0.1:
        return
    raw, second = _capture(
        device,
        DeviceConfig(other[-1], CHANNELS, config.range_ch1, config.range_ch2),
        _ALIAS_LOOK,
        deadline,
    )
    for channel in suspects:
        finding, codes = findings[channel], raw[:, CHANNELS.index(channel)]
        if finding.frequency * _ALIAS_LOOK < 4 and len(_rising_edges(codes, *_code_range(codes))) < 4:
            continue  # simply too slow for the short capture
        scale = ChannelScale.of(device.calibration, channel, second.range_of(channel), second.sample_rate)
        low, high = _code_range(codes)
        flat = (high - low) * scale.volts_per_count < 0.35 * (finding.high - finding.low)
        seen = 0.0 if flat else _frequency(codes, second.sample_rate)
        finding.frequency = unalias(finding.frequency, config.sample_rate, seen, second.sample_rate)


def unalias(f1: float, rate1: float, f2: float, rate2: float, limit: float = 60e6) -> float:
    """Lowest frequency up to ``limit`` that appears as ``f1`` at ``rate1`` and ``f2`` at ``rate2``.

    ``f2 = 0`` means that the signal looked like DC there.  ``f1`` is returned if both agree
    or if no frequency explains them.
    """
    tolerance = 2e-3 * rate2
    if abs(f1 - f2) < max(0.02 * f1, tolerance):
        return f1
    k = np.arange(math.ceil(limit / rate1) + 1)
    candidates = np.sort(np.concatenate((k * rate1 + f1, k[1:] * rate1 - f1)))
    seen = np.abs(candidates - np.rint(candidates / rate2) * rate2)
    fitting = candidates[(np.abs(seen - f2) < tolerance) & (candidates <= limit)]
    return float(fitting[0]) if len(fitting) else f1


# --------------------------------------------------------------------------------------
# Choice of settings
# --------------------------------------------------------------------------------------


def choose_settings(settings: ScopeSettings, findings: dict[str, ChannelFinding]) -> ScopeSettings:
    """New settings for the signals in ``findings``; ``settings`` supplies everything else."""
    new = copy.deepcopy(settings)
    active = [c for c in CHANNELS if findings.get(c, ChannelFinding()).active]
    shown = active or list(new.enabled_channels) or ["CH1"]
    for channel in CHANNELS:
        item = new.channel(channel)
        item.enabled = channel in shown
        if not item.enabled:
            continue
        item.hw_range = 0
        if item.coupling is Coupling.GND:
            item.coupling = Coupling.DC
        # Two channels get one half of the screen each.
        centre = 0.0 if len(shown) == 1 else (2.0 if channel == shown[0] else -2.0)
        _fit_vertical(item, findings.get(channel, ChannelFinding()), centre, half=2.0 if centre else 4.0)

    repetitive = [c for c in active if findings[c].frequency > 0]
    if repetitive:
        # The slowest signal, because the others usually are stable relative to it as well.
        slowest = min(findings[c].frequency for c in repetitive)
        source = next(c for c in repetitive if findings[c].frequency <= 1.02 * slowest)
        new.timebase.seconds_per_div = _timebase(findings[source].frequency)
    else:
        moving = [c for c in active if findings[c].kind == "signal"]
        source = (moving or shown)[0]
        new.timebase.seconds_per_div = SLOW_SECONDS_PER_DIV if moving else IDLE_SECONDS_PER_DIV
    new.timebase.sample_rate, new.timebase.record_length = 0.0, 0
    new.timebase.roll, new.timebase.zoom_enabled = "auto", False
    new.acquisition.mode, new.acquisition.segments = AcqMode.SAMPLE, 1

    t, item = new.trigger, new.channel(source)
    t.type, t.mode, t.source = TriggerType.EDGE, TriggerMode.AUTO, source
    t.slope, t.coupling = Slope.RISING, TriggerCoupling.DC
    t.position, t.delay_s, t.holdoff_s = 0.5, 0.0, 0.0
    t.level = _on_screen(item, findings[source].middle) if source in active else 0.0
    t.level2 = t.level - item.units_per_div
    return new


def _on_screen(item: ChannelSettings, volts: float) -> float:
    """What the trace shows for ``volts`` at the BNC, in channel units."""
    return _corrected(item, volts) * item.scale + item.unit_offset


def _corrected(item: ChannelSettings, volts: float) -> float:
    return 0.0 if item.coupling is Coupling.AC else volts + item.user_offset_v


def _fit_vertical(item: ChannelSettings, finding: ChannelFinding, centre: float, half: float) -> None:
    """Choose volts/div and position so that the signal fills at most 7/8 of ``2 * half`` divisions."""
    if not finding.active:
        item.volts_per_div, item.position_div = 1.0, centre
        return
    offset = _corrected(item, finding.middle)
    if finding.kind == "dc":
        # The zero line stays in the middle, so that the distance of the trace can be seen.
        needed = abs(offset) / (0.75 * half)
    else:
        # The zero line must remain on the screen, or nobody could tell the level.
        needed = max((finding.high - finding.low) / (1.75 * half), abs(offset) / 4.0)
    steps = [v for v in VOLTS_PER_DIV if v >= needed * (1 - 1e-9)]
    item.volts_per_div = steps[0] if steps else VOLTS_PER_DIV[-1]
    middle = _on_screen(item, finding.middle) / item.units_per_div if item.units_per_div else 0.0
    item.position_div = centre if finding.kind == "dc" else round(centre - middle, 1)


def _timebase(frequency: float) -> float:
    """The step that shows closest to :data:`PERIODS` periods."""
    wanted = PERIODS / frequency / H_DIVS
    return min(SECONDS_PER_DIV, key=lambda step: abs(math.log(step / wanted)))
