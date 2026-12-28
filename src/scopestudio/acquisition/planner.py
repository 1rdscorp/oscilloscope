# SPDX-License-Identifier: GPL-3.0-or-later
"""Translate the user's settings into what the hardware and the engine have to do.

:func:`plan` is a pure function: the same settings and capabilities always give the same
plan, and only a change of :attr:`AcquisitionPlan.device_config` needs a new data stream.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from ..core.types import (
    CHANNELS,
    H_DIVS,
    V_DIVS,
    AcqMode,
    ChannelSettings,
    Coupling,
    ScopeSettings,
    TimeCondition,
    TriggerMode,
    TriggerType,
)
from ..device.base import RANGES, Capabilities, DeviceConfig
from .messages import message_seconds

#: Samples per channel of an automatic record (the part that is on the screen).
AUTO_RECORD = 1_000_000
#: The same in roll mode, where the whole screen is processed again for every update.
ROLL_RECORD = 250_000
#: Largest record per channel.
MAX_RECORD = 16 * 1024 * 1024
#: An automatic record is never shorter than this, so that spectrum and frequency
#: measurements still have something to work with at the fastest timebases.
MIN_RECORD = 2048
#: Points across the screen in peak-detect and high-resolution mode.
REDUCED_POINTS = 10_000
#: Up to this many raw samples per screen the reduction happens per frame, so that the
#: full-rate data stay available; longer screens are reduced before they are stored.
RAW_REDUCE_LIMIT = 4_000_000
#: Largest useful number of samples per averaged point: 8 extra bits, the resolution in
#: which means are stored and far beyond what the linearity of the ADC supports.
MAX_OVERSAMPLING = 65_536
#: Fewest points across the screen that ``hires_bits`` may ask for.
MIN_HIRES_POINTS = 200
#: Samples over which the trigger search can follow a pulse, a pause or an interval.  Longer
#: time conditions lower the automatic sample rate.
TRIGGER_SAMPLES = 6_000_000
#: Samples in which the serial trigger looks for the longest message of its protocol twice.
#: More would cost time and memory without making the bits any clearer.
SERIAL_SAMPLES = 1_000_000
#: Blocks of reduced data that the shortest time a trigger has to judge should last at least.
TIMING_BLOCKS = 20
#: Samples on both sides of the screen for sin(x)/x interpolation.
MARGIN = 32
#: Upper limit of one ring buffer in bytes.
MEMORY_LIMIT = 256 * 1024 * 1024
#: Seconds of data the ring holds at least: what the engine may fall behind.
RING_SECONDS = 0.35
#: Memory of the waveform history, which also takes the segments of segmented memory.
HISTORY_BYTES = 256 * 1024 * 1024
#: Bytes per sample of a finished trace, without and with an envelope (float32).
TRACE_BYTES, ENVELOPE_BYTES = 4, 12
#: Bytes per stored sample and channel: raw, and reduced (mean, minimum, maximum as uint16).
RAW_BYTES, REDUCED_BYTES = 1, 6
#: Roll starts here when ``TimebaseSettings.roll`` is "auto".
ROLL_SECONDS_PER_DIV = 0.2
#: Hardware rate for timebases that need less than the slowest one; averaging hides noise.
SLOW_HARDWARE_RATE = 100e3
#: Smallest burst block, as OpenHantek uses, and the only size that works at 48 MS/s.
BURST_BLOCK, EXPERIMENTAL_BLOCK = 20_480, 2048
#: Largest equivalent-time resolution gain.
MAX_ETS_FACTOR = 50
#: Points across the screen that it aims at, and the most that a whole record may have.
ETS_POINTS, MAX_ETS_POINTS = 2500, 4_000_000
#: Rates below the slowest hardware rate, made by averaging.
SOFTWARE_RATES = tuple(m * 10.0**e for e in range(5) for m in (1, 2, 5) if m * 10**e <= 10_000)

#: What a 6022BE can do, for planning while no device is attached.
DEFAULT_CAPABILITIES = Capabilities(
    sample_rates_1ch=(
        *(20e3, 32e3, 40e3, 50e3, 64e3, 100e3, 128e3, 200e3, 400e3, 500e3),
        *(1e6, 2e6, 3e6, 4e6, 5e6, 6e6, 8e6, 10e6, 12e6, 15e6, 16e6, 24e6),
    ),
    sample_rates_2ch=(
        *(20e3, 32e3, 40e3, 50e3, 64e3, 100e3, 128e3, 200e3, 400e3, 500e3),
        *(1e6, 2e6, 3e6, 4e6, 5e6, 6e6, 8e6, 10e6, 12e6),
    ),
    burst_rates_1ch=(30e6,),
    burst_rates_2ch=(15e6,),
    experimental_rates_1ch=(48e6,),
)

_TIMED_TRIGGERS = (
    *(TriggerType.PULSE, TriggerType.RUNT, TriggerType.SLOPE, TriggerType.TIMEOUT),
    *(TriggerType.INTERVAL, TriggerType.NTH_EDGE, TriggerType.PATTERN),
)
_TOLERANCE = 1 + 1e-9
_REFERENCE = re.compile(r"\b(CH[12]|MATH[1-4])\b")


@dataclass(frozen=True)
class AcquisitionPlan:
    """Everything the engine needs to know about one acquisition set-up.

    ``record_samples`` and ``pre_samples`` count *trace* samples, i.e. after decimation;
    ``pre_samples`` is the number of them before t = 0.  Margins for interpolation and
    deskew are included, so a record is a little longer than the screen.
    """

    sample_rate: float  # hardware rate in S/s
    channels: tuple[str, ...]  # what the hardware samples
    outputs: tuple[str, ...]  # traces of a frame: enabled channels plus those a math trace etc. needs
    range_ch1: int
    range_ch2: int
    ac_ch1: bool  # hardware AC coupling (modified units only)
    ac_ch2: bool
    block: int  # samples per channel of one burst block, 0 = continuous
    stream_decimation: int  # raw samples per stored sample (mean, minimum and maximum are kept)
    frame_decimation: int  # stored samples per trace sample
    record_samples: int
    pre_samples: int
    roll: bool
    mode: AcqMode  # the mode that is really in effect
    ets_factor: int  # equivalent-time bins per sample interval (1 = off)
    capacity: int  # ring buffer length in stored samples per channel
    screen_seconds: float
    position: float  # trigger point on the screen, 0..1
    delay_s: float
    notes: tuple[str, ...] = ()  # why the user got something else than requested
    segments: int = 1  # records of one acquisition, not more than the history can hold

    @property
    def decimation(self) -> int:
        """Raw samples per trace sample."""
        return self.stream_decimation * self.frame_decimation

    @property
    def storage_rate(self) -> float:
        return self.sample_rate / self.stream_decimation

    @property
    def effective_rate(self) -> float:
        """Sample rate of the traces."""
        return self.sample_rate / self.decimation

    @property
    def dt(self) -> float:
        return 1.0 / self.effective_rate

    @property
    def duration(self) -> float:
        """Length of a record in seconds."""
        return self.record_samples / self.effective_rate

    @property
    def stored_record(self) -> int:
        return self.record_samples * self.frame_decimation

    @property
    def stored_pre(self) -> int:
        return self.pre_samples * self.frame_decimation

    @property
    def bits_gained(self) -> float:
        """Extra resolution from averaging, half a bit per octave of oversampling."""
        averaged = self.mode is AcqMode.HIRES or (
            self.mode is not AcqMode.PEAK and self.stream_decimation > 1
        )
        return 0.5 * math.log2(self.decimation) if averaged else 0.0

    @property
    def device_config(self) -> DeviceConfig:
        return DeviceConfig(
            sample_rate=self.sample_rate,
            channels=self.channels,
            range_ch1=self.range_ch1,
            range_ch2=self.range_ch2,
            ac_ch1=self.ac_ch1,
            ac_ch2=self.ac_ch2,
            block=self.block,
        )

    def range_of(self, channel: str) -> int:
        return self.range_ch1 if channel == "CH1" else self.range_ch2

    def hardware_ac(self, channel: str) -> bool:
        return self.ac_ch1 if channel == "CH1" else self.ac_ch2


# --------------------------------------------------------------------------------------
# Channels and ranges
# --------------------------------------------------------------------------------------


def referenced_channels(names: Iterable[str], settings: ScopeSettings) -> set[str]:
    """CH1/CH2 behind trace names or expressions, following MATHn definitions."""
    todo, seen = list(names), set()
    while todo:
        for name in _REFERENCE.findall(todo.pop() or ""):
            if name in seen:
                continue
            seen.add(name)
            index = int(name[4:]) - 1 if name.startswith("MATH") else -1
            if 0 <= index < len(settings.math):
                todo.append(settings.math[index].expression)
    return seen & set(CHANNELS)


def trigger_sources(settings: ScopeSettings) -> tuple[str, ...]:
    """Trace names the trigger looks at (empty in free-running mode)."""
    t = settings.trigger
    if t.mode is TriggerMode.FREE:
        return ()
    if t.type is TriggerType.PATTERN:
        used = [c for c, p in zip(CHANNELS, (t.pattern_ch1, t.pattern_ch2), strict=True) if p.upper() != "X"]
        return tuple(used) or ("CH1",)
    if t.type is TriggerType.SERIAL:
        return CHANNELS
    return (t.source,)


def output_channels(settings: ScopeSettings) -> tuple[str, ...]:
    """Channels a frame must contain: enabled ones and inputs of other enabled functions."""
    names = [f"MATH{i + 1}" for i, m in enumerate(settings.math) if m.enabled]
    names += [s for d in settings.decoders if d.enabled for s in d.sources.values()]
    names += [s for m in settings.measurements if m.enabled for s in (m.source, m.source2)]
    names += settings.spectrum.sources if settings.spectrum.enabled else []
    names += [settings.mask.source] if settings.mask.enabled else []
    wanted = set(settings.enabled_channels) | referenced_channels(names, settings)
    return tuple(c for c in CHANNELS if c in wanted)


def hardware_channels(settings: ScopeSettings) -> tuple[str, ...]:
    """The front end can sample CH1 alone or both channels, never CH2 alone."""
    needed = set(output_channels(settings)) | referenced_channels(trigger_sources(settings), settings)
    return CHANNELS if "CH2" in needed else ("CH1",)


def gain_code(channel: ChannelSettings) -> int:
    """Most sensitive input range that still covers the visible +-4 divisions.

    The position, a transducer offset and a zero correction move the visible window, so they count too.
    """
    if channel.hw_range in RANGES:
        return channel.hw_range
    scale, volts_per_div = channel.scale, abs(channel.volts_per_div)
    offset = channel.position_div * volts_per_div  # of the zero line from the middle, in volts
    if scale:
        offset += channel.unit_offset / abs(scale)
    if channel.coupling is not Coupling.AC:  # the correction of a level that AC coupling removes anyway
        offset += channel.user_offset_v if scale > 0 else -channel.user_offset_v
    needed = V_DIVS / 2 * volts_per_div + abs(offset)
    fitting = [code for code, full_scale in RANGES.items() if needed <= full_scale * _TOLERANCE]
    return max(fitting, default=min(RANGES))


def next_lower_gain(code: int) -> int:
    """The next less sensitive range, or the least sensitive one itself."""
    return max((c for c in RANGES if c < code), default=min(RANGES))


# --------------------------------------------------------------------------------------
# Rates
# --------------------------------------------------------------------------------------


def screen_seconds(settings: ScopeSettings) -> float:
    return H_DIVS * max(settings.timebase.seconds_per_div, 1e-12)


def available_rates(settings: ScopeSettings, caps: Capabilities) -> tuple[float, ...]:
    """Sample rates the user can choose for the present channels and timebase, ascending.

    Rates below the slowest hardware rate are made by averaging.  Rates that would need
    more than :data:`MAX_RECORD` samples for one screen are left out.
    """
    rates = _hardware_rates(settings, caps, roll=_wants_roll(settings))
    slow = tuple(r for r in SOFTWARE_RATES if r < rates[0])
    limit = MAX_RECORD / screen_seconds(settings) * _TOLERANCE
    return tuple(r for r in slow + rates if r <= limit) or slow[:1] or rates[:1]


def _hardware_rates(settings: ScopeSettings, caps: Capabilities, *, roll: bool) -> tuple[float, ...]:
    n = len(hardware_channels(settings))
    burst = settings.device.stream_mode != "continuous" and not roll
    rates = caps.rates(n, burst=burst)
    if burst and n == 1 and settings.device.allow_experimental_rates:
        rates = tuple(sorted(set(rates) | set(caps.experimental_rates_1ch)))
    return rates


def _wants_roll(settings: ScopeSettings, single: bool = False) -> bool:
    t = settings.timebase
    if t.roll == "on":
        return True
    # Someone who asked for a real trigger event wants to see it, not a strip chart.
    waits = single or settings.trigger.mode in (TriggerMode.NORMAL, TriggerMode.SINGLE)
    return t.roll != "off" and not waits and t.seconds_per_div >= ROLL_SECONDS_PER_DIV / _TOLERANCE


def _highest(rates: tuple[float, ...], limit: float) -> float:
    return max((r for r in rates if r <= limit * _TOLERANCE), default=rates[0])


def _floor_125(value: float) -> float:
    exponent = math.floor(math.log10(value) + 1e-12)
    mantissa = value / 10.0**exponent * _TOLERANCE
    return float(f"{5 if mantissa >= 5 else 2 if mantissa >= 2 else 1}e{exponent}")


# --------------------------------------------------------------------------------------
# The plan
# --------------------------------------------------------------------------------------


def plan(
    settings: ScopeSettings,
    caps: Capabilities,
    *,
    single: bool = False,
    gain_limit: Mapping[str, int] | None = None,
    history_bytes: int = HISTORY_BYTES,
) -> AcquisitionPlan:
    """Work out the acquisition for ``settings`` on a device with ``caps``.

    ``single`` plans one triggered acquisition, whatever trigger mode is set.
    ``gain_limit`` caps the gain code per channel; the engine uses it when a DC component
    that software AC coupling hides from the screen overloads the input range.
    ``history_bytes`` is the memory for finished records, which all segments have to share.
    """
    notes: list[str] = []
    timebase, acquisition = settings.timebase, settings.acquisition
    channels = hardware_channels(settings)
    outputs = output_channels(settings)
    roll = _wants_roll(settings, single)
    screen = screen_seconds(settings)
    mode = acquisition.mode
    if roll and mode in (AcqMode.AVERAGE, AcqMode.ENVELOPE, AcqMode.ETS):
        notes.append(f"The {mode} mode needs triggered records and is off in roll mode.")
        mode = AcqMode.SAMPLE

    manual_record = max(0, min(int(timebase.record_length), MAX_RECORD))
    if manual_record:
        manual_record = max(manual_record, 16)

    deskew = min(max((abs(settings.channel(c).deskew_s) for c in outputs), default=0.0), screen + 1e-3)
    segments = 1 if roll else max(1, int(acquisition.segments))
    memory = history_bytes / (segments * max(1, len(outputs))) if segments > 1 else math.inf

    def points_for(sample_bytes: int) -> float:
        """How many samples the screen part of a record may have if all segments are to fit."""
        return max(16.0, (memory / sample_bytes - 2 * MARGIN - 4) * screen / (screen + 2 * deskew))

    if mode in (AcqMode.HIRES, AcqMode.PEAK):
        rate, stream_dec, frame_dec = _reduced_rates(
            settings, caps, roll, screen, mode, manual_record, points_for, notes
        )
    else:
        rate, stream_dec = _sample_rates(settings, caps, roll, screen, manual_record, points_for, notes)
        frame_dec = 1
    effective = rate / (stream_dec * frame_dec)
    sample_bytes = ENVELOPE_BYTES if stream_dec > 1 or mode is AcqMode.PEAK else TRACE_BYTES

    position = min(1.0, max(0.0, settings.trigger.position))
    margin = MARGIN + math.ceil(deskew * effective)
    span = math.ceil(screen * effective - 1e-6)
    if manual_record:
        record, pre = manual_record, round(manual_record * position)
        if record < span:
            notes.append("The record is shorter than the screen at this sample rate.")
    else:
        record, pre = span + 2 * margin, round(span * position) + margin
        spare = int(min(MIN_RECORD, memory / sample_bytes)) - record
        if spare > 0 and rate not in caps.experimental_rates_1ch:
            record, pre = record + spare, pre + spare // 2

    block = 0
    if _needs_blocks(settings, caps, rate, len(channels), roll, stream_dec):
        block = _block_size(rate, caps, record * frame_dec)
        longest = max(16, block * 3 // 4 // frame_dec)
        if record > longest:
            notes.append(f"Only {longest} samples per record are possible at this rate.")
            pre, record = round(pre * longest / record), longest

    largest = MEMORY_LIMIT // (len(channels) * (RAW_BYTES if stream_dec == 1 else REDUCED_BYTES))
    if record * frame_dec > 0.8 * largest:
        shorter = int(0.8 * largest) // frame_dec
        notes.append(f"The record is limited to {shorter} samples by the memory.")
        pre, record = round(pre * shorter / record), shorter
    ets_factor = 1
    if mode is AcqMode.ETS:
        wanted = max(1, min(MAX_ETS_FACTOR, math.ceil(ETS_POINTS / max(span, 1))))
        ets_factor = max(1, min(wanted, MAX_ETS_POINTS // record))
        if ets_factor < wanted:
            notes.append("The record is too long for the full equivalent-time resolution.")
    # A serial trigger finds an event only when it has seen the whole message and the next one.
    behind = max(RING_SECONDS, 6 * _message(settings))
    capacity, delay = _ring_size(
        rate / stream_dec, record * frame_dec, block, settings.trigger.delay_s, largest, behind
    )
    if delay != settings.trigger.delay_s:
        notes.append("The delay is limited by the memory for samples before the trigger.")
    if segments > 1 and record * sample_bytes > memory:
        segments = max(1, int(segments * memory / (record * sample_bytes)))
        notes.append(f"Only {segments} segments of this length fit into the memory.")

    gains = {}
    for name in CHANNELS:
        code = gain_code(settings.channel(name))
        if gain_limit and not settings.channel(name).hw_range:
            code = min(code, gain_limit.get(name, code))
        gains[name] = code
    has_ac = settings.device.has_ac_mod or caps.ac_coupling
    return AcquisitionPlan(
        sample_rate=rate,
        channels=channels,
        outputs=outputs,
        range_ch1=gains["CH1"],
        # A channel that is not sampled must not cause a restart when its knob is turned.
        range_ch2=gains["CH2"] if "CH2" in channels else 1,
        ac_ch1=has_ac and settings.ch1.coupling is Coupling.AC,
        ac_ch2=has_ac and settings.ch2.coupling is Coupling.AC and "CH2" in channels,
        block=block,
        stream_decimation=stream_dec,
        frame_decimation=frame_dec,
        record_samples=record,
        pre_samples=pre,
        roll=roll,
        mode=mode,
        ets_factor=ets_factor,
        capacity=capacity,
        screen_seconds=screen,
        position=position,
        delay_s=delay,
        notes=tuple(notes),
        segments=segments,
    )


def _message(settings: ScopeSettings) -> float:
    """Duration in seconds of the longest message that a serial trigger waits for, else 0."""
    t = settings.trigger
    if t.mode is TriggerMode.FREE or t.type is not TriggerType.SERIAL:
        return 0.0
    return message_seconds(t.serial, screen_seconds(settings))


def _times(settings: ScopeSettings) -> tuple[float, float]:
    """Shortest and longest time that the trigger has to judge; (inf, 0) if there is none."""
    t = settings.trigger
    if (
        t.mode is TriggerMode.FREE
        or t.type not in _TIMED_TRIGGERS
        or (t.type is TriggerType.PATTERN and t.pattern_entry)
    ):
        return math.inf, 0.0
    single = t.type in (TriggerType.TIMEOUT, TriggerType.NTH_EDGE)
    ranged = t.condition in (TimeCondition.INSIDE, TimeCondition.OUTSIDE) and not single
    times = [x for x in ((t.time_min, t.time_max) if ranged else (t.time_min,)) if x > 0]
    return min(times, default=math.inf), max(times, default=0.0)


def _trigger_rate_limit(settings: ScopeSettings) -> float:
    """Fastest rate at which the trigger search can remember the longest time it has to judge."""
    message, (_, longest) = _message(settings), _times(settings)
    if message > 0:
        return SERIAL_SAMPLES / (2 * message)
    return TRIGGER_SAMPLES / longest if longest > 0 else math.inf


def _slow_enough(settings: ScopeSettings, rate: float, notes: list[str]) -> float:
    """``rate``, limited to what the trigger can follow; says so if the user has chosen it."""
    limit = _trigger_rate_limit(settings)
    if rate <= limit * _TOLERANCE:
        return rate
    if settings.timebase.sample_rate > 0:
        notes.append("The sample rate is reduced so that the trigger can follow events this long.")
    return limit


def _sample_rates(
    settings: ScopeSettings,
    caps: Capabilities,
    roll: bool,
    screen: float,
    manual_record: int,
    points_for: Callable[[int], float],
    notes: list[str],
) -> tuple[float, int]:
    """Hardware rate and stream decimation for the modes that keep every sample."""
    wanted = settings.timebase.sample_rate
    if wanted > 0:
        rates = _hardware_rates(settings, caps, roll=roll)
        target = min(wanted, MAX_RECORD / screen)
        if target < wanted / _TOLERANCE:
            notes.append("The sample rate is reduced because one screen would not fit into the memory.")
        elif wanted > rates[-1] * _TOLERANCE:
            notes.append("The sample rate is reduced to the highest one possible with these channels.")
        target = min(target, rates[-1])
        if not roll:
            target = _slow_enough(settings, target, notes)
    else:
        # The fastest rate that streams without gaps; burst rates only on request.
        rates = caps.rates(
            len(hardware_channels(settings)), burst=settings.device.stream_mode == "burst" and not roll
        )
        target = (manual_record or (ROLL_RECORD if roll else AUTO_RECORD)) / screen
        if not roll:
            target = _slow_enough(settings, min(target, rates[-1]), notes)
        if not manual_record and target > points_for(TRACE_BYTES) / screen:
            notes.append(_segment_note(settings))
            target = points_for(TRACE_BYTES) / screen
            if target < rates[0]:
                target = points_for(ENVELOPE_BYTES) / screen
    if target * _TOLERANCE >= rates[0]:
        return _highest(rates, target), 1
    continuous = caps.rates(len(hardware_channels(settings)), burst=False)
    rate = _highest(continuous, SLOW_HARDWARE_RATE)
    return rate, math.ceil(rate / _floor_125(target) - 1e-9)


def _segment_note(settings: ScopeSettings) -> str:
    return f"Fewer samples per record, so that {settings.acquisition.segments} segments fit into the memory."


def _reduced_rates(
    settings: ScopeSettings,
    caps: Capabilities,
    roll: bool,
    screen: float,
    mode: AcqMode,
    manual_record: int,
    points_for: Callable[[int], float],
    notes: list[str],
) -> tuple[float, int, int]:
    """Hardware rate, stream and frame decimation for peak detect and high resolution."""
    points = manual_record or REDUCED_POINTS
    continuous = caps.rates(len(hardware_channels(settings)), burst=False)
    wanted = settings.timebase.sample_rate
    if wanted > 0:
        rates = _hardware_rates(settings, caps, roll=roll)
        rate = _highest(rates, wanted)
        if rate * screen > RAW_REDUCE_LIMIT and rate not in continuous:
            rate, rates = _highest(continuous, rate), continuous
            notes.append("The sample rate is reduced to one without gaps, which this timebase needs.")
    else:
        # Peak detect sees more glitches the faster it samples; averaging has a limit.
        limit = MAX_OVERSAMPLING * points / screen if mode is AcqMode.HIRES else math.inf
        rates, rate = continuous, _highest(continuous, limit)
    if not roll:
        if rate * screen > RAW_REDUCE_LIMIT and _needs_samples(settings, screen / points):
            slower = _highest(rates, RAW_REDUCE_LIMIT / screen)
            if slower * screen <= RAW_REDUCE_LIMIT * _TOLERANCE:
                rate = slower
                notes.append("The sample rate is reduced so that the trigger can look at every sample.")
            else:
                notes.append("At this timebase the trigger cannot look at every sample.")
        if rate * screen <= RAW_REDUCE_LIMIT * _TOLERANCE:
            rate = _highest(rates, _slow_enough(settings, rate, notes))
    raw = rate * screen
    reduced = raw > RAW_REDUCE_LIMIT * _TOLERANCE
    factor = max(1, math.floor(raw / points * _TOLERANCE))
    if mode is AcqMode.HIRES and settings.acquisition.hires_bits > 0:
        asked = round(4.0 ** min(settings.acquisition.hires_bits, 12.0))
        # More points than a record can hold, or too few to draw a curve, are no use.
        factor = max(math.ceil(raw / MAX_RECORD), min(asked, max(1, math.floor(raw / MIN_HIRES_POINTS))))
        if factor < asked:
            notes.append(f"Only {0.5 * math.log2(factor):.1f} extra bits are possible at this timebase.")
    if not manual_record:
        most = points_for(ENVELOPE_BYTES if reduced or mode is AcqMode.PEAK else TRACE_BYTES)
        if raw / factor > most:
            factor = math.ceil(raw / most)
            notes.append(_segment_note(settings))
    return (rate, factor, 1) if reduced else (rate, 1, factor)


def _needs_samples(settings: ScopeSettings, block: float) -> bool:
    """Would the trigger miss something if it only got the extremes of blocks of ``block`` seconds?

    They tell that there was a pulse but not how long it was, and a formula has no extremes.
    """
    t = settings.trigger
    if t.mode is TriggerMode.FREE:
        return False
    formula = t.source.startswith("MATH") and t.type not in (TriggerType.PATTERN, TriggerType.SERIAL)
    return formula or _times(settings)[0] < TIMING_BLOCKS * block


def _needs_blocks(
    settings: ScopeSettings, caps: Capabilities, rate: float, n_channels: int, roll: bool, stream_dec: int
) -> bool:
    if roll or stream_dec > 1:
        return False
    return settings.device.stream_mode == "burst" or rate not in caps.rates(n_channels, burst=False)


def _block_size(rate: float, caps: Capabilities, stored_record: int) -> int:
    """Burst block: twice the record, so that the trigger has as much room as the record."""
    if rate in caps.experimental_rates_1ch:
        return EXPERIMENTAL_BLOCK
    return max(BURST_BLOCK, math.ceil(2 * stored_record / 1024) * 1024)


def _ring_size(
    rate: float, record: int, block: int, delay_s: float, largest: int, seconds: float
) -> tuple[int, float]:
    """Ring length in stored samples, and the delay limited to what fits into it.

    Room for several records keeps older data for browsing after a stop; at high rates the
    ``seconds`` that the engine may fall behind are what counts.  Rounded up to a power of two, so that
    small changes of the settings do not need a new buffer.
    """
    before = math.ceil(max(0.0, -delay_s) * rate)
    before = min(before, max(0, largest // 2 - record))
    wanted = max(4 * record, 2 * block, math.ceil(seconds * rate), 65_536) + 2 * before
    capacity = min(largest, 1 << math.ceil(math.log2(wanted)))
    if delay_s < 0 and before < math.ceil(-delay_s * rate):
        delay_s = -before / rate
    return capacity, delay_s
