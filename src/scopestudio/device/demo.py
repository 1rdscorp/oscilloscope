# SPDX-License-Identifier: GPL-3.0-or-later
"""A scope that needs no hardware: virtual signals behind a model of the 6022BE front end.

The model works on raw ADC counts like the real device.  It has the four gain ranges with
their nominal scale, a zero offset and a gain error for every range (which the calibration
in the virtual EEPROM corrects), input noise, 20 MHz bandwidth, AC coupling with 1.6 Hz and
clipping at 0 and 255.  The samples arrive in real time.
"""

from __future__ import annotations

import copy
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any

import numpy as np
from scipy.signal import lfilter

from ..core.types import ScopeSettings, from_dict, to_dict
from . import protocol
from .base import (
    COUNTS_PER_VOLT,
    RANGES,
    Calibration,
    Capabilities,
    DeviceConfig,
    DeviceError,
    DeviceInfo,
    ScopeDevice,
    StreamCallback,
)
from .siggen import BLOCK, PAIRS, SIGNALS, SignalSource, exact

_log = logging.getLogger(__name__)

BANDWIDTH = 20e6  # analog bandwidth of the front end in hertz
_AC_TIME_CONSTANT = 0.1  # seconds: 100 nF into 1 MOhm
_CHUNK_SECONDS = 0.01  # wall-clock length of one callback; limited to one generator block
_MAX_LAG_SECONDS = 0.5  # a consumer that is further behind loses samples, like a full FIFO
_REARM_SECONDS = 1.5e-3  # stop, restart and settling between two blocks

# What this particular "unit" does wrong.  ``raw = V * counts/V / gain + 128 + offset``.
_OFFSET = {
    "CH1": {1: 3.32, 2: 2.61, 5: -1.74, 10: -6.18},
    "CH2": {1: -2.27, 2: -4.35, 5: 5.21, 10: 8.68},
}
_OFFSET_HS = {
    "CH1": {1: 1.85, 2: 0.79, 5: -4.12, 10: -9.45},
    "CH2": {1: -4.10, 2: -6.33, 5: 2.86, 10: 5.40},
}
_GAIN = {
    "CH1": {1: 1.024, 2: 0.986, 5: 1.032, 10: 0.972},
    "CH2": {1: 0.982, 2: 1.018, 5: 0.990, 10: 1.036},
}


def _factory_eeprom() -> bytes:
    """EEPROM as delivered: the boot record, offsets in whole counts and the gain factors.

    The missing fraction leaves an error of up to half a count for the calibration to remove.
    """

    def whole(table: dict[str, dict[int, float]]) -> dict[str, dict[int, float]]:
        return {ch: {g: float(round(v)) for g, v in row.items()} for ch, row in table.items()}

    blank = bytes.fromhex("C0B4042260000000") + bytes([0xFF]) * (protocol.EEPROM_SIZE - 8)
    image = bytearray(
        protocol.encode_calibration(
            Calibration(whole(_OFFSET), whole(_OFFSET_HS), copy.deepcopy(_GAIN)), blank
        )
    )
    image[56 : protocol.EEPROM_CAL_END] = blank[56 : protocol.EEPROM_CAL_END]
    return bytes(image)


@dataclass(frozen=True)
class SignalInfo:
    """What the virtual generator feeds into one channel."""

    key: str  # key of siggen.SIGNALS, or of siggen.PAIRS if ``pair`` is True
    label: str
    params: dict[str, Any] = field(default_factory=dict)
    pair: bool = False
    line: str = ""  # which line of a pair this channel carries, e.g. "SDA"


@dataclass(frozen=True)
class SavedSignals:
    """What :meth:`DemoDevice.save_signals` returns."""

    sources: dict[str, SignalSource]
    signals: dict[str, SignalInfo]


@dataclass
class _Stream:
    """One run of the reader thread."""

    config: DeviceConfig
    on_data: StreamCallback
    on_error: Callable[[DeviceError], None]
    stop: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


class DemoDevice(ScopeDevice):
    """Virtual 6022BE.

    ``time_scale`` > 1 delivers samples faster than real time and ``math.inf`` as fast as the
    callback takes them; sample rate and signals stay the same in units of stream time.
    ``noise_lsb`` is the RMS input noise in ADC counts.
    """

    def __init__(
        self, *, time_scale: float = 1.0, noise_lsb: float = 0.7, serial: str = "DEMO6022", seed: int = 6022
    ) -> None:
        if not time_scale > 0:
            raise ValueError("time_scale must be positive")
        self.info = DeviceInfo(
            model="Demo 6022BE", serial=serial, firmware="virtual", location="demo", is_demo=True
        )
        self.capabilities = Capabilities(
            sample_rates_1ch=protocol.stream_rates(1),
            sample_rates_2ch=protocol.stream_rates(2),
            burst_rates_1ch=protocol.burst_rates(1),
            burst_rates_2ch=protocol.burst_rates(2),
            experimental_rates_1ch=(protocol.EXPERIMENTAL_RATE,),
            ac_coupling=True,
        )
        self.calibration = Calibration()
        self.config = DeviceConfig()
        self._time_scale = float(time_scale)
        self._eeprom = bytearray(_factory_eeprom())
        self._random = np.random.Generator(np.random.SFC64(seed))
        self._noise = self._random.standard_normal(1 << 20, dtype=np.float32) * np.float32(noise_lsb)
        self._open = False
        self._stream: _Stream | None = None
        self._clock = Fraction(0)  # stream time in seconds at which the next run starts
        self._history: deque[tuple[float, int, int]] = deque()  # (time, delivered, lost) totals
        self._cal_frequency = 1000.0
        self._sources: dict[str, SignalSource] = {}
        self._signals: dict[str, SignalInfo] = {}
        self.set_signal("CH1", "probe_comp")
        self.set_signal("CH2", "sine")

    # ---------------------------------------------------------------- virtual generator

    # A signal may have a parameter of the same name as one of these, such as the channel of MIDI.
    def set_signal(self, channel: str, key: str, /, **params: Any) -> None:
        """Connect a single-line signal to ``channel``.  Takes effect at once, also while running.

        Raises ValueError for unknown keys, unknown parameters and values out of range.
        """
        if channel not in ("CH1", "CH2"):
            raise ValueError(f"Unknown channel {channel!r}.")
        definition = SIGNALS.get(key)
        if definition is None:
            raise ValueError(f"Unknown signal {key!r}.")
        if key == "probe_comp":
            params.setdefault("frequency", self._cal_frequency)
        values = definition.resolve(**params)
        self._sources[channel] = definition.build(**values).limited(BANDWIDTH)
        self._signals[channel] = SignalInfo(key, definition.label, values)

    def set_pair(self, key: str, /, **params: Any) -> None:
        """Connect a two-line signal: its first line to CH1 and the second to CH2."""
        definition = PAIRS.get(key)
        if definition is None:
            raise ValueError(f"Unknown signal pair {key!r}.")
        values = definition.resolve(**params)
        pair = definition.build(**values).limited(BANDWIDTH)
        # One assignment, so that the reader thread never sees half a pair.
        self._sources = {"CH1": pair.ch1, "CH2": pair.ch2}
        self._signals = {
            channel: SignalInfo(key, definition.label, values, True, line)
            for channel, line in zip(("CH1", "CH2"), definition.lines, strict=True)
        }

    def signal(self, channel: str) -> SignalInfo:
        """What is connected to ``channel`` at the moment."""
        return self._signals[channel]

    def save_signals(self) -> SavedSignals:
        """What is connected to both channels, for :meth:`restore_signals`."""
        return SavedSignals(dict(self._sources), dict(self._signals))

    def restore_signals(self, saved: SavedSignals) -> None:
        """Connect the signals again that :meth:`save_signals` has returned."""
        self._sources, self._signals = dict(saved.sources), dict(saved.signals)

    def load_scenario(self, name: str, settings: ScopeSettings | None = None) -> ScopeSettings:
        """Connect the signals of ``SCENARIOS[name]`` and return matching scope settings."""
        scenario = SCENARIOS.get(name)
        if scenario is None:
            raise ValueError(f"Unknown scenario {name!r}.")
        if scenario.pair is not None:
            key, params = scenario.pair
            self.set_pair(key, **params)
        elif scenario.ch1 is not None:
            key, params = scenario.ch1
            self.set_signal("CH1", key, **params)
            self.set_signal("CH2", "sine")
        return scenario.apply_to(settings or ScopeSettings())

    # ---------------------------------------------------------------- ScopeDevice

    def open(self) -> None:
        self.calibration = protocol.decode_calibration(bytes(self._eeprom))
        self._open = True

    def close(self) -> None:
        self.stop()
        self._open = False

    def configure(self, config: DeviceConfig) -> DeviceConfig:
        self._require_open()
        for channel in ("CH1", "CH2"):
            if config.range_of(channel) not in RANGES:
                raise DeviceError(f"{channel}: there is no gain {config.range_of(channel)}.")
        if not config.channels or not set(config.channels) <= {"CH1", "CH2"}:
            raise DeviceError(f"Impossible choice of channels: {config.channels!r}.")
        # The hardware always samples CH1, alone or together with CH2.
        channels = ("CH1", "CH2") if "CH2" in config.channels else ("CH1",)
        rates = self.capabilities.rates(len(channels))
        if len(channels) == 1:
            rates += self.capabilities.experimental_rates_1ch
        try:
            rate = protocol.nearest_rate(config.sample_rate, rates)
        except ValueError as exc:
            raise DeviceError(f"Impossible sample rate: {config.sample_rate!r}.") from exc
        block = max(0, int(config.block))
        if rate == protocol.EXPERIMENTAL_RATE:  # the FIFO is the only memory that is fast enough
            block = min(block or protocol.FIFO_BYTES, protocol.FIFO_BYTES)
        self.stop()
        self.config = replace(config, sample_rate=rate, channels=channels, block=block)
        return replace(self.config)

    def start(self, on_data: StreamCallback, on_error: Callable[[DeviceError], None]) -> None:
        self._require_open()
        self.stop()
        self._history.clear()
        stream = _Stream(replace(self.config), on_data, on_error)
        stream.thread = threading.Thread(target=self._run, args=(stream,), name="demo-reader", daemon=True)
        self._stream = stream
        stream.thread.start()

    def stop(self) -> None:
        stream = self._stream
        if stream is None:
            return
        stream.stop.set()
        if stream.thread is not None and stream.thread is not threading.current_thread():
            stream.thread.join()
        self._stream = None

    @property
    def streaming(self) -> bool:
        stream = self._stream
        return stream is not None and stream.thread is not None and stream.thread.is_alive()

    @property
    def throughput(self) -> float:
        history = tuple(self._history)
        if len(history) < 2:
            return 0.0
        delivered = history[-1][1] - history[0][1]
        lost = history[-1][2] - history[0][2]
        return delivered / (delivered + lost) if delivered else 0.0

    def set_cal_frequency(self, hz: float) -> float:
        """Change the test signal; every channel that shows "Probe compensation" follows."""
        try:
            _, real = protocol.encode_cal_frequency(hz)
        except ValueError as exc:
            raise DeviceError("The frequency of the calibration output is not a number.") from exc
        self._cal_frequency = real
        for channel, info in tuple(self._signals.items()):
            if info.key == "probe_comp" and not info.pair:
                self.set_signal(channel, "probe_comp", **{**info.params, "frequency": real})
        return real

    def read_eeprom(self, offset: int, length: int) -> bytes:
        self._require_open()
        self._check_eeprom_range(offset, length)
        return bytes(self._eeprom[offset : offset + length])

    def write_eeprom(self, offset: int, data: bytes) -> None:
        self._require_open()
        self._check_eeprom_range(offset, len(data))
        if offset < protocol.EEPROM_PROTECTED and data:
            raise DeviceError(
                "Bytes 0 to 7 of the EEPROM are write-protected.",
                "They hold the USB identity; without it the scope is no longer recognised.",
            )
        self._eeprom[offset : offset + len(data)] = data
        if self.calibration.source in ("default", "eeprom"):
            self.calibration = protocol.decode_calibration(bytes(self._eeprom))

    # ---------------------------------------------------------------- internals

    def _require_open(self) -> None:
        if not self._open:
            raise DeviceError("The demo device is not open.")

    @staticmethod
    def _check_eeprom_range(offset: int, length: int) -> None:
        if offset < 0 or length < 0 or offset + length > protocol.EEPROM_SIZE:
            raise DeviceError(f"The EEPROM has only {protocol.EEPROM_SIZE} bytes.")

    def _run(self, stream: _Stream) -> None:
        try:
            self._deliver(stream)
        except Exception as exc:
            _log.exception("demo stream failed")
            stream.on_error(DeviceError(f"The demo device stopped: {exc}"))

    def _deliver(self, stream: _Stream) -> None:
        """Produce samples in step with the monotonic clock until the stream is stopped."""
        config = stream.config
        rate = config.sample_rate
        pace = rate * self._time_scale  # samples per wall-clock second
        front_end = _FrontEnd(self, config)
        chunk = max(1, min(BLOCK, int(rate * _CHUNK_SECONDS)))
        gap = round(_REARM_SECONDS * rate) + protocol.SETTLE_BYTES // len(config.channels)
        first = index = math.ceil(self._clock * exact(rate))
        left = config.block or chunk
        delivered = lost = 0
        fresh = True
        began = time.monotonic()
        self._history.append((began, 0, 0))
        while not stream.stop.is_set():
            size = min(chunk, left) if config.block else chunk
            if math.isfinite(pace):
                now = time.monotonic()
                behind = (now - began) * pace - (index - first)
                if behind < size:
                    stream.stop.wait(max(1e-3, (size - behind) / pace))
                    continue
                if behind > _MAX_LAG_SECONDS * pace + size:
                    dropped = int(behind) - size
                    index += dropped
                    lost += dropped
                    left = config.block or chunk
                    fresh = True
            stream.on_data(front_end.digitise(index, size), fresh)
            fresh = False
            index += size
            delivered += size
            if config.block:
                left -= size
                if left <= 0:
                    index += gap
                    left = config.block
                    fresh = True
            self._note_progress(delivered, lost)
        self._clock = index / exact(rate)

    def _note_progress(self, delivered: int, lost: int) -> None:
        now = time.monotonic()
        history = self._history
        history.append((now, delivered, lost))
        while len(history) > 2 and now - history[1][0] > 2.0:
            history.popleft()


class _FrontEnd:
    """Input stage and ADC for one stream configuration."""

    def __init__(self, device: DemoDevice, config: DeviceConfig) -> None:
        self._device = device
        self._rate = config.sample_rate
        self._channels = config.channels
        self._raw = np.empty((BLOCK, len(config.channels)), dtype=np.uint8)
        offsets = _OFFSET_HS if config.sample_rate >= 30e6 else _OFFSET
        self._scale: dict[str, tuple[float, float]] = {}
        for ch in config.channels:
            gain = config.range_of(ch)
            # The added half turns the truncation to uint8 into rounding.
            self._scale[ch] = (COUNTS_PER_VOLT[gain] / _GAIN[ch][gain], 128.5 + offsets[ch][gain])
        self._pole = math.exp(-1.0 / (_AC_TIME_CONSTANT * self._rate))
        coupled = {"CH1": config.ac_ch1, "CH2": config.ac_ch2}
        # The coupling capacitor has had time to charge to the mean voltage.
        self._state = {
            ch: np.array([-self._pole * device._sources[ch].mean()]) for ch in self._channels if coupled[ch]
        }

    def digitise(self, start: int, n: int) -> np.ndarray:
        """Raw samples, uint8 of shape (n, channels); the buffer is reused."""
        device = self._device
        raw = self._raw[:n]
        sources = device._sources
        for column, channel in enumerate(self._channels):
            volts = sources[channel].samples(start, n, self._rate)
            if channel in self._state:
                b, a = (self._pole, -self._pole), (1.0, -self._pole)
                filtered, self._state[channel] = lfilter(
                    b, a, volts.astype(np.float64), zi=self._state[channel]
                )
                volts = filtered.astype(np.float32)
            scale, zero = self._scale[channel]
            volts *= np.float32(scale)
            at = int(device._random.integers(0, len(device._noise) - n + 1))
            volts += device._noise[at : at + n]
            volts += np.float32(zero)
            np.clip(volts, 0.0, 255.0, out=volts)
            raw[:, column] = volts
        return raw


# --------------------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    """A ready-made demonstration: what the generator does and how the scope should look at it."""

    name: str
    group: str
    description: str
    ch1: tuple[str, dict[str, Any]] | None = None  # (signal key, parameters); CH2 gets a sine
    pair: tuple[str, dict[str, Any]] | None = None  # or a two-line signal for both channels
    settings: dict[str, Any] = field(default_factory=dict)  # nested patch in the form of core.types.to_dict

    def apply_to(self, settings: ScopeSettings) -> ScopeSettings:
        """New settings: factory defaults plus this scenario.

        The look of the screen and the device options of ``settings`` are kept.
        """
        result = to_dict(ScopeSettings())
        result["display"] = to_dict(settings.display) | {"xy_mode": False, "persistence": "off"}
        result["device"] = to_dict(settings.device)
        _merge(result, self.settings)
        return from_dict(ScopeSettings, result)


def _merge(target: dict[str, Any], patch: dict[str, Any]) -> None:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def _view(
    seconds_per_div: float,
    ch1: tuple[float, float],
    ch2: tuple[float, float] | None = None,
    /,
    *,
    position: float = 0.5,
    measure: tuple[str, ...] = (),
    **more: Any,
) -> dict[str, Any]:
    """Settings patch from the time base and (volts/div, position) of the channels."""
    patch: dict[str, Any] = {
        "timebase": {"seconds_per_div": seconds_per_div},
        "ch1": {"volts_per_div": ch1[0], "position_div": ch1[1]},
        "ch2": {"enabled": ch2 is not None},
        "trigger": {"position": position},
    }
    if ch2 is not None:
        patch["ch2"] |= {"volts_per_div": ch2[0], "position_div": ch2[1]}
    if measure:
        patch["measurements"] = [
            {"kind": kind, "source": source, "source2": "CH2" if kind.startswith(("phase", "delay")) else ""}
            for source, _, kind in (item.partition(".") for item in measure)
        ]
    _merge(patch, more)
    return patch


def _bus(protocol_id: str, lines: tuple[str, ...], **options: Any) -> list[dict[str, Any]]:
    sources = dict(zip(lines, ("CH1", "CH2"), strict=False))
    return [{"enabled": True, "protocol": protocol_id, "options": options, "sources": sources}]


def _message_start(
    level: float, holdoff: float, source: str = "CH1", slope: str = "falling"
) -> dict[str, Any]:
    """Trigger on the first edge after a pause: a hold-off longer than one message finds it."""
    return {"source": source, "slope": slope, "level": level, "holdoff_s": holdoff, "mode": "normal"}


_X10 = {"probe": 10.0}
_XY = {"display": {"xy_mode": True}, "trigger": {"mode": "free"}}

_SCENARIOS = (
    # ---- Basics
    Scenario(
        "Probe compensation",
        "Basics",
        "The scope's own test signal seen through a slightly overcompensated probe.",
        ch1=("probe_comp", {"compensation": 12.0}),
        settings=_view(2e-4, (0.5, -2.0), trigger={"level": 1.0}, measure=("CH1.vamp", "CH1.freq", "CH1.overshoot_pos")),
    ),
    Scenario(
        "RC low pass",
        "Basics",
        "Input and output of an RC low pass at its corner frequency: -3 dB and -45 degrees.",
        pair=("filter", {}),
        settings=_view(2e-4, (1.0, 0.0), (1.0, 0.0), measure=("CH1.vpp", "CH2.vpp", "CH1.phase_rr")),
    ),
    Scenario(
        "Noisy sine",
        "Basics",
        "A small sine in noise, averaged 16 times. HF reject keeps the trigger stable.",
        ch1=("sine_noise", {"amplitude": 0.4, "noise": 0.05}),
        settings=_view(2e-4, (0.1, 0.0), trigger={"coupling": "HF reject"}, acquisition={"mode": "average"}),
    ),
    Scenario(
        "Clipped sine",
        "Basics",
        "14 V peak-peak do not fit the ±5 V input. The marked zones show what the ADC cannot see.",
        ch1=("sine", {"amplitude": 14.0}),
        settings=_view(2e-4, (2.0, 0.0), measure=("CH1.vpp",)),
    ),
    Scenario(
        "RC charging",
        "Basics",
        "Capacitor voltage with a time constant of 1 ms, ready for the time cursors.",
        ch1=("rc", {}),
        settings=_view(
            2e-3, (1.0, -2.0), trigger={"level": 2.0}, cursors={"mode": "time", "t1": 0.0, "t2": 1e-3}
        ),
    ),
    Scenario(
        "Ringing edge",
        "Basics",
        "A square wave with 30 % overshoot that rings at 2 MHz.",
        ch1=("square", {"frequency": 50e3, "overshoot": 30.0}),
        settings=_view(5e-7, (0.5, 0.0), measure=("CH1.overshoot_pos", "CH1.rise_time", "CH1.settling_time")),
    ),
    Scenario(
        "Equivalent-time sampling",
        "Basics",
        "The edges of a 1 MHz square are rebuilt from many periods, finer than 24 MS/s can sample them.",
        ch1=("square", {"frequency": 1_000_237.0, "rise_time": 20e-9}),
        settings=_view(5e-8, (0.5, 0.0), acquisition={"mode": "ets"}),
    ),
    # ---- Signals and spectra
    Scenario(
        "AM transmitter",
        "Signals",
        "100 kHz carrier, 80 % modulated with 1 kHz.",
        ch1=("am", {"depth": 80.0}),
        settings=_view(2e-4, (1.0, 0.0), trigger={"level": 1.6, "holdoff_s": 5e-4}, spectrum={"enabled": True, "start_hz": 90e3, "stop_hz": 110e3}),
    ),
    Scenario(
        "Audio two-tone",
        "Signals",
        "19 kHz and 20 kHz with intermodulation at -40 dBc. The products show up in the spectrum.",
        ch1=("two_tone", {}),
        settings=_view(
            2e-3, (0.5, 0.0), trigger={"level": 1.7, "holdoff_s": 5e-4},
            spectrum={"enabled": True, "window": "blackman-harris", "stop_hz": 50e3},
        ),
    ),
    Scenario(
        "Distorted sine",
        "Signals",
        "1 kHz with 1 % second, 0.5 % third and 0.2 % fifth harmonic: THD is 1.14 %.",
        ch1=("distorted", {"amplitude": 8.0}),
        settings=_view(5e-3, (1.0, 0.0), spectrum={"enabled": True, "stop_hz": 10e3}, measure=("CH1.thd",)),
    ),
    Scenario(
        "Frequency sweep",
        "Signals",
        "100 Hz to 10 kHz in 100 ms, for the spectrogram.",
        ch1=("sweep", {}),
        settings=_view(2e-2, (0.5, 0.0), trigger={"mode": "free"}),
    ),
    Scenario(
        "Music",
        "Signals",
        "Plucked notes, an ordinary audio signal in roll mode.",
        ch1=("audio", {}),
        settings=_view(0.2, (0.5, 0.0), timebase={"roll": "on"}),
    ),
    Scenario(
        "ECG",
        "Signals",
        "Heart beat at 72 per minute in roll mode.",
        ch1=("ecg", {}),
        settings=_view(0.5, (0.2, -1.0), timebase={"roll": "on"}, trigger={"level": 0.6}, measure=("CH1.pulse_rate",)),
    ),
    # ---- Trigger
    Scenario(
        "Rare glitch",
        "Trigger",
        "One 200 ns spike in 1000 clock pulses. The pulse-width trigger catches every one.",
        ch1=("events", {"event": "glitch"}),
        settings=_view(
            1e-5, (1.0, -2.0),
            trigger={"type": "pulse", "slope": "rising", "level": 1.65, "condition": "<", "time_min": 2e-6, "mode": "normal"},
        ),
    ),
    Scenario(
        "Runt pulses",
        "Trigger",
        "One pulse in 100 reaches only 45 % of its height.",
        ch1=("events", {"event": "runt", "every": 100}),
        settings=_view(
            2e-5, (1.0, -2.0),
            trigger={"type": "runt", "slope": "rising", "level": 2.5, "level2": 0.8, "condition": ">", "time_min": 1e-6, "mode": "normal"},
        ),
    ),
    Scenario(
        "Missing pulse",
        "Trigger",
        "One pulse in 100 is missing. The timeout trigger reports the long pause.",
        ch1=("events", {"event": "missing", "every": 100}),
        settings=_view(
            5e-5, (1.0, -2.0),
            trigger={"type": "timeout", "slope": "falling", "level": 1.65, "time_min": 8e-5, "mode": "normal"},
        ),
    ),
    Scenario(
        "Slow edge",
        "Trigger",
        "One edge in 100 takes 25 µs. The slope trigger measures the time between two levels.",
        ch1=("events", {"event": "slow edge", "every": 100}),
        settings=_view(
            1e-5, (1.0, -2.0),
            trigger={"type": "slope", "slope": "rising", "level": 2.97, "level2": 0.33, "condition": ">", "time_min": 5e-6, "mode": "normal"},
        ),
    ),
    Scenario(
        "PRBS eye",
        "Trigger",
        "Random data at 1 Mbit/s with 2 % jitter. Persistence shows the eye, the jitter window measures it.",
        ch1=("prbs", {}),
        settings=_view(2e-7, (0.5, 0.0), trigger={"slope": "either"}, display={"persistence": "phosphor"}),
    ),
    Scenario(
        "PAL video",
        "Trigger",
        "Composite video with grey bars. The diagonal line moves from line to line.",
        ch1=("video", {"standard": "PAL"}),
        settings=_view(1e-5, (0.2, -1.5), position=0.1, trigger={"type": "video", "video_standard": "PAL", "video_line": 100}),
    ),
    Scenario(
        "NTSC video",
        "Trigger",
        "Composite video with grey bars, triggered at the vertical sync of the first field.",
        ch1=("video", {"standard": "NTSC"}),
        settings=_view(1e-4, (0.2, -1.5), trigger={"type": "video", "video_standard": "NTSC", "video_line": -1}),
    ),
    # ---- Power and components
    Scenario(
        "Mains power",
        "Power",
        "230 V through a 200:1 probe and the current of a motor with a rectifier next to it.",
        pair=("mains", {}),
        settings=_view(
            5e-3, (0.5, 0.0), (0.1, 0.0),
            ch1={"probe": 200.0},
            ch2={"unit": "A", "unit_per_volt": 10.0},
            measure=("CH1.vrms", "CH2.vrms", "CH1.freq"),
        ),
    ),
    Scenario(
        "Switching transistor",
        "Power",
        "Drain voltage (x100 probe) and current (1 A/V). Both overlap at the edges: switching loss.",
        pair=("switching", {}),
        settings=_view(
            5e-6, (1.0, 0.0), (0.5, -3.0),
            ch1={"probe": 100.0},
            ch2={"unit": "A"},
            trigger={"level": 200.0, "slope": "falling"},
        ),
    ),
    Scenario(
        "PWM motor drive",
        "Power",
        "20 kHz pulses whose width follows a 50 Hz sine.",
        ch1=("pwm", {}),
        settings=_view(2e-3, (1.0, -2.0), trigger={"level": 1.65}, decoders=_bus("pwm", ("data",))),
    ),
    Scenario(
        "Lissajous",
        "Power",
        "Frequency ratio 2:3 in XY mode.",
        pair=("lissajous", {}),
        settings=_view(5e-4, (1.0, 0.0), (1.0, 0.0), **_XY),
    ),
    Scenario(
        "Zener diode curve",
        "Power",
        "Component tester: voltage in X, current through 1 kOhm in Y.",
        pair=("iv_curve", {"component": "zener"}),
        settings=_view(5e-3, (1.0, 0.0), (1.0, 0.0), ch2={"unit": "A", "unit_per_volt": 1e-3}, **_XY),
    ),
    Scenario(
        "Transistor curves",
        "Power",
        "Collector current against collector voltage for five base currents.",
        pair=("transistor", {}),
        settings=_view(5e-3, (1.0, -3.0), (0.2, -3.0), ch2={"unit": "A", "unit_per_volt": 0.01}, **_XY),
    ),
    # ---- Serial buses
    Scenario(
        "UART 115200",
        "Serial buses",
        "Text at 115200 Bd, 8N1.",
        ch1=("uart", {}),
        settings=_view(2e-4, (1.0, -2.0), position=0.1, trigger=_message_start(1.65, 3e-3), decoders=_bus("uart", ("tx",))),
    ),
    Scenario(
        "UART parity error",
        "Serial buses",
        "The last character has a wrong parity bit. The serial trigger waits for it.",
        ch1=("uart", {"baud": 9600.0, "text": "Temp=21.4\\r\\n", "parity": "even", "interval": 0.05, "fault": True}),
        settings=_view(
            2e-3, (1.0, -2.0), position=0.8,
            trigger={
                "type": "serial", "level": 1.65, "mode": "normal",
                "serial": {"protocol": "uart", "options": {"baud": 9600.0, "parity": "even"}, "event": "parity_error"},
            },
            decoders=_bus("uart", ("tx",), baud=9600.0, parity="even"),
        ),
    ),
    Scenario(
        "I2C sensor",
        "Serial buses",
        "A temperature sensor at address 0x48 with clock stretching, then a device that does not answer.",
        pair=("i2c", {}),
        settings=_view(
            2e-4, (2.0, 1.0), (2.0, -2.0), position=0.1,
            trigger=_message_start(1.65, 5e-3, "CH2"), decoders=_bus("i2c", ("scl", "sda")),
        ),
    ),
    Scenario(
        "SPI flash",
        "Serial buses",
        "Clock and data in mode 0. The pause between messages separates the frames.",
        pair=("spi", {}),
        settings=_view(
            2e-5, (2.0, 1.0), (2.0, -2.0), position=0.1,
            trigger=_message_start(1.65, 3e-4, slope="rising"), decoders=_bus("spi", ("clk", "mosi"), mode=0),
        ),
    ),
    Scenario(
        "CAN bus",
        "Serial buses",
        "Standard, extended and remote frames at 500 kbit/s on CAN_H and CAN_L.",
        pair=("can", {}),
        settings=_view(
            1e-4, (1.0, -2.0), (1.0, -4.0), position=0.1,
            trigger=_message_start(3.0, 2.5e-3, slope="rising"),
            decoders=_bus("can", ("can",), bitrate=500e3, polarity="CAN_H"),
        ),
    ),
    Scenario(
        "LIN bus",
        "Serial buses",
        "A LIN 2.x frame at 19200 Bd on a 12 V bus, seen through a x10 probe.",
        ch1=("lin", {}),
        settings=_view(
            5e-4, (0.5, -1.0), position=0.1, ch1=_X10,
            trigger=_message_start(6.0, 1e-2), decoders=_bus("lin", ("lin",)),
        ),
    ),
    Scenario(
        "1-Wire thermometer",
        "Serial buses",
        "A DS18B20 answers with its serial number and its temperature.",
        ch1=("onewire", {}),
        settings=_view(
            2e-3, (2.0, -1.0), position=0.05, trigger=_message_start(2.5, 2e-2), decoders=_bus("onewire", ("dq",))
        ),
    ),
    Scenario(
        "DMX512",
        "Serial buses",
        "Stage lighting data for 24 channels; the trigger looks for the break.",
        ch1=("dmx", {}),
        settings=_view(
            2e-4, (1.0, -2.0), position=0.15,
            trigger={"type": "pulse", "slope": "falling", "level": 1.65, "condition": ">", "time_min": 88e-6, "mode": "normal"},
            decoders=_bus("dmx512", ("dmx",)),
        ),
    ),
    Scenario(
        "MIDI",
        "Serial buses",
        "Notes from a keyboard at 31250 Bd.",
        ch1=("midi", {}),
        settings=_view(
            2e-4, (1.0, -2.0), position=0.1, trigger=_message_start(1.65, 2e-3), decoders=_bus("midi", ("midi",))
        ),
    ),
    Scenario(
        "Modbus RTU",
        "Serial buses",
        "Request and reply at 19200 Bd, 8E1.",
        ch1=("modbus", {}),
        settings=_view(
            2e-3, (1.0, -2.0), position=0.05, trigger=_message_start(1.65, 3e-2), decoders=_bus("modbus", ("bus",))
        ),
    ),
    Scenario(
        "SENT pressure sensor",
        "Serial buses",
        "Two 12-bit values per message with 3 µs ticks; the trigger looks for the 56-tick sync pulse.",
        ch1=("sent", {}),
        settings=_view(
            1e-4, (1.0, -3.0), position=0.2,
            trigger={"type": "interval", "slope": "falling", "level": 2.5, "condition": "=", "time_min": 168e-6, "mode": "normal"},
            decoders=_bus("sent", ("data",)),
        ),
    ),
    Scenario(
        "Infrared remote (NEC)",
        "Serial buses",
        "One key press and a repeat code at the output of an infrared receiver.",
        ch1=("nec", {}),
        settings=_view(
            1e-2, (1.0, -2.0), position=0.05, trigger=_message_start(1.65, 0.15), decoders=_bus("ir_nec", ("data",))
        ),
    ),
    Scenario(
        "Infrared remote (RC-5)",
        "Serial buses",
        "14 Manchester bits at the output of an infrared receiver.",
        ch1=("rc5", {}),
        settings=_view(
            5e-3, (1.0, -2.0), position=0.1, trigger=_message_start(1.65, 5e-2), decoders=_bus("ir_rc5", ("data",))
        ),
    ),
    Scenario(
        "WS2812 LED strip",
        "Serial buses",
        "Colours for eight LEDs.",
        ch1=("ws2812", {}),
        settings=_view(
            5e-5, (1.0, -2.0), position=0.1,
            trigger=_message_start(1.65, 1e-3, slope="rising"), decoders=_bus("ws2812", ("data",)),
        ),
    ),
    Scenario(
        "Manchester data",
        "Serial buses",
        "Self-clocking data at 100 kbit/s after a preamble.",
        ch1=("manchester", {}),
        settings=_view(
            1e-4, (1.0, -2.0), position=0.1,
            trigger=_message_start(1.65, 1e-3, slope="rising"),
            decoders=_bus("manchester", ("data",), bitrate=100e3),
        ),
    ),
    Scenario(
        "I2S audio",
        "Serial buses",
        "Bit clock and data of a 16-bit stereo stream.",
        pair=("i2s", {}),
        settings=_view(
            2e-5, (2.0, 1.0), (2.0, -2.0), trigger={"level": 1.65}, decoders=_bus("i2s", ("sck", "sd"))
        ),
    ),
    Scenario(
        "Quadrature encoder",
        "Serial buses",
        "A shaft that turns to and fro. The decoder counts the position.",
        pair=("quadrature", {}),
        settings=_view(
            1e-2, (2.0, 1.0), (2.0, -2.0), trigger={"level": 1.65}, decoders=_bus("quadrature", ("a", "b"))
        ),
    ),
    Scenario(
        "PS/2 keyboard",
        "Serial buses",
        "Keys A and B are pressed and released.",
        pair=("ps2", {}),
        settings=_view(
            1e-3, (2.0, 0.0), (2.0, -3.0), position=0.05,
            trigger=_message_start(2.5, 2e-2), decoders=_bus("ps2", ("clk", "data")),
        ),
    ),
    Scenario(
        "DALI lighting",
        "Serial buses",
        "Forward and backward frame on a 16 V bus, seen through a x10 probe.",
        ch1=("dali", {}),
        settings=_view(
            5e-3, (0.5, -1.0), position=0.1, ch1=_X10,
            trigger=_message_start(8.0, 3.5e-2), decoders=_bus("dali", ("data",)),
        ),
    ),
    Scenario(
        "DCC model railway",
        "Serial buses",
        "Speed command for locomotive 3 on the rails, seen through a x10 probe.",
        ch1=("dcc", {}),
        settings=_view(1e-3, (0.5, 0.0), ch1=_X10, decoders=_bus("dcc", ("data",))),
    ),
)  # fmt: skip

#: Name -> scenario, in menu order; ``Scenario.group`` gives the sub-menu.
SCENARIOS: dict[str, Scenario] = {s.name: s for s in _SCENARIOS}
