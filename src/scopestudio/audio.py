# SPDX-License-Identifier: GPL-3.0-or-later
"""Sine output through the sound card, the signal source of the frequency-response measurement.

The library behind it (PortAudio) is loaded when it is needed for the first time: a PC without any
sound hardware must still be able to run the program.  Every failure is an :class:`AudioError` with
a text for the user.
"""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np

from .dsp.bode import ToneGenerator

log = logging.getLogger(__name__)

#: Windows lists every output once per driver model.  WASAPI has full device names and the shortest path.
_PREFERRED_HOST_API = "Windows WASAPI"
#: Highest usable frequency as a part of the sample rate; the converter's filter starts above it.
_USABLE_BAND = 0.45


class AudioError(Exception):
    """A problem with the sound output; message and hint can be shown to the user as they are."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.hint = hint


@dataclass(frozen=True)
class OutputDevice:
    index: int  # PortAudio's number, changes when devices come and go
    name: str  # stable, stored in the settings
    channels: int
    sample_rate: float
    is_default: bool = False

    @property
    def max_frequency(self) -> float:
        return _USABLE_BAND * self.sample_rate


def _load() -> ModuleType:
    try:
        import sounddevice
    except (ImportError, OSError) as error:  # OSError: the PortAudio library itself is missing
        log.info("no sound output: %s", error)
        raise AudioError(
            "The sound output cannot be used: the PortAudio library is missing.",
            "Install the program again, or use an external generator.",
        ) from error
    except Exception as error:  # sounddevice.PortAudioError, which cannot be imported in this case
        log.info("no sound output: %s", error)
        raise AudioError(
            "This computer has no working sound output.",
            "Connect or switch on a sound device, or use an external generator.",
        ) from error
    return sounddevice


def output_devices(*, rescan: bool = False) -> list[OutputDevice]:
    """All sound outputs, the default one first.  Empty if the PC has none.

    ``rescan`` also finds devices that were plugged in after the first call.  It must not be used
    while a tone is playing.  Raises AudioError if the sound system cannot be asked.
    """
    sd = _load()
    try:
        if rescan:
            # PortAudio reads the device list only when it starts.
            sd._terminate()
            sd._initialize()
        devices, host_apis = list(sd.query_devices()), list(sd.query_hostapis())
    except sd.PortAudioError as error:
        raise AudioError(f"The sound outputs cannot be listed: {_reason(error)}.") from error
    usable = [i for i, d in enumerate(devices) if d["max_output_channels"] > 0]
    preferred = [i for i in usable if host_apis[devices[i]["hostapi"]]["name"] == _PREFERRED_HOST_API]
    usable = preferred or usable
    defaults = {api["default_output_device"] for api in host_apis}
    found = [
        OutputDevice(
            index=i,
            name=str(devices[i]["name"]),
            channels=int(devices[i]["max_output_channels"]),
            sample_rate=float(devices[i]["default_samplerate"]),
            is_default=i in defaults,
        )
        for i in usable
    ]
    return sorted(found, key=lambda d: not d.is_default)


def find_device(name: str = "") -> OutputDevice:
    """The output called ``name``, or the default one for "".  Raises AudioError."""
    devices = output_devices()
    if not devices:
        raise AudioError(
            "This PC has no sound output.",
            "Connect a sound card, headphones or a USB audio adapter and scan again, "
            "or use an external generator.",
        )
    if not name:
        return devices[0]
    for device in devices:
        if device.name == name:
            return device
    raise AudioError(f'The sound output "{name}" is not connected.', "Connect it or choose another output.")


class ToneOutput:
    """A sine on all channels of a sound output until :meth:`close`.

    Frequency and level may change at any time without clicks.  Use it as a context manager::

        with ToneOutput() as tone:
            tone.set(1000.0, 0.5)
    """

    def __init__(self, device: str = "") -> None:
        sd = _load()
        self.device = find_device(device)
        self.generator = ToneGenerator(self.device.sample_rate)
        self.underflows = 0  # how often the PC was too late; every one is a gap in the tone
        try:
            self._stream: Any = sd.OutputStream(
                device=self.device.index,
                samplerate=self.device.sample_rate,
                channels=min(2, self.device.channels),
                dtype="float32",
                callback=self._fill,
            )
            self._stream.start()
        except (sd.PortAudioError, ValueError) as error:
            raise AudioError(
                f'The sound output "{self.device.name}" cannot be started: {_reason(error)}.',
                "Close other programs that use it, or choose another output.",
            ) from error

    def _fill(self, out: np.ndarray, frames: int, _time: Any, status: Any) -> None:
        """PortAudio callback, runs on its thread."""
        if status and status.output_underflow:
            self.underflows += 1
        out[:] = self.generator.next_block(frames)[:, None]

    @property
    def playing(self) -> bool:
        """False after :meth:`close` and when the device was unplugged."""
        return self._stream is not None and bool(self._stream.active)

    @property
    def max_frequency(self) -> float:
        return self.device.max_frequency

    @property
    def latency(self) -> float:
        """Seconds until a change of the tone reaches the output."""
        return float(self._stream.latency) if self._stream is not None else 0.0

    def set(self, frequency: float, amplitude: float) -> None:
        """New tone; ``amplitude`` relative to full scale.  Raises AudioError if it cannot be produced."""
        if not self.playing:
            raise AudioError(
                f'The sound output "{self.device.name}" has stopped.', "Was it unplugged? Connect it again."
            )
        if frequency > self.max_frequency:
            raise AudioError(
                f'"{self.device.name}" reaches {self.max_frequency / 1000:.4g} kHz only.',
                "Lower the stop frequency, or choose a higher sample rate in the sound settings of the PC.",
            )
        self.generator.set(frequency, amplitude)

    def close(self) -> None:
        """Fade out and release the device.  Safe to call twice."""
        stream, self._stream = self._stream, None
        if stream is None:
            return
        self.generator.stop()
        deadline = time.monotonic() + 0.3
        while stream.active and not self.generator.silent and time.monotonic() < deadline:
            time.sleep(0.005)
        # The device may be gone; there is nothing left to do about it then.
        with contextlib.suppress(_load().PortAudioError):
            stream.stop()
            stream.close()

    def __enter__(self) -> ToneOutput:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _reason(error: Exception) -> str:
    """PortAudio's own words without its error number."""
    text = str(error).split(" [PaErrorCode")[0].strip().rstrip(".")
    return text or type(error).__name__
