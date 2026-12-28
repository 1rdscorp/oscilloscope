# SPDX-License-Identifier: GPL-3.0-or-later
"""Serial trigger: fires on an element that a protocol decoder found.

The whole record is decoded with the decoder that also draws the annotations, so the scope
triggers on exactly what the user sees.  START, STOP and other beginnings fire at their edge,
i.e. at the start of the annotation; everything with content fires at its end, which is the
moment at which the content is known.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.types import DecoderSettings, SerialTriggerSettings, Trace, TriggerSettings
from .conditioning import ConditionedSignal

if TYPE_CHECKING:
    from ..decoders.base import Annotation

_INSTANTS = frozenset({"start", "restart", "sof", "stop"})


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _decoder_settings(s: TriggerSettings, available: Mapping[str, Any]) -> DecoderSettings | None:
    """Translate the trigger settings; ``None`` if the protocol is unknown.

    Without an explicit wiring the first line of the decoder is the trigger source, and its next lines
    take the other channels in order.
    """
    from ..decoders import REGISTRY, assign_sources

    if s.serial.protocol not in REGISTRY:
        return None
    options = _mapping(s.serial.options)
    sources = {str(k): str(v) for k, v in s.serial.sources.items() if v}
    thresholds = {
        str(k): float(v)
        for k, v in s.serial.thresholds.items()
        if isinstance(v, int | float) and math.isfinite(v)
    }
    if not sources:
        others = sorted(key for key in available if key != s.source)
        sources = assign_sources(s.serial.protocol, [s.source, *others])
    return DecoderSettings(
        protocol=s.serial.protocol, options=options, sources=sources, thresholds=thresholds
    )


def _fires_at_start(serial: SerialTriggerSettings) -> bool:
    """Does the event mark an instant, such as "Start of frame", rather than some content?"""
    from ..decoders import REGISTRY

    label = REGISTRY[serial.protocol].trigger_events.get(serial.event, "")
    return serial.event in _INSTANTS or "start" in label.lower()


def matches(annotation: Annotation, serial: SerialTriggerSettings) -> bool:
    """Does the annotation satisfy the trigger?  The event ``"error"`` accepts any error."""
    if annotation.kind != serial.event and not (serial.event == "error" and annotation.error):
        return False
    if serial.value < 0:
        return True
    return annotation.value is not None and not (annotation.value ^ serial.value) & serial.mask


def serial_search(
    signals: Mapping[str, ConditionedSignal | None],
    dt: float,
    s: TriggerSettings,
    *,
    lsb: Mapping[str, float] | None = None,
) -> Callable[[int], np.ndarray] | None:
    """Prepare a serial trigger search; see ``_Evaluate`` in :mod:`.engine`.

    ``lsb`` is the size of an ADC step per channel, in channel units.  With it the decoder tells a
    small signal from the noise of an idle line in the same way as for the annotations on screen.
    """
    settings = _decoder_settings(s, signals)
    if settings is None:
        return None
    found: list[np.ndarray] = []

    def evaluate(_end: int) -> np.ndarray:
        # Decoding only the first part would be faster, but automatic bit rates and
        # thresholds need all the data, and a frame cut in half looks like an error.
        if not found:
            found.append(_decode(signals, dt, settings, s.serial, lsb or {}))
        return found[0]

    return evaluate


def _decode(
    signals: Mapping[str, ConditionedSignal | None],
    dt: float,
    settings: DecoderSettings,
    serial: SerialTriggerSettings,
    lsb: Mapping[str, float],
) -> np.ndarray:
    from ..decoders import run_decoder

    traces = {
        key: Trace(key, signal.read(0, signal.size), dt, lsb=lsb.get(key, 0.0))
        for key, signal in signals.items()
        if signal is not None and key in settings.sources.values()
    }
    at_start = _fires_at_start(serial)
    times = [a.t_start if at_start else a.t_stop for a in run_decoder(settings, traces) if matches(a, serial)]
    # Different lines or rows may report the same instant twice.
    return np.unique(np.asarray(times, dtype=np.float64)) / dt
