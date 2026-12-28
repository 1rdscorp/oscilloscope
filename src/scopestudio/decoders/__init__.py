# SPDX-License-Identifier: GPL-3.0-or-later
"""Protocol decoders.  Importing this package fills :data:`REGISTRY`."""

from __future__ import annotations

import importlib
import logging
import math
from collections.abc import Iterable, Mapping
from typing import Any

from scopestudio.core.types import DecoderSettings, Trace
from scopestudio.decoders.base import REGISTRY, Annotation, Decoder, Line, LogicSignal, Option, register
from scopestudio.decoders.logic import (
    auto_threshold,
    clean_options,
    estimate_baud,
    levels_missing,
    to_logic,
)

__all__ = [
    "MODULES",
    "REGISTRY",
    "Annotation",
    "Decoder",
    "DecoderSettings",
    "Line",
    "LogicSignal",
    "Option",
    "annotation_rows",
    "assign_sources",
    "auto_threshold",
    "check_decoder",
    "clean_options",
    "create_decoder",
    "decoder_list",
    "estimate_baud",
    "register",
    "run_decoder",
    "to_logic",
]

_log = logging.getLogger(__name__)

#: One module per protocol family.  PyInstaller cannot see these imports, so its spec file
#: has to list them as hidden imports.
MODULES = (
    "uart", "i2c", "spi", "can", "lin", "onewire", "midi", "dmx512", "modbus",
    "i2s", "manchester", "sent", "ir", "ws2812", "pwm", "dali", "dcc", "ps2", "quadrature", "parallel2",
)  # fmt: skip

for _module in MODULES:
    _full_name = f"{__name__}.{_module}"
    try:
        importlib.import_module(_full_name)
    except ModuleNotFoundError as exc:
        if exc.name != _full_name:
            raise
        _log.warning("decoder module %s is not installed", _module)

_BASE_ROWS = ("bits", "data", "frame", "warning")


def decoder_list() -> list[type[Decoder]]:
    """All decoders sorted by name, for menus."""
    return sorted(REGISTRY.values(), key=lambda cls: cls.name.lower())


def create_decoder(protocol: str, options: Mapping[str, Any] | None = None) -> Decoder:
    """Instance of ``protocol`` with ``options`` coerced to their allowed values."""
    try:
        cls = REGISTRY[protocol]
    except KeyError:
        raise ValueError(f"Unknown protocol {protocol!r}") from None
    return cls(**clean_options(cls.options, options or {}))


def assign_sources(protocol: str, available: Iterable[str]) -> dict[str, str]:
    """Default line to channel assignment: required lines first, one channel per line."""
    lines = sorted(REGISTRY[protocol].lines, key=lambda line: line.optional)
    channels = list(available)
    if all(line.optional for line in lines):
        lines = lines[:1]
    return {line.key: channel for line, channel in zip(lines, channels, strict=False)}


def _sources(settings: DecoderSettings, available: Iterable[str]) -> dict[str, str]:
    used = {k: v for k, v in settings.sources.items() if v}
    return used or assign_sources(settings.protocol, available)


def check_decoder(settings: DecoderSettings, available: Iterable[str] | Mapping[str, Trace]) -> str:
    """Why ``settings`` cannot run with the ``available`` traces, "" if they can.

    Names are enough to check the wiring.  With the traces themselves the logic levels are checked
    as well.  The message is meant for the user.
    """
    problem = _wiring_problem(settings, available)
    if problem or not isinstance(available, Mapping):
        return problem
    cls = REGISTRY[settings.protocol]
    sources = _sources(settings, available)
    wired = {line: sources[line.key] for line in cls.lines if sources.get(line.key)}
    without = [line for line, channel in wired.items() if _no_levels(settings, channel, available[channel])]
    optional = [line for line in wired if line.optional]
    # A line that the decoder can do without does not stop the others.
    if any(not line.optional for line in without) or (optional and all(line in without for line in optional)):
        channels = " and ".join(dict.fromkeys(wired[line] for line in without))
        return f"{cls.name}: no two logic levels found on {channels}, set the threshold by hand"
    return ""


def _no_levels(settings: DecoderSettings, channel: str, trace: Any) -> bool:
    threshold = settings.thresholds.get(channel)
    if not isinstance(trace, Trace) or (threshold is not None and math.isfinite(threshold)):
        return False
    return levels_missing(trace.y, trace.lsb)


def _wiring_problem(settings: DecoderSettings, available: Iterable[str]) -> str:
    cls = REGISTRY.get(settings.protocol)
    if cls is None:
        return f"Unknown protocol {settings.protocol!r}"
    names = list(available)
    sources = _sources(settings, names)
    for line in cls.lines:
        source = sources.get(line.key)
        if source and source not in names:
            return f"{cls.name}: {line.label} is assigned to {source}, which is switched off"
        if not source and not line.optional:
            return f"{cls.name}: {line.label} has no channel"
    if not any(sources.get(line.key) for line in cls.lines):
        return f"{cls.name}: no channel assigned"
    return ""


def run_decoder(settings: DecoderSettings, traces: Mapping[str, Trace]) -> list[Annotation]:
    """Digitise the source traces and decode them.

    Returns an empty list if the decoder is disabled or cannot run; :func:`check_decoder`
    tells the reason.  Empty ``sources`` use :func:`assign_sources`.
    """
    if not settings.enabled or _wiring_problem(settings, traces):
        return []
    decoder = create_decoder(settings.protocol, settings.options)
    # On an inverted line the level between the frames is the low one.
    released_high = not decoder.opt.get("inverted", False)
    logic: dict[str, LogicSignal] = {}
    signals: dict[str, LogicSignal] = {}
    known = {line.key for line in REGISTRY[settings.protocol].lines}
    for key, channel in _sources(settings, traces).items():
        if key not in known:
            continue
        if channel not in logic:
            logic[channel] = to_logic(
                traces[channel], settings.thresholds.get(channel), released_high=released_high
            )
        signals[key] = logic[channel]
    return decoder.decode(signals)


def annotation_rows(annotations: Iterable[Annotation]) -> list[str]:
    """Row names in display order.

    Decoders with a second data line put it on rows like ``"data/rx"``; these follow the
    four basic rows bits, data, frame and warning of the first line.
    """

    def order(row: str) -> tuple[str, int, str]:
        base, _, line = row.partition("/")
        return line, _BASE_ROWS.index(base) if base in _BASE_ROWS else len(_BASE_ROWS), base

    return sorted({a.row for a in annotations}, key=order)
