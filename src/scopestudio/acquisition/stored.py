# SPDX-License-Identifier: GPL-3.0-or-later
"""Finished traces under changed channel settings.

As long as the raw samples of a record exist it is simply made again, see
:meth:`~.engine.AcquisitionEngine.reprocess`.  Older records of the history, records from files and
averages consist of finished traces only.  :func:`follow_settings` works out from those what the
channel settings of today would have made of the same input signal.  Scale, offset, inversion and
time shift are exact.  What is not in the traces any more stays as it was, and a text says so.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ..core.types import (
    CHANNELS,
    ChannelSettings,
    Coupling,
    FilterKind,
    FilterSettings,
    Frame,
    ScopeSettings,
    Trace,
)
from ..dsp.filters import apply_filter, response

_GROUNDED = (
    "The input was grounded when this record was taken, so it holds no signal. Press Run for a new one."
)
_WITHOUT_DC = "This record was taken with AC coupling, so its DC part is not known. Press Run for a new one."
_FILTERED = "The filter that this record was taken with cannot be changed any more. Press Run for a new one."


def follow_settings(frame: Frame, made: ScopeSettings, wanted: ScopeSettings) -> tuple[Frame, dict[str, str]]:
    """``frame``, whose channel traces fit the settings ``made``, as the settings ``wanted`` show it.

    Also returns a text for every channel that could not follow in everything.  ``Frame.settings`` of
    the result tells what its traces really are.  Other traces than channels are left alone.
    """
    traces, problems, real = dict(frame.traces), {}, wanted
    for key in CHANNELS:
        if key not in traces:
            continue
        before, after = made.channel(key), wanted.channel(key)
        if before == after:
            continue
        possible, problem = _possible(before, after)
        if problem:
            problems[key] = problem
            real = wanted.copy() if real is wanted else real
            real.channel(key).coupling, real.channel(key).filter = possible.coupling, possible.filter
        has_relay = made.device.has_ac_mod and before.coupling is Coupling.AC
        traces[key] = _converted(traces[key], before, possible, corrected=has_relay)
    return replace(frame, traces=traces, settings=real), problems


def _possible(made: ChannelSettings, wanted: ChannelSettings) -> tuple[ChannelSettings, str]:
    """``wanted`` with the parts of ``made`` that cannot be undone, and a text if there are any."""
    if wanted.coupling is Coupling.GND:
        return wanted, ""
    if made.coupling is Coupling.GND:
        return replace(wanted, coupling=Coupling.GND), _GROUNDED
    if made.filter.kind is not FilterKind.NONE and _effect(made.filter) != _effect(wanted.filter):
        possible, problem = replace(wanted, filter=made.filter), _FILTERED
    else:
        possible, problem = wanted, ""
    if made.coupling is Coupling.AC and wanted.coupling is Coupling.DC:
        return replace(possible, coupling=Coupling.AC), _WITHOUT_DC
    return possible, problem


def _effect(f: FilterSettings) -> tuple[Any, ...]:
    """The parts of filter settings that make a difference."""
    if f.kind is FilterKind.NONE:
        return (f.kind,)
    low = None if f.kind is FilterKind.LOWPASS else f.low_hz
    high = None if f.kind is FilterKind.HIGHPASS else f.high_hz
    return f.kind, low, high, f.order, f.design, f.zero_phase


def _converted(trace: Trace, made: ChannelSettings, wanted: ChannelSettings, *, corrected: bool) -> Trace:
    """``trace`` rescaled from ``made`` to ``wanted``, which must be possible.

    ``corrected`` tells that a trace with AC coupling contains the zero correction ``user_offset_v``.
    That is so if the hardware did it; in software the mean is removed instead.
    """
    y, low, high = trace.y, trace.y_min, trace.y_max
    changes: dict[str, Any] = {
        "t0": trace.t0 + wanted.deskew_s - made.deskew_s,
        "unit": wanted.unit,
        "label": wanted.label,
    }
    if wanted.coupling is Coupling.GND:
        y = np.zeros_like(y)
        envelope = {} if low is None or high is None else {"y_min": y.copy(), "y_max": y.copy()}
        lsb = trace.lsb * _ratio(made, wanted)
        return replace(trace, y=y, lsb=abs(lsb), clipped_low=False, clipped_high=False, **envelope, **changes)

    ratio = _ratio(made, wanted)
    gain = _dc_gain(made.filter, trace.dt)
    if made.coupling is Coupling.DC and wanted.coupling is Coupling.AC:
        shift = gain * wanted.unit_offset - ratio * _mean(y)
    else:
        shift = wanted.unit_offset - ratio * made.unit_offset
        if made.coupling is Coupling.DC or corrected:
            shift += (wanted.user_offset_v - made.user_offset_v) * wanted.scale
        shift *= gain
    if ratio != 1 or shift != 0:
        y, low, high = (None if x is None else _scaled(x, ratio, shift) for x in (y, low, high))
        changes["lsb"] = trace.lsb * abs(ratio)
        if ratio < 0:
            low, high = high, low
            changes |= {"clipped_low": trace.clipped_high, "clipped_high": trace.clipped_low}
    if made.filter.kind is FilterKind.NONE and wanted.filter.kind is not FilterKind.NONE and len(y):
        # The envelope of the filtered signal cannot be had from that of the unfiltered one.
        y, low, high = np.asarray(apply_filter(y, trace.dt, wanted.filter)), None, None
    return replace(trace, y=y, y_min=low, y_max=high, **changes)


def _ratio(made: ChannelSettings, wanted: ChannelSettings) -> float:
    return wanted.scale / made.scale if made.scale else 1.0


def _scaled(x: np.ndarray, ratio: float, shift: float) -> np.ndarray:
    return (x * ratio + shift).astype(x.dtype if x.dtype.kind == "f" else np.float32)


def _dc_gain(f: FilterSettings, dt: float) -> float:
    """What the filter leaves of a constant level, 0 to 1."""
    return 1.0 if f.kind is FilterKind.NONE else float(abs(response(f, dt, np.zeros(1))[0]))


def _mean(y: np.ndarray) -> float:
    finite = np.isfinite(y)
    return float(np.mean(y, where=finite, dtype=np.float64)) if finite.any() else 0.0
