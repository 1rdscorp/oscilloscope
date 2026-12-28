# SPDX-License-Identifier: GPL-3.0-or-later
"""Video trigger for composite signals of the 625-line (PAL, SECAM) and 525-line (NTSC) systems.

Sync pulses are separated by level: the signal is low-passed to remove the colour carrier,
clamped to the sync tips line by line (so hum and AC coupling do not matter) and sliced half
way between sync tip and blanking level.  Positions are therefore the half-amplitude points
of the leading sync edges, which is the timing reference of ITU-R BT.470-6.  Signals with
positive-going sync are recognised.

Pulse widths tell the three kinds of sync pulses apart: equalising pulses (2.35 us), line
sync (4.7 us) and the broad pulses of the vertical sync (27 us).  Vertical sync starts on a
line boundary in the first (odd) field and in the middle of a line in the second (even) one.
Lines are numbered as in the standards: line 1 starts with the first broad pulse in the
625-line system and with the first equalising pulse, three lines earlier, in the 525-line one.

The field trigger fires at the leading edge of the first broad pulse.  Progressive sources
(240p/288p) send only odd fields.

Faster signals are averaged down to about 4 MS/s first.  Behind the 1 MHz low pass nothing is
lost by that: the edges move by less than 20 ns, and it saves most of the work.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .conditioning import ConditionedSignal, schmitt

ANY_LINE, ODD_FIELD, EVEN_FIELD = 0, -1, -2

_LUMA_CORNER_HZ = 1e6  # passes the sync edges, removes the colour carrier and noise
_ANALYSIS_RATE = 4e6  # samples per second that are enough for the sync edges
# Pulse widths in seconds: limits between equalising, line and broad pulses.
_WIDTHS = np.array((1.0e-6, 3.5e-6, 8.0e-6, 15e-6, 35e-6))
_EQUALISING, _LINE, _BROAD = 1, 2, 4  # intervals of _WIDTHS
_PORCH_DELAY = 4e-6  # from the end of a line sync pulse to the back porch behind the colour burst
_MAX_DT = 1e-6  # an equalising pulse must span at least two samples
_PROBE_LINES = 100  # that tell the polarity of a long record
_CLEAR_SCORE = 0.9
_MIN_SHARE = 0.1  # of the lines in the record that must have a recognisable sync pulse


@dataclass(frozen=True)
class VideoStandard:
    name: str
    line_s: float  # line period, seconds
    lines: int  # per frame (two fields)
    first_broad: int  # half lines from the start of line 1 to the vertical sync of the first field

    @property
    def half_lines(self) -> int:
        """Half lines per frame."""
        return 2 * self.lines


PAL = VideoStandard("PAL", 64e-6, 625, 0)
NTSC = VideoStandard("NTSC", 1.001 / 15750, 525, 6)


def video_standard(name: str) -> VideoStandard:
    return NTSC if name.strip().upper().startswith("NTSC") else PAL


@dataclass
class VideoSync:
    """Sync structure of a piece of composite video; positions in samples."""

    position: np.ndarray  # leading edges of all sync pulses
    kind: np.ndarray
    half_line: np.ndarray  # running count of half lines; even numbers start a line
    vertical: np.ndarray  # indices of the first broad pulse of each vertical sync

    @property
    def line_starts(self) -> np.ndarray:
        return self.position[self.half_line % 2 == 0]

    def fields(self, odd: bool) -> np.ndarray:
        """Starts of the vertical sync of all odd (first) or even (second) fields."""
        v = self.vertical
        return self.position[v[(self.half_line[v] % 2 == 0) == odd]]

    def counted_from(self, start: float) -> bool:
        """Is there a vertical sync before all pulses behind ``start``, to count lines from?"""
        later = np.flatnonzero(self.position >= start)
        return bool(self.vertical.size and later.size and self.vertical[0] <= later[0])

    def line(self, number: int, standard: VideoStandard) -> np.ndarray:
        """Starts of line ``number`` (1 .. 625 or 525).

        Lines are counted from the preceding vertical sync, those at the beginning of the
        record back from the following one.
        """
        if not self.vertical.size or not 1 <= number <= standard.lines:
            return np.empty(0)
        index = np.arange(len(self.position))
        reference = self.vertical[np.maximum(np.searchsorted(self.vertical, index, side="right") - 1, 0)]
        second_field = self.half_line[reference] % 2 == 1
        at_reference = standard.first_broad + np.where(second_field, standard.lines, 0)
        count = (at_reference + self.half_line - self.half_line[reference]) % standard.half_lines
        return self.position[count == 2 * (number - 1)]


def separate_sync(y: np.ndarray, dt: float, standard: VideoStandard) -> VideoSync | None:
    """Find and classify the sync pulses; ``None`` if ``y`` is no composite video signal."""
    if dt > _MAX_DT or len(y) * dt < 3 * standard.line_s:
        return None
    step = max(1, int(1.0 / (dt * _ANALYSIS_RATE) * (1 + 1e-9)))
    if step > 1:
        sync = _separate_sync(_averaged(y, step), step * dt, standard)
        if sync is not None:
            sync.position = sync.position * step + 0.5 * (step - 1)
        return sync
    return _separate_sync(y, dt, standard)


def _averaged(y: np.ndarray, step: int) -> np.ndarray:
    """Means of ``step`` consecutive samples; an incomplete last group is dropped."""
    count = len(y) // step
    y = np.asarray(y)[: count * step]
    total = y[0::step].astype(np.result_type(y.dtype, np.float32))
    for k in range(1, step):
        total += y[k::step]
    return total / step


def _separate_sync(y: np.ndarray, dt: float, standard: VideoStandard) -> VideoSync | None:
    luma = ConditionedSignal.lowpass(y, dt, min(_LUMA_CORNER_HZ, 0.25 / dt)).read(0, len(y))
    good = np.isfinite(luma)
    if not good.all():
        if not good.any():
            return None
        luma = np.where(good, luma, np.median(luma[good]))
    polarities = [luma, -luma]
    probe = round(_PROBE_LINES * standard.line_s / dt)
    if len(luma) > 4 * probe:
        scores = [_sync_pulses(z[:probe], dt, standard)[0] for z in polarities]
        if max(scores) > _CLEAR_SCORE:
            polarities = [polarities[int(np.argmax(scores))]]
    candidates = (_sync_pulses(z, dt, standard) for z in polarities)
    score, position, kind = max(candidates, key=lambda c: c[0])
    return _count_half_lines(position, kind, dt, standard) if score >= 0.5 else None


def _sync_pulses(z: np.ndarray, dt: float, standard: VideoStandard) -> tuple[float, np.ndarray, np.ndarray]:
    """``(score, leading edges, kinds)`` for negative-going sync.

    The score is the share of line sync pulses that follow another one after whole lines.
    """
    nothing = 0.0, np.empty(0), np.empty(0, np.int64)
    z = z - _sync_tips(z, round(standard.line_s / dt))
    white = float(np.percentile(z[:: max(1, len(z) // 100_000)], 99.0))
    if not white > 0:
        return nothing
    # First cut: 15 % is half the sync height in a white picture, still in the sync in a black one.
    starts, stops = _low_pulses(z, 0.15 * white, 0.1 * white)
    # Cut near the tip, a line sync pulse may look as short as an equalising one.
    short = np.isin(np.digitize((stops - starts) * dt, _WIDTHS), (_EQUALISING, _LINE))
    if np.count_nonzero(short) < 2:
        return nothing
    porch = np.minimum((stops[short] + _PORCH_DELAY / dt).astype(np.int64), len(z) - 1)
    middle = (0.5 * (starts[short] + stops[short])).astype(np.int64)
    tip, blanking = float(np.median(z[middle])), float(np.median(z[porch]))
    if not blanking > tip:
        return nothing
    starts, stops = _low_pulses(z, 0.5 * (tip + blanking), 0.5 * (blanking - tip))
    kind = np.digitize((stops - starts) * dt, _WIDTHS)
    keep = np.isin(kind, (_EQUALISING, _LINE, _BROAD))
    starts, kind = starts[keep], kind[keep]
    distance = np.diff(starts[kind == _LINE]) * dt / standard.line_s
    # A few pulses of noise among hundreds of lines may have whole distances by chance.
    if distance.size < max(2, _MIN_SHARE * len(z) * dt / standard.line_s):
        return nothing
    whole = np.abs(distance - np.rint(distance)) < np.clip(0.03 * distance, 0.03, 0.1)
    return float(np.mean(whole & (distance > 0.5))), starts, kind


def _low_pulses(z: np.ndarray, level: float, hysteresis: float) -> tuple[np.ndarray, np.ndarray]:
    initial, edges, _ = schmitt(z, level, hysteresis)
    edges = edges[0 if initial else 1 :]
    return edges[: len(edges) // 2 * 2 : 2], edges[1::2]


def _sync_tips(z: np.ndarray, line: int) -> np.ndarray:
    """Level of the sync tips along ``z``: the minimum of every line, joined linearly."""
    count = len(z) // line
    tips = z[: count * line].reshape(count, line).min(axis=1)
    return np.interp(np.arange(len(z)), (np.arange(count) + 0.5) * line, tips)


def _count_half_lines(
    position: np.ndarray, kind: np.ndarray, dt: float, standard: VideoStandard
) -> VideoSync:
    line = position[kind == _LINE]
    distance = np.diff(line)
    nominal = standard.line_s / dt
    single = distance[np.abs(distance / nominal - 1.0) < 0.03]
    half = 0.5 * (float(np.median(single)) if single.size else nominal)
    # Drop pulses that are not on the grid of half lines around the nearest line sync pulse.
    nearest = line[np.clip(np.searchsorted(line, position), 0, len(line) - 1)]
    offset = (position - nearest) / half
    keep = np.abs(offset - np.rint(offset)) < 0.2
    position, kind = position[keep], kind[keep]
    half_line = np.concatenate(([0], np.cumsum(np.rint(np.diff(position) / half).astype(np.int64))))
    fresh = np.diff(half_line, prepend=-1) > 0  # a disturbed pulse may have been counted twice
    position, kind, half_line = position[fresh], kind[fresh], half_line[fresh]
    # Line sync pulses start lines by definition, which fixes the parity of the count.
    half_line += int(np.median(half_line[kind == _LINE] % 2))
    broad = kind == _BROAD
    first = np.flatnonzero(broad[1:] & ~broad[:-1]) + 1
    confirmed = first[first + 2 < len(broad)]
    confirmed = confirmed[broad[confirmed + 1] & broad[confirmed + 2]]
    return VideoSync(position, kind, half_line, confirmed)


def video_search(
    signal: ConditionedSignal, dt: float, standard_name: str, line: int, start: int
) -> tuple[Callable[[int], np.ndarray], int]:
    """Prepare a video trigger search; see ``_prepare`` in :mod:`.engine`.

    ``line``: 0 any line, -1 odd field, -2 even field, n line n.  Only the video around the
    searched part is looked at: some lines on both sides for the pulse structure, and if lines have
    to be counted, a whole field before it, or behind it if there is no vertical sync before.
    """
    standard = video_standard(standard_name)
    few_lines = 20 * standard.line_s / dt
    field = 0.5 * standard.lines * standard.line_s / dt
    before = few_lines + field if line > 0 else few_lines
    span = few_lines if line == ANY_LINE else field

    def evaluate(end: int) -> np.ndarray:
        a, b = max(0, int(start - before)), min(signal.size, int(end + few_lines) + 1)
        sync = separate_sync(signal.read(a, b), dt, standard)
        if line > 0 and b < signal.size and sync is not None and not sync.counted_from(start - a):
            b = min(signal.size, int(end + few_lines + field) + 1)
            sync = separate_sync(signal.read(a, b), dt, standard)
        if sync is None:
            return np.empty(0)
        if line == ANY_LINE:
            hits = sync.line_starts
        elif line < 0:
            hits = sync.fields(odd=line == ODD_FIELD)
        else:
            hits = sync.line(line, standard)
        return hits + a

    return evaluate, int(span) + 1
