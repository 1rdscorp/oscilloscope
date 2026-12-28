# SPDX-License-Identifier: GPL-3.0-or-later
"""Waveform history: the most recent frames, bounded by count and by memory."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Iterator

from ..core.types import Frame


def frame_bytes(frame: Frame) -> int:
    """Memory held by the sample arrays of ``frame``."""
    return sum(
        array.nbytes
        for trace in frame.traces.values()
        for array in (trace.y, trace.y_min, trace.y_max)
        if array is not None
    )


class FrameHistory:
    """Thread-safe list of past frames, oldest first.

    Frames are kept by reference and must be treated as immutable.  The newest frame is
    always kept, even if it alone exceeds ``max_bytes``, and so are the other segments of the
    segmented acquisition it belongs to.
    """

    def __init__(self, depth: int = 200, max_bytes: int = 256 * 1024 * 1024) -> None:
        self._lock = threading.Lock()
        self._frames: deque[tuple[Frame, int]] = deque()
        self._depth = max(1, int(depth))
        self._max_bytes = max(1, int(max_bytes))
        self._bytes = 0

    @property
    def depth(self) -> int:
        return self._depth

    @depth.setter
    def depth(self, value: int) -> None:
        with self._lock:
            self._depth = max(1, int(value))
            self._trim()

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @max_bytes.setter
    def max_bytes(self, value: int) -> None:
        with self._lock:
            self._max_bytes = max(1, int(value))
            self._trim()

    @property
    def nbytes(self) -> int:
        return self._bytes

    def add(self, frame: Frame) -> None:
        size = frame_bytes(frame)
        with self._lock:
            self._frames.append((frame, size))
            self._bytes += size
            self._trim()

    def _trim(self) -> None:
        if not self._frames:
            return
        newest = self._frames[-1][0]
        together = 1 + (newest.segment if newest.segments > 1 else 0)
        while len(self._frames) > together and (
            len(self._frames) > self._depth or self._bytes > self._max_bytes
        ):
            self._bytes -= self._frames.popleft()[1]

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
            self._bytes = 0

    def snapshot(self) -> list[Frame]:
        """All frames, oldest first, as a list that later additions do not change."""
        with self._lock:
            return [frame for frame, _ in self._frames]

    def __len__(self) -> int:
        return len(self._frames)

    def __iter__(self) -> Iterator[Frame]:
        return iter(self.snapshot())

    def __getitem__(self, index: int | slice) -> Frame | list[Frame]:
        if isinstance(index, slice):
            return self.snapshot()[index]
        with self._lock:
            return self._frames[index][0]

    def find(
        self, predicate: Callable[[Frame], bool], start: int = 0, *, reverse: bool = False
    ) -> int | None:
        """Index of the first frame at or after ``start`` that satisfies ``predicate``.

        With ``reverse`` the search runs from ``start`` towards older frames; a negative
        ``start`` counts from the newest frame.
        """
        frames = self.snapshot()
        if start < 0:
            start += len(frames)
        order = range(min(start, len(frames) - 1), -1, -1) if reverse else range(max(start, 0), len(frames))
        return next((i for i in order if predicate(frames[i])), None)

    def search(self, predicate: Callable[[Frame], bool]) -> list[int]:
        """Indices of all frames that satisfy ``predicate``, oldest first."""
        return [i for i, frame in enumerate(self.snapshot()) if predicate(frame)]
