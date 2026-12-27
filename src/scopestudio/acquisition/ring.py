# SPDX-License-Identifier: GPL-3.0-or-later
"""Sample ring buffer between the device reader thread and the acquisition engine.

Samples are addressed by *absolute index*: the first sample ever appended is 0 and the
index never wraps, so a trigger position stays valid for as long as the data exists.
Storage is one contiguous row per column, which makes the frequent operation (reading a
long run of one channel) a plain memory copy.
"""

from __future__ import annotations

import bisect
import threading
import time
from collections.abc import Sequence

import numpy as np


class DataLost(IndexError):
    """The requested samples were already overwritten or have not arrived yet."""


class RingBuffer:
    """Bounded store for one writer and any number of readers.

    ``channels`` is a column count or a sequence of names, ``capacity`` the number of
    samples kept per column.  The lock only protects the indices: samples are copied
    without it, and a reader that was overtaken by the writer gets :class:`DataLost`
    instead of mixed data.
    """

    def __init__(
        self, channels: int | Sequence[str], capacity: int, *, dtype: np.typing.DTypeLike = np.uint8
    ):
        self.channels = channels if isinstance(channels, int) else len(channels)
        self.capacity = int(capacity)
        if self.channels < 1 or self.capacity < 1:
            raise ValueError("a ring buffer needs at least one channel and one sample")
        self._data = np.empty((self.channels, self.capacity), dtype=dtype)
        self._cond = threading.Condition(threading.Lock())
        self._write_lock = threading.Lock()
        self._first = 0
        self._end = 0
        self._marks: list[int] = []  # ascending indices of samples that do not follow their predecessor
        self._break_pending = False
        self._wakeups = 0

    # -- state -------------------------------------------------------------------------

    @property
    def first(self) -> int:
        """Index of the oldest sample still stored."""
        return self._first

    @property
    def end(self) -> int:
        """Index one past the newest sample."""
        return self._end

    def __len__(self) -> int:
        with self._cond:
            return self._end - self._first

    @property
    def nbytes(self) -> int:
        return self._data.nbytes

    # -- writing -----------------------------------------------------------------------

    def append(self, samples: np.ndarray, discontinuity: bool = False) -> None:
        """Store ``samples`` of shape (n, channels), or (n,) for one channel.

        ``discontinuity`` marks the first of them as not following the stored data.  The
        array is copied and may be reused by the caller afterwards.
        """
        samples = np.asarray(samples)
        if samples.ndim == 1:
            samples = samples[:, None]
        if samples.ndim != 2 or samples.shape[1] != self.channels:
            raise ValueError(f"expected (n, {self.channels}) samples, got {samples.shape}")
        n = len(samples)
        with self._write_lock:
            if n == 0:
                self._break_pending |= discontinuity
                return
            begin = self._end
            new_end = begin + n
            with self._cond:
                # Invalidate before overwriting, so that a concurrent reader notices.
                self._first = max(self._first, new_end - self.capacity)
            keep = samples[max(0, n - self.capacity) :]
            pos = (new_end - len(keep)) % self.capacity
            head = min(len(keep), self.capacity - pos)
            for c in range(self.channels):
                column = keep[:, c]
                self._data[c, pos : pos + head] = column[:head]
                if head < len(keep):
                    self._data[c, : len(keep) - head] = column[head:]
            with self._cond:
                if (discontinuity or self._break_pending) and begin > 0:
                    self._marks.append(begin)
                self._break_pending = False
                self._end = new_end
                stale = bisect.bisect_right(self._marks, self._first)
                if stale:
                    del self._marks[:stale]
                self._cond.notify_all()

    # -- reading -----------------------------------------------------------------------

    def read(self, channel_index: int, start: int, stop: int) -> np.ndarray:
        """Copy of samples ``start <= i < stop`` of one column; raises :class:`DataLost`."""
        return self._copy(slice(channel_index, channel_index + 1), start, stop)[0]

    def read_all(self, start: int, stop: int) -> np.ndarray:
        """Copy of all columns as an array of shape (channels, stop - start)."""
        return self._copy(slice(None), start, stop)

    def _copy(self, columns: slice, start: int, stop: int) -> np.ndarray:
        start, stop = int(start), int(stop)
        self._check(start, stop)
        n = max(0, stop - start)
        pos = start % self.capacity
        head = min(n, self.capacity - pos)
        source = self._data[columns]
        out = np.empty((source.shape[0], n), dtype=self._data.dtype)
        out[:, :head] = source[:, pos : pos + head]
        if head < n:
            out[:, head:] = source[:, : n - head]
        self._check(start, stop)
        return out

    def _check(self, start: int, stop: int) -> None:
        with self._cond:
            if start < self._first or stop > self._end:
                raise DataLost(f"samples {start}..{stop} are outside the buffer {self._first}..{self._end}")

    # -- continuity --------------------------------------------------------------------

    def contiguous_from(self, index: int) -> int:
        """End (exclusive) of the gap-free run of samples that begins at ``index``."""
        with self._cond:
            i = bisect.bisect_right(self._marks, index)
            return self._marks[i] if i < len(self._marks) else self._end

    def contiguous_start(self, index: int) -> int:
        """Oldest stored sample that is connected to sample ``index`` without a gap."""
        with self._cond:
            i = bisect.bisect_right(self._marks, index)
            return max(self._first, self._marks[i - 1]) if i else self._first

    def discontinuities(self, start: int = 0, stop: int | None = None) -> list[int]:
        """Marked sample indices ``start <= i < stop`` that are still stored."""
        with self._cond:
            hi = len(self._marks) if stop is None else bisect.bisect_left(self._marks, stop)
            return self._marks[bisect.bisect_left(self._marks, start) : hi]

    # -- waiting -----------------------------------------------------------------------

    @property
    def wakeups(self) -> int:
        """Number of :meth:`wake` calls so far; see ``ticket`` of :meth:`wait_for`."""
        return self._wakeups

    def wait_for(self, index: int, timeout: float | None = None, *, ticket: int | None = None) -> bool:
        """Block until sample ``index - 1`` has arrived (``end >= index``).

        Returns False after ``timeout`` seconds or as soon as :meth:`wake` is called.
        ``ticket`` is a value of :attr:`wakeups` read earlier: a wake since then counts as
        well, so that no request made between the two calls is slept through.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            if ticket is None:
                ticket = self._wakeups
            while self._end < index:
                if self._wakeups != ticket:
                    return False
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._cond.wait(remaining)
            return True

    def wake(self) -> None:
        """Make every current :meth:`wait_for` return at once."""
        with self._cond:
            self._wakeups += 1
            self._cond.notify_all()
