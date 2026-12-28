# SPDX-License-Identifier: GPL-3.0-or-later
"""Data logger: measured values at a fixed interval, from seconds to months.

One CSV row per interval::

    Local time,Elapsed (s),Unix time (s),Frequency CH1 (Hz),RMS CH2 (V),Alarms
    2026-03-01 12:00:01.000,1.000,1772362801.000,1000.02,3.31,

Local time is what people and spreadsheets read; the Unix time stays unambiguous when the
clock changes to or from summer time.  Elapsed time comes from a monotonic clock, so setting
the PC clock does not bend it.  Rows are due at multiples of the interval after the start:
nothing accumulates, and rows missed during sleep of the PC are left out, not repeated.

A log may consist of several files: ``name.csv``, ``name_002.csv`` ...  The comment line
``# Log: name, part 2`` tells them from other files whose names only look alike.
"""

from __future__ import annotations

import errno
import itertools
import logging
import math
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import date, datetime
from os.path import normcase
from pathlib import Path
from typing import IO, NamedTuple

import numpy as np

from .. import APP_NAME, __version__
from .exporters import quote_cell
from .paths import FileError, read_error, write_error

log = logging.getLogger(__name__)

AGGREGATES = ("last", "mean", "min", "max")
CONDITIONS = ("above", "below", "inside", "outside")
SEPARATORS = (",", ";", "\t", "|")

_FIXED = ("Local time", "Elapsed (s)", "Unix time (s)")
_ALARM_COLUMN = "Alarms"
#: Rows kept in memory while the file cannot be written, e.g. a network drive is away.
_MAX_PENDING = 200_000
#: Longest pause in seconds between attempts to write to a file that cannot be written.
_MAX_RETRY = 60.0


@dataclass(frozen=True)
class Column:
    """A logged quantity.  ``name`` is the key in :meth:`MeasurementLogger.update`."""

    name: str
    unit: str = ""

    @property
    def title(self) -> str:
        return f"{self.name} ({self.unit})" if self.unit else self.name


@dataclass(frozen=True)
class Limit:
    """Alarm condition for one column.

    ``above`` compares with ``high``, ``below`` with ``low``; ``inside`` and ``outside`` use
    both.  The alarm ends only when the value has returned by more than ``hysteresis``, and
    starts only after the condition held for ``delay_s`` seconds.
    """

    column: str
    condition: str
    low: float = -math.inf
    high: float = math.inf
    hysteresis: float = 0.0
    delay_s: float = 0.0

    def __post_init__(self) -> None:
        if self.condition not in CONDITIONS:
            raise ValueError(f"unknown condition {self.condition!r}")
        if math.isnan(self.low) or math.isnan(self.high) or self.low > self.high:
            raise ValueError("the lower limit must not be greater than the upper one")
        if not self.hysteresis >= 0 or not self.delay_s >= 0:
            raise ValueError("hysteresis and delay must not be negative")

    def violated(self, value: float, active: bool = False) -> bool:
        """Is ``value`` an alarm?  An ``active`` alarm is held within the hysteresis."""
        margin = self.hysteresis if active else 0.0
        above, below = value > self.high - margin, value < self.low + margin
        if self.condition == "above":
            return above
        if self.condition == "below":
            return below
        if self.condition == "outside":
            return above or below
        return self.low - margin <= value <= self.high + margin

    def __str__(self) -> str:
        bounds = {"above": f"{self.high:g}", "below": f"{self.low:g}"}
        return f"{self.column} {self.condition} {bounds.get(self.condition, f'{self.low:g}..{self.high:g}')}"


@dataclass(frozen=True)
class AlarmEvent:
    limit: Limit
    active: bool  # True = the alarm began, False = it ended
    value: float
    time: float  # Unix time


@dataclass(frozen=True)
class LogSeries:
    """Newest rows for a trend graph, oldest first."""

    unix_time: np.ndarray
    elapsed: np.ndarray  # seconds
    values: dict[str, np.ndarray]


class _Row(NamedTuple):
    day: date
    data: bytes


class _Stamp(NamedTuple):
    elapsed: float
    unix: float


class _LimitState:
    def __init__(self, limit: Limit) -> None:
        self.limit = limit
        self.active = False
        self.since: float | None = None  # monotonic time at which the condition became true
        self.count = 0
        self.seen = False  # active at any time since the last row

    def feed(self, value: float, now: float) -> bool:
        """Returns True if the alarm began or ended.  nan (not measurable) changes nothing."""
        if math.isnan(value):
            return False
        if not self.limit.violated(value, self.active):
            self.since = None
            changed, self.active = self.active, False
            return changed
        if self.since is None:
            self.since = now
        if self.active or now - self.since < self.limit.delay_s:
            return False
        self.active = self.seen = True
        self.count += 1
        return True


class MeasurementLogger:
    """Logs named values to CSV and keeps the newest rows in memory.

    :meth:`update` takes new values at any rate, from any thread.  Every ``interval_s`` one
    row is written with the ``aggregate`` (last, mean, min, max) of the values that arrived
    since the previous row; a column without a new value stays empty.  Call :meth:`start` to
    let threads of the logger produce and write the rows, or :meth:`poll` regularly.  With
    ``interval_s=0`` every update is a row, which a thread of the logger writes.

    If ``path`` is a log that was begun under this name and has the same columns, it is continued
    after repairing a line that a crash cut off; otherwise a new file ``name_002.csv`` is started.
    A new file is also started every ``rotate_bytes`` or, with ``rotate_daily``, for every day;
    with ``keep_files`` the oldest files of this log are deleted.

    Rows reach the disk after at most ``flush_s`` seconds.  :meth:`update` never waits for the
    disk.  While the file cannot be written the rows are kept in memory, :attr:`error` tells
    why, and the attempts become rarer, down to one per minute.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        columns: Sequence[Column | str],
        *,
        interval_s: float = 1.0,
        aggregate: str = "last",
        limits: Sequence[Limit] = (),
        on_alarm: Callable[[AlarmEvent], None] | None = None,
        separator: str = ",",
        decimal: str = ".",
        append: bool = True,
        flush_s: float = 5.0,
        rotate_bytes: int = 0,
        rotate_daily: bool = False,
        keep_files: int = 0,
        ring: int = 86_400,
        note: str = "",
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.columns = tuple(c if isinstance(c, Column) else Column(c) for c in columns)
        names = [c.name for c in self.columns]
        if not names or len(set(names)) != len(names):
            raise ValueError("the logger needs at least one column, and their names must differ")
        if aggregate not in AGGREGATES:
            raise ValueError(f"unknown aggregate {aggregate!r}")
        unknown = [limit.column for limit in limits if limit.column not in names]
        if unknown:
            raise ValueError(f"limit for unknown column {unknown[0]!r}")
        if separator not in SEPARATORS or decimal not in (".", ",") or separator == decimal:
            raise ValueError("unusable combination of separator and decimal sign")
        if not interval_s >= 0 or not math.isfinite(interval_s):
            raise ValueError("the interval must not be negative")
        self.interval_s, self.aggregate = float(interval_s), aggregate
        self.on_alarm = on_alarm
        self.separator, self.decimal = separator, decimal
        self.flush_s, self.note = flush_s, note
        self.rotate_bytes, self.rotate_daily, self.keep_files = rotate_bytes, rotate_daily, keep_files
        self._clock, self._monotonic = clock, monotonic
        # Guards values, limits and rows in memory, and is only ever held for a moment.
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)  # the threads have a new reason to wake up
        # Held during all work with files.  Never ask for it while holding the other one.
        self._io = threading.Lock()
        self._index = {name: i for i, name in enumerate(names)}
        self._limits = [_LimitState(limit) for limit in limits]
        self._last = np.full(len(names), np.nan)
        self._sum = np.zeros(len(names))
        self._count = np.zeros(len(names), np.int64)
        self._low = np.full(len(names), np.inf)
        self._high = np.full(len(names), -np.inf)
        self._ring = np.full((max(1, ring), 2 + len(names)), np.nan)
        self._rows = 0
        self._pending: deque[_Row] = deque()  # not in the file yet
        self._lost_rows = 0
        self.error = ""  # why rows could not be written; empty when all is well
        self._closing = self._closed = False
        self._threads: dict[str, threading.Thread] = {}

        self.base_path = Path(path)
        if not self.base_path.suffix:
            self.base_path = self.base_path.with_suffix(".csv")
        self._path = self.base_path
        self._part = 0  # number of the file at ``_path``
        self._file_bytes = 0
        self._file_day: date | None = None  # of the last row in the file; None if there is no row
        self._torn: tuple[Path, int] | None = None  # a failed write left something behind this position
        stamps = self._open(append)
        self._start_unix = clock()
        self._start = monotonic()
        self._offset = 0.0
        if stamps is not None:
            first, last = stamps
            # Behind the last row, even if the PC clock was set back since then.
            self._offset = max(first.elapsed + self._start_unix - first.unix, last.elapsed + 0.001)
        self._due = 1  # rows are due at start + k * interval
        self._next_write = self._start + flush_s
        self._retry = 0.0  # present pause between attempts; 0 = the last one was successful

    # -- files -------------------------------------------------------------------------------

    @property
    def path(self) -> Path:
        """The file that is being written."""
        return self._path

    def files(self) -> list[Path]:
        """All existing files of this log, oldest first."""
        return [path for _, path in self._parts()]

    def _parts(self) -> list[tuple[int, Path]]:
        """Number and path of the files of this log.  Other files are never written or deleted."""
        stem, suffix = (re.escape(normcase(x)) for x in (self.base_path.stem, self.base_path.suffix))
        pattern = re.compile(rf"{stem}(?:_(\d{{3,}}))?{suffix}")
        found = []
        for entry in self.base_path.parent.iterdir():
            if m := pattern.fullmatch(normcase(entry.name)):
                part = int(m.group(1) or 1)
                if normcase(self._path_of(part).name) == normcase(entry.name) and self._is_part(entry, part):
                    found.append((part, entry))
        return sorted(found)

    def _path_of(self, part: int) -> Path:
        base = self.base_path
        return base if part == 1 else base.with_name(f"{base.stem}_{part:03d}{base.suffix}")

    def _identity(self, part: int) -> str:
        name = self.base_path.stem.encode(errors="replace").decode()
        return f"Log: {' '.join(name.split())}, part {part}"

    def _is_part(self, path: Path, part: int) -> bool:
        """Does the header say so?  A similar name proves nothing."""
        try:
            if not path.is_file():
                return False
            with open(path, "rb") as stream:
                head = stream.read(8192)
        except OSError as error:
            log.debug("%s cannot be read: %s", path.name, error)
            return False
        lines = head.decode("utf-8-sig", errors="replace").splitlines()
        comments = itertools.takewhile(lambda line: line.startswith("#"), lines)
        return normcase(f"# {self._identity(part)}") in map(normcase, comments)

    @property
    def _titles(self) -> str:
        titles = [*_FIXED, *(c.title for c in self.columns)]
        if self._limits:
            titles.append(_ALARM_COLUMN)
        return self.separator.join(quote_cell(t, self.separator) for t in titles)

    def _open(self, append: bool) -> tuple[_Stamp, _Stamp] | None:
        """Continue the newest file, or begin a new one.  Returns the first and last row that are there."""
        try:
            parts = self._parts()
            if parts and append:
                self._part, self._path = parts[-1]
                try:
                    known, stamps = self._continue()
                except OSError as error:
                    raise read_error(self._path, error) from error
                if known:
                    return stamps
            self._new_file()
        except OSError as error:
            raise write_error(self._path, error) from error
        return None

    def _continue(self) -> tuple[bool, tuple[_Stamp, _Stamp] | None]:
        """Repair the file.  Returns whether it is the same table, and its first and last row if any."""
        with open(self._path, "r+b") as stream:
            head = stream.read(65536).decode("utf-8-sig", errors="replace")
            lines = head.split("\r\n")
            row = next((i for i, line in enumerate(lines) if line and not line.startswith("#")), None)
            if row is None or lines[row] != self._titles or row + 1 >= len(lines):
                return False, None
            # After a power failure the last line may be incomplete or consist of zero bytes.
            size = position = stream.seek(0, os.SEEK_END)
            found = -1
            while found < 0:  # ends at the latest at the title row
                position = max(0, position - 65536)
                stream.seek(position)
                found = stream.read(65538).rfind(b"\r\n")
            keep = position + found + 2
            if keep < size:
                log.warning("%s: %d bytes of an incomplete row were removed", self._path.name, size - keep)
                stream.truncate(keep)
            self._file_bytes = keep
            position = max(0, keep - 65538)
            stream.seek(position)
            tail = stream.read(keep - 2 - position)
        last_line = tail.rpartition(b"\r\n")[2].decode(errors="replace")
        if last_line == self._titles:
            return True, None
        self._file_day = datetime.fromtimestamp(self._clock()).date()
        last = self._stamp(last_line)
        if last is None:
            return True, None
        with suppress(OverflowError, OSError, ValueError):
            self._file_day = datetime.fromtimestamp(last.unix).date()
        first = self._stamp(lines[row + 1]) if row + 2 < len(lines) else None
        return True, (first or last, last)

    def _stamp(self, line: str) -> _Stamp | None:
        """Elapsed and Unix time of a row, None if they cannot be read."""
        try:
            elapsed, unix = (float(c.replace(self.decimal, ".")) for c in line.split(self.separator)[1:3])
        except ValueError:
            return None
        return _Stamp(elapsed, unix) if math.isfinite(elapsed) and math.isfinite(unix) else None

    def _header(self) -> bytes:
        zone = datetime.fromtimestamp(self._clock()).astimezone().strftime("%z")
        interval = f"{self.interval_s:g} s" if self.interval_s else "every acquisition"
        comments = [
            f"{APP_NAME} {__version__} measurement log",
            self._identity(self._part),
            f"UTC offset at the start of this file: {zone[:3]}:{zone[3:]}",
            f"Interval: {interval}, value: {self.aggregate}",
            *(f"Alarm: {state.limit}" for state in self._limits),
            *(f"Note: {line}" for line in self.note.splitlines() if line.strip()),
        ]
        text = "".join(f"# {' '.join(c.split())}\r\n" for c in comments) + self._titles + "\r\n"
        return text.encode("utf-8-sig", errors="replace")

    def _new_file(self) -> None:
        """Begin the next file of the log.  If that fails, nothing has changed."""
        parts = self._parts() if self.keep_files > 0 or not self._part else []
        part = max([self._part, *(number for number, _ in parts)]) + 1
        while os.path.lexists(self._path_of(part)):
            part += 1
        previous = self._path, self._part
        self._path, self._part = self._path_of(part), part
        created = False
        try:
            data = self._header()
            with open(self._path, "xb", buffering=0) as stream:
                created = True
                _write_all(stream, data)
        except OSError:
            if created:
                with suppress(OSError):
                    self._path.unlink()
            if previous[1]:
                self._path, self._part = previous
            raise
        self._file_bytes, self._file_day = len(data), None
        if self.keep_files > 0:
            for _, old in [*parts, (part, self._path)][: -self.keep_files]:
                try:
                    old.unlink()
                except OSError as error:
                    log.warning("%s cannot be deleted: %s", old.name, error)

    def _write_pending(self, sync: bool = False) -> None:
        """Write the rows in memory to the file.  ``_lock`` must not be held: this may take long."""
        with self._io:
            with self._lock:
                rows, self._pending = self._pending, deque()
            if not rows:
                return
            failure: OSError | None = None
            try:
                while rows:
                    day = self._file_day
                    if day is not None and self._begins_file(rows[0], day, self._file_bytes):
                        self._new_file()
                    batch = self._batch(rows)
                    self._append(b"".join(row.data for row in batch), sync)
                    self._file_day = batch[-1].day
                    for _ in batch:
                        rows.popleft()
            except OSError as error:
                failure = error
            except Exception as error:
                log.exception("writing the log failed")
                failure = OSError(str(error))
            finally:
                with self._changed:
                    self._pending.extendleft(reversed(rows))
                    self._drop_surplus()
                    self._written(failure)
                    self._changed.notify_all()

    def _begins_file(self, row: _Row, day: date, size: int) -> bool:
        """Does a new file begin with ``row``?  The present one has ``size`` bytes and ends with ``day``."""
        return (self.rotate_daily and row.day != day) or 0 < self.rotate_bytes <= size

    def _batch(self, rows: Iterable[_Row]) -> list[_Row]:
        """The first of ``rows``, up to the one at which a new file begins."""
        batch: list[_Row] = []
        size = self._file_bytes
        for row in rows:
            if batch and self._begins_file(row, batch[-1].day, size):
                break
            batch.append(row)
            size += len(row.data)
        return batch

    def _append(self, data: bytes, sync: bool) -> None:
        """Add ``data`` to the file completely or, if that raises OSError, not at all."""
        self._cut_off()
        position = None
        try:
            # The file is opened anew each time, so that it can be copied, or even moved.
            # Without a buffer nothing is left that closing the file would write.
            with open(self._path, "ab", buffering=0) as stream:
                position = stream.tell()
                if position == 0:
                    data = self._header() + data
                _write_all(stream, data)
                if sync:
                    os.fsync(stream.fileno())
        except OSError:
            if position is not None:
                self._torn = self._path, position
                with suppress(OSError):
                    self._cut_off()
            raise
        self._file_bytes = position + len(data)

    def _cut_off(self) -> None:
        """Remove what a failed write left in the file: no half rows, and no duplicates after a retry."""
        if self._torn is not None:
            path, position = self._torn
            with suppress(FileNotFoundError), open(path, "r+b", buffering=0) as stream:
                if stream.seek(0, os.SEEK_END) > position:
                    stream.truncate(position)
            self._torn = None

    def _written(self, failure: OSError | None) -> None:
        """Note the result of an attempt to write, and when to make the next one."""
        now = self._monotonic()
        if failure is None:
            self.error, self._retry, self._next_write = "", 0.0, now + self.flush_s
            return
        message = str(write_error(self._path, failure))
        if message != self.error:
            log.warning("log rows are kept in memory: %s", message)
        self.error = message
        if now >= self._next_write:  # an extra attempt by flush() does not delay the next one
            pause = 2 * self._retry or max(self.flush_s, 1.0)
            self._retry = min(pause, max(self.flush_s, _MAX_RETRY))
            self._next_write = now + self._retry

    def _drop_surplus(self) -> None:
        while len(self._pending) > _MAX_PENDING:
            self._pending.popleft()
            self._lost_rows += 1

    # -- values --------------------------------------------------------------------------------

    def update(self, values: Mapping[str, float]) -> None:
        """New values by column name; unknown names are ignored and nan means "not measurable"."""
        events = []
        with self._lock:
            if self._closed:
                return
            now = self._monotonic()
            for name, value in values.items():
                index = self._index.get(name)
                if index is None or value is None:
                    continue
                value = float(value)
                if math.isfinite(value):
                    self._last[index] = value
                    self._sum[index] += value
                    self._count[index] += 1
                    self._low[index] = min(self._low[index], value)
                    self._high[index] = max(self._high[index], value)
                for state in self._limits:
                    if state.limit.column == name and state.feed(value, now):
                        events.append(AlarmEvent(state.limit, state.active, value, self._clock()))
            if self.interval_s == 0:
                self._row(now)
                self._start_thread("logger", self._write_time, self._write_pending)
        self._report(events)

    def poll(self) -> bool:
        """Write a row if one is due.  Returns True if it was."""
        due = self._produce()
        with self._lock:
            write = not self._closed and self._monotonic() >= self._write_time()
        if write:
            self._write_pending()
        return due

    def _produce(self) -> bool:
        """Put a row into memory if one is due."""
        with self._lock:
            now = self._monotonic()
            if self._closed or self.interval_s == 0:
                return False
            position = (now - self._start) / self.interval_s
            if position < self._due - 1e-9:
                return False
            # The nominal time, unless rows were missed.
            self._due = math.floor(position + 1e-9) + 1
            self._row(now)
            return True

    def _row_time(self) -> float:
        """Monotonic time of the next row."""
        return self._start + self._due * self.interval_s

    def _write_time(self) -> float:
        """Monotonic time at which the rows in memory have to be written."""
        return self._next_write if self._pending else math.inf

    def _aggregated(self) -> np.ndarray:
        used = self._count > 0
        if self.aggregate == "mean":
            values = np.divide(self._sum, self._count, out=np.full(len(used), np.nan), where=used)
        else:
            values = {"last": self._last, "min": self._low, "max": self._high}[self.aggregate].copy()
        values[~used] = np.nan
        self._sum[:], self._count[:] = 0.0, 0
        self._low[:], self._high[:] = np.inf, -np.inf
        return values

    def _row(self, now: float) -> None:
        unix = self._clock()
        elapsed = self._offset + now - self._start
        values = self._aggregated()
        self._ring[self._rows % len(self._ring)] = (unix, elapsed, *values)
        self._rows += 1
        moment = datetime.fromtimestamp(unix)
        numbers = [f"{elapsed:.3f}", f"{unix:.3f}"]
        numbers += [f"{v:.10g}" if math.isfinite(v) else "" for v in values.tolist()]
        if self.decimal != ".":
            numbers = [n.replace(".", self.decimal) for n in numbers]
        cells = [moment.isoformat(sep=" ", timespec="milliseconds"), *numbers]
        if self._limits:
            alarms = "; ".join(str(s.limit) for s in self._limits if s.active or s.seen)
            cells.append(quote_cell(alarms, self.separator))
            for state in self._limits:
                state.seen = state.active
        text = self.separator.join(cells) + "\r\n"
        self._pending.append(_Row(moment.date(), text.encode(errors="replace")))
        self._drop_surplus()
        if len(self._pending) == 1:
            self._changed.notify_all()

    def _report(self, events: Sequence[AlarmEvent]) -> None:
        """Callbacks run outside the lock, so that they may use the logger."""
        for event in events:
            log.info("alarm %s: %s (%g)", "on" if event.active else "off", event.limit, event.value)
            if self.on_alarm is not None:
                try:
                    self.on_alarm(event)
                except Exception:
                    log.exception("the alarm callback failed")

    # -- state ---------------------------------------------------------------------------------

    @property
    def rows(self) -> int:
        """Rows produced since the logger was created."""
        return self._rows

    @property
    def lost_rows(self) -> int:
        """Rows discarded because the file could not be written for a very long time, or on closing."""
        return self._lost_rows

    @property
    def elapsed(self) -> float:
        """Seconds since the start of the log."""
        return self._offset + self._monotonic() - self._start

    @property
    def active_alarms(self) -> list[Limit]:
        with self._lock:
            return [s.limit for s in self._limits if s.active]

    @property
    def alarm_counts(self) -> list[tuple[Limit, int]]:
        """How often every alarm began."""
        with self._lock:
            return [(s.limit, s.count) for s in self._limits]

    def series(self, last: int | None = None) -> LogSeries:
        """Copy of the newest rows, at most ``last`` of them."""
        with self._lock:
            size = len(self._ring)
            count = min(self._rows, size) if last is None else min(self._rows, size, max(0, last))
            order = (np.arange(self._rows - count, self._rows)) % size
            data = self._ring[order]
        values = {c.name: data[:, 2 + i].copy() for i, c in enumerate(self.columns)}
        return LogSeries(data[:, 0].copy(), data[:, 1].copy(), values)

    # -- running -------------------------------------------------------------------------------

    def start(self) -> None:
        """Produce and write rows from threads of the logger until :meth:`close`."""
        if self.interval_s == 0:
            raise ValueError("a logger without interval writes a row at every update")
        self._start_thread("logger rows", self._row_time, self._produce)
        self._start_thread("logger", self._write_time, self._write_pending)

    def _start_thread(self, name: str, due: Callable[[], float], work: Callable[[], object]) -> None:
        with self._lock:
            if name in self._threads or self._closing:
                return
            thread = threading.Thread(target=self._loop, args=(due, work), name=name, daemon=True)
            self._threads[name] = thread
            thread.start()

    def _loop(self, due: Callable[[], float], work: Callable[[], object]) -> None:
        """Call ``work`` at the monotonic time that ``due`` tells, again and again."""
        while True:
            with self._changed:
                if self._closing:
                    return
                wait = due() - self._monotonic()
                if wait > 0:
                    self._changed.wait(min(max(wait, 0.001), 60.0))
                    continue
            try:
                work()
            except Exception:
                log.exception("a log row was lost")

    def flush(self) -> None:
        """Write everything to the disk now.  Raises FileError if that is impossible."""
        self._write_pending(sync=True)
        with self._lock:
            if self.error and self._pending:
                raise FileError(self.error, "The rows are kept in memory; the logger tries again.")

    def close(self) -> None:
        """Write a last row with the values since the previous one, then all pending rows.

        If they cannot be written even now they are lost: see :attr:`error` and :attr:`lost_rows`.
        """
        with self._changed:
            self._closing = True
            self._changed.notify_all()
        for thread in self._threads.values():
            if thread is not threading.current_thread():
                thread.join()
        with self._lock:
            if self._closed:
                return
            if self.interval_s > 0 and self._count.any():
                self._row(self._monotonic())
            self._closed = True
        self._write_pending(sync=True)
        with self._lock:
            if self._pending:
                self.error += f" Rows lost: {len(self._pending)}."
                log.error("%s", self.error)
                self._lost_rows += len(self._pending)
                self._pending.clear()

    def __enter__(self) -> MeasurementLogger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _write_all(stream: IO[bytes], data: bytes) -> None:
    """Write to an unbuffered file, which may take only a part at a time."""
    rest = memoryview(data)
    while rest:
        count = stream.write(rest)
        if not count:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        rest = rest[count:]
