# SPDX-License-Identifier: GPL-3.0-or-later
"""Data logger: measured values at a fixed interval, from seconds to months.

One CSV row per interval::

    Local time,Elapsed (s),Unix time (s),Frequency CH1 (Hz),RMS CH2 (V),Alarms
    2026-03-01 12:00:01.000,1.000,1772362801.000,1000.02,3.31,

Local time is what people and spreadsheets read; the Unix time stays unambiguous when the
clock changes to or from summer time.  Elapsed time comes from a monotonic clock, so setting
the PC clock does not bend it.  Rows are due at multiples of the interval after the start:
nothing accumulates, and rows missed during sleep of the PC are left out, not repeated.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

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
    let a thread of the logger write the rows, or :meth:`poll` regularly.  With
    ``interval_s=0`` every update is a row.

    If ``path`` exists and has the same columns, the log is continued after repairing a line
    that a crash cut off; otherwise a new file ``name_002.csv`` is started.  A new file is
    also started every ``rotate_bytes`` or, with ``rotate_daily``, at midnight; with
    ``keep_files`` the oldest files of this log are deleted.

    Rows reach the disk after at most ``flush_s`` seconds.  While the file cannot be written
    they are kept in memory and :attr:`error` tells why.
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
        self._lock = threading.RLock()
        self._index = {name: i for i, name in enumerate(names)}
        self._limits = [_LimitState(limit) for limit in limits]
        self._last = np.full(len(names), np.nan)
        self._sum = np.zeros(len(names))
        self._count = np.zeros(len(names), np.int64)
        self._low = np.full(len(names), np.inf)
        self._high = np.full(len(names), -np.inf)
        self._ring = np.full((max(1, ring), 2 + len(names)), np.nan)
        self._rows = 0
        self._pending: deque[str] = deque(maxlen=_MAX_PENDING)
        self._lost_rows = 0
        self._file_bytes = 0
        self.error = ""  # why rows could not be written; empty when all is well
        self._closed = False
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

        self.base_path = Path(path)
        if not self.base_path.suffix:
            self.base_path = self.base_path.with_suffix(".csv")
        started = self._open(append)
        self._start_unix = clock()
        self._start = monotonic()
        # A continued log goes on counting from its first row.
        self._offset = max(0.0, self._start_unix - started) if started is not None else 0.0
        self._due = 1  # rows are due at start + k * interval
        self._flushed = self._start
        self._day = datetime.fromtimestamp(self._start_unix).date()

    # -- files -------------------------------------------------------------------------------

    @property
    def path(self) -> Path:
        """The file that is being written."""
        return self._path

    def files(self) -> list[Path]:
        """All existing files of this log, oldest first."""
        pattern = re.compile(
            re.escape(self.base_path.stem) + r"(?:_(\d{3,}))?" + re.escape(self.base_path.suffix)
        )
        found = []
        for entry in self.base_path.parent.iterdir():
            if (m := pattern.fullmatch(entry.name)) and entry.is_file():
                found.append((int(m.group(1) or 1), entry))
        return [entry for _, entry in sorted(found)]

    @property
    def _titles(self) -> str:
        titles = [*_FIXED, *(c.title for c in self.columns)]
        if self._limits:
            titles.append(_ALARM_COLUMN)
        return self.separator.join(quote_cell(t, self.separator) for t in titles)

    def _open(self, append: bool) -> float | None:
        """Continue the newest file, or begin a new one.  Returns the Unix time of its first row."""
        try:
            existing = self.files()
            self._path = existing[-1] if existing else self.base_path
            if existing and append:
                try:
                    started = self._continue(self._path)
                except OSError as error:
                    raise read_error(self._path, error) from error
                if started is not None:
                    return started
            if existing:
                self._path = self._next_path()
            self._write_header()
        except OSError as error:
            raise write_error(self._path, error) from error
        return None

    def _continue(self, path: Path) -> float | None:
        """Repair ``path`` and return the Unix time of its first row; None if it is another table."""
        with open(path, "r+b") as stream:
            head = stream.read(65536).decode("utf-8-sig", errors="replace")
            lines = head.split("\r\n")
            row = next((i for i, line in enumerate(lines) if line and not line.startswith("#")), None)
            if row is None or lines[row] != self._titles or row + 1 >= len(lines):
                return None
            # After a power failure the last line may be incomplete or consist of zero bytes.
            size = position = stream.seek(0, os.SEEK_END)
            found = -1
            while found < 0:  # ends at the latest at the title row
                position = max(0, position - 65536)
                stream.seek(position)
                found = stream.read(65538).rfind(b"\r\n")
            keep = position + found + 2
            if keep < size:
                log.warning("%s: %d bytes of an incomplete row were removed", path.name, size - keep)
                stream.truncate(keep)
            self._file_bytes = keep
        if row + 1 < len(lines) and lines[row + 1]:
            cells = lines[row + 1].split(self.separator)
            try:
                return float(cells[2].replace(self.decimal, "."))
            except (IndexError, ValueError):
                pass
        return self._clock()

    def _next_path(self) -> Path:
        numbers = [int(m.group(1)) for f in self.files() if (m := re.search(r"_(\d{3,})$", f.stem))]
        number = max([1, *numbers]) + 1
        return self.base_path.with_name(f"{self.base_path.stem}_{number:03d}{self.base_path.suffix}")

    def _write_header(self) -> None:
        zone = datetime.fromtimestamp(self._clock()).astimezone().strftime("%z")
        interval = f"{self.interval_s:g} s" if self.interval_s else "every acquisition"
        comments = [
            f"{APP_NAME} {__version__} measurement log",
            f"UTC offset at the start of this file: {zone[:3]}:{zone[3:]}",
            f"Interval: {interval}, value: {self.aggregate}",
            *(f"Alarm: {state.limit}" for state in self._limits),
            *(f"Note: {line}" for line in self.note.splitlines() if line.strip()),
        ]
        text = "".join(f"# {' '.join(c.split())}\r\n" for c in comments) + self._titles + "\r\n"
        data = text.encode("utf-8-sig")
        with open(self._path, "xb") as stream:
            stream.write(data)
        self._file_bytes = len(data)

    def _rotate(self) -> None:
        self._write_pending()
        if self.error:
            return  # stay with the old file until its rows are safe
        previous = self._path
        try:
            self._path = self._next_path()
            self._write_header()
        except OSError as error:
            self._path = previous
            self._fail(error)
            return
        if self.keep_files > 0:
            for old in self.files()[: -self.keep_files]:
                try:
                    old.unlink()
                except OSError as error:
                    log.warning("%s cannot be deleted: %s", old.name, error)

    def _fail(self, error: OSError) -> None:
        message = str(write_error(self._path, error))
        if message != self.error:
            log.warning("log rows are kept in memory: %s", message)
        self.error = message

    def _write_pending(self, sync: bool = False) -> None:
        self._flushed = self._monotonic()
        if not self._pending:
            return
        data = "".join(self._pending).encode()
        try:
            # The file is opened anew each time, so that it can be copied, or even moved.
            with open(self._path, "ab") as stream:
                position = stream.tell()
                try:
                    stream.write(data)
                    stream.flush()
                    if sync:
                        os.fsync(stream.fileno())
                except OSError:
                    stream.truncate(position)  # no half rows and no duplicates after a retry
                    raise
        except OSError as error:
            self._fail(error)
            return
        self._pending.clear()
        self._file_bytes += len(data)
        self.error = ""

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
        self._report(events)

    def poll(self) -> bool:
        """Write a row if one is due.  Returns True if it was."""
        with self._lock:
            now = self._monotonic()
            if self._closed or self.interval_s == 0:
                return False
            position = (now - self._start) / self.interval_s
            due = position >= self._due - 1e-9
            if due:
                # The nominal time, unless rows were missed.
                self._due = math.floor(position + 1e-9) + 1
                self._row(now)
            elif self._pending and now - self._flushed >= self.flush_s:
                self._write_pending()
            return due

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
        if self.rotate_daily and moment.date() != self._day:
            self._rotate()
        self._day = moment.date()
        if len(self._pending) == self._pending.maxlen:
            self._lost_rows += 1
        self._pending.append(self.separator.join(cells) + "\r\n")
        if now - self._flushed >= self.flush_s:
            self._write_pending()
        if self.rotate_bytes > 0 and self._file_bytes + sum(map(len, self._pending)) >= self.rotate_bytes:
            self._rotate()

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
        """Rows discarded because the file could not be written for a very long time."""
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
        """Write rows from a thread of the logger until :meth:`close`."""
        if self.interval_s == 0:
            raise ValueError("a logger without interval writes a row at every update")
        if self._thread is None and not self._closed:
            self._thread = threading.Thread(target=self._loop, name="logger", daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while not self._closed:
            with self._lock:
                wait = self._start + self._due * self.interval_s - self._monotonic()
                if self._pending:
                    wait = min(wait, self._flushed + self.flush_s - self._monotonic())
            if self._wake.wait(min(max(wait, 0.001), 60.0)):
                return
            try:
                self.poll()
            except Exception:
                log.exception("a log row was lost")

    def flush(self) -> None:
        """Write everything to the disk now.  Raises FileError if that is impossible."""
        with self._lock:
            self._write_pending(sync=True)
            if self.error and self._pending:
                raise FileError(self.error, "The rows are kept in memory; the logger tries again.")

    def close(self) -> None:
        """Write a last row with the values since the previous one, then all pending rows."""
        self._wake.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join()
        with self._lock:
            if self._closed:
                return
            if self.interval_s > 0 and self._count.any():
                self._row(self._monotonic())
            self._closed = True
            self._write_pending(sync=True)

    def __enter__(self) -> MeasurementLogger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
