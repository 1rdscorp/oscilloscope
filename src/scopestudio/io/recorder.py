# SPDX-License-Identifier: GPL-3.0-or-later
"""Gapless recording of the raw sample stream to disk, and reading of files of any size.

:class:`StreamRecorder` is a tap on the device's reader thread: it copies each block into a
bounded queue and returns, its own thread writes.  :class:`RecordingReader` maps the file
into memory, so that opening and viewing a recording of 10**9 samples takes no longer than
a short one.

File layout (``.s6rec``, little-endian, append-only)::

    file header   magic, length, CRC-32, JSON (versions, time, device, settings)
    chunk ...     48-byte header with CRC-32, then the payload
      JSON        one per acquisition set-up: rate, channels, ranges, zero and volts per count
      samples     marks | uint8 samples, channels interleaved | minimum and maximum per 256 samples
      scaling     JSON: probe factor, unit and so on of the channels, whenever the user has changed them
      table       position of all chunks, written on closing
    trailer       offset of the table, magic

Samples are addressed by their index in the *part* (all chunks of one set-up).  A *mark*
says at which index the data do not follow what came before, and at what time they start.
Without table and trailer, i.e. after a crash or a power failure, the reader finds the
chunks by walking over their headers; at most the last seconds are lost.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import shutil
import struct
import threading
import time
import zlib
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .. import APP_NAME, __version__
from ..acquisition.planner import AcquisitionPlan
from ..acquisition.processing import ChannelScale, apply_channel, to_volts
from ..core.types import CHANNELS, Coupling, FilterKind, Frame, ScopeSettings, Trace, to_dict
from ..core.units import format_si
from ..device.base import RANGES, Calibration, DeviceInfo
from .paths import FileError, largest_file, read_error, write_cause, write_error
from .session import dump_json, local_time, settings_from_json

log = logging.getLogger(__name__)

SUFFIX = ".s6rec"
MAGIC = b"S6REC\r\n\x1a"
END_MAGIC = b"S6END\r\n\x1a"
FORMAT_VERSION = 1

#: Samples per entry of the stored overview, and the step between levels of the pyramid.
BUCKET = 256
LEVEL_STEP = 16

_FILE_HEADER = struct.Struct("<8sII")  # magic, JSON length, CRC-32 of the JSON
_CHUNK = struct.Struct("<4sHHIIQQQII")  # magic, kind, channels, part, marks, first, samples, payload, CRCs
_TRAILER = struct.Struct("<Q8s")
_CHUNK_MAGIC = b"S6CK"
_JSON, _SAMPLES, _TABLE, _SCALING = 1, 2, 3, 4  # a reader ignores kinds that it does not know
#: Channel settings that say what the codes of the converter mean.  They may be corrected later.
SCALING = ("probe", "unit", "unit_per_volt", "unit_offset", "user_offset_v", "invert")

_MARK = np.dtype([("index", "<u8"), ("time", "<f8"), ("lost", "<u8"), ("flags", "<u4")])
_ROW = np.dtype(
    [("offset", "<u8"), ("kind", "<u4"), ("part", "<u4"), ("marks", "<u4"),
     ("first", "<u8"), ("samples", "<u8"), ("payload", "<u8")]
)  # fmt: skip

#: Mark flags: why the data do not continue.
START, INTERRUPTED, QUEUE_FULL = 1, 2, 4
#: A crash can damage what was written after the last flush to the disk; this much is checked.
_CHECK_BYTES = 256 * 1024**2
#: Largest number of samples that is turned into a trace at once.
MAX_TRACE = 16 * 1024 * 1024


# --------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------


def _part_info(plan: AcquisitionPlan, calibration: Calibration) -> dict[str, Any]:
    """What the reader has to know about an acquisition set-up."""
    scales = {}
    for channel in plan.channels:
        scale = ChannelScale.of(calibration, channel, plan.range_of(channel), plan.sample_rate)
        scales[channel] = {"zero": scale.zero, "volts_per_count": scale.volts_per_count}
    return {
        "sample_rate": plan.sample_rate,
        "channels": list(plan.channels),
        "ranges": {channel: plan.range_of(channel) for channel in plan.channels},
        "hardware_ac": {channel: plan.hardware_ac(channel) for channel in plan.channels},
        "block": plan.block,
        "scales": scales,
    }


def _scaling_of(settings: ScopeSettings) -> dict[str, dict[str, Any]]:
    return {c: {name: getattr(settings.channel(c), name) for name in SCALING} for c in CHANNELS}


def _extremes(samples: np.ndarray) -> np.ndarray:
    """Minimum and maximum of every ``BUCKET`` samples, shape (entries, 2, channels)."""
    count, channels = samples.shape
    whole = count // BUCKET
    out = np.empty((-(-count // BUCKET), 2, channels), np.uint8)
    for c in range(channels):
        column = samples[:, c].copy()  # contiguous data are reduced many times faster
        blocks = column[: whole * BUCKET].reshape(whole, BUCKET)
        out[:whole, 0, c], out[:whole, 1, c] = blocks.min(axis=1), blocks.max(axis=1)
        if whole < len(out):
            rest = column[whole * BUCKET :]
            out[whole, 0, c], out[whole, 1, c] = rest.min(), rest.max()
    return out


class RecordingWriter:
    """Writes the file format; not thread-safe.  :class:`StreamRecorder` adds queue and limits."""

    def __init__(self, path: str | os.PathLike[str], header: Mapping[str, Any], chunk_bytes: int = 4 << 20):
        self.path = Path(path)
        self.chunk_bytes = max(chunk_bytes, 4 * BUCKET)
        text = dump_json({"format": "scopestudio-recording", "version": FORMAT_VERSION, **header}).encode()
        try:
            self._file = open(self.path, "wb")
            self._file.write(_FILE_HEADER.pack(MAGIC, len(text), zlib.crc32(text)) + text)
            self._file.flush()
        except OSError as error:
            raise write_error(self.path, error) from error
        self.position = _FILE_HEADER.size + len(text)  # bytes of complete chunks
        self._rows: list[tuple[int, ...]] = []
        self._part = -1
        self._channels = 0
        self._buffer = np.empty((0, 0), np.uint8)
        self._fill = 0
        self._written = 0  # samples of this part that are in the file
        self._marks: list[tuple[int, float, int, int]] = []
        self._unsynced = False
        # What a reader will find in the file, whatever happens to the rest.
        self.stored_samples = 0  # per channel, of all parts
        self.stored_runs = 0  # stretches without a gap
        self.stored_end = 0.0  # recording time after the last sample
        self._sample_rate = 0.0
        self._run = (0, 0.0)  # index and time of the first sample of the last stored run

    @property
    def pending_bytes(self) -> int:
        return self._fill * self._channels

    def begin_part(self, info: Mapping[str, Any]) -> None:
        """Start a new set-up; ``info`` as made by ``_part_info``."""
        self.flush(everything=True)
        self._part += 1
        self._channels = len(info["channels"])
        rows = self.chunk_bytes // self._channels // BUCKET * BUCKET
        self._buffer = np.empty((rows, self._channels), np.uint8)
        self._written = 0
        self._sample_rate = float(info["sample_rate"])
        self._append(_JSON, [dump_json(info).encode()])

    def rescale(self, scaling: Mapping[str, Any]) -> None:
        """The samples have been scaled wrongly so far: these channel settings are right for all of them."""
        self._append(_SCALING, [dump_json(scaling).encode()])

    def mark(self, start_time: float, lost: int, flags: int) -> None:
        """The next sample is at ``start_time`` seconds and does not follow the previous one."""
        self._marks.append((self._written + self._fill, start_time, lost, flags))

    def add(self, samples: np.ndarray) -> None:
        done = 0
        while done < len(samples):
            count = min(len(self._buffer) - self._fill, len(samples) - done)
            self._buffer[self._fill : self._fill + count] = samples[done : done + count]
            self._fill += count
            done += count
            if self._fill == len(self._buffer):
                self.flush()

    def flush(self, everything: bool = False) -> None:
        """Write the buffered samples: whole overview entries, or ``everything`` at the end of a part."""
        count = self._fill if everything else self._fill // BUCKET * BUCKET
        if not count:
            return
        end = self._written + count
        marks = np.array([m for m in self._marks if m[0] < end], _MARK)
        self._marks = [m for m in self._marks if m[0] >= end]
        samples = self._buffer[:count]
        overview = _extremes(samples)
        self._append(_SAMPLES, [marks.tobytes(), samples.data, overview.tobytes()], len(marks), count)
        self._written = end
        if len(marks):
            self._run = int(marks["index"][-1]), float(marks["time"][-1])
        self.stored_samples += count
        self.stored_runs += len(marks)
        self.stored_end = self._run[1] + (end - self._run[0]) / self._sample_rate
        self._buffer[: self._fill - count] = self._buffer[count : self._fill].copy()
        self._fill -= count

    def _append(self, kind: int, payload: Sequence[Any], marks: int = 0, samples: int = 0) -> None:
        size, crc = 0, 0
        for part in payload:
            size += memoryview(part).nbytes
            crc = zlib.crc32(part, crc)
        head = _CHUNK.pack(
            _CHUNK_MAGIC,
            kind,
            self._channels,
            max(self._part, 0),
            marks,
            self._written,
            samples,
            size,
            crc,
            0,
        )
        head = head[:-4] + struct.pack("<I", zlib.crc32(head[:-4]))
        self._file.write(head)
        for part in payload:
            self._file.write(part)
        self._file.flush()
        self._unsynced = True
        self._rows.append((self.position, kind, max(self._part, 0), marks, self._written, samples, size))
        self.position += len(head) + size

    def sync(self) -> None:
        """Make sure that everything written so far survives a power failure."""
        if self._unsynced:
            os.fsync(self._file.fileno())
            self._unsynced = False

    def close(self) -> None:
        """Write what is buffered and the table of chunks."""
        try:
            self.flush(everything=True)
            self._finish()
        finally:
            self._file.close()

    def abandon(self) -> bool:
        """Close after a write error: cut off the torn chunk and try to add the table.

        Returns whether the file is complete up to that point.  Otherwise the reader has to search
        for the chunks, and those that the system still held back may be missing.
        """
        with contextlib.suppress(OSError):
            self._file.close()
        try:
            self._file = open(self.path, "r+b")
            self._file.truncate(self.position)
            self._file.seek(self.position)
            self._finish()
            return True
        except OSError as error:
            log.warning("%s was closed without its table: %s", self.path.name, error)
            return False
        finally:
            with contextlib.suppress(OSError):
                self._file.close()

    def discard(self) -> None:
        """Close and delete the file."""
        with contextlib.suppress(OSError):
            self._file.close()
        self.path.unlink(missing_ok=True)

    def _finish(self) -> None:
        table = np.array(self._rows, _ROW)
        offset = self.position
        self._append(_TABLE, [table.tobytes()])
        self._file.write(_TRAILER.pack(offset, END_MAGIC))
        self._file.flush()
        self._unsynced = True
        self.sync()


@dataclass(frozen=True)
class RecorderStatus:
    state: str  # recording | finished | error
    reason: str  # why it ended, for the user; empty while recording
    samples: int  # per channel, accepted so far; after an error those that are in the file
    seconds: float  # recorded time including gaps
    bytes_written: int
    dropped_blocks: int  # blocks that did not fit into the queue because the disk was too slow
    dropped_samples: int  # of these blocks, and those that were lost by a write error
    gaps: int  # interruptions of any kind
    queue_fill: float  # 0..1
    free_bytes: int  # on the drive


@dataclass
class _Block:
    samples: np.ndarray
    discontinuity: bool
    plan: AcquisitionPlan
    arrival: float
    lost: int


class StreamRecorder:
    """Records everything that arrives at :meth:`tap`.

        recorder = StreamRecorder(path, calibration=device.calibration, settings=settings)
        remove = engine.add_stream_tap(recorder.tap)
        ...
        remove(); status = recorder.close()

    Recording ends by :meth:`close`, at ``max_seconds`` or ``max_bytes`` (0 = no limit), at the
    largest file size that the drive allows, when less than ``min_free_bytes`` are left on it, or
    on a write error.  ``on_finished`` is then called with the final status on the writer thread.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        calibration: Calibration | None = None,
        settings: ScopeSettings | None = None,
        device: DeviceInfo | None = None,
        note: str = "",
        max_seconds: float = 0.0,
        max_bytes: int = 0,
        min_free_bytes: int = 512 * 1024**2,
        queue_bytes: int = 128 * 1024**2,
        chunk_bytes: int = 4 * 1024**2,
        flush_seconds: float = 1.0,
        sync_seconds: float = 2.0,
        on_finished: Callable[[RecorderStatus], None] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        path = Path(path)
        self.path = path if path.suffix else path.with_suffix(SUFFIX)
        self.calibration = calibration or Calibration()
        self.max_seconds, self.max_bytes = max_seconds, max_bytes
        self._size_reason = "The size limit was reached."
        limit = largest_file(self.path.parent)
        if limit and not 0 < max_bytes <= limit:
            self.max_bytes = limit
            self._size_reason = f"The drive allows no files above {limit / 1e9:.1f} GB (FAT32)."
        self.min_free_bytes, self.queue_bytes = min_free_bytes, queue_bytes
        self.flush_seconds, self.sync_seconds = flush_seconds, sync_seconds
        self.on_finished = on_finished
        self._clock = clock
        try:
            self._free = self._free_bytes()
        except OSError as error:
            raise write_error(self.path, error) from error
        if self._free < min_free_bytes:
            raise FileError(
                f"Only {self._free / 1e9:.1f} GB are free on the drive of {self.path.name}.",
                "Free some space or record to another drive.",
            )
        created = time.time()
        self._writer = RecordingWriter(
            self.path,
            {
                "app": f"{APP_NAME} {__version__}",
                "created": local_time(created),
                "created_unix": created,
                "device": vars(device) if device else {},
                "calibration": self.calibration.source,
                "settings": to_dict(settings) if settings else None,
                "note": note,
            },
            chunk_bytes,
        )
        self._cond = threading.Condition()
        self._queue: deque[_Block] = deque()
        self._queued = 0
        self._accepted = 0  # samples that were put into the queue
        self._closing = False
        self._done = False
        self._lost = 0  # samples dropped since the last accepted block
        self._broken = False  # a discontinuity was seen on a block that was dropped
        self._dropped_blocks = self._dropped_samples = 0
        self._state, self._reason = "recording", ""
        self._ending = "Stopped by the user."
        self._scaling = _scaling_of(settings) if settings else None
        self._rescaled = False  # and that has not been written yet
        # Only the writer thread changes these.
        self._setup: Any = None
        self._samples = self._gaps = 0
        self._end = 0.0  # recording time after the last sample
        self._latency = math.inf  # smallest (arrival - recording time) seen lately
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()

    # -- reader thread ---------------------------------------------------------------------

    def tap(self, samples: np.ndarray, discontinuity: bool, plan: AcquisitionPlan) -> None:
        """Queue one block of raw samples; never waits for the disk."""
        arrival = self._clock()
        with self._cond:
            if self._closing or self._done:
                return
            if len(samples) == 0 or self._queued + samples.nbytes > self.queue_bytes:
                self._broken |= discontinuity
                if len(samples):
                    self._dropped_blocks += 1
                    self._dropped_samples += len(samples)
                    self._lost += len(samples)
                return
        # Only this thread adds to the queue, so there is still room after the copy.
        block = _Block(samples.copy(), discontinuity or self._broken, plan, arrival, self._lost)
        self._lost, self._broken = 0, False
        with self._cond:
            self._queue.append(block)
            self._queued += block.samples.nbytes
            self._accepted += len(block.samples)
            self._cond.notify()

    # -- any thread --------------------------------------------------------------------------

    def follow(self, settings: ScopeSettings) -> None:
        """Take over probe factor, unit and so on if the user has corrected them.

        They apply to the whole recording, because the samples in the file are the plain codes of the
        converter.
        """
        scaling = _scaling_of(settings)
        with self._cond:
            if not self._closing and self._scaling not in (None, scaling):
                self._scaling, self._rescaled = scaling, True
                self._cond.notify()

    @property
    def status(self) -> RecorderStatus:
        with self._cond:
            return RecorderStatus(
                state=self._state,
                reason=self._reason,
                samples=self._samples,
                seconds=self._end,
                bytes_written=self._writer.position,
                dropped_blocks=self._dropped_blocks,
                dropped_samples=self._dropped_samples,
                gaps=self._gaps,
                queue_fill=min(1.0, self._queued / max(1, self.queue_bytes)),
                free_bytes=self._free,
            )

    @property
    def recording(self) -> bool:
        return self._state == "recording"

    def close(self, reason: str = "") -> RecorderStatus:
        """Write what is queued, close the file and return the final status."""
        with self._cond:
            self._ending = reason or self._ending
            self._closing = True
            self._cond.notify()
        if threading.current_thread() is not self._thread:
            self._thread.join()
        return self.status

    def __enter__(self) -> StreamRecorder:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # -- writer thread -----------------------------------------------------------------------

    def _run(self) -> None:
        state, reason = "finished", ""
        try:
            reason = self._record()
            with self._cond:
                self._closing = True  # what arrives while the file is being closed is not lost data
            self._writer.close()
        except OSError as error:
            log.error("recording stopped: %s", error)
            state, saved = "error", self._salvage()
            stopped = f"Recording stopped: {write_cause(error)}. {saved}"
            reason = stopped if saved else str(write_error(self.path, error))
        except Exception as error:
            log.exception("recording failed")
            state, saved = "error", self._salvage() or "Nothing was saved."
            reason = f"Recording stopped after an internal error: {error}. {saved}"
        with self._cond:
            self._state, self._reason, self._done = state, reason, True
            self._queue.clear()
            self._queued = 0
        if self.on_finished is not None:
            try:
                self.on_finished(self.status)
            except Exception:
                log.exception("the callback at the end of a recording failed")

    def _salvage(self) -> str:
        """Close the file after an error and count what is in it.  Tells the user what was saved."""
        with self._cond:
            self._closing = True
        complete = self._writer.abandon()
        writer = self._writer
        with self._cond:
            self._dropped_samples += self._accepted - writer.stored_samples
            self._samples, self._end = writer.stored_samples, writer.stored_end
            self._gaps = max(0, writer.stored_runs - 1)
        if not self._samples:
            return ""
        length = format_si(self._end, "s", 3) if self._end < 1000 else f"{self._end:,.0f} s"
        return f"The first {length} were saved." if complete else f"At most the first {length} were saved."

    def _record(self) -> str:
        """Write blocks until something ends the recording; returns the reason."""
        flushed = synced = checked = time.monotonic()
        while True:
            with self._cond:
                if not self._queue and not self._closing:
                    self._cond.wait(self.flush_seconds / 4)
                block = self._queue.popleft() if self._queue else None
                rescaled, self._rescaled = self._rescaled, False
                ending = self._ending if block is None and self._closing else ""
            if rescaled:
                self._writer.rescale(self._scaling)
            if ending:
                return ending
            if block is not None:
                position = self._writer.position
                reason = self._store(block)
                with self._cond:
                    self._queued -= block.samples.nbytes
                if reason:
                    return reason
                if self._writer.position != position:
                    flushed = time.monotonic()
            now = time.monotonic()
            if now - flushed >= self.flush_seconds:
                self._writer.flush()
                flushed = now
            if now - synced >= self.sync_seconds:
                self._writer.sync()
                synced = time.monotonic()
            if now - checked >= 1.0:
                self._free = self._free_bytes()
                checked = now
                if self._free < self.min_free_bytes:
                    return "Stopped because the drive is almost full."

    def _free_bytes(self) -> int:
        return shutil.disk_usage(self.path.parent).free

    def _store(self, block: _Block) -> str:
        samples, plan = block.samples, block.plan
        rate = plan.sample_rate
        setup = plan.device_config
        first = self._setup is None
        flags = START if setup != self._setup else 0
        flags |= INTERRUPTED if block.discontinuity and not first else 0
        flags |= QUEUE_FULL if block.lost and not first else 0
        if flags:
            start = self._start_time(block, flags) if not first else 0.0
            if setup != self._setup:
                info = _part_info(plan, self.calibration)
                info["start_unix"] = time.time() - (self._clock() - block.arrival) - len(samples) / rate
                self._writer.begin_part(info)
                self._setup = setup
            self._writer.mark(start, 0 if first else block.lost, flags)
            self._gaps += not first
            self._end = start
        reason = ""
        if self.max_seconds > 0:
            room = math.ceil((self.max_seconds - self._end) * rate - 1e-6)
            if room <= len(samples):
                samples, reason = samples[: max(room, 0)], "The time limit was reached."
        if self.max_bytes > 0:
            # 1 % covers overview, headers and table.
            free = self.max_bytes / 1.01 - 4096 - self._writer.position - self._writer.pending_bytes
            room = int(max(free, 0) // samples.shape[1])
            if room < len(samples):
                samples, reason = samples[:room], self._size_reason
        self._writer.add(samples)
        with self._cond:
            self._samples += len(samples)
            self._end += len(samples) / rate
        # The delay of the fastest delivery is the best link between PC clock and sample time.
        # It may creep upwards, because the two crystals differ by up to 100 ppm.
        creep = 200e-6 * len(samples) / rate
        self._latency = min(self._latency + creep, block.arrival - self._end)
        return reason

    def _start_time(self, block: _Block, flags: int) -> float:
        """Recording time of the first sample of ``block``, which follows a gap."""
        counted = self._end + block.lost / block.plan.sample_rate
        if not flags & (INTERRUPTED | START):
            return counted  # only the queue overflowed: the length of the gap is known exactly
        duration = len(block.samples) / block.plan.sample_rate
        return max(counted, block.arrival - duration - self._latency)


# --------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Gap:
    """Samples are missing between ``t_start`` and ``t_stop`` (seconds since the start)."""

    t_start: float
    t_stop: float
    lost_samples: int  # known only for a full queue, else 0
    reason: str

    @property
    def duration(self) -> float:
        return self.t_stop - self.t_start


@dataclass(frozen=True)
class Overview:
    """Minimum and maximum per column in channel units; columns without data are nan."""

    t: np.ndarray  # centre of every column
    low: np.ndarray
    high: np.ndarray


@dataclass
class RecordingPart:
    """A stretch of the recording with one acquisition set-up."""

    sample_rate: float
    channels: tuple[str, ...]
    ranges: dict[str, int]
    hardware_ac: dict[str, bool]
    scales: dict[str, ChannelScale]
    block: int = 0
    start_unix: float = 0.0  # PC clock at the first sample, 0 = unknown
    samples: int = 0
    # Chunks: index of the first sample and position of the samples in the file.
    chunk_first: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64), repr=False)
    chunk_offset: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64), repr=False)
    # Contiguous runs: index of the first sample, number of samples, start time.
    run_first: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64), repr=False)
    run_count: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64), repr=False)
    run_time: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    levels: list[np.ndarray] = field(default_factory=list, repr=False)  # (entries, 2, channels)

    @property
    def t_start(self) -> float:
        return float(self.run_time[0])

    @property
    def t_stop(self) -> float:
        return float(self.run_time[-1] + self.run_count[-1] / self.sample_rate)

    def index_at(self, t: np.ndarray) -> np.ndarray:
        """Number of samples that were taken before the times ``t`` (ascending or not)."""
        run = np.searchsorted(self.run_time, t, side="right") - 1
        inside = np.ceil((t - self.run_time[run]) * self.sample_rate - 1e-6)
        index = self.run_first[run] + np.clip(inside, 0, self.run_count[run]).astype(np.int64)
        return np.where(run < 0, 0, index)


class RecordingReader:
    """Random access to a recording.  Times are seconds since its start.

    ``settings`` are the channel settings used for scaling, by default those that were active
    when the recording started, with the last probe factor and unit that the user chose while it
    was going on (``rescaled``).  Assign other ones to apply a different probe, unit or filter.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.warnings: list[str] = []
        try:
            size = self.path.stat().st_size
            if size < _FILE_HEADER.size:
                raise FileError(f"{self.path.name} is empty or not a recording.")
            self._data = np.memmap(self.path, np.uint8, "r")
        except OSError as error:
            raise read_error(self.path, error) from error
        try:
            self._open()
        except BaseException:
            self.close()  # Windows would keep the file locked
            raise

    # -- opening -----------------------------------------------------------------------------

    def _open(self) -> None:
        self.header, position = self._file_header()
        self.created = float(self.header.get("created_unix") or 0.0)
        self.device = self.header.get("device") or {}
        self.note = str(self.header.get("note") or "")
        self.settings = settings_from_json(self.header.get("settings"))
        table = self._stored_table()
        #: False if the recording was cut off by a crash or a power failure.
        self.complete = table is not None
        if table is None:
            table = self._scan(position)
            self.warnings.append(
                "The recording was not closed properly; everything up to the last chunk is there."
            )
        self.rescaled = self._apply_scaling(table)
        self.parts: list[RecordingPart] = []
        self._gap_table: list[np.ndarray] = []  # start, stop, lost, flags; burst mode makes millions
        self._dc: dict[str, float] = {}
        self._load_parts(table)
        if not self.parts:
            raise FileError(f"{self.path.name} holds no samples.")
        self._gaps = np.concatenate(self._gap_table)
        # The first sample may have come long after the file was created.
        self.created = self.parts[0].start_unix or self.created

    def _bytes(self, start: int, count: int) -> bytes:
        return self._data[start : start + count].tobytes()

    def _file_header(self) -> tuple[dict[str, Any], int]:
        magic, length, crc = _FILE_HEADER.unpack(self._bytes(0, _FILE_HEADER.size))
        if magic != MAGIC:
            raise FileError(f"{self.path.name} is not a recording of {APP_NAME}.")
        text = self._bytes(_FILE_HEADER.size, length)
        if len(text) != length or zlib.crc32(text) != crc:
            raise FileError(f"The beginning of {self.path.name} is damaged.")
        header = json.loads(text)
        if header.get("version", 0) > FORMAT_VERSION:
            raise FileError(
                f"{self.path.name} was made by a newer version of the program.",
                "Install the current version.",
            )
        return header, _FILE_HEADER.size + length

    def _chunk_at(self, offset: int, check_payload: bool = False) -> tuple[int, ...] | None:
        """Table row of the chunk at ``offset``, None if there is no intact one."""
        head = self._bytes(offset, _CHUNK.size)
        if len(head) < _CHUNK.size or head[:4] != _CHUNK_MAGIC:
            return None
        _, kind, _, part, marks, first, samples, size, crc, head_crc = _CHUNK.unpack(head)
        body = offset + _CHUNK.size
        if zlib.crc32(head[:-4]) != head_crc or body + size > len(self._data):
            return None
        if check_payload and zlib.crc32(self._data[body : body + size]) != crc:
            return None
        return offset, kind, part, marks, first, samples, size

    def _stored_table(self) -> np.ndarray | None:
        tail = self._bytes(max(0, len(self._data) - _TRAILER.size), _TRAILER.size)
        if len(tail) < _TRAILER.size:
            return None
        offset, magic = _TRAILER.unpack(tail)
        if magic != END_MAGIC or offset > len(self._data):
            return None
        row = self._chunk_at(offset, check_payload=True)
        if row is None or row[1] != _TABLE:
            return None
        return np.frombuffer(self._bytes(offset + _CHUNK.size, row[-1]), _ROW)

    def _scan(self, position: int) -> np.ndarray:
        """Find the chunks without the table and drop the damaged end."""
        rows = []
        while (row := self._chunk_at(position)) is not None:
            rows.append(row)
            position += _CHUNK.size + row[-1]
        first_checked = len(rows)
        checked = 0
        while first_checked and checked < _CHECK_BYTES:
            first_checked -= 1
            checked += rows[first_checked][-1]
        for index in range(first_checked, len(rows)):
            if self._chunk_at(rows[index][0], check_payload=True) is None:
                rows = rows[:index]
                break
        return np.array(rows, _ROW)

    def _apply_scaling(self, table: np.ndarray) -> bool:
        """Use the last channel settings that were chosen while the recording was going on."""
        for row in reversed(table[table["kind"] == _SCALING].tolist()):
            offset, size = row[0], row[-1]
            if self._chunk_at(offset, check_payload=True) is None:
                continue
            scaling = json.loads(self._bytes(offset + _CHUNK.size, size))
            settings = to_dict(self.settings)
            for channel in CHANNELS:
                known = scaling.get(channel, {})
                settings[channel.lower()].update({k: known[k] for k in SCALING if k in known})
            self.settings = settings_from_json(settings)
            self.warnings.append(
                "Probe factor, unit or offset were changed during the recording. All of it is shown with "
                "the last ones."
            )
            return True
        return False

    def rescale(self, settings: ScopeSettings) -> None:
        """Show the samples with the probe factor, unit, offset and inversion of ``settings``."""
        fresh = self.settings.copy()
        for channel in CHANNELS:
            for name in SCALING:
                setattr(fresh.channel(channel), name, getattr(settings.channel(channel), name))
        self.settings = fresh

    def _load_parts(self, table: np.ndarray) -> None:
        end: float | None = None
        for number in np.unique(table["part"]).tolist():
            rows = table[table["part"] == number]
            info_rows, data = rows[rows["kind"] == _JSON], rows[rows["kind"] == _SAMPLES]
            if not len(info_rows) or not len(data):
                continue
            offset, size = int(info_rows["offset"][0]), int(info_rows["payload"][0])
            if self._chunk_at(offset, check_payload=True) is None:
                self.warnings.append("A part of the recording is damaged and was left out.")
                continue
            part = _parse_part(json.loads(self._bytes(offset + _CHUNK.size, size)))
            channels = len(part.channels)
            offsets = data["offset"].astype(np.int64) + _CHUNK.size
            mark_bytes = data["marks"].astype(np.int64) * _MARK.itemsize
            counts = data["samples"].astype(np.int64)
            part.samples = int(counts.sum())
            part.chunk_first = data["first"].astype(np.int64)
            part.chunk_offset = offsets + mark_bytes
            marks = np.frombuffer(
                b"".join(
                    self._bytes(o, n) for o, n in zip(offsets.tolist(), mark_bytes.tolist(), strict=True)
                ),
                _MARK,
            )
            positions = (part.chunk_offset + counts * channels).tolist()
            entries = (-(-counts // BUCKET)).tolist()
            part.levels = [
                np.concatenate(
                    [
                        self._data[p : p + n * 2 * channels].reshape(n, 2, channels)
                        for p, n in zip(positions, entries, strict=True)
                    ]
                )
            ]
            if not len(marks):
                continue
            part.run_first = marks["index"].astype(np.int64)
            part.run_count = np.diff(part.run_first, append=part.samples)
            part.run_time = marks["time"].astype(np.float64)
            if (
                part.run_first[0] != 0
                or (part.run_count < 0).any()
                or not np.isfinite(part.run_time).all()
                or (np.diff(part.run_time) < 0).any()
                or (np.cumsum(counts) - counts != part.chunk_first).any()
            ):
                self.warnings.append("The time marks of a part are damaged; it was left out.")
                continue
            stops = part.run_time + part.run_count / part.sample_rate
            begins = np.concatenate(([part.t_start if end is None else end], stops[:-1]))
            skip = 1 if end is None else 0  # the very first sample follows no gap
            self._gap_table.append(
                np.rec.fromarrays(
                    (begins[skip:], part.run_time[skip:], marks["lost"][skip:], marks["flags"][skip:]),
                    names="start,stop,lost,flags",
                )
            )
            end = float(stops[-1])
            self.parts.append(part)

    # -- facts -------------------------------------------------------------------------------

    @property
    def t_start(self) -> float:
        return self.parts[0].t_start

    @property
    def t_stop(self) -> float:
        return self.parts[-1].t_stop

    @property
    def channels(self) -> tuple[str, ...]:
        return tuple(c for c in CHANNELS if any(c in p.channels for p in self.parts))

    @property
    def samples(self) -> int:
        """Samples per channel in the whole file."""
        return sum(p.samples for p in self.parts)

    @property
    def sample_rate(self) -> float:
        return self.parts[0].sample_rate

    @property
    def gap_count(self) -> int:
        return len(self._gaps)

    @property
    def gaps(self) -> list[Gap]:
        """All interruptions, oldest first."""
        return self.gaps_between(-math.inf, math.inf)

    def gaps_between(self, t_start: float, t_stop: float) -> list[Gap]:
        """Interruptions that lie at least partly within a time range."""
        first = int(np.searchsorted(self._gaps["stop"], t_start, side="right"))
        last = int(np.searchsorted(self._gaps["start"], t_stop, side="left"))
        return [
            Gap(start, stop, lost, _gap_reason(flags))
            for start, stop, lost, flags in self._gaps[first:last].tolist()
        ]

    # -- samples -----------------------------------------------------------------------------

    def raw(self, part: int, start: int, stop: int) -> np.ndarray:
        """Copy of the ADC codes ``start <= i < stop`` of a part, shape (n, channels)."""
        return self._raw(self.parts[part], start, stop, slice(None))

    def _raw(self, part: RecordingPart, start: int, stop: int, column: int | slice) -> np.ndarray:
        start, stop = max(0, start), min(stop, part.samples)
        channels, data = len(part.channels), self._data  # another thread may close the file meanwhile
        if not len(data):
            raise FileError(f"{self.path.name} has been closed.")
        if stop <= start:
            return np.empty((0, channels), np.uint8)[:, column]
        pieces = []
        chunk = int(np.searchsorted(part.chunk_first, start, side="right")) - 1
        while start < stop:
            first = int(part.chunk_first[chunk])
            last = int(part.chunk_first[chunk + 1]) if chunk + 1 < len(part.chunk_first) else part.samples
            count = min(stop, last) - start
            offset = int(part.chunk_offset[chunk]) + (start - first) * channels
            pieces.append(data[offset : offset + count * channels].reshape(count, channels)[:, column])
            start += count
            chunk += 1
        return np.concatenate(pieces)

    def _mean_volts(self, channel: str) -> float:
        """Mean of the recording, estimated from spread-out samples, for software AC coupling."""
        if channel not in self._dc:
            total, count = 0.0, 0
            for part in self.parts:
                if channel not in part.channels:
                    continue
                column = part.channels.index(channel)
                length = min(part.samples, 65536)
                for start in np.linspace(0, part.samples - length, 16).astype(np.int64).tolist():
                    volts = to_volts(self._raw(part, start, start + length, column), part.scales[channel])
                    total += float(volts.sum(dtype=np.float64))
                    count += len(volts)
            self._dc[channel] = total / count if count else 0.0
        return self._dc[channel]

    def _grid(self, t_start: float, t_stop: float) -> tuple[float, float, int]:
        """``(t0, dt, count)`` of the samples in a time range, aligned with the first of them."""
        t_start, t_stop = max(t_start, self.t_start), min(t_stop, self.t_stop)
        inside = [p for p in self.parts if p.t_stop > t_start and p.t_start < t_stop]
        if not inside or t_stop <= t_start:
            raise FileError("There are no samples in the selected time range.")
        # The part that fills most of the range sets the sample rate.
        main = max(inside, key=lambda p: min(p.t_stop, t_stop) - max(p.t_start, t_start))
        dt = 1.0 / main.sample_rate
        run = max(0, int(np.searchsorted(main.run_time, t_start, side="right")) - 1)
        origin = float(main.run_time[run])
        t0 = origin + math.ceil((t_start - origin) / dt - 1e-6) * dt
        return t0, dt, max(1, math.ceil((t_stop - t0) / dt - 1e-6))

    def _values(
        self, channel: str, t0: float, dt: float, start: int, stop: int
    ) -> tuple[np.ndarray, bool, bool]:
        """float32 samples ``start <= i < stop`` of a grid; gaps are nan.  Also: clipped low, high."""
        out = np.full(stop - start, np.nan, np.float32)
        low = high = False
        setting = self.settings.channel(channel)
        ta, tb = t0 + (start - 0.5) * dt, t0 + (stop - 0.5) * dt
        margin = _filter_margin(setting.filter, dt)
        for part in self.parts:
            if channel not in part.channels:
                continue
            column, scale = part.channels.index(channel), part.scales[channel]
            step = 1.0 / part.sample_rate
            same = abs(step - dt) * (stop - start) < 1e-3 * dt
            i0 = max(0, int(np.searchsorted(part.run_time, ta, side="right")) - 1)
            i1 = int(np.searchsorted(part.run_time, tb, side="left"))
            for run in range(i0, i1):
                origin, count = float(part.run_time[run]), int(part.run_count[run])
                # Grid positions covered by this run, and the sample of the run at each of them.
                g0 = max(start, math.ceil((origin - t0) / dt - 0.5))
                g1 = min(stop, math.ceil((origin + count * step - t0) / dt - 0.5))
                if g1 <= g0:
                    continue
                if same:
                    s0 = min(max(0, round((t0 + g0 * dt - origin) / step)), count - 1)
                    s1 = min(count, s0 + g1 - g0)
                    index = None
                else:
                    index = np.rint((t0 + np.arange(g0, g1) * dt - origin) / step).astype(np.int64)
                    index = np.clip(index, 0, count - 1)
                    s0, s1 = int(index[0]), int(index[-1]) + 1
                before, after = min(margin, s0), min(margin, count - s1)
                base = int(part.run_first[run])
                raw = self._raw(part, base + s0 - before, base + s1 + after, column)
                core = raw[before : before + s1 - s0]
                low, high = low or int(core.min()) == 0, high or int(core.max()) == 255
                hardware_ac = part.hardware_ac.get(channel, False)
                software_ac = setting.coupling is Coupling.AC and not hardware_ac
                y = apply_channel(
                    to_volts(raw, scale),
                    step,
                    setting,
                    hardware_ac=hardware_ac,
                    dc=self._mean_volts(channel) if software_ac else None,
                )[before : before + s1 - s0]
                if index is not None:
                    y = y[index - s0]
                out[g0 - start : g0 - start + len(y)] = y
        if setting.coupling is Coupling.GND:
            low = high = False
        return (out, high, low) if setting.scale < 0 else (out, low, high)

    def trace(
        self,
        channel: str,
        t_start: float,
        t_stop: float,
        *,
        max_samples: int = MAX_TRACE,
        shorten: bool = False,
    ) -> Trace:
        """All samples of ``channel`` in a time range, in channel units.  Gaps are filled with nan.

        A range of more than ``max_samples`` raises FileError, or is cut with ``shorten``.
        """
        self._check_channel(channel)
        t0, dt, count = self._grid(t_start, t_stop)
        if count > max_samples:
            if not shorten:
                raise FileError(
                    f"The time range holds {count:,} samples; at most {max_samples:,} can be loaded at once.",
                    "Select a shorter range.",
                )
            count = max_samples
        y, low, high = self._values(channel, t0, dt, 0, count)
        return replace(self._empty_trace(channel, t0, dt), y=y, clipped_low=low, clipped_high=high)

    def _check_channel(self, channel: str) -> None:
        if channel not in self.channels:
            raise FileError(f"{channel} was not recorded.")

    def _empty_trace(self, channel: str, t0: float, dt: float) -> Trace:
        setting = self.settings.channel(channel)
        part = next(p for p in self.parts if channel in p.channels)
        return Trace(
            name=channel,
            y=np.empty(0, np.float32),
            dt=dt,
            t0=t0 + setting.deskew_s,
            unit=setting.unit,
            label=setting.label,
            lsb=part.scales[channel].volts_per_count * abs(setting.scale),
        )

    def frame(
        self,
        t_start: float,
        t_stop: float,
        channels: Sequence[str] | None = None,
        *,
        max_samples: int = MAX_TRACE,
        shorten: bool = False,
    ) -> Frame:
        """A time range as a frame, for display, analysis and export.  See :meth:`trace`."""
        traces = {
            c: self.trace(c, t_start, t_stop, max_samples=max_samples, shorten=shorten)
            for c in (channels or self.channels)
        }
        return self._as_frame(traces)

    def _as_frame(self, traces: dict[str, Trace]) -> Frame:
        first = next(iter(traces.values()))
        stop = first.t0 + first.duration
        return Frame(
            seq=0,
            traces=traces,
            sample_rate=first.sample_rate,
            wall_time=self.created + first.t0,
            stream_time=first.t0,
            overrun=bool(self.gaps_between(first.t0, stop)),
            settings=self.settings.copy(),
        )

    # -- overview ----------------------------------------------------------------------------

    def _level(self, part: RecordingPart, factor: float) -> tuple[int, np.ndarray] | None:
        """Coarsest level of the pyramid with entries of at most ``factor`` samples."""
        if factor < BUCKET:
            return None
        depth = int(math.log(factor / BUCKET, LEVEL_STEP) + 1e-9)
        while len(part.levels) <= depth and len(part.levels[-1]) > LEVEL_STEP:
            fine = part.levels[-1]
            starts = np.arange(0, len(fine), LEVEL_STEP)
            coarse = np.empty((len(starts), *fine.shape[1:]), np.uint8)
            coarse[:, 0] = np.minimum.reduceat(fine[:, 0], starts)
            coarse[:, 1] = np.maximum.reduceat(fine[:, 1], starts)
            part.levels.append(coarse)
        depth = min(depth, len(part.levels) - 1)
        return BUCKET * LEVEL_STEP**depth, part.levels[depth]

    def overview(self, channel: str, t_start: float, t_stop: float, columns: int) -> Overview:
        """Extremes of ``channel`` in ``columns`` equal parts of a time range, at any zoom.

        Works on the stored pyramid, so its duration does not depend on the length of the
        range.  An extreme may appear up to 1/16 column too early or late.  The channel's
        filter is not applied.
        """
        self._check_channel(channel)
        columns = max(1, int(columns))
        if not t_stop > t_start:
            raise FileError("The time range is empty.")
        borders = np.linspace(t_start, t_stop, columns + 1)
        low = np.full(columns, np.nan)
        high = np.full(columns, np.nan)
        for part in self.parts:
            if channel not in part.channels or part.t_stop <= t_start or part.t_start >= t_stop:
                continue
            column = part.channels.index(channel)
            index = part.index_at(borders)
            used = np.flatnonzero(index[1:] > index[:-1])
            if not len(used):
                continue
            level = self._level(part, (index[-1] - index[0]) / len(used) / LEVEL_STEP)
            if level is None:
                raw = self._raw(part, int(index[0]), int(index[-1]), column)
                lows = highs = raw
                begin, end = index[used] - index[0], index[used + 1] - index[0]
            else:
                size, table = level
                lows, highs = table[:, 0, column], table[:, 1, column]
                begin, end = index[used] // size, -(-index[used + 1] // size)
            # Pairs of borders: every other result covers one column.
            pairs = np.column_stack((begin, end)).ravel()
            pairs, last = np.minimum(pairs, len(lows) - 1), pairs[1::2] >= len(lows)
            bottom = np.minimum.reduceat(lows, pairs)[::2]
            top = np.maximum.reduceat(highs, pairs)[::2]
            # A border beyond the last entry had to be moved back; add that entry again.
            bottom[last] = np.minimum(bottom[last], lows[-1])
            top[last] = np.maximum(top[last], highs[-1])
            gain, offset = self._linear(part, channel)
            a, b = bottom * gain + offset, top * gain + offset
            low[used] = np.fmin(low[used], np.minimum(a, b))
            high[used] = np.fmax(high[used], np.maximum(a, b))
        t = 0.5 * (borders[1:] + borders[:-1]) + self.settings.channel(channel).deskew_s
        return Overview(t, low, high)

    def _linear(self, part: RecordingPart, channel: str) -> tuple[float, float]:
        """``units = code * gain + offset``, the same conversion as for traces."""
        setting, scale = self.settings.channel(channel), part.scales[channel]
        if setting.coupling is Coupling.GND:
            return 0.0, 0.0
        correction = setting.user_offset_v
        if setting.coupling is Coupling.AC and not part.hardware_ac.get(channel, False):
            correction = -self._mean_volts(channel)
        volts = correction - scale.zero * scale.volts_per_count
        return scale.volts_per_count * setting.scale, volts * setting.scale + setting.unit_offset

    def overview_frame(self, t_start: float, t_stop: float, columns: int = 4000) -> Frame:
        """The overview of all channels as a frame with envelopes, so that it can be drawn like any other."""
        traces = {}
        for channel in self.channels:
            view = self.overview(channel, t_start, t_stop, columns)
            traces[channel] = replace(
                self._empty_trace(channel, 0.0, (t_stop - t_start) / columns),
                t0=float(view.t[0]),
                y=(0.5 * (view.low + view.high)).astype(np.float32),
                y_min=view.low.astype(np.float32),
                y_max=view.high.astype(np.float32),
            )
        return self._as_frame(traces)

    # -- saving a range ----------------------------------------------------------------------

    def export_range(
        self,
        path: str | os.PathLike[str],
        t_start: float,
        t_stop: float,
        format: str | None = None,
        *,
        channels: Sequence[str] | None = None,
        **options: Any,
    ) -> Any:
        """Export a time range with :func:`exporters.export`; ``options`` are ``ExportOptions`` fields.

        CSV, TSV, JSON and WAV work for ranges of any length, the other formats up to
        16 M samples.  A path ending in ``.s6rec`` cuts out a new recording.
        """
        from . import exporters

        path = Path(path)
        if format is None and path.suffix.lower() == SUFFIX:
            self.save_range(path, t_start, t_stop)
            return exporters.ExportResult(path)
        exporter = exporters.exporter_for(path, format)
        names = tuple(channels or self.channels)
        t0, dt, count = self._grid(t_start, t_stop)
        if count <= MAX_TRACE or not exporter.streams:
            frame = self.frame(t_start, t_stop, names)
        else:
            traces = {}
            for name in names:
                self._check_channel(name)
                values: Any = _LazySamples(self, name, t0, dt, count)
                traces[name] = replace(self._empty_trace(name, t0, dt), y=values)
            frame = self._as_frame(traces)
        options.setdefault("device", str(self.device.get("model", "")))
        options.setdefault("notes", self.note)
        return exporters.export(path, frame, exporter.key, **options)

    def save_range(self, path: str | os.PathLike[str], t_start: float, t_stop: float) -> Path:
        """Copy the raw samples of a time range into a new recording, gaps included."""
        path = Path(path)
        if path.exists() and path.samefile(self.path):
            raise FileError("A recording cannot be cut into its own file.", "Choose another name.")
        t_start, t_stop = max(t_start, self.t_start), min(t_stop, self.t_stop)
        header = {k: v for k, v in self.header.items() if k not in ("format", "version")}
        header["created_unix"] = self.created + t_start
        header["created"] = local_time(self.created + t_start)
        header["settings"] = to_dict(self.settings)
        writer = RecordingWriter(path, header)
        begun = 0
        try:
            for number, part in enumerate(self.parts):
                fresh = True
                for t0, first, last in self._runs(part, t_start, t_stop):
                    if fresh:
                        writer.begin_part(_part_json(part))
                    writer.mark(t0 - t_start, 0, START if fresh else INTERRUPTED)
                    fresh = False
                    for start in range(first, last, 1 << 21):
                        writer.add(self.raw(number, start, min(start + (1 << 21), last)))
                    begun += last - first
            if not begun:
                raise FileError("There are no samples in the selected time range.")
            writer.close()
        except OSError as error:
            writer.discard()
            raise write_error(path, error) from error
        except FileError:
            writer.discard()
            raise
        return path

    @staticmethod
    def _runs(part: RecordingPart, t_start: float, t_stop: float) -> Iterator[tuple[float, int, int]]:
        """``(time, first, last)`` of the contiguous samples of a part within a time range."""
        rate = part.sample_rate
        for origin, first, count in zip(
            part.run_time.tolist(), part.run_first.tolist(), part.run_count.tolist(), strict=True
        ):
            i0 = max(0, math.ceil((t_start - origin) * rate - 1e-6))
            i1 = min(count, math.ceil((t_stop - origin) * rate - 1e-6))
            if i1 > i0:
                yield origin + i0 / rate, first + i0, first + i1

    # -- closing -----------------------------------------------------------------------------

    def close(self) -> None:
        """Release the file, so that Windows lets it be moved or deleted."""
        self._data = np.empty(0, np.uint8)

    def __enter__(self) -> RecordingReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class _LazySamples:
    """Stands in for ``Trace.y`` of a range that is too long for memory; slices are arrays."""

    dtype = np.dtype(np.float32)

    def __init__(self, reader: RecordingReader, channel: str, t0: float, dt: float, count: int) -> None:
        self._reader, self._channel, self._t0, self._dt, self._count = reader, channel, t0, dt, count

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, part: slice) -> np.ndarray:
        start, stop, _ = part.indices(self._count)
        return self._reader._values(self._channel, self._t0, self._dt, start, max(start, stop))[0]


def _filter_margin(filter_settings: Any, dt: float) -> int:
    """Extra samples on both sides that let the filter settle."""
    if filter_settings.kind is FilterKind.NONE:
        return 0
    corner = filter_settings.high_hz if filter_settings.kind is FilterKind.LOWPASS else filter_settings.low_hz
    return int(min(262_144, 5.0 / max(corner * dt, 1e-9)))


def _gap_reason(flags: int) -> str:
    if flags & START:
        return "The acquisition settings changed."
    if flags & INTERRUPTED:
        return "The sample stream was interrupted."
    return "The disk was too slow."


def _parse_part(info: Any) -> RecordingPart:
    try:
        channels = tuple(str(c) for c in info["channels"])
        part = RecordingPart(
            sample_rate=float(info["sample_rate"]),
            channels=channels,
            ranges={c: int(info["ranges"][c]) for c in channels},
            hardware_ac={c: info.get("hardware_ac", {}).get(c) is True for c in channels},
            scales={
                c: ChannelScale(float(info["scales"][c]["zero"]), float(info["scales"][c]["volts_per_count"]))
                for c in channels
            },
            block=int(info.get("block", 0)),
            start_unix=float(info.get("start_unix", 0.0)),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise FileError("The description of the recording is damaged.") from error
    if not channels or not part.sample_rate > 0 or any(r not in RANGES for r in part.ranges.values()):
        raise FileError("The description of the recording is damaged.")
    return part


def _part_json(part: RecordingPart) -> dict[str, Any]:
    return {
        "sample_rate": part.sample_rate,
        "channels": list(part.channels),
        "ranges": part.ranges,
        "hardware_ac": part.hardware_ac,
        "block": part.block,
        "scales": {c: {"zero": s.zero, "volts_per_count": s.volts_per_count} for c, s in part.scales.items()},
    }
