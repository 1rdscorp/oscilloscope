# SPDX-License-Identifier: GPL-3.0-or-later
"""Driver for the Hantek 6022BE and its relatives.

Threads: the USB event thread only copies received data into a queue.  One reader thread
per stream takes it from there, removes the start-up transient, calls ``on_data`` and does
everything that has to wait for the device: re-arming in block mode and restarting after
a transfer error.  The callbacks therefore may take their time; up to 64 MB are buffered.

The start sequence and the amount of data to discard follow the measurements in
OpenHantek6022 issue #485.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import math
import threading
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import NoReturn

import numpy as np

from scopestudio.core.types import DeviceSettings
from scopestudio.device.base import (
    RANGES,
    Calibration,
    Capabilities,
    DeviceConfig,
    DeviceDisconnected,
    DeviceDriverMissing,
    DeviceError,
    DeviceInfo,
    DeviceNotFound,
    ScopeDevice,
    StreamCallback,
)
from scopestudio.device.protocol import (
    BLANK_FX2_ID,
    CPUCS,
    DSO_6022BE,
    EEPROM_PROTECTED,
    EEPROM_SIZE,
    EXPERIMENTAL_RATE,
    FIFO_BYTES,
    FIRMWARE_BCD,
    PACKET_SIZE,
    RATE_CODES,
    SCOPE_IDS,
    SETTLE_BYTES,
    FirmwareState,
    Request,
    ScopeModel,
    burst_rates,
    decode_calibration,
    encode_cal_frequency,
    encode_coupling,
    identify,
    load_firmware,
    nearest_rate,
    stream_rates,
    upload_plan,
)
from scopestudio.device.transport import (
    UNPLUGGED_HINT,
    DeviceInUse,
    UsbBackend,
    UsbDeviceEntry,
    UsbFault,
    UsbIoError,
    UsbTransport,
    default_backend,
    usb_error,
)

logger = logging.getLogger(__name__)

REENUMERATION_TIMEOUT = 15.0  # s; the firmware itself needs about 1.6 s
#: s that Windows gets to bind the driver to the new USB ID after an upload.  It does so in a moment, except for the
#: first time on a PC or on another port: then it takes up to a minute.
DRIVER_GRACE = 60.0
_MOVED_GRACE = 5.0  # s before a scope at another location is accepted as the uploaded one
_COMMAND_ATTEMPTS = 3
_PASSING_FAULTS = frozenset({UsbFault.TIMEOUT, UsbFault.STALL, UsbFault.IO})  # worth another attempt
_RETRY_PAUSE = 0.02  # s
_OPEN_GRACE = 3.0  # s in which Windows may still be busy with a scope that has just got its firmware
_EEPROM_TIMEOUT_MS = 2000
_EEPROM_RUN = 16  # bytes per write request; each byte takes the scope about 10 ms
_SILENCE_TIMEOUT = 1.0  # s without data (at least) until a stream is restarted
_MAX_RESTARTS = 3  # in a row without receiving any usable data
_LOGGED_RESTARTS = 10  # per stream, a bad cable could fill the log
_BACKLOG_LIMIT = 64 * 1024 * 1024  # bytes waiting for the data callback
_FULL_SPEED_LIMIT = 800e3  # bytes/s through a USB 1.1 port or hub
_CALLBACK_TIMEOUT = 10.0  # s that stop() waits for a data callback to return
#: Bytes per request.  Large blocks are fast; one USB packet each is what every chip has to manage.
_UPLOAD_BLOCKS = (1023, 64)
_MAX_UPLOADS = 3  # of the firmware, if the scope does not start it
_START_GRACE = 3.0  # s after an upload in which the scope has left the bus if the firmware runs
_MAX_SHORT_READS = 64  # while waiting for a stream to start


@dataclass(frozen=True)
class StreamStatistics:
    """Counters of the current (or last) stream since :meth:`Hantek6022.start`."""

    received_bytes: int = 0
    dropped_bytes: int = 0  # discarded because the data callback was too slow
    restarts: int = 0  # after transfer errors
    blocks: int = 0  # completed in block mode


@dataclass(frozen=True)
class UsbLink:
    """How the opened scope is connected."""

    high_speed: bool  # False on a USB 1.1 port or hub: only the lowest sample rates work
    raw_io: bool  # WinUSB passes queued reads on without a pause between them
    serialised_reads: bool  # it does not: samples may be lost at high rates


def _round_up(value: float, step: int) -> int:
    return max(1, math.ceil(value / step)) * step


def plan_transfers(
    byte_rate: float,
    total: int = 0,
    *,
    serialised: bool = False,
    max_transfer: int = 4 * 1024 * 1024,
    size: int = 0,
    count: int = 0,
) -> tuple[int, int]:
    """Bytes per USB transfer and number of queued transfers.

    ``total`` is the size of one block in block mode, 0 for streaming.  ``size`` and
    ``count`` override the automatic choice within sensible limits.  Streams use 10 ms per
    transfer (a compromise between latency and callback rate) and queue 250 ms.  If WinUSB
    serialises the reads, the FIFO overflows between any two of them at high rates, so there
    should be as few as possible.
    """
    if size > 0:
        # A transfer that takes longer than 0.5 s would look like a dead device.
        size = _round_up(min(size, byte_rate * 0.5), PACKET_SIZE)
    elif total:
        size = _round_up(total if serialised else min(max(total / 8, 2048), 256 * 1024), PACKET_SIZE)
    elif serialised:
        size = _round_up(min(byte_rate * 0.04, 1024 * 1024), PACKET_SIZE)
    else:
        size = _round_up(min(byte_rate * 0.01, 256 * 1024), PACKET_SIZE)
    size = min(size, max(1, max_transfer // PACKET_SIZE) * PACKET_SIZE)
    if count > 0:
        count = min(max(count, 2), 128)
    elif total:
        count = 32
    else:
        count = min(max(math.ceil(byte_rate * 0.25 / size), 8), 32)
    if total:
        count = min(count, math.ceil(total / size))
    return size, max(1, min(count, _BACKLOG_LIMIT // size))


class _ThroughputMeter:
    """Received / nominal data rate over a sliding window.

    Only the time between two arrivals of an uninterrupted stream counts, so re-arming
    between blocks does not look like a loss.  Short blocks give no usable measurement.
    """

    WINDOW = 3.0  # s
    MINIMUM = 0.25  # s of data needed for a meaningful ratio

    def __init__(self, byte_rate: float, transfer_seconds: float) -> None:
        self._byte_rate = byte_rate
        self._silence = 0.05 + 2 * transfer_seconds  # s without data that are still normal
        self._lock = threading.Lock()
        self._items: deque[tuple[float, float, int]] = deque()  # (arrival, duration, bytes)
        self._last: float | None = None

    def interrupt(self) -> None:
        with self._lock:
            self._last = None

    def add(self, now: float, count: int) -> None:
        with self._lock:
            if self._last is not None:
                self._items.append((now, now - self._last, count))
            self._last = now
            while self._items and self._items[0][0] < now - self.WINDOW:
                self._items.popleft()

    def ratio(self, now: float) -> float:
        with self._lock:
            items = [i for i in self._items if i[0] >= now - self.WINDOW]
            last = self._last
        seconds = sum(i[1] for i in items)
        if last is not None:
            seconds += max(0.0, now - last - self._silence)
        if seconds < self.MINIMUM:
            return 0.0
        # More than 1.0 can only be the jitter of the arrival times.
        return min(1.0, sum(i[2] for i in items) / (seconds * self._byte_rate))


class _StreamInterrupted(DeviceError):
    """The device stopped sending; a restart may help."""


class _Stream:
    """One run from start() to stop(), including all restarts in between."""

    def __init__(
        self,
        device: Hantek6022,
        transport: UsbTransport,
        config: DeviceConfig,
        on_data: StreamCallback,
        on_error: Callable[[DeviceError], None],
    ) -> None:
        self.on_data = on_data
        self.on_error = on_error
        self._device = device
        self._transport = transport
        self._clock = device.backend.now
        self._width = len(config.channels)
        self._block_bytes = config.block * self._width
        byte_rate = config.sample_rate * self._width
        self._snapshot = config.sample_rate == EXPERIMENTAL_RATE
        total = 0
        if self._snapshot:
            # Only what the FIFO holds is contiguous at this rate: the reads start after the
            # sampling has started, and there is nothing that could be discarded.
            self._size, self._count, total = FIFO_BYTES, 1, FIFO_BYTES
        else:
            if self._block_bytes:
                total = _round_up(SETTLE_BYTES + FIFO_BYTES + self._block_bytes, PACKET_SIZE)
            self._size, self._count = plan_transfers(
                byte_rate,
                total,
                serialised=transport.serialised_reads,
                max_transfer=transport.max_transfer,
                size=device.settings.transfer_size,
                count=device.settings.transfer_count,
            )
        self._total = total
        transfer_seconds = self._size / byte_rate
        self._timeout = max(_SILENCE_TIMEOUT, 4 * transfer_seconds + SETTLE_BYTES / byte_rate)
        self.meter = _ThroughputMeter(byte_rate, transfer_seconds)
        self.alive = True
        self._stopping = False
        self._released = False
        self._condition = threading.Condition()
        self._queue: deque[tuple[bytes, bool, bool] | DeviceError] = deque()  # (data, short, gap)
        self._queued_bytes = 0
        self._gap = False
        self._received = 0
        self._dropped = 0
        self._restarts = 0
        self._blocks = 0
        self._progress = False  # usable data arrived since the last (re)start
        self._measuring = False  # the start-up transient is over
        self._thread = threading.Thread(target=self._run, name="scope-reader", daemon=True)

    @property
    def statistics(self) -> StreamStatistics:
        return StreamStatistics(self._received, self._dropped, self._restarts, self._blocks)

    # -- control, called by the owner of the device ------------------------------------

    def start(self) -> None:
        """Start sampling; errors of the first start are raised here."""
        try:
            for attempt in range(1, _MAX_RESTARTS + 1):
                try:
                    self._arm()
                    break
                except UsbIoError as exc:
                    if attempt == _MAX_RESTARTS:
                        raise
                    logger.info("starting to sample again: %s", exc)
                    self._transport.stop_bulk()
                    if exc.fault is UsbFault.STALL:
                        self._transport.clear_halt()
                    self._device.backend.sleep(_RETRY_PAUSE)
        except BaseException:
            self.alive = False
            self._release()
            raise
        self._thread.start()

    def stop(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        if threading.current_thread() is self._thread:
            # Called from a callback: the reader thread ends when the callback returns.
            self._release()
            return
        if self._thread.ident is not None:
            self._thread.join(_CALLBACK_TIMEOUT)
            if self._thread.is_alive():
                logger.error("the data callback does not return, the reader thread is abandoned")

    def _release(self) -> None:
        with self._condition:
            if self._released:
                return
            self._released = True
        self._transport.stop_bulk()

    # -- event thread ------------------------------------------------------------------

    def _receive(self, data: memoryview, short: bool) -> None:
        now = self._clock()
        chunk = bytes(data)
        with self._condition:
            # One transfer always fits, however large: a stream without any data would count as dead.
            accepted = not self._queue or self._queued_bytes + len(chunk) <= _BACKLOG_LIMIT
            if accepted:
                self._queue.append((chunk, short, self._gap))
                self._gap = False
                self._queued_bytes += len(chunk)
                self._received += len(chunk)
                self._condition.notify()
            else:
                self._dropped += len(chunk)
                self._gap = True
            measuring = self._measuring
        if measuring:
            self.meter.add(now, len(chunk) if accepted else 0)

    def _end(self, error: DeviceError) -> None:
        with self._condition:
            self._queue.append(error)
            self._condition.notify()

    # -- reader thread -----------------------------------------------------------------

    def _arm(self) -> None:
        """(Re)start sampling with the reads already waiting for the first sample.

        Stopping first makes the scope close its FIFO, so that at most 2 KB of old data are
        fetched by the new reads.  They usually end with a short packet.
        """
        self._transport.stop_bulk()
        with self._condition:
            self._queue.clear()
            self._queued_bytes = 0
            self._gap = False
            self._measuring = False
        self.meter.interrupt()
        self._progress = False
        self._device._switch(False)
        if self._snapshot:
            self._device._switch(True)
        self._transport.start_bulk(self._size, self._count, self._receive, self._end, self._total)
        if not self._snapshot:
            self._device._switch(True)

    def _next(self) -> tuple[bytes, bool, bool] | None:
        """The next chunk; None when the stream is to be stopped."""
        with self._condition:
            if not self._condition.wait_for(lambda: self._stopping or self._queue, self._timeout):
                raise _StreamInterrupted("The scope stopped sending samples.", UNPLUGGED_HINT)
            if self._stopping:
                return None
            item = self._queue.popleft()
            if isinstance(item, DeviceError):
                raise item
            self._queued_bytes -= len(item[0])
            return item

    def _acquire(self) -> None:
        """Deliver one block, or a continuous stream until it is stopped."""
        settle = 0 if self._snapshot else SETTLE_BYTES + FIFO_BYTES
        remaining = self._block_bytes
        first = True
        short_reads = 0
        while (item := self._next()) is not None:
            data, short, gap = item
            if settle and short:
                # Everything up to here was sampled before the start command.
                settle = SETTLE_BYTES
                short_reads += 1
                if short_reads > _MAX_SHORT_READS:
                    raise _StreamInterrupted("The scope does not start sampling.", UNPLUGGED_HINT)
                continue
            skip = min(settle, len(data))
            settle -= skip
            if gap and not first:
                if remaining:
                    raise _StreamInterrupted("Samples were lost inside a block.")
                first = True
            usable = len(data) - skip
            if remaining:
                usable = min(usable, remaining)
            usable -= usable % self._width
            if usable:
                samples = np.frombuffer(data, np.uint8, usable, skip).reshape(-1, self._width)
                self._progress = self._measuring = True
                if self._stopping:
                    return
                self.on_data(samples, first)
                first = False
            if remaining:
                remaining -= usable
                if not remaining:
                    self._blocks += 1
                    self._measuring = False
                    self.meter.interrupt()
                    return
            if short:
                raise _StreamInterrupted("The scope stopped sampling.", UNPLUGGED_HINT)

    def _run(self) -> None:
        error: DeviceError | None = None
        try:
            self._run_blocks()
        except DeviceError as exc:
            error = exc
        except Exception as exc:
            logger.exception("the data callback failed")
            error = DeviceError(f"Internal error while processing samples: {exc}")
        try:
            self._release()
        except DeviceError as exc:
            logger.debug("stopping the transfers failed: %s", exc)
        self.alive = False
        if error is not None and not self._stopping:
            self.on_error(error)

    def _run_blocks(self) -> None:
        failures = 0
        armed = True
        while not self._stopping:
            try:
                if not armed:
                    self._arm()
                armed = False
                self._acquire()
                failures = 0
            except DeviceDisconnected:
                raise
            except (UsbIoError, _StreamInterrupted) as exc:
                failures = 1 if self._progress else failures + 1
                self._restarts += 1
                if not self._transport.is_present():
                    raise usb_error(UsbFault.NO_DEVICE, "read samples") from exc
                if failures > _MAX_RESTARTS:
                    self._device._raise_classified(exc)
                level = logging.WARNING if self._restarts <= _LOGGED_RESTARTS else logging.DEBUG
                logger.log(level, "restarting the sample stream: %s", exc)
                if isinstance(exc, UsbIoError) and exc.fault is UsbFault.STALL:
                    self._transport.stop_bulk()
                    with contextlib.suppress(UsbIoError):
                        self._transport.clear_halt()
                with self._condition:
                    self._condition.wait_for(lambda: self._stopping, 0.01 * 4**failures)


class Hantek6022(ScopeDevice):
    """Hantek DSO-6022BE/BL or Voltcraft DSO-2020 running the open firmware 0x0210.

    ``configure`` leaves the device stopped.  ``set_cal_frequency`` and the EEPROM methods
    interrupt a running stream (the firmware stops sampling on every request) and start it
    again; the next data are then marked as discontinuous.
    """

    def __init__(
        self,
        entry: UsbDeviceEntry | None = None,
        *,
        backend: UsbBackend | None = None,
        settings: DeviceSettings | None = None,
        blank_model: ScopeModel | None = None,
    ) -> None:
        """``entry`` selects the scope by serial number or else by location, None takes the
        first one.  ``blank_model`` allows a bare FX2 chip (04B4:8613, a scope with a damaged
        EEPROM) to be used and says which scope it really is.
        """
        self.backend = backend or default_backend()
        self.settings = settings or DeviceSettings()
        known = identify(entry.vid, entry.pid, entry.bcd) if entry else None
        self.info = DeviceInfo(
            model=(known[0] if known else blank_model or DSO_6022BE).name,
            serial=entry.serial if entry else "",
            location=entry.location if entry else "",
        )
        self.capabilities = self._make_capabilities(high_speed=True)
        self.calibration = Calibration()
        self.eeprom = b""  # image read when opening (b"" if that failed), kept up to date
        self._entry = entry
        self._blank_model = blank_model
        self._transport: UsbTransport | None = None
        self._stream: _Stream | None = None
        self._config = DeviceConfig()
        self._in_sync = False  # whether the scope has got all of _config
        self._cal_request = 1000.0  # Hz
        self._statistics = StreamStatistics()

    def apply_settings(self, settings: DeviceSettings) -> None:
        """Take over transfer sizes and the AC modification; used from the next start on."""
        self.settings = settings
        self.capabilities = dataclasses.replace(self.capabilities, ac_coupling=settings.has_ac_mod)

    def _make_capabilities(self, high_speed: bool) -> Capabilities:
        ac = self.settings.has_ac_mod
        if not high_speed:
            return Capabilities(
                stream_rates(1, _FULL_SPEED_LIMIT), stream_rates(2, _FULL_SPEED_LIMIT), ac_coupling=ac
            )
        return Capabilities(
            sample_rates_1ch=stream_rates(1),
            sample_rates_2ch=stream_rates(2),
            burst_rates_1ch=burst_rates(1),
            burst_rates_2ch=burst_rates(2),
            experimental_rates_1ch=(EXPERIMENTAL_RATE,),
            ac_coupling=ac,
        )

    # -- opening -----------------------------------------------------------------------

    def open(self) -> None:
        """Find the scope, load its firmware if needed (about 2 s) and read the calibration.

        May be called again after a disconnect; the last configuration and calibration
        frequency are restored.  Does nothing if the device is open and still :attr:`connected`.
        """
        if self.connected:
            return
        self.close()
        transport, model = self._connect()
        self._transport = transport
        try:
            self._entry = transport.entry
            self.info = DeviceInfo(
                model=model.name,
                serial=transport.entry.serial,
                firmware=f"{FIRMWARE_BCD >> 8:x}.{FIRMWARE_BCD & 0xFF:02x}",
                location=transport.entry.location,
            )
            self.capabilities = self._make_capabilities(transport.high_speed)
            if not transport.high_speed:
                logger.warning("the scope runs at USB 1.1 speed, only low sample rates are possible")
            self.eeprom = self._read_eeprom_image()
            self.calibration = decode_calibration(self.eeprom)
            self._config = self._apply(self._normalise(self._config))
            self._command(Request.CAL_FREQUENCY, encode_cal_frequency(self._cal_request)[0])
        except BaseException:
            self._transport = None
            transport.close()
            raise

    def _connect(self) -> tuple[UsbTransport, ScopeModel]:
        """Open the wanted scope with firmware running."""
        wanted = self._entry.serial if self._entry else ""
        for entry in self._candidates():
            model, state = self._identify(entry)
            if entry.fault is not None:
                raise usb_error(entry.fault, "open the scope")
            loaded = state is not FirmwareState.READY
            if loaded:
                entry = self._load_firmware(entry, model)
            if wanted and entry.serial and entry.serial != wanted:
                continue  # only now is it known that this is another scope
            return self._open_loaded(entry) if loaded else self.backend.open(entry), model
        if wanted:
            raise DeviceNotFound(f"The scope with serial number {wanted} is not connected.", UNPLUGGED_HINT)
        raise DeviceNotFound("No oscilloscope found.", UNPLUGGED_HINT)

    def _open_loaded(self, entry: UsbDeviceEntry) -> UsbTransport:
        """Open a scope that has just come back with its firmware."""
        end = self.backend.now() + _OPEN_GRACE
        while True:
            try:
                return self.backend.open(entry)
            except (DeviceInUse, UsbIoError, DeviceDriverMissing, DeviceNotFound) as exc:
                if self.backend.now() >= end:
                    raise
                logger.info("the scope cannot be opened yet: %s", exc)
                self.backend.sleep(0.25)

    def _identify(self, entry: UsbDeviceEntry) -> tuple[ScopeModel, FirmwareState]:
        if entry.usb_id == BLANK_FX2_ID and self._blank_model is not None:
            return self._blank_model, FirmwareState.NONE
        found = identify(entry.vid, entry.pid, entry.bcd)
        assert found is not None, "only known IDs are listed"
        return found

    def _candidates(self) -> list[UsbDeviceEntry]:
        """Attached scopes that may be the wanted one, best match first."""
        ids = SCOPE_IDS | {BLANK_FX2_ID} if self._blank_model else SCOPE_IDS
        entries = self.backend.list_devices(ids)
        wanted = self._entry
        if wanted is None:
            return sorted(entries, key=lambda e: (not e.accessible, not e.serial))[:1]
        same_place = [e for e in entries if e.location == wanted.location]
        if not wanted.serial:
            # The location is the only identity.  A single scope may have been moved.
            return same_place or (entries if len(entries) == 1 else [])
        exact = [e for e in entries if e.serial == wanted.serial]
        if exact:
            return exact
        # Without firmware a scope has no serial number: it takes an upload to find out.
        unknown = [e for e in same_place if not e.serial]
        return unknown + [e for e in entries if not e.serial and e.accessible and e not in unknown]

    # -- firmware ----------------------------------------------------------------------

    def _load_firmware(self, entry: UsbDeviceEntry, model: ScopeModel) -> UsbDeviceEntry:
        """Upload the firmware and wait until the scope is back on the bus."""
        try:
            records = load_firmware(model)
        except (OSError, ValueError) as exc:
            raise DeviceError(f"The scope firmware cannot be used: {exc}", "Reinstall this program.") from exc
        problem = ""
        for attempt in range(_MAX_UPLOADS):
            before = {e.location for e in self._running(self.backend.list_devices({model.running_id}))}
            logger.info("loading firmware into %s at %s", model.name, entry.location)
            transport = self.backend.open(entry)
            try:
                problem = self._upload(
                    transport, records, _UPLOAD_BLOCKS if attempt == 0 else _UPLOAD_BLOCKS[-1:]
                )
            finally:
                transport.close()
            try:
                entry = self._wait_for_firmware(entry, model, before)
            except DeviceNotFound as exc:
                if problem:
                    raise DeviceNotFound(str(exc), f"{exc.hint} Check of the upload: {problem}.") from exc
                raise
            if self._identify(entry)[1] is FirmwareState.READY:
                if problem:
                    logger.warning("the firmware runs, although the check of the upload failed: %s", problem)
                return entry
            logger.warning("the scope at %s is without firmware again", entry.location)
        if problem:
            raise DeviceError(
                "The scope does not start its firmware.",
                "Unplug it, wait a few seconds and plug it into another port of the computer, not a hub. If "
                f"this happens every time, please report this line: {problem}.",
            )
        raise DeviceError(
            "The scope does not start its firmware.",
            "Unplug it, wait a few seconds and plug it in again. If this happens every time, use another "
            "USB port or cable.",
        )

    def _upload(
        self, transport: UsbTransport, records: Sequence[tuple[int, bytes]], blocks: Sequence[int]
    ) -> str:
        """Load and start a firmware.  Returns what was wrong when it was read back, "" if nothing.

        The check repairs a faulty transfer, but it does not decide: whether the firmware works shows when
        the scope comes back with the IDs and the version of it.

        The chip reads its memory from even addresses only and takes an odd one for the even one below
        (EZ-USB Technical Reference Manual 001-13670, 2.3.11).  Writing works from any address.
        """

        def write(address: int, data: bytes) -> None:
            for attempt in range(5):
                try:
                    return transport.control_write(Request.MEMORY, address, data, timeout_ms=1000)
                except UsbIoError as exc:
                    if exc.fault not in _PASSING_FAULTS or attempt == 4:
                        raise
                    logger.debug("repeating a write of the firmware: %s", exc)
                    self.backend.sleep(_RETRY_PAUSE)

        def difference(address: int, data: bytes) -> str:
            skip = address & 1
            found = transport.control_read(Request.MEMORY, address - skip, len(data) + skip, timeout_ms=1000)[
                skip:
            ]
            if found == data:
                return ""
            at = next((i for i, (a, b) in enumerate(zip(data, found, strict=False)) if a != b), len(found))
            return (
                f"0x{address + at:04X}: sent {data[at : at + 8].hex(' ')}, read {found[at : at + 8].hex(' ') or 'nothing'}"
                f" (block 0x{address:04X}, {len(found)} of {len(data)} bytes)"
            )

        readable = True
        problem = ""
        for size in blocks:
            hold, *segments, _release = upload_plan(records, size)
            write(*hold)
            total = len(segments)
            for _ in range(2):
                for segment in segments:
                    write(*segment)
                if not readable:
                    break
                try:
                    wrong = [(s, text) for s in segments if (text := difference(*s))]
                except UsbIoError as exc:
                    readable = False
                    problem = f"cannot be read back ({exc.fault.value})"
                    logger.warning("the firmware %s", problem)
                    break
                if not wrong:
                    problem = ""
                    break
                problem = f"{len(wrong)} of {total} blocks differ, {wrong[0][1]}"
                logger.warning("firmware check with blocks of %d bytes: %s", size, problem)
                for _segment, text in wrong[1:6]:
                    logger.warning("  %s", text)
                segments = [segment for segment, _text in wrong]
            if not problem:
                break
        try:
            transport.control_write(Request.MEMORY, CPUCS, b"\x00", timeout_ms=1000)
        except DeviceError as exc:
            # The scope leaves the bus at once, often before it has acknowledged the request.
            logger.debug("expected error when the firmware starts: %s", exc)
        return problem

    def _running(self, entries: list[UsbDeviceEntry]) -> list[UsbDeviceEntry]:
        return [e for e in entries if self._identify(e)[1] is FirmwareState.READY]

    def _wait_for_firmware(
        self, uploaded: UsbDeviceEntry, model: ScopeModel, before: set[str]
    ) -> UsbDeviceEntry:
        """The entry of the scope after an upload.

        It is one without firmware if the scope has lost its power for a moment, which happens
        easily while it is being plugged in, or if it did not start the firmware.
        """
        start = self.backend.now()
        limit = DRIVER_GRACE if self.backend.hides_driverless else REENUMERATION_TIMEOUT
        logged: list[tuple[object, ...]] | None = None
        seen_since: float | None = None
        left = False
        ids = {model.running_id, model.loader_id, uploaded.usb_id}
        while True:
            entries = self.backend.list_devices(ids)
            running = self._running(entries)
            waited = self.backend.now() - start
            seen = [(f"{e.vid:04X}:{e.pid:04X}", f"{e.bcd:04X}", e.location, e.fault) for e in entries]
            if seen != logged:
                logged = seen
                logger.info("%.1f s after the upload on the bus: %s", waited, seen or "no scope")
            idle = next((e for e in entries if e.location == uploaded.location and e not in running), None)
            if idle is None:
                left = True
            elif idle.accessible and (left or waited > _START_GRACE):
                return idle
            found = next((e for e in running if e.location == uploaded.location), None)
            if found is None:
                # Some systems number the ports differently after a re-enumeration.
                new = [e for e in running if e.location not in before]
                if len(new) == 1 and ("@" in uploaded.location or waited > _MOVED_GRACE):
                    found = new[0]
            if found is not None:
                if found.accessible:
                    return found
                seen_since = waited if seen_since is None else seen_since
                if waited - seen_since > DRIVER_GRACE:
                    raise usb_error(found.fault or UsbFault.IO, "open the scope")
            elif waited > limit:
                raise DeviceNotFound(
                    "The scope did not come back after its firmware was loaded.",
                    "Unplug it, wait a few seconds and plug it in again. If this happens every time, use "
                    "another USB port or cable, and check that the WinUSB driver is assigned to the USB ID "
                    f"{model.running_id[0]:04X}:{model.running_id[1]:04X}.",
                )
            self.backend.sleep(0.2)

    # -- requests ----------------------------------------------------------------------

    def _require_transport(self) -> UsbTransport:
        if self._transport is None:
            raise DeviceDisconnected("The scope is not open.")
        return self._transport

    def _send(self, request: Request, value: int, data: bytes, timeout_ms: int = 500) -> None:
        """Vendor request, repeated after a fault because all of them are idempotent.

        Windows reports every fault on the wire as a stall, so that one means little.
        """
        transport = self._require_transport()
        for attempt in range(_COMMAND_ATTEMPTS):
            try:
                return transport.control_write(request, value, data, timeout_ms)
            except UsbIoError as exc:
                if exc.fault not in _PASSING_FAULTS or attempt == _COMMAND_ATTEMPTS - 1:
                    raise
                logger.debug("repeating a request: %s", exc)
                self.backend.sleep(_RETRY_PAUSE)

    def _switch(self, sampling: bool) -> None:
        """Start or stop sampling; the caller finds out what an error means."""
        self._send(Request.START, 0, bytes([sampling]))

    def _write(self, request: Request, value: int, data: bytes, timeout_ms: int = 500) -> None:
        try:
            self._send(request, value, data, timeout_ms)
        except UsbIoError as exc:
            self._raise_classified(exc)

    def _command(self, request: Request, value: int) -> None:
        self._write(request, 0, bytes([value]))

    def _raise_classified(self, error: DeviceError) -> NoReturn:
        """Raise ``error``, or DeviceDisconnected if that is the real reason.

        Windows often reports an unplugged device as a general failure.
        """
        if self._transport is not None and not self._reachable(self._transport):
            raise usb_error(UsbFault.NO_DEVICE, "reach the scope") from error
        raise error

    @staticmethod
    def _reachable(transport: UsbTransport) -> bool:
        """Whether the scope is there and takes requests.

        If it has dropped off the bus for a moment it is listed as before, but nothing reaches
        it through the old handle any more: then the transport is given up.
        """
        if not transport.is_present():
            return False
        for _ in range(_COMMAND_ATTEMPTS):
            try:
                transport.control_write(Request.START, 0, b"\x00")
                return True
            except UsbIoError as exc:
                logger.debug("the scope does not take requests: %s", exc)
            except DeviceDisconnected:
                break
        transport.lost = True
        return False

    @property
    def connected(self) -> bool:
        """Whether the opened scope is still on the bus.  Does not disturb a stream.

        A scope that was away for a moment only counts as gone once a request has failed.
        """
        return self._transport is not None and self._transport.is_present()

    # -- configuration -----------------------------------------------------------------

    @property
    def config(self) -> DeviceConfig:
        """A copy of the configuration in use."""
        return dataclasses.replace(self._config)

    def configure(self, config: DeviceConfig) -> DeviceConfig:
        """Stop, send all settings and return them as applied.

        The rate is replaced by the nearest one the device has for this number of channels,
        "CH2 only" becomes both channels, and the 48 MS/s mode is limited to its 2048
        contiguous samples per block.
        """
        self._require_transport()
        wanted = self._normalise(config)
        self.stop()
        self._config = self._apply(wanted)
        return self.config

    def _normalise(self, config: DeviceConfig) -> DeviceConfig:
        if not config.channels or not set(config.channels) <= {"CH1", "CH2"}:
            raise DeviceError(f"Invalid channel selection: {config.channels!r}")
        channels = ("CH1", "CH2") if "CH2" in config.channels else ("CH1",)
        for gain in (config.range_ch1, config.range_ch2):
            if gain not in RANGES:
                raise DeviceError(f"The input range code {gain!r} does not exist.")
        rates = self.capabilities.rates(len(channels))
        experimental = self.capabilities.experimental_rates_1ch
        if len(channels) == 1 and config.sample_rate in experimental:
            rates = experimental  # only on explicit request, never as the nearest rate
        try:
            rate = nearest_rate(config.sample_rate, rates)
        except ValueError as exc:
            raise DeviceError(f"Invalid sample rate: {config.sample_rate!r}") from exc
        block = max(0, int(config.block))
        if rate == EXPERIMENTAL_RATE:
            block = min(block or FIFO_BYTES, FIFO_BYTES)
        return dataclasses.replace(config, sample_rate=rate, channels=channels, block=block)

    def _apply(self, config: DeviceConfig) -> DeviceConfig:
        self._in_sync = False
        ac = self.settings.has_ac_mod
        config = dataclasses.replace(config, ac_ch1=config.ac_ch1 and ac, ac_ch2=config.ac_ch2 and ac)
        self._command(Request.CHANNELS, len(config.channels))
        self._command(Request.GAIN_CH1, config.range_ch1)
        self._command(Request.GAIN_CH2, config.range_ch2)
        self._command(Request.SAMPLE_RATE, RATE_CODES[config.sample_rate])
        self._command(Request.COUPLING, encode_coupling(config.ac_ch1, config.ac_ch2))
        self._in_sync = True
        return config

    # -- streaming ---------------------------------------------------------------------

    def start(self, on_data: StreamCallback, on_error: Callable[[DeviceError], None]) -> None:
        """Start sampling; a running stream is replaced.

        Both callbacks run on the reader thread.  ``on_error`` is called at most once, after
        which the stream has ended; short interruptions are repaired without it.
        """
        transport = self._require_transport()
        self.stop()
        if not self._in_sync:  # an earlier configure() failed half-way
            self._config = self._apply(self._config)
        # Known before it starts, because the first callback may already call stop().
        stream = self._stream = _Stream(self, transport, self._config, on_data, on_error)
        try:
            stream.start()
        except DeviceError as exc:
            self._stream = None
            self._raise_classified(exc)
        except BaseException:
            self._stream = None
            raise

    def stop(self) -> None:
        """Stop sampling and wait for the callbacks to end, unless called from one of them."""
        stream = self._stream
        if stream is None:
            return
        stream.stop()
        if self._transport is not None:
            try:
                self._switch(False)
            except DeviceError as exc:
                logger.debug("cannot stop sampling: %s", exc)
        self._statistics = stream.statistics
        self._stream = None  # last, because `streaming` must not end before the device is idle

    @property
    def streaming(self) -> bool:
        stream = self._stream
        return stream is not None and stream.alive

    @property
    def throughput(self) -> float:
        stream = self._stream
        return stream.meter.ratio(self.backend.now()) if stream is not None and stream.alive else 0.0

    @property
    def link(self) -> UsbLink | None:
        """None while the scope is closed."""
        transport = self._transport
        if transport is None:
            return None
        return UsbLink(transport.high_speed, transport.raw_io, transport.serialised_reads)

    @property
    def statistics(self) -> StreamStatistics:
        stream = self._stream
        return self._statistics if stream is None else stream.statistics

    @contextlib.contextmanager
    def _paused(self) -> Iterator[None]:
        """Interrupt a running stream for a vendor request and start it again afterwards."""
        stream = self._stream if self.streaming else None
        if stream is None:
            yield
            return
        self.stop()
        try:
            yield
        except DeviceDisconnected:
            raise
        except BaseException:
            self.start(stream.on_data, stream.on_error)
            raise
        self.start(stream.on_data, stream.on_error)

    # -- calibration output and EEPROM -------------------------------------------------

    def set_cal_frequency(self, hz: float) -> float:
        """Set the calibration output to the possible frequency nearest to ``hz``."""
        try:
            code, frequency = encode_cal_frequency(hz)
        except ValueError as exc:
            raise DeviceError(f"Invalid calibration frequency: {hz!r}") from exc
        self._require_transport()
        with self._paused():
            self._command(Request.CAL_FREQUENCY, code)
        self._cal_request = frequency
        return frequency

    def _read_eeprom(self, offset: int, length: int) -> bytes:
        transport = self._require_transport()
        try:
            data = transport.control_read(Request.EEPROM, offset, length, _EEPROM_TIMEOUT_MS)
        except UsbIoError as exc:
            self._raise_classified(exc)
        if len(data) != length:
            raise DeviceError("The calibration memory of the scope cannot be read.")
        return data

    def _read_eeprom_image(self) -> bytes:
        """The whole EEPROM, b"" if it does not answer: the scope works without it.

        The firmware does not report a failed read, so the content has to be checked.
        """
        image = b""
        for _ in range(2):
            try:
                image = self._read_eeprom(0, EEPROM_SIZE)
            except DeviceDisconnected:
                raise
            except DeviceError as exc:
                logger.warning("cannot read the EEPROM: %s", exc)
                continue
            if image[0] == 0xC0:
                return image
        logger.warning("the EEPROM of the scope has no valid boot record, its calibration is ignored")
        return image

    @staticmethod
    def _check_range(offset: int, length: int) -> None:
        if offset < 0 or length < 0 or offset + length > EEPROM_SIZE:
            raise DeviceError(f"The EEPROM has only {EEPROM_SIZE} bytes.")

    def read_eeprom(self, offset: int, length: int) -> bytes:
        """Read from the device; see :attr:`eeprom` for a copy that costs nothing."""
        self._check_range(offset, length)
        self._require_transport()
        if not length:
            return b""
        with self._paused():
            return self._read_eeprom(offset, length)

    def write_eeprom(self, offset: int, data: bytes) -> None:
        """Write and verify.  Only changed bytes are written, at about 10 ms each.

        Bytes 0-7 hold the USB identity of the scope and are refused.  If the calibration in
        use came from the EEPROM it is replaced by what was written.
        """
        data = bytes(data)
        self._check_range(offset, len(data))
        if offset < EEPROM_PROTECTED:
            raise DeviceError(
                "EEPROM bytes 0 to 7 are write-protected.",
                "They hold the USB identity of the scope; it would not be recognised any more.",
            )
        self._require_transport()
        if not data:
            return
        with self._paused():
            for _ in range(2):
                current = self._read_eeprom(offset, len(data))
                for start, run in _changed_runs(current, data):
                    self._write(Request.EEPROM, offset + start, run, _EEPROM_TIMEOUT_MS)
                current = self._read_eeprom(offset, len(data))
                if current == data:
                    break
            if len(self.eeprom) == EEPROM_SIZE:
                self.eeprom = self.eeprom[:offset] + current + self.eeprom[offset + len(data) :]
            else:
                self.eeprom = self._read_eeprom(0, EEPROM_SIZE)
            if current != data:
                raise DeviceError(
                    "The scope did not store the data correctly.",
                    "Its calibration memory may be worn out or write-protected.",
                )
        if self.calibration.source in ("default", "eeprom"):
            self.calibration = decode_calibration(self.eeprom)

    def close(self) -> None:
        self.stop()
        transport, self._transport = self._transport, None
        if transport is not None:
            transport.close()


def _changed_runs(old: bytes, new: bytes) -> Iterator[tuple[int, bytes]]:
    """``(start, bytes)`` of the parts of ``new`` that differ from ``old``, 16 bytes at most."""
    start: int | None = None
    for i in range(len(new) + 1):
        changed = i < len(new) and old[i] != new[i]
        if start is not None and (not changed or i - start == _EEPROM_RUN):
            yield start, new[start:i]
            start = None
        if changed and start is None:
            start = i
