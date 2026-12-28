# SPDX-License-Identifier: GPL-3.0-or-later
"""Behavioural model of 6022 scopes on a USB bus, for running the real driver without hardware.

It models what the host can observe of the FX2 boot loader and of firmware 0x0210,
including the unpleasant parts: every vendor request stops sampling, a FIFO overflow is
silent, old data and empty packets are waiting when a stream is started, the first bytes
after a start are useless, and the device leaves the bus after a firmware upload.

Time is virtual.  :meth:`EmulatedBus.now` follows real time multiplied by ``speed``, and
:meth:`EmulatedBus.sleep` just moves it forward, so waiting for a re-enumeration costs
nothing.  Unless the bus is ``strict``, sampling pauses instead of losing data when the
host is late, which keeps tests independent of the load of the machine.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Iterator

import numpy as np
from scipy.signal import lfilter

from scopestudio.device.base import COUNTS_PER_VOLT, RANGES, DeviceError, DeviceNotFound
from scopestudio.device.protocol import (
    BLANK_FX2_ID,
    CPUCS,
    DSO_6022BE,
    EEPROM_SIZE,
    FIFO_BYTES,
    FIRMWARE_BCD,
    MODELS,
    PACKET_SIZE,
    RATE_CODES,
    SCOPE_IDS,
    FirmwareState,
    Request,
    ScopeModel,
    decode_cal_frequency,
    load_firmware,
)
from scopestudio.device.transport import (
    DataCallback,
    EndCallback,
    UsbBackend,
    UsbDeviceEntry,
    UsbFault,
    UsbTransport,
    usb_error,
)

#: ``signal(channel, start_index, n, rate)`` -> ``n`` volts at the BNC of "CH1" or "CH2".
#: Sample ``i`` is taken at bus time ``i / rate``, also across restarts of the stream.
SignalFunction = Callable[[str, int, int, float], np.ndarray]

_RATES = {code: rate for rate, code in RATE_CODES.items()} | {164: 400e3}  # 164: see protocol.py
_END = None  # marks a packet that ends a transfer early
_FIFO_PACKETS = FIFO_BYTES // PACKET_SIZE
_EEPROM_SECONDS_PER_BYTE = 0.01
_AC_SECONDS = 0.1  # time constant of the AC modification: 100 nF, 1 Mohm

#: Zero offsets in counts of the emulated front end; whole numbers, as in a factory EEPROM.
DEFAULT_OFFSETS: dict[str, dict[int, float]] = {
    "CH1": {1: 2.0, 2: -1.0, 5: 3.0, 10: -4.0},
    "CH2": {1: -3.0, 2: 1.0, 5: -2.0, 10: 5.0},
}


def factory_eeprom(model: ScopeModel, offsets: dict[str, dict[int, float]] = DEFAULT_OFFSETS) -> bytes:
    """EEPROM as delivered: boot record and whole-count offsets, everything else erased."""
    image = bytearray(b"\xff" * EEPROM_SIZE)
    vid, pid = model.loader_id
    image[:8] = bytes([0xC0, vid & 0xFF, vid >> 8, pid & 0xFF, pid >> 8, 0, 0, 0])
    for index, gain in enumerate((10, 10, 10, 5, 2, 1, 1, 1)):
        for c, channel in enumerate(("CH1", "CH2")):
            for block in (8, 24):  # below and from 30 MS/s
                image[block + 2 * index + c] = 128 + round(offsets[channel][gain])
    return bytes(image)


class EmulatedDevice:
    """One scope.  Public attributes are the physical world and may be changed at any time."""

    def __init__(
        self,
        bus: EmulatedBus,
        location: str,
        serial: str,
        *,
        model: ScopeModel = DSO_6022BE,
        state: FirmwareState = FirmwareState.NONE,
        signal: SignalFunction | None = None,
        offsets: dict[str, dict[int, float]] | None = None,
        gain_errors: dict[str, dict[int, float]] | None = None,
        noise_counts: float = 0.0,
        ac_mod: bool = False,
        eeprom: bytes | None = None,
        blank: bool = False,
        high_speed: bool = True,
    ) -> None:
        self.bus = bus
        self.location = location
        self.serial = serial
        self.model = model
        self.state = state
        self.signal = signal  # None: both probes are connected to the calibration output
        self.offsets = offsets or DEFAULT_OFFSETS
        self.gain_errors = gain_errors  # real gain / nominal gain, per channel and gain code
        self.noise_counts = noise_counts
        self.ac_mod = ac_mod
        self.blank = blank  # damaged EEPROM: the chip reports the Cypress default ID
        self.high_speed = high_speed
        self.eeprom = bytearray(factory_eeprom(model, self.offsets) if eeprom is None else eeprom)

        self.reenumeration_time = 1.6  # s off the bus after an upload
        self.driver_delay = 0.0  # s after the re-enumeration until the driver is usable
        self.garbage_bytes = 3000  # random data at the start of each stream
        self.startup_gap = 1536  # bytes lost at offset 2048 of each stream
        self.empty_packets = True  # a stop request puts an empty packet into the FIFO

        # Faults
        self.open_fault: UsbFault | None = None  # when opening it in any state
        self.running_open_fault: UsbFault | None = None  # only after the firmware upload
        self.claim_fault: UsbFault | None = None  # listed as usable, but cannot be claimed
        self.release_fault: UsbFault | None = UsbFault.IO  # last write of an upload
        self.failed_boots = 0  # number of uploads whose firmware does not start
        self.corrupt_writes = 0  # number of firmware writes that arrive with a flipped bit
        self.large_writes_broken = False  # writes of more than one USB packet arrive damaged
        self.memory_reads = ""  # "wrong": reading the RAM gives zeros; "stall": it is refused
        self.stuck = False  # accepts all requests, but delivers no samples
        self.eeprom_read_broken = False  # reads return zeros without an error, as the firmware does
        self.eeprom_write_protected = False
        self.worn_eeprom_bytes: set[int] = set()  # addresses that keep their old content

        # Observations
        self.requests: list[tuple[int, int, bytes]] = []  # (request, wValue, data) of writes
        self.starts = 0
        self.reads_queued_at_start = False
        self.overflow_bytes = 0

        self.lock = threading.RLock()
        self.generation = 0  # changes with every disconnect, old handles become useless
        self._attached = True
        self._gone_until = 0.0
        self._driver_ready_at = 0.0
        self._ram = bytearray(0x4000)
        self._cpu_held = False
        self._request_faults: dict[int, list[UsbFault]] = {}
        self._rng = np.random.default_rng(6022)
        self._halted = False
        self._short_after: int | None = None
        self._queued = 0  # bytes in all reads queued by the host
        self._fifo: deque[bytes | None] = deque()  # stopped samples in the scope
        self._in_flight: deque[bytes | None] = deque()  # already on the way into queued reads
        self._transfer = bytearray()  # what the oldest queued read has received so far
        self._start_time = 0.0
        self._first_index = 0
        self._position = 0  # bytes delivered since the start of the stream
        self._lost = 0  # bytes lost before that position
        self._gaps: list[tuple[int, int]] = []  # (position, bytes) that will be lost
        self._filter_state: dict[str, np.ndarray] = {}
        self._reset_firmware()

    # -- life cycle --------------------------------------------------------------------

    def _reset_firmware(self) -> None:
        self.gains = {"CH1": 1, "CH2": 1}
        self.rate = 1e6
        self.channels = 2
        self.coupling = 0x11
        self.cal_frequency = 1000.0
        self._drop_data()

    def _drop_data(self) -> None:
        self.sampling = False
        self._fifo.clear()
        self._in_flight.clear()
        self._transfer.clear()

    def unplug(self) -> None:
        with self.lock:
            self._attached = False
            self._leave()

    def drop_out(self, seconds: float = 0.05) -> None:
        """Leave the bus for a moment, but keep the power: electric interference, reset of a hub.

        The firmware stays in the RAM and runs on, so the scope comes back ready for use.
        """
        with self.lock:
            self._gone_until = self.bus.now() + seconds
            self._leave()

    def _leave(self) -> None:
        self.generation += 1
        self._queued = 0
        self._drop_data()

    def plug_in(self, location: str | None = None) -> None:
        """Connect it again, without firmware because the RAM lost its content."""
        with self.lock:
            self._attached = True
            self._gone_until = 0.0
            self.generation += 1
            self._queued = 0
            self.state = FirmwareState.NONE
            self.location = location or self.location
            self._ram = bytearray(0x4000)
            self._cpu_held = False
            self._halted = False
            self._reset_firmware()

    @property
    def present(self) -> bool:
        return self._attached and self.bus.now() >= self._gone_until

    @property
    def usb_id(self) -> tuple[int, int]:
        if self.state is not FirmwareState.NONE:
            return self.model.running_id
        return BLANK_FX2_ID if self.blank else self.model.loader_id

    def entry(self) -> UsbDeviceEntry:
        ready = self.state is FirmwareState.READY
        fault = self._open_fault()
        return UsbDeviceEntry(
            *self.usb_id,
            bcd=FIRMWARE_BCD if ready else 0,
            serial=self.serial if ready and fault is None else "",
            location=self.location,
            accessible=fault is None,
            error="" if fault is None else str(usb_error(fault, "open the scope")),
            fault=fault,
        )

    def _open_fault(self) -> UsbFault | None:
        if self.open_fault is not None:
            return self.open_fault
        if self.state is FirmwareState.READY:
            if self.running_open_fault is not None:
                return self.running_open_fault
            if self.bus.now() < self._driver_ready_at:
                return UsbFault.NO_DRIVER
        return None

    # -- fault injection ---------------------------------------------------------------

    def fail_request(self, request: int, fault: UsbFault, times: int = 1) -> None:
        """Let the next ``times`` control transfers with this request fail."""
        self._request_faults.setdefault(request, []).extend([fault] * times)

    def stall_bulk(self) -> None:
        """Halt the data endpoint until the host clears the stall."""
        self._halted = True

    def short_transfer(self, length: int) -> None:
        """Stop sampling behind the host's back: the next read ends after ``length`` bytes."""
        self._short_after = length

    def drop_packets(self, count: int) -> None:
        """Silently lose ``count`` packets of 512 bytes of the running stream."""
        with self.lock:
            self._gaps.append((self._position, count * PACKET_SIZE))
            self._gaps.sort()

    # -- control requests --------------------------------------------------------------

    def check_connection(self, generation: int) -> None:
        if generation != self.generation or not self.present:
            raise usb_error(self.bus.dead_handle_fault, "reach the scope")

    def _injected_fault(self, request: int) -> None:
        faults = self._request_faults.get(request)
        if faults:
            raise usb_error(faults.pop(0), f"send request 0x{request:02X}")

    def control_write(self, generation: int, request: int, value: int, data: bytes) -> None:
        with self.lock:
            self.check_connection(generation)
            self.requests.append((request, value, bytes(data)))
            self._injected_fault(request)
            stall = usb_error(UsbFault.STALL, f"send request 0x{request:02X}")
            if request == Request.MEMORY:
                self._write_memory(value, data)
                return
            if self.state is FirmwareState.NONE:
                raise stall
            self._stop_sampling()
            if request == Request.EEPROM:
                if self.eeprom_write_protected or value + len(data) > EEPROM_SIZE:
                    raise stall
                for address, byte in enumerate(data, value):
                    if address not in self.worn_eeprom_bytes:
                        self.eeprom[address] = byte
                self.bus.sleep(len(data) * _EEPROM_SECONDS_PER_BYTE)
                return
            if Request.GAIN_CH1 <= request <= Request.CAL_FREQUENCY and not data:
                raise usb_error(UsbFault.TIMEOUT, "wait for the data that was not sent")
            if self.state is FirmwareState.FOREIGN and request > Request.START:
                raise stall
            if not self._execute(request, data[0] if data else 0):
                raise stall

    def _execute(self, request: int, byte: int) -> bool:
        """What handle_vendorcommand() of the firmware does; False = STALL."""
        match request:
            case Request.GAIN_CH1 | Request.GAIN_CH2:
                if byte not in RANGES:
                    return False
                self.gains["CH1" if request == Request.GAIN_CH1 else "CH2"] = byte
            case Request.SAMPLE_RATE:
                if byte not in _RATES:
                    return False
                self.rate = _RATES[byte]
            case Request.START:
                if byte == 1:
                    self._start_sampling()
            case Request.CHANNELS:
                self.channels = byte  # stored even if it is rejected
                return byte in (1, 2)
            case Request.COUPLING:
                self.coupling = byte
            case Request.CAL_FREQUENCY:
                frequency = decode_cal_frequency(byte)
                if frequency is None:
                    return False
                self.cal_frequency = frequency
            case _:
                return False
        return True

    def control_read(self, generation: int, request: int, value: int, length: int) -> bytes:
        with self.lock:
            self.check_connection(generation)
            self._injected_fault(request)
            if request == Request.MEMORY:
                if self.memory_reads == "stall":
                    raise usb_error(UsbFault.STALL, "read the RAM")
                if self.memory_reads == "wrong":
                    return bytes(length)
                value &= ~1  # the chip ignores the lowest bit when its RAM is read
                return bytes(self._ram[value : value + length])
            if self.state is FirmwareState.NONE:
                raise usb_error(UsbFault.STALL, f"read request 0x{request:02X}")
            self._stop_sampling()
            if request != Request.EEPROM:
                raise usb_error(UsbFault.STALL, f"read request 0x{request:02X}")
            if self.eeprom_read_broken:
                return bytes(length)
            return bytes(self.eeprom[value : value + length])

    def _write_memory(self, address: int, data: bytes) -> None:
        if address == CPUCS:
            held, self._cpu_held = self._cpu_held, bool(data[0] & 1)
            if held and not self._cpu_held:
                if self.failed_boots:
                    self.failed_boots -= 1
                else:
                    self._boot()
            return
        if not self._cpu_held:
            return  # the running CPU would crash sooner or later; the image check fails here
        if address + len(data) > len(self._ram):
            raise usb_error(UsbFault.STALL, "write outside the RAM")
        if self.corrupt_writes or (self.large_writes_broken and len(data) > 64):
            self.corrupt_writes = max(0, self.corrupt_writes - 1)
            data = bytes([data[0] ^ 0x10]) + data[1:]
        self._ram[address : address + len(data)] = data

    def _boot(self) -> None:
        """Run what is in the RAM: a shipped image re-enumerates, anything else is dead."""
        self.generation += 1
        self._reset_firmware()
        for model in dict.fromkeys((self.model, *MODELS)):
            if all(self._ram[a : a + len(d)] == d for a, d in load_firmware(model)):
                self.model = model
                self.state = FirmwareState.READY
                self._gone_until = self.bus.now() + self.reenumeration_time
                self._driver_ready_at = self._gone_until + self.driver_delay
                break
        else:
            self._attached = False
        if self.release_fault is not None:
            raise usb_error(self.release_fault, "start the firmware")

    # -- sampling ----------------------------------------------------------------------

    @property
    def _byte_rate(self) -> float:
        return self.rate * (1 if self.channels == 1 else 2)

    def _available(self) -> int:
        """Bytes sampled and not lost that the host has not fetched yet."""
        if not self.sampling or self.stuck:
            return 0
        elapsed = self.bus.now() - self._start_time
        lost = self._lost + sum(size for _, size in self._gaps)
        return max(0, int(elapsed * self._byte_rate) - self._position - lost)

    def _start_sampling(self) -> None:
        self.reads_queued_at_start = self._queued > 0
        if self._queued:
            self._in_flight.extend(self._fifo)
        self._fifo.clear()
        self.starts += 1
        self.sampling = True
        self._start_time = self.bus.now()
        self._first_index = round(self._start_time * self.rate)
        self._position = 0
        self._lost = 0
        self._gaps = [(FIFO_BYTES, self.startup_gap)] if self.startup_gap else []
        self._filter_state = {"CH1": np.zeros(1), "CH2": np.zeros(1)}

    def _stop_sampling(self) -> None:
        """Every vendor request ends up here; the unread rest stays in the FIFO."""
        partial = False
        if self.sampling:
            rest = min(self._available(), self._queued + FIFO_BYTES) // 2 * 2
            if rest:
                self._fifo.append(self._generate(rest))
            partial = rest % PACKET_SIZE != 0
            self.sampling = False
        packets = sum(1 if p is _END else -(-len(p) // PACKET_SIZE) for p in self._fifo)
        if partial or (self.empty_packets and packets < _FIFO_PACKETS):
            self._fifo.append(_END)

    def set_queued(self, generation: int, count: int) -> None:
        """The host has ``count`` bytes worth of reads queued from now on."""
        with self.lock:
            if generation != self.generation:
                return
            self._handle_overflow(self._available())
            self._queued = count
            if not count:  # cancelled reads take their data with them
                self._transfer.clear()
                self._in_flight.clear()
                while sum(len(p) for p in self._fifo if p is not _END) > FIFO_BYTES:
                    self._fifo.popleft()

    def clear_halt(self, generation: int) -> None:
        with self.lock:
            self.check_connection(generation)
            self._halted = False

    def bulk_read(self, generation: int, size: int) -> tuple[bytes, bool] | float:
        """Complete the oldest queued read: ``(data, short)``, or the seconds to wait."""
        with self.lock:
            self.check_connection(generation)
            if self._halted:
                self.sampling = False
                raise usb_error(UsbFault.STALL, "read samples")
            while (queue := self._in_flight or self._fifo) and len(self._transfer) < size:
                packet = queue.popleft()
                if packet is _END:
                    return self._complete(True)
                room = size - len(self._transfer)
                self._transfer += packet[:room]
                if len(packet) > room:
                    queue.appendleft(packet[room:])
            missing = size - len(self._transfer)
            if missing == 0:
                return self._complete(False)
            available = self._available()
            self._handle_overflow(available)
            if self.sampling and self._short_after is not None and available >= self._short_after:
                self._transfer += self._generate(min(self._short_after, missing))
                self._short_after = None
                self.sampling = False
                return self._complete(True)
            if available < missing:
                return (missing - available) / self._byte_rate if self.sampling else 0.001
            self._transfer += self._generate(missing)
            return self._complete(False)

    def _complete(self, short: bool) -> tuple[bytes, bool]:
        data = bytes(self._transfer)
        self._transfer.clear()
        return data, short

    def _handle_overflow(self, available: int) -> None:
        excess = available - self._queued - FIFO_BYTES
        if excess <= 0:
            return
        if self.bus.strict:
            lost = -(-excess // PACKET_SIZE) * PACKET_SIZE
            self._gaps.append((self._position + self._queued + FIFO_BYTES, lost))
            self._gaps.sort()
            self.overflow_bytes += lost
        else:
            self._start_time += excess / self._byte_rate

    def _generate(self, count: int) -> bytes:
        """The next ``count`` bytes of the stream, with gaps and start-up garbage applied."""
        parts = []
        while count:
            if self._gaps and self._gaps[0][0] <= self._position:
                self._lost += self._gaps.pop(0)[1]
                continue
            n = min(count, self._gaps[0][0] - self._position) if self._gaps else count
            data = self._sample(self._position + self._lost, n)
            garbage = min(n, max(0, self.garbage_bytes - self._position))
            data[:garbage] = self._rng.integers(0, 256, garbage, dtype=np.uint8)
            parts.append(data.tobytes())
            self._position += n
            count -= n
        return b"".join(parts)

    def _sample(self, position: int, count: int) -> np.ndarray:
        """``count`` interleaved bytes starting ``position`` bytes after the start command."""
        width = 1 if self.channels == 1 else 2
        first, n = self._first_index + position // width, -(-count // width)
        raw = np.empty((n, width), dtype=np.uint8)
        for column, channel in enumerate(("CH1", "CH2")[:width]):
            gain = self.gains[channel]
            volts = self._volts(channel, first, n)
            if self.ac_mod and not self.coupling & (0x01 if channel == "CH1" else 0x10):
                volts = self._high_pass(channel, volts)
            scale = COUNTS_PER_VOLT[gain]
            if self.gain_errors is not None:
                scale *= self.gain_errors[channel][gain]
            counts = 128.0 + self.offsets[channel][gain] + scale * volts
            if self.noise_counts:
                counts = counts + self._rng.normal(0.0, self.noise_counts, n)
            raw[:, column] = np.clip(np.rint(counts), 0, 255)
        return raw.reshape(-1)[:count]

    def _volts(self, channel: str, first: int, n: int) -> np.ndarray:
        if self.signal is not None:
            return np.asarray(self.signal(channel, first, n, self.rate), dtype=float)
        phase = (first + np.arange(n)) * (self.cal_frequency / self.rate) % 1.0
        return np.where(phase < 0.5, 2.0, 0.0)

    def _high_pass(self, channel: str, volts: np.ndarray) -> np.ndarray:
        pole = float(np.exp(-1.0 / (self.rate * _AC_SECONDS)))
        result, self._filter_state[channel] = lfilter(
            [pole, -pole], [1.0, -pole], volts, zi=self._filter_state[channel]
        )
        return result


class EmulatedBus(UsbBackend):
    """A USB bus with emulated scopes; use it wherever a :class:`UsbBackend` is accepted."""

    def __init__(self, *, speed: float = 1.0, strict: bool = False) -> None:
        """``strict``: sampling does not wait for the host, so a slow host loses data."""
        self.speed = speed
        self.strict = strict
        #: Like libusb on Windows: a scope that has left and come back cannot be told from one
        #: that was there all the time, as long as somebody has it open.
        self.hides_returns = False
        #: What requests on a handle fail with once the scope has left the bus.
        self.dead_handle_fault = UsbFault.NO_DEVICE
        self.devices: list[EmulatedDevice] = []
        self._transports: list[EmulatedTransport] = []
        self._origin = time.perf_counter()
        self._skipped = 0.0

    def add_device(self, *, location: str = "", serial: str = "", **options: object) -> EmulatedDevice:
        """Plug in a scope; ``options`` are the keyword arguments of :class:`EmulatedDevice`."""
        number = len(self.devices) + 1
        device = EmulatedDevice(
            self,
            location or f"1-{number}",
            serial or f"{0x5E1A6022A000 + number:012X}",
            **options,  # type: ignore[arg-type]
        )
        self.devices.append(device)
        return device

    def now(self) -> float:
        return (time.perf_counter() - self._origin) * self.speed + self._skipped

    def sleep(self, seconds: float) -> None:
        self._skipped += seconds

    def list_devices(self, ids: Collection[tuple[int, int]] = SCOPE_IDS) -> list[UsbDeviceEntry]:
        entries = []
        for device in self.devices:
            with device.lock:
                hidden = self.hides_driverless and device._open_fault() is UsbFault.NO_DRIVER
                if device.present and not hidden and device.usb_id in ids:
                    entries.append(device.entry())
        return entries

    def open(self, entry: UsbDeviceEntry) -> EmulatedTransport:
        for device in self.devices:
            with device.lock:
                if device.present and device.location == entry.location and device.usb_id == entry.usb_id:
                    fault = device._open_fault() or device.claim_fault
                    if fault is not None:
                        raise usb_error(fault, "open the scope")
                    if any(t.is_present() and t.device is device for t in self._transports):
                        raise usb_error(UsbFault.ACCESS, "open the scope")
                    transport = EmulatedTransport(self, device)
                    self._transports.append(transport)
                    return transport
        raise DeviceNotFound("The scope is no longer connected.")

    def _closed(self, transport: EmulatedTransport) -> None:
        if transport in self._transports:
            self._transports.remove(transport)


class EmulatedTransport(UsbTransport):
    """Transport to an :class:`EmulatedDevice`; one thread plays the part of the event thread."""

    def __init__(self, bus: EmulatedBus, device: EmulatedDevice) -> None:
        self.device = device
        self.entry = device.entry()
        self.high_speed = device.high_speed
        self._bus = bus
        self._generation = device.generation
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False

    @contextlib.contextmanager
    def _access(self) -> Iterator[None]:
        if self._closed:
            raise usb_error(UsbFault.NO_DEVICE, "use a closed device")
        try:
            yield
        except DeviceError as exc:
            raise self._noted(exc) from None

    def control_write(self, request: int, value: int, data: bytes, timeout_ms: int = 500) -> None:
        with self._access():
            self.device.control_write(self._generation, request, value, data)

    def control_read(self, request: int, value: int, length: int, timeout_ms: int = 500) -> bytes:
        with self._access():
            return self.device.control_read(self._generation, request, value, length)

    def clear_halt(self) -> None:
        with self._access():
            self.device.clear_halt(self._generation)

    def is_present(self) -> bool:
        if self._closed or self.lost or not self.device.present:
            return False
        if self._bus.hides_returns:
            return self.device.usb_id == self.entry.usb_id
        return self.device.generation == self._generation

    def start_bulk(
        self, size: int, count: int, on_data: DataCallback, on_end: EndCallback, total: int = 0
    ) -> None:
        if size <= 0 or size % PACKET_SIZE or count < 1:
            raise ValueError(f"invalid read queue: {count} x {size} bytes")
        with self._access():
            self.stop_bulk()
            self.device.check_connection(self._generation)
        self._stop = threading.Event()
        queued = min(count, -(-total // size)) if total else count
        self.device.set_queued(self._generation, queued * size)
        self._thread = threading.Thread(
            target=self._run,
            args=(self._stop, size, count, queued, total, on_data, on_end),
            name="emulated-usb-events",
            daemon=True,
        )
        self._thread.start()

    def _run(
        self,
        stop: threading.Event,
        size: int,
        count: int,
        queued: int,
        total: int,
        on_data: DataCallback,
        on_end: EndCallback,
    ) -> None:
        received = 0
        while queued and not stop.is_set():
            try:
                result = self.device.bulk_read(self._generation, size)
            except DeviceError as exc:
                if not stop.is_set():
                    on_end(self._noted(exc))
                return
            if isinstance(result, float):
                stop.wait(min(result / self._bus.speed, 0.02))
                continue
            data, short = result
            queued -= 1
            if stop.is_set():
                return
            self.device.set_queued(self._generation, queued * size)
            on_data(memoryview(data), short)
            received = 0 if short else received + len(data)
            while queued < count and (not total or received + queued * size < total):
                queued += 1
            if not stop.is_set():
                self.device.set_queued(self._generation, queued * size)

    def stop_bulk(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        self.device.set_queued(self._generation, 0)

    def close(self) -> None:
        if not self._closed:
            self.stop_bulk()
            self._closed = True
            self._bus._closed(self)
