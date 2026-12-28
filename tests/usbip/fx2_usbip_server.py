# SPDX-License-Identifier: GPL-3.0-or-later
"""A Hantek 6022BE on the network: USB/IP server that behaves like the real FX2 chip.

With a USB/IP client the operating system sees a real USB device, so the whole stack below our Python code
(driver package, WinUSB, libusb, firmware upload, re-enumeration, queued bulk transfers) runs without a scope.

It is deliberately independent of ``scopestudio.device.emulator``: a mistake in one model shows up as a
disagreement with the other.  Descriptors are read from the shipped firmware image itself.

    python fx2_usbip_server.py [--pattern counter|scope] [--port 3240]
    usbip attach -r 127.0.0.1 -b 1-1        # again after the firmware upload, as the device re-enumerates
"""

from __future__ import annotations

import argparse
import collections
import logging
import math
import socket
import struct
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("fx2")
FIRMWARE = Path(__file__).resolve().parents[2] / "src/scopestudio/device/firmware/dso6022be-firmware.hex"
BUS_ID = "1-1"
EPIPE, ENODEV, ECONNRESET = -32, -19, -104

LOADER_DEVICE = bytes.fromhex("12010002ffffff40b404226000000000 0001".replace(" ", ""))
LOADER_CONFIG = bytes.fromhex("0902120001010080320904000000ffffff00")

RATES = {
    48: 48e6, 30: 30e6, 24: 24e6, 16: 16e6, 15: 15e6, 12: 12e6, 10: 10e6, 8: 8e6, 6: 6e6, 5: 5e6, 4: 4e6,
    3: 3e6, 2: 2e6, 1: 1e6, 150: 500e3, 164: 400e3, 140: 400e3, 120: 200e3, 113: 128e3, 110: 100e3,
    106: 64e3, 105: 50e3, 104: 40e3, 103: 32e3, 102: 20e3,
}  # fmt: skip


def load_image(path: Path) -> bytes:
    image = bytearray(0x4000)
    for line in path.read_text(encoding="ascii").split():
        record = bytes.fromhex(line[1:])
        if record[3] == 0:
            address = record[1] << 8 | record[2]
            image[address : address + record[0]] = record[4:-1]
    return bytes(image)


class Stall(Exception):
    pass


class Fx2:
    """State of the chip.  ``generation`` changes whenever it drops off the bus."""

    def __init__(self, pattern: str, fifo: int) -> None:
        self.reference = load_image(FIRMWARE)
        self.pattern, self.fifo = pattern, fifo
        self.eeprom = bytearray(b"\xff" * 256)
        self.eeprom[:8] = bytes.fromhex("c0b4042260000000")
        for i in range(8):
            self.eeprom[8 + 2 * i], self.eeprom[9 + 2 * i] = 131, 126
            self.eeprom[24 + 2 * i], self.eeprom[25 + 2 * i] = 132, 125
        self.lock = threading.RLock()
        self.generation = 0
        self.available_at = 0.0
        self.running_firmware = False
        self.ram = bytearray(0x4000)
        self.reset_state()

    def reset_state(self) -> None:
        self.in_reset = False
        self.channels, self.rate, self.gains = 2, 1e6, [1, 1]
        self.sampling = False
        self.alt = 0
        self.started = 0.0
        self.consumed = 0  # bytes handed out since start
        self.lost = 0

    # -- descriptors -----------------------------------------------------------------

    @property
    def device_descriptor(self) -> bytes:
        return self.reference[0x3D00:0x3D12] if self.running_firmware else LOADER_DEVICE

    def descriptor(self, kind: int, index: int) -> bytes:
        if kind == 1:
            return self.device_descriptor
        if kind == 2:
            return self.reference[0x3D1C : 0x3D1C + 137] if self.running_firmware else LOADER_CONFIG
        if kind == 3 and self.running_firmware and index <= 3:
            if index == 0:
                return b"\x04\x03\x09\x04"
            text = ("", "OpenHantek", "DSO-6022BE", "0123456789AB")[index].encode("utf-16-le")
            return bytes([len(text) + 2, 3]) + text
        if kind == 6 and self.running_firmware:
            return self.reference[0x3D12:0x3D1C]
        raise Stall

    # -- control requests ------------------------------------------------------------

    def control(self, setup: bytes, data: bytes) -> bytes:
        request_type, request, value, _index, length = struct.unpack("<BBHHH", setup)
        with self.lock:
            if request_type & 0x60 == 0x40:
                return self.vendor(request_type, request, value, data, length)
            if request == 6:
                return self.descriptor(value >> 8, value & 0xFF)[:length]
            if request == 0:
                return b"\0\0"[:length]
            if request == 8:
                return b"\0"  # the firmware always answers 0
            if request == 10:
                return bytes([self.alt])
            if request == 11:
                self.alt = value
                return b""
            if request in (1, 3, 5, 9):
                return b""
        raise Stall

    def vendor(self, request_type: int, request: int, value: int, data: bytes, length: int) -> bytes:
        reading = bool(request_type & 0x80)
        if request == 0xA0:
            return self.ram_access(value, data, length, reading)
        if not self.running_firmware:
            raise Stall
        self.sampling = False  # the firmware stops before it even looks at the request
        if request == 0xA2:
            if reading:
                return bytes(self.eeprom[value : value + length])
            time.sleep(0.004 * len(data))
            self.eeprom[value : value + len(data)] = data
            return b""
        if not 0xE0 <= request <= 0xE6 or reading or not data:
            raise Stall
        argument = data[0]
        if request in (0xE0, 0xE1):
            if argument not in (1, 2, 5, 10):
                raise Stall
            self.gains[request - 0xE0] = argument
        elif request == 0xE2:
            if argument not in RATES:
                raise Stall
            self.rate = RATES[argument]
        elif request == 0xE3 and argument == 1:
            self.sampling, self.started, self.consumed = True, time.perf_counter(), 0
        elif request == 0xE4:
            if argument not in (1, 2):
                raise Stall
            self.channels = argument
        elif request == 0xE6 and argument in (101, 102):
            raise Stall
        return b""

    def ram_access(self, address: int, data: bytes, length: int, reading: bool) -> bytes:
        if address == 0xE600:
            released = self.in_reset and data and data[0] == 0
            self.in_reset = bool(data and data[0])
            if released:
                self.boot()
            return b""
        if address + max(len(data), length) > 0x4000:
            raise Stall
        if reading:
            address &= ~1  # the chip ignores the lowest bit when its RAM is read
            return bytes(self.ram[address : address + length])
        self.ram[address : address + len(data)] = data
        return b""

    def boot(self) -> None:
        used = np.frombuffer(self.reference, np.uint8) != 0
        same = np.frombuffer(bytes(self.ram), np.uint8) == np.frombuffer(self.reference, np.uint8)
        if not same[used].all():
            log.error(
                "uploaded image differs from the shipped firmware in %d bytes", int((~same[used]).sum())
            )
            return
        log.info("firmware accepted, re-enumerating")
        self.reset_state()
        self.running_firmware = True
        self.generation += 1
        self.available_at = time.monotonic() + 1.6

    # -- samples -----------------------------------------------------------------------

    def bytes_ready(self) -> int:
        """Bytes waiting in the FIFO; drops whole packets when the host is too slow."""
        if not self.sampling:
            return 0
        produced = int((time.perf_counter() - self.started) * self.rate * self.channels)
        waiting = produced - self.consumed
        if waiting > self.fifo:
            drop = (waiting - self.fifo + 511) // 512 * 512
            self.consumed += drop
            self.lost += drop
            waiting -= drop
        return waiting

    def take(self, count: int) -> bytes:
        first = self.consumed // self.channels
        n = count // self.channels
        index = np.arange(first, first + n)
        out = np.empty((n, self.channels), np.uint8)
        if self.pattern == "counter":
            out[:, 0] = index % 251
            if self.channels == 2:
                out[:, 1] = index % 241
        else:
            t = index / self.rate
            volts = np.where(t * 1000 % 1 < 0.5, 2.0, 0.0)
            out[:, 0] = np.clip(np.rint(131 + volts * 24.75 * self.gains[0]), 0, 255)
            if self.channels == 2:
                volts = 0.4 * np.sin(2 * math.pi * 5000 * t)
                out[:, 1] = np.clip(np.rint(126 + volts * 24.75 * self.gains[1]), 0, 255)
        garbage = max(0, min(n, 1024 // self.channels - first))
        out[:garbage] = 0
        self.consumed += count
        return out.tobytes()


class Connection:
    """One imported device, i.e. one plug-in cycle."""

    def __init__(self, sock: socket.socket, chip: Fx2) -> None:
        self.sock, self.chip = sock, chip
        self.generation = chip.generation
        self.send_lock = threading.Lock()
        self.pending: collections.deque[tuple[int, int]] = collections.deque()  # seqnum, length
        self.open = True

    def serve(self) -> None:
        threading.Thread(target=self.bulk_loop, daemon=True).start()
        try:
            while self.open:
                self.handle(self.receive(48))
                if self.chip.generation != self.generation:
                    time.sleep(0.05)
                    break
        except (ConnectionError, OSError) as error:
            log.info("connection ended: %s", error)
        finally:
            self.open = False
            self.sock.close()

    def receive(self, count: int) -> bytes:
        data = bytearray()
        while len(data) < count:
            part = self.sock.recv(count - len(data))
            if not part:
                raise ConnectionError("client closed the connection")
            data += part
        return bytes(data)

    def handle(self, header: bytes) -> None:
        command, sequence, _, direction, endpoint = struct.unpack(">5I", header[:20])
        if command == 2:  # unlink
            target = struct.unpack(">I", header[20:24])[0]
            with self.chip.lock:
                found = [item for item in self.pending if item[0] == target]
                for item in found:
                    self.pending.remove(item)
            self.send(struct.pack(">5Ii24x", 4, sequence, 0, 0, 0, ECONNRESET if found else 0))
            return
        if command != 1:
            raise ConnectionError(f"unknown command {command}")
        length = struct.unpack(">I", header[24:28])[0]
        setup = header[40:48]
        payload = self.receive(length) if direction == 0 and length else b""
        if endpoint == 0:
            try:
                answer, status = self.chip.control(setup, payload), 0
            except Stall:
                answer, status = b"", EPIPE
            if setup[0] & 0x60 == 0x40:
                log.debug("vendor %s -> %d", setup.hex(), status)
            size = len(answer) if direction else len(payload)
            self.reply(sequence, status, size, answer if direction else b"")
        elif direction == 1:
            with self.chip.lock:
                self.pending.append((sequence, length))
        else:
            self.reply(sequence, EPIPE, 0, b"")

    def reply(self, sequence: int, status: int, size: int, data: bytes) -> None:
        self.send(struct.pack(">5Ii4I8x", 3, sequence, 0, 0, 0, status, size, 0, 0xFFFFFFFF, 0) + data)

    def send(self, data: bytes) -> None:
        with self.send_lock:
            self.sock.sendall(data)

    def bulk_loop(self) -> None:
        was_sampling = False
        while self.open:
            replies = []
            with self.chip.lock:
                ready = self.chip.bytes_ready()
                while self.pending and self.pending[0][1] <= ready:
                    sequence, length = self.pending.popleft()
                    replies.append((sequence, self.chip.take(length)))
                    ready -= length
                if was_sampling and not self.chip.sampling and self.pending:
                    replies.append((self.pending.popleft()[0], b""))  # stop commits a short packet
                was_sampling = self.chip.sampling
            for sequence, data in replies:
                try:
                    self.reply(sequence, 0, len(data), data)
                except OSError:
                    return
            if not replies:
                time.sleep(0.0005)


class Server:
    def __init__(self, chip: Fx2, host: str = "127.0.0.1", port: int = 3240) -> None:
        self.chip = chip
        self.listener = socket.create_server((host, port))
        self.port = self.listener.getsockname()[1]

    def serve_forever(self) -> None:
        while True:
            try:
                sock, address = self.listener.accept()
            except OSError:
                return
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self.greet, args=(sock, address), daemon=True).start()

    def record(self) -> bytes:
        device = self.chip.device_descriptor
        vendor, product, release = struct.unpack("<HHH", device[8:14])
        return struct.pack(
            ">256s32s3I3H6B", b"/sys/devices/fx2", BUS_ID.encode(), 1, 2, 3,
            vendor, product, release, *device[4:7], 1, 1, 1,
        )  # fmt: skip

    def greet(self, sock: socket.socket, address: object) -> None:
        connection = Connection(sock, self.chip)
        try:
            version, code, _ = struct.unpack(">HHI", connection.receive(8))
            present = time.monotonic() >= self.chip.available_at
            if code == 0x8005:
                body = struct.pack(">I", int(present))
                if present:
                    body += self.record() + b"\xff\0\0\0"
                sock.sendall(struct.pack(">HHI", version, 0x0005, 0) + body)
                sock.close()
            elif code == 0x8003:
                bus_id = connection.receive(32).rstrip(b"\0").decode()
                if bus_id != BUS_ID or not present:
                    sock.sendall(struct.pack(">HHI", version, 0x0003, 1))
                    sock.close()
                    return
                sock.sendall(struct.pack(">HHI", version, 0x0003, 0) + self.record())
                log.info("%s imported the device", address)
                connection.serve()
        except (ConnectionError, OSError, struct.error) as error:
            log.info("greeting failed: %s", error)
            sock.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pattern", choices=("counter", "scope"), default="scope")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3240)
    parser.add_argument("--fifo", type=int, default=4 << 20, help="bytes buffered before samples are lost")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(message)s"
    )
    server = Server(Fx2(args.pattern, args.fifo), args.host, args.port)
    log.info("listening on port %d", server.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
