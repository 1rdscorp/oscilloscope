# SPDX-License-Identifier: GPL-3.0-or-later
"""A user-space USB/IP client as a ``UsbBackend``, so that the driver can talk to :mod:`fx2_usbip_server`."""

from __future__ import annotations

import socket
import struct
import threading
from collections.abc import Collection

from scopestudio.device.base import DeviceDisconnected, DeviceNotFound
from scopestudio.device.transport import (
    DataCallback,
    EndCallback,
    UsbBackend,
    UsbDeviceEntry,
    UsbFault,
    UsbTransport,
    usb_error,
)

NOT_ISOCHRONOUS = 0xFFFFFFFF


def _receive(sock: socket.socket, count: int) -> bytes:
    data = bytearray()
    while len(data) < count:
        part = sock.recv(count - len(data))
        if not part:
            raise ConnectionError("server closed the connection")
        data += part
    return bytes(data)


class UsbIpBackend(UsbBackend):
    def __init__(self, port: int) -> None:
        self.port = port

    def request(self, code: int, body: bytes = b"") -> tuple[socket.socket, int]:
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.sendall(struct.pack(">HHI", 0x0111, code, 0) + body)
        return sock, struct.unpack(">HHI", _receive(sock, 8))[2]

    def list_devices(self, ids: Collection[tuple[int, int]] = ()) -> list[UsbDeviceEntry]:
        sock, _ = self.request(0x8005)
        with sock:
            if not struct.unpack(">I", _receive(sock, 4))[0]:
                return []
            record = _receive(sock, 312)
        vid, pid, bcd = struct.unpack(">3H", record[300:306])
        if ids and (vid, pid) not in ids:
            return []
        return [UsbDeviceEntry(vid, pid, bcd, "0123456789AB" if vid == 0x04B5 else "", "1-1")]

    def open(self, entry: UsbDeviceEntry) -> UsbTransport:
        sock, status = self.request(0x8003, entry.location.encode().ljust(32, b"\0"))
        if status:
            sock.close()
            raise DeviceNotFound("The device is gone.")
        _receive(sock, 312)
        sock.settimeout(None)
        return UsbIpTransport(sock, entry)


class UsbIpTransport(UsbTransport):
    def __init__(self, sock: socket.socket, entry: UsbDeviceEntry) -> None:
        self.entry = entry
        self.sock = sock
        self.lock = threading.Lock()
        self.changed = threading.Condition()
        self.sequence = 0
        self.answers: dict[int, tuple[int, bytes]] = {}
        self.waiting: dict[int, int] = {}  # sequence -> direction of control transfers
        self.bulk: dict[int, int] = {}  # sequence -> length of queued reads
        self.alive = True
        self.on_data: DataCallback | None = None
        self.on_end: EndCallback | None = None
        self.size = self.remaining = 0
        self.limited = False
        threading.Thread(target=self._reader, daemon=True).start()

    def _submit(
        self, direction: int, endpoint: int, length: int, setup: bytes = bytes(8), out: bytes = b""
    ) -> int:
        with self.lock:
            self.sequence += 1
            number = self.sequence
            if endpoint:
                self.bulk[number] = length
            else:
                self.waiting[number] = direction
            header = struct.pack(">10I", 1, number, 0, direction, endpoint, 0, length, 0, NOT_ISOCHRONOUS, 0)
            try:
                self.sock.sendall(header + setup + out)
            except OSError as error:
                raise usb_error(UsbFault.NO_DEVICE, "talk to the scope") from error
        return number

    def _reader(self) -> None:
        try:
            while True:
                header = _receive(self.sock, 48)
                command, number = struct.unpack(">2I", header[:8])
                if command == 4:
                    continue
                status, size = struct.unpack(">iI", header[20:28])
                if number in self.bulk:
                    data = _receive(self.sock, size)
                    self._bulk_done(number, status, data)
                    continue
                data = _receive(self.sock, size) if self.waiting[number] else b""
                with self.changed:
                    self.answers[number] = status, data
                    self.changed.notify_all()
        except (OSError, KeyError):
            with self.changed:
                self.alive = False
                self.changed.notify_all()
            if self.on_end is not None:
                self.on_end(DeviceDisconnected("The scope was unplugged."))

    def _bulk_done(self, number: int, status: int, data: bytes) -> None:
        length = self.bulk.pop(number)
        if self.on_data is None or status:
            return
        short = len(data) < length
        self.on_data(memoryview(data), short)
        if self.on_data is None:
            return
        if short and self.limited:
            self.remaining = self.total
        if not self.limited or self.remaining > 0:
            self._queue()

    def _queue(self) -> None:
        length = min(self.size, self.remaining) if self.limited else self.size
        self.remaining -= length
        self._submit(1, 6, length)

    def _control(self, setup: bytes, direction: int, length: int, out: bytes, timeout_ms: int) -> bytes:
        number = self._submit(direction, 0, length, setup, out)
        with self.changed:
            if not self.changed.wait_for(
                lambda: number in self.answers or not self.alive, timeout_ms / 1000 + 2
            ):
                raise usb_error(UsbFault.TIMEOUT, "talk to the scope")
            if number not in self.answers:
                raise usb_error(UsbFault.NO_DEVICE, "talk to the scope")
            status, data = self.answers.pop(number)
        if status:
            raise usb_error(UsbFault.STALL, "talk to the scope")
        return data

    def control_write(self, request: int, value: int, data: bytes, timeout_ms: int = 500) -> None:
        self._control(
            struct.pack("<BBHHH", 0x40, request, value, 0, len(data)), 0, len(data), data, timeout_ms
        )

    def control_read(self, request: int, value: int, length: int, timeout_ms: int = 500) -> bytes:
        return self._control(
            struct.pack("<BBHHH", 0xC0, request, value, 0, length), 1, length, b"", timeout_ms
        )

    def start_bulk(
        self, size: int, count: int, on_data: DataCallback, on_end: EndCallback, total: int = 0
    ) -> None:
        self.on_data, self.on_end = on_data, on_end
        self.size, self.total, self.remaining, self.limited = size, total, total, total > 0
        for _ in range(count):
            if not self.limited or self.remaining > 0:
                self._queue()

    def stop_bulk(self) -> None:
        self.on_data = self.on_end = None
        for number in list(self.bulk):
            with self.lock:
                self.sequence += 1
                self.sock.sendall(struct.pack(">6I24x", 2, self.sequence, 0, 0, 0, number))

    def clear_halt(self) -> None:
        pass

    def is_present(self) -> bool:
        return self.alive

    def close(self) -> None:
        self.on_data = self.on_end = None
        self.sock.close()
