# SPDX-License-Identifier: GPL-3.0-or-later
"""The driver against a second, independently written model of the chip (see tests/usbip)."""

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from scopestudio.device.base import DeviceConfig
from scopestudio.device.discovery import find_devices, open_device

sys.path.insert(0, str(Path(__file__).with_name("usbip")))

from client import UsbIpBackend
from fx2_usbip_server import Fx2, Server


@pytest.fixture
def chip():
    return Fx2("counter", 8 << 20)


@pytest.fixture
def backend(chip):
    server = Server(chip, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield UsbIpBackend(server.port)
    server.listener.close()


def record(device, samples, timeout=10.0):
    blocks, errors, enough = [], [], threading.Event()

    def on_data(data, discontinuity):
        blocks.append((data.copy(), discontinuity))
        if sum(len(b) for b, _ in blocks) >= samples:
            enough.set()

    device.start(on_data, errors.append)
    assert enough.wait(timeout), errors
    device.stop()
    assert not errors
    return blocks


def test_upload_configure_and_stream(chip, backend):
    (found,) = find_devices(backend=backend)
    assert found.state == "no_firmware"
    device = open_device(found, backend=backend)
    try:
        assert chip.running_firmware
        assert device.calibration.offset["CH1"][1] == pytest.approx(3)
        assert device.calibration.offset["CH2"][1] == pytest.approx(-2)
        device.configure(DeviceConfig(sample_rate=8e6, range_ch1=10, range_ch2=5))
        assert (chip.rate, chip.channels, chip.gains) == (8e6, 2, [10, 5])
        blocks = record(device, 1_000_000)
        assert blocks[0][1] and not any(flag for _, flag in blocks[1:])
        data = np.concatenate([block for block, _ in blocks]).astype(int)
        assert (np.diff(data[:, 0]) % 251 == 1).all()
        assert (np.diff(data[:, 1]) % 241 == 1).all()
    finally:
        device.close()


def test_single_channel_and_blocks(chip, backend):
    device = open_device(backend=backend)
    try:
        applied = device.configure(DeviceConfig(sample_rate=30e6, channels=("CH1",), block=20_000))
        assert chip.channels == 1 and applied.sample_rate == 30e6
        blocks = record(device, 200_000)
        assert sum(flag for _, flag in blocks) >= 5
        assert all((np.diff(b[:, 0].astype(int)) % 251 == 1).all() for b, _ in blocks)
    finally:
        device.close()


def test_commands_while_streaming_do_not_corrupt_the_data(chip, backend):
    device = open_device(backend=backend)
    try:
        device.configure(DeviceConfig(sample_rate=4e6))
        pieces, errors = [], []
        device.start(lambda data, gap: pieces.append((data.copy(), gap)), errors.append)
        for frequency in (50.0, 1000.0, 25_000.0):
            time.sleep(0.1)
            assert device.set_cal_frequency(frequency) == pytest.approx(frequency, rel=0.01)
        time.sleep(0.1)
        device.stop()
        assert not errors and sum(gap for _, gap in pieces) == 4
        run = np.concatenate([p for p, _ in pieces]).astype(int)
        starts = np.cumsum([len(p) for p, _ in pieces])[:-1][[gap for _, gap in pieces[1:]]] - 1
        steps = np.delete(np.diff(run[:, 0]) % 251, starts)
        assert (steps == 1).all()
    finally:
        device.close()
