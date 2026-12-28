# SPDX-License-Identifier: GPL-3.0-or-later
"""Ring buffer: absolute indices, wrap-around, gaps, waiting and concurrent use."""

import threading
import time

import numpy as np
import pytest

from scopestudio.acquisition.ring import DataLost, RingBuffer
from timing import budget


def pattern(start: int, stop: int, channel: int = 0) -> np.ndarray:
    """A byte that can be told from its absolute index (period 251 is prime to any capacity)."""
    return ((np.arange(start, stop) * (1 + 2 * channel) + 7 * channel) % 251).astype(np.uint8)


def frames(start: int, stop: int, channels: int = 2) -> np.ndarray:
    return np.stack([pattern(start, stop, c) for c in range(channels)], axis=1)


def test_random_chunks_and_reads_match_the_stream():
    rng = np.random.default_rng(1)
    ring, end = RingBuffer(("CH1", "CH2"), 1000), 0
    for _ in range(300):
        n = int(rng.integers(0, 400))
        ring.append(frames(end, end + n))
        end += n
        assert ring.end == end
        assert ring.first == max(0, end - 1000)
        assert len(ring) == min(end, 1000)
        a, b = sorted(int(v) for v in rng.integers(ring.first, end + 1, 2))
        for c in (0, 1):
            np.testing.assert_array_equal(ring.read(c, a, b), pattern(a, b, c))
        np.testing.assert_array_equal(ring.read_all(a, b), frames(a, b).T)


def test_chunk_larger_than_the_buffer_keeps_its_end():
    ring = RingBuffer(1, 100)
    ring.append(pattern(0, 30))
    ring.append(pattern(30, 1030))
    assert (ring.first, ring.end) == (930, 1030)
    np.testing.assert_array_equal(ring.read(0, 930, 1030), pattern(930, 1030))


def test_read_returns_a_copy_and_append_copies_its_input():
    ring, data = RingBuffer(1, 10), np.arange(5, dtype=np.uint8)
    ring.append(data)
    data[:] = 99
    out = ring.read(0, 0, 5)
    out[:] = 77
    np.testing.assert_array_equal(ring.read(0, 0, 5), np.arange(5))


def test_reading_outside_the_stored_range_raises():
    ring = RingBuffer(1, 10)
    ring.append(pattern(0, 25))
    for a, b in ((14, 20), (20, 26), (0, 1)):
        with pytest.raises(DataLost):
            ring.read(0, a, b)
    assert ring.read(0, 20, 20).size == 0


def test_wrong_shapes_are_refused():
    ring = RingBuffer(2, 10)
    with pytest.raises(ValueError):
        ring.append(np.zeros((5, 3), np.uint8))
    with pytest.raises(ValueError):
        ring.append(np.zeros(5, np.uint8))
    with pytest.raises(ValueError):
        RingBuffer(0, 10)
    with pytest.raises(ValueError):
        RingBuffer(1, 0)


def test_gaps_delimit_contiguous_runs():
    ring = RingBuffer(1, 1000)
    ring.append(pattern(0, 100), True)  # the start of a stream is no gap
    ring.append(pattern(100, 200))
    ring.append(pattern(200, 300), True)
    ring.append(pattern(300, 350), True)
    assert ring.discontinuities() == [200, 300]
    assert ring.discontinuities(201, 300) == []
    assert ring.discontinuities(200, 301) == [200, 300]
    assert [ring.contiguous_from(i) for i in (0, 199, 200, 299, 300, 349)] == [200, 200, 300, 300, 350, 350]
    assert [ring.contiguous_start(i) for i in (0, 199, 200, 299, 300, 349)] == [0, 0, 200, 200, 300, 300]


def test_overwritten_gaps_are_forgotten():
    ring = RingBuffer(1, 100)
    ring.append(pattern(0, 50))
    ring.append(pattern(50, 100), True)
    ring.append(pattern(100, 160))
    assert ring.first == 60
    assert ring.discontinuities() == []
    assert ring.contiguous_start(159) == 60
    assert ring.contiguous_from(60) == 160


def test_gap_announced_without_data_applies_to_the_next_sample():
    ring = RingBuffer(1, 100)
    ring.append(pattern(0, 10))
    ring.append(np.empty((0, 1), np.uint8), True)
    ring.append(pattern(10, 20))
    assert ring.discontinuities() == [10]


def test_other_sample_types():
    ring = RingBuffer(3, 10, dtype=np.uint16)
    ring.append(np.array([[1, 2, 60000]], np.uint16))
    assert ring.read(2, 0, 1)[0] == 60000
    assert ring.nbytes == 60


def test_wait_for():
    ring = RingBuffer(1, 100)
    ring.append(pattern(0, 10))
    assert ring.wait_for(10, 0)
    started = time.monotonic()
    assert not ring.wait_for(11, 0.02)
    assert time.monotonic() - started >= 0.02

    writer = threading.Timer(0.02, lambda: ring.append(pattern(10, 20)))
    writer.start()
    assert ring.wait_for(15, 5)
    assert ring.end == 20

    waker = threading.Timer(0.02, ring.wake)
    waker.start()
    started = time.monotonic()
    assert not ring.wait_for(1000, 5)
    assert time.monotonic() - started < 2


def test_wake_before_the_wait_is_not_lost():
    ring = RingBuffer(1, 100)
    ticket = ring.wakeups
    ring.wake()
    started = time.monotonic()
    assert not ring.wait_for(1, 5, ticket=ticket)
    assert time.monotonic() - started < 1


def test_concurrent_reader_never_sees_mixed_data():
    ring, stop = RingBuffer(1, 1 << 16), threading.Event()
    rng = np.random.default_rng(2)
    source = pattern(0, 251 * 64)

    def write() -> None:
        end = 0
        while not stop.is_set():
            n = 251 * 8
            offset = end % 251
            ring.append(source[offset : offset + n])
            end += n

    thread = threading.Thread(target=write)
    thread.start()
    good = lost = 0
    try:
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline or good < 50:
            end = ring.end
            begin = max(0, end - int(rng.integers(1, 1 << 16)))
            try:
                data = ring.read(0, begin, end)
            except DataLost:
                lost += 1
                continue
            np.testing.assert_array_equal(data, source[(np.arange(begin, end) % 251)])
            good += 1
    finally:
        stop.set()
        thread.join()
    assert good >= 50


def test_append_is_much_faster_than_the_usb_stream():
    ring, chunk = RingBuffer(2, 1 << 23), np.zeros((1 << 17, 2), np.uint8)
    ring.append(np.zeros((1 << 23, 2), np.uint8))  # touch the memory first
    started = time.perf_counter()
    for _ in range(200):  # 52 MB, more than one second of the fastest stream
        ring.append(chunk)
    assert time.perf_counter() - started < budget(0.5)
