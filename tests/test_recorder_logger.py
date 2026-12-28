# SPDX-License-Identifier: GPL-3.0-or-later
"""Raw stream recordings and the measurement logger."""

from __future__ import annotations

import csv
import os
import shutil
import struct
import threading
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from scopestudio.acquisition.planner import DEFAULT_CAPABILITIES, AcquisitionPlan, plan
from scopestudio.core.types import Coupling, FilterKind, ScopeSettings
from scopestudio.device.base import COUNTS_PER_VOLT, Calibration, DeviceInfo
from scopestudio.io import recorder as recorder_module
from scopestudio.io.importers import import_file, load_any
from scopestudio.io.logger import AlarmEvent, Column, Limit, MeasurementLogger
from scopestudio.io.paths import FileError
from scopestudio.io.recorder import BUCKET, RecordingReader, StreamRecorder
from timing import budget

RATE = 1e6


def make_plan(rate: float = RATE, channels: int = 2, gain: int = 1) -> AcquisitionPlan:
    settings = ScopeSettings()
    settings.ch2.enabled = channels == 2
    base = plan(settings, DEFAULT_CAPABILITIES)
    names = ("CH1", "CH2")[:channels]
    return replace(base, sample_rate=rate, channels=names, range_ch1=gain, range_ch2=gain, block=0)


class Clock:
    """Arrival times under the control of the test."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Feeder:
    """Plays the device thread: samples arrive as soon as they have been taken."""

    def __init__(self, recorder: StreamRecorder, clock: Clock) -> None:
        self.recorder, self.clock = recorder, clock

    def send(
        self, samples: np.ndarray, discontinuity: bool = False, p: AcquisitionPlan | None = None
    ) -> None:
        p = p or make_plan(channels=samples.shape[1])
        self.clock.now += len(samples) / p.sample_rate
        self.recorder.tap(samples, discontinuity, p)


def ramp(n: int, channels: int = 2, start: int = 0) -> np.ndarray:
    """Codes that tell the sample index modulo 200; CH2 = 255 - CH1."""
    a = ((np.arange(start, start + n) % 200) + 20).astype(np.uint8)
    return np.stack((a, 255 - a), axis=1)[:, :channels]


@pytest.fixture
def path(tmp_path) -> Path:
    return tmp_path / "r.s6rec"


def record(path: Path, blocks: list[tuple[np.ndarray, bool, AcquisitionPlan | None, float]], **options):
    """Record blocks of (samples, discontinuity, plan, seconds that nothing arrives before)."""
    clock = Clock()
    with StreamRecorder(path, clock=clock, min_free_bytes=0, **options) as recorder:
        feeder = Feeder(recorder, clock)
        for samples, discontinuity, p, pause in blocks:
            clock.now += pause
            feeder.send(samples, discontinuity, p)
        return recorder.close()


# --------------------------------------------------------------------------------------
# Recorder
# --------------------------------------------------------------------------------------


def test_round_trip(path):
    settings = ScopeSettings()
    settings.ch1.probe = 10.0
    settings.ch2.label = "ref"
    calibration = Calibration()
    calibration.offset["CH1"][1] = 2.0
    calibration.gain["CH2"][1] = 1.1
    data = ramp(100_000)
    blocks = [(data[i : i + 7777], i == 0, None, 0.0) for i in range(0, len(data), 7777)]
    status = record(
        path, blocks, settings=settings, calibration=calibration, device=DeviceInfo("Hantek 6022BE", "SN1"), note="µ",
        chunk_bytes=20_000,
    )  # fmt: skip
    assert (status.state, status.samples, status.gaps, status.dropped_blocks) == ("finished", 100_000, 0, 0)
    assert status.seconds == pytest.approx(0.1)

    with RecordingReader(path) as reader:
        assert reader.complete
        assert reader.warnings == []
        assert reader.samples == 100_000
        assert reader.channels == ("CH1", "CH2")
        assert (reader.t_start, reader.t_stop) == (0.0, pytest.approx(0.1))
        assert reader.gaps == []
        assert reader.device["serial"] == "SN1"
        assert reader.created == pytest.approx(time.time(), abs=5)
        assert reader.frame(0.05, 0.06).wall_time == pytest.approx(reader.created + 0.05, abs=1e-6)
        assert reader.note == "µ"
        np.testing.assert_array_equal(reader.raw(0, 0, 100_000), data)
        np.testing.assert_array_equal(reader.raw(0, 9_990, 10_020), data[9_990:10_020])

        trace = reader.trace("CH1", 0.0123, 0.0456)
        assert len(trace.y) == 33_300
        assert trace.t0 == pytest.approx(0.0123)
        expected = (data[12_300:45_600, 0] - 128.0 - 2.0) / COUNTS_PER_VOLT[1] * 10
        np.testing.assert_allclose(trace.y, expected, atol=1e-5)
        assert trace.lsb == pytest.approx(10 / COUNTS_PER_VOLT[1])

        frame = reader.frame(-5.0, 99.0)
        assert len(frame["CH2"].y) == 100_000
        np.testing.assert_allclose(frame["CH2"].y, (data[:, 1] - 128.0) * 1.1 / COUNTS_PER_VOLT[1], atol=1e-5)
        assert frame["CH2"].label == "ref"
        assert frame.overrun is False
        assert frame.settings.ch1.probe == 10.0
        with pytest.raises(FileError, match="no samples"):
            reader.trace("CH1", 0.2, 0.3)
        with pytest.raises(FileError, match="at most"):
            reader.trace("CH1", 0.0, 0.1, max_samples=1000)
        assert len(reader.trace("CH1", 0.0, 0.1, max_samples=1000, shorten=True).y) == 1000


@pytest.mark.parametrize("crash", [False, True])
def test_a_corrected_probe_factor_is_right_for_the_whole_recording(path, tmp_path, crash):
    first, clock = ScopeSettings(), Clock()
    first.ch2.label = "clock"
    corrected = first.copy()
    corrected.ch1.probe, corrected.ch1.invert = 10.0, True
    corrected.ch2.unit, corrected.ch2.unit_per_volt = "A", 5.0
    recorder = StreamRecorder(path, clock=clock, min_free_bytes=0, settings=first, flush_seconds=0.01)
    feeder = Feeder(recorder, clock)
    feeder.send(ramp(5000), True)
    recorder.follow(first)  # nothing new
    feeder.send(ramp(5000, start=5000))
    recorder.follow(corrected)
    feeder.send(ramp(5000, start=10_000))
    recorder.close("The end.")
    assert recorder.status.reason == "The end."
    if crash:
        path = truncated(path, path.stat().st_size - 40)
    with RecordingReader(path) as reader:
        assert reader.rescaled and any("changed during the recording" in text for text in reader.warnings)
        assert reader.gaps == [] and reader.samples == 15_000 and reader.complete != crash
        volts = (ramp(15_000)[:, 0] - 128.0) / COUNTS_PER_VOLT[1]
        np.testing.assert_allclose(reader.trace("CH1", 0, 1).y, -10 * volts, atol=1e-5)
        current = reader.trace("CH2", 0, 1)
        assert (current.unit, current.label) == ("A", "clock")
        reader.save_range(tmp_path / "part.s6rec", 0.002, 0.004)
        reader.rescale(first)
        np.testing.assert_allclose(reader.trace("CH1", 0, 1).y, volts, atol=1e-5)
    with RecordingReader(tmp_path / "part.s6rec") as part:
        assert part.settings.ch1.probe == 10.0 and part.settings.ch2.unit == "A" and not part.rescaled
    with pytest.raises(FileError, match="closed"):
        part.trace("CH1", 0, 1)


def test_scaling_can_be_changed_afterwards(path):
    record(path, [(ramp(5000), True, None, 0.0)])
    with RecordingReader(path) as reader:
        volts = reader.trace("CH1", 0, 1).y
        reader.settings.ch1.invert = True
        reader.settings.ch1.unit, reader.settings.ch1.unit_per_volt = "A", 2.0
        reader.settings.ch1.unit_offset = 0.5
        reader.settings.ch1.deskew_s = 1e-6
        trace = reader.trace("CH1", 0, 1)
        np.testing.assert_allclose(trace.y, 0.5 - 2 * volts, atol=1e-5)
        assert (trace.unit, trace.t0) == ("A", 1e-6)
        view = reader.overview("CH1", 0, 5e-3, 10)
        np.testing.assert_allclose(view.low, np.full(10, trace.y.min()), atol=1e-5)
        np.testing.assert_allclose(view.high, np.full(10, trace.y.max()), atol=1e-5)
        reader.settings.ch1 = ScopeSettings().ch1
        reader.settings.ch1.coupling = Coupling.AC
        trace = reader.trace("CH1", 0, 1)
        assert abs(float(trace.y.mean())) < 1e-3
        view = reader.overview("CH1", 0, 5e-3, 1)
        assert view.high[0] == pytest.approx(trace.y.max(), abs=1e-5)


def test_clipping_is_reported(path):
    data = ramp(3000)
    data[1500, 0] = 255
    record(path, [(data, True, None, 0.0)])
    with RecordingReader(path) as reader:
        trace = reader.trace("CH1", 1e-3, 2e-3)
        assert (trace.clipped_low, trace.clipped_high) == (False, True)
        assert not reader.trace("CH1", 0, 1.4e-3).clipped_high
        reader.settings.ch1.invert = True
        trace = reader.trace("CH1", 1e-3, 2e-3)
        assert (trace.clipped_low, trace.clipped_high) == (True, False)


def test_filter_has_no_seams(path):
    """A filtered range equals the same range cut out of the filtered whole."""
    rng = np.random.default_rng(0)
    data = rng.integers(60, 200, (50_000, 1), dtype=np.uint8)
    record(path, [(data, True, None, 0.0)])
    with RecordingReader(path) as reader:
        reader.settings.ch1.filter.kind = FilterKind.LOWPASS
        reader.settings.ch1.filter.high_hz = 20e3
        whole = reader.trace("CH1", 0, 1).y
        part = reader.trace("CH1", 0.02, 0.021).y
        np.testing.assert_allclose(part, whole[20_000:21_000], atol=1e-4)


def test_gap_from_an_interrupted_stream(path):
    data = ramp(30_000)
    status = record(
        path,
        [
            (data[:10_000], True, None, 0),
            (data[10_000:20_000], True, None, 0.25),
            (data[20_000:], False, None, 0),
        ],
    )
    assert status.gaps == 1
    assert status.seconds == pytest.approx(0.28, abs=1e-4)
    with RecordingReader(path) as reader:
        (gap,) = reader.gaps
        assert gap.t_start == pytest.approx(0.01)
        assert gap.duration == pytest.approx(0.25, abs=1e-4)
        assert "interrupted" in gap.reason
        frame = reader.frame(0.009, 0.261)
        assert frame.overrun is True
        y = frame["CH1"].y
        assert len(y) == pytest.approx(252_000, abs=2)
        hole = np.isnan(y)
        assert np.isfinite(y[:1000]).all()
        assert hole[1000:250_900].all()
        assert np.isfinite(y[251_005:]).all()
        volts = (data[10_005:10_500, 0] - 128.0) / COUNTS_PER_VOLT[1]
        second = np.flatnonzero(hole)[-1] + 1
        np.testing.assert_allclose(y[second + 5 : second + 500], volts, atol=1e-5)
        assert reader.frame(0.0, 0.01).overrun is False
        assert reader.gaps_between(0.1, 0.2) == [gap]
        assert reader.gaps_between(0.27, 0.28) == []
        # The overview is empty inside the gap, and only there.
        view = reader.overview("CH1", 0.0, 0.28, 28)
        np.testing.assert_array_equal(np.isnan(view.low), [False] + [True] * 25 + [False] * 2)


class SlowDisk:
    """Lets the writer wait until the test allows it to go on."""

    def __init__(self, monkeypatch) -> None:
        self.go = threading.Event()
        original = recorder_module.RecordingWriter.add
        gate = self.go

        def add(self, samples):
            gate.wait(10)
            original(self, samples)

        monkeypatch.setattr(recorder_module.RecordingWriter, "add", add)


def test_full_queue_never_blocks_and_counts(path, monkeypatch):
    disk = SlowDisk(monkeypatch)
    clock = Clock()
    data = ramp(100_000)
    recorder = StreamRecorder(path, clock=clock, min_free_bytes=0, queue_bytes=40_000)
    feeder = Feeder(recorder, clock)
    slowest = 0.0
    for i in range(10):
        started = time.perf_counter()
        feeder.send(data[i * 5000 : (i + 1) * 5000], i == 0)
        slowest = max(slowest, time.perf_counter() - started)
    assert slowest < 0.5
    status = recorder.status
    assert status.dropped_blocks == 6  # four blocks of 10 kB fit
    assert status.dropped_samples == 30_000
    assert status.queue_fill == 1.0
    disk.go.set()
    deadline = time.monotonic() + 10
    while recorder.status.queue_fill > 0 and time.monotonic() < deadline:
        time.sleep(0.001)
    feeder.send(data[50_000:55_000])
    status = recorder.close()
    assert (status.samples, status.gaps, status.dropped_blocks) == (25_000, 1, 6)
    with RecordingReader(path) as reader:
        (gap,) = reader.gaps
        # The samples were counted, so the time is exact although blocks are missing.
        assert (gap.lost_samples, gap.t_start, gap.t_stop) == (
            30_000,
            pytest.approx(0.02),
            pytest.approx(0.05),
        )
        assert "slow" in gap.reason
        y = reader.trace("CH1", 0.0, 1.0).y
        assert len(y) == 55_000
        np.testing.assert_allclose(
            y[50_000:], (data[50_000:55_000, 0] - 128.0) / COUNTS_PER_VOLT[1], atol=1e-5
        )
        assert int(np.isnan(y).sum()) == 30_000


def test_change_of_range_and_rate(path):
    first, second, third = make_plan(gain=1), make_plan(gain=10), make_plan(rate=2e6, channels=1)
    data = ramp(4000)
    record(path, [(data, True, first, 0), (data, True, second, 0), (data[:, :1], True, third, 0)])
    with RecordingReader(path) as reader:
        assert [p.sample_rate for p in reader.parts] == [1e6, 1e6, 2e6]
        assert [p.ranges["CH1"] for p in reader.parts] == [1, 10, 1]
        assert len(reader.gaps) == 2
        assert "settings" in reader.gaps[0].reason
        assert reader.t_stop == pytest.approx(0.010)
        frame = reader.frame(0.0, 0.010)
        ch1, ch2 = frame["CH1"].y, frame["CH2"].y
        assert len(ch1) == 10_000
        np.testing.assert_allclose(ch1[:4000], (data[:, 0] - 128.0) / 24.75, atol=1e-5)
        np.testing.assert_allclose(ch1[4000:8000], (data[:, 0] - 128.0) / 250.0, atol=1e-5)
        # The last part has twice the rate; every second sample is shown.
        np.testing.assert_allclose(ch1[8000:], (data[::2, 0] - 128.0) / 24.75, atol=1e-5)
        assert np.isnan(ch2[8000:]).all()
        view = reader.overview("CH1", 0.0, 0.010, 10)
        assert view.high[0] == pytest.approx((219 - 128) / 24.75, abs=1e-5)
        assert view.high[5] == pytest.approx((219 - 128) / 250, abs=1e-5)


@pytest.mark.parametrize("chunk_bytes", [3 * BUCKET, 65_536, 1 << 22])
def test_overview_against_brute_force(path, chunk_bytes):
    rng = np.random.default_rng(2)
    n = 1_000_003
    data = rng.normal(128, 10, (n, 2)).clip(0, 255).astype(np.uint8)
    data[765_432, 0], data[123_456, 0] = 255, 0  # single samples must stay visible at any zoom
    blocks = [(data[i : i + 100_000], i == 0, None, 0.0) for i in range(0, n, 100_000)]
    record(path, blocks, chunk_bytes=chunk_bytes)
    with RecordingReader(path) as reader:
        volts = (data[:, 0] - 128.0) / COUNTS_PER_VOLT[1]
        for start, stop, columns in (
            (0, n, 10),
            (0, n, 777),
            (120_000, 130_000, 100),
            (765_000, 766_000, 1000),
        ):
            view = reader.overview("CH1", start / RATE, stop / RATE, columns)
            assert np.nanmin(view.low) == pytest.approx(volts[start:stop].min(), abs=1e-6)
            assert np.nanmax(view.high) == pytest.approx(volts[start:stop].max(), abs=1e-6)
            borders = np.linspace(start, stop, columns + 1)
            spike = volts[start:stop].argmax() + start
            column = int(np.nanargmax(view.high))
            width = (stop - start) / columns
            assert borders[column] - width / 16 - 1 <= spike <= borders[column + 1] + width / 16 + 1
            # Every column holds at least its own samples and at most 1/16 column more.
            for k in range(0, columns, max(1, columns // 50)):
                a, b = int(np.ceil(borders[k])), int(np.ceil(borders[k + 1]))
                margin = int(width / 16) + 1
                if b > a:
                    assert view.low[k] <= volts[a:b].min() + 1e-6
                    assert view.low[k] >= volts[max(0, a - margin) : b + margin].min() - 1e-6
                    assert view.high[k] >= volts[a:b].max() - 1e-6
                    assert view.high[k] <= volts[max(0, a - margin) : b + margin].max() + 1e-6
        beyond = reader.overview("CH1", -1.0, 2.0, 30)
        assert np.isnan(beyond.low[:10]).all()
        assert np.isfinite(beyond.low[10:20]).all()
        frame = reader.overview_frame(0.0, n / RATE, 500)
        assert frame["CH2"].y_max.max() == pytest.approx((data[:, 1].max() - 128) / 24.75, abs=1e-5)
        assert len(frame["CH1"].y) == 500


def truncated(path: Path, size: int) -> Path:
    copy = path.with_name("copy.s6rec")
    with open(path, "rb") as source, open(copy, "wb") as target:
        target.write(source.read(size))
    return copy


def test_readable_after_a_crash_at_any_moment(path):
    data = ramp(200_000)
    blocks = [(data[i : i + 20_000], i == 0 or i == 100_000, None, 0.0) for i in range(0, len(data), 20_000)]
    record(path, blocks, chunk_bytes=2**15)
    size = path.stat().st_size
    rng = np.random.default_rng(0)
    counts = []
    for cut in sorted([size - 1, size - 40, *rng.integers(size // 10, size, 20).tolist()]):
        with RecordingReader(truncated(path, cut)) as reader:
            assert not reader.complete
            assert "not closed" in reader.warnings[0]
            counts.append(reader.samples)
            np.testing.assert_array_equal(reader.raw(0, 0, reader.samples), data[: reader.samples])
            assert reader.samples * 2 > cut * 0.95 - 3 * 2**15
    assert counts == sorted(counts)
    assert counts[-1] == 200_000


def test_damaged_tail_after_a_power_failure(path):
    """The file has its full length, but the last blocks never reached the disk."""
    data = ramp(100_000)
    record(path, [(data[:50_000], True, None, 0), (data[50_000:], False, None, 0)], chunk_bytes=2**15)
    content = bytearray(path.read_bytes())
    content[-40_000:] = bytes(40_000)
    path.write_bytes(content)
    with RecordingReader(path) as reader:
        assert 60_000 < reader.samples < 100_000
        np.testing.assert_array_equal(reader.raw(0, 0, reader.samples), data[: reader.samples])


def test_open_file_is_already_readable(path):
    clock = Clock()
    recorder = StreamRecorder(path, clock=clock, min_free_bytes=0, flush_seconds=0.02)
    Feeder(recorder, clock).send(ramp(10_000), True)
    deadline = time.monotonic() + 5
    while recorder.status.bytes_written < 20_000 and time.monotonic() < deadline:
        time.sleep(0.005)
    copy = truncated(path, path.stat().st_size)
    with RecordingReader(copy) as reader:
        assert reader.samples == 10_000 // BUCKET * BUCKET
    recorder.close()
    with RecordingReader(path) as reader:
        assert reader.samples == 10_000


def test_time_and_size_limit(tmp_path):
    finished = []
    data = ramp(10_000)
    status = record(
        tmp_path / "a.s6rec",
        [(data, i == 0, None, 0) for i in range(10)],
        max_seconds=0.0345,
        on_finished=finished.append,
    )
    assert status.samples == 34_500
    assert status.state == "finished"
    assert "time limit" in status.reason
    assert finished == [status]
    with RecordingReader(tmp_path / "a.s6rec") as reader:
        assert reader.t_stop == pytest.approx(0.0345)

    status = record(tmp_path / "b.s6rec", [(data, i == 0, None, 0) for i in range(100)], max_bytes=500_000)
    assert "size limit" in status.reason
    size = (tmp_path / "b.s6rec").stat().st_size
    assert 480_000 < size <= 500_000
    assert status.dropped_blocks == 0


def test_free_space(path, monkeypatch):
    usage = shutil.disk_usage(path.parent)
    free = [10**9]
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage._replace(free=free[0]))
    with pytest.raises(FileError, match="free"):
        StreamRecorder(path, min_free_bytes=2 * 10**9)
    assert not path.exists()
    done = threading.Event()
    recorder = StreamRecorder(path, min_free_bytes=10**8, on_finished=lambda _: done.set())
    monkeypatch.setattr(time, "monotonic", lambda original=time.monotonic: original() * 20)  # hurry
    recorder.tap(ramp(1000), True, make_plan())
    free[0] = 10**7
    assert done.wait(5)
    status = recorder.close()
    assert "almost full" in status.reason
    assert recorder.recording is False
    recorder.tap(ramp(1000), False, make_plan())
    with RecordingReader(path) as reader:
        assert reader.samples == 1000


def test_write_error_keeps_what_was_written(path, monkeypatch):
    original = recorder_module.RecordingWriter._append
    calls = []

    def failing(self, kind, payload, *args):
        calls.append(kind)
        if len(calls) == 4:
            self._file.write(b"torn chunk")
            raise OSError(28, "No space left on device")
        original(self, kind, payload, *args)

    monkeypatch.setattr(recorder_module.RecordingWriter, "_append", failing)
    clock = Clock()
    recorder = StreamRecorder(path, clock=clock, min_free_bytes=0, chunk_bytes=2**14)
    data = ramp(100_000)
    for i in range(10):
        Feeder(recorder, clock).send(data[i * 10_000 : (i + 1) * 10_000], i == 0)
    status = recorder.close()
    assert status.state == "error"
    assert "disk is full" in status.reason
    with RecordingReader(path) as reader:
        assert reader.complete
        assert reader.samples == 2 * 8192
        np.testing.assert_array_equal(reader.raw(0, 0, 99_999), data[: 2 * 8192])


def test_unwritable_folder(tmp_path):
    with pytest.raises(FileError):
        StreamRecorder(tmp_path / "no" / "x.s6rec", min_free_bytes=0)


def test_empty_and_foreign_files(path):
    StreamRecorder(path, min_free_bytes=0).close()
    with pytest.raises(FileError, match="no samples"):
        RecordingReader(path)
    path.write_bytes(b"hello world, this is not a recording")
    with pytest.raises(FileError, match="not a recording"):
        RecordingReader(path)
    path.write_bytes(b"")
    with pytest.raises(FileError, match="empty"):
        RecordingReader(path)
    with pytest.raises(FileError, match="does not exist"):
        RecordingReader(path.with_name("nothing"))


def test_burst_mode_makes_many_segments(path):
    data = ramp(200_000, channels=1)
    blocks = [(data[i : i + 2048], True, None, 0.001) for i in range(0, 200_000, 2048)]
    record(path, blocks)
    with RecordingReader(path) as reader:
        assert reader.gap_count == len(blocks) - 1
        gaps = np.array([g.duration for g in reader.gaps])
        np.testing.assert_allclose(gaps, 0.001, atol=1e-4)
        y = reader.trace("CH1", 0, 1).y
        assert int(np.isfinite(y).sum()) == 200_000


def test_export_ranges(path, tmp_path, monkeypatch):
    data = ramp(60_000)
    record(
        path,
        [(data[:30_000], True, None, 0), (data[30_000:], True, None, 0.01)],
        device=DeviceInfo("Hantek 6022BE"),
    )
    with RecordingReader(path) as reader:
        reader.export_range(tmp_path / "x.csv", 0.001, 0.002)
        text = (tmp_path / "x.csv").read_text()
        assert "Device: Hantek 6022BE" in text
        frame = load_any(tmp_path / "x.csv")
        assert len(frame["CH1"].y) == 1000
        assert frame["CH1"].t0 == pytest.approx(0.001)
        np.testing.assert_allclose(frame["CH1"].y, reader.trace("CH1", 0.001, 0.002).y, atol=1e-6)

        # Ranges too long for memory are streamed and must give the same file content.
        whole = reader.frame(0.0, 0.07)
        monkeypatch.setattr(recorder_module, "MAX_TRACE", 1000)
        for name in ("y.csv", "y.wav", "y.json"):
            options = {"wav_format": "float32"} if name.endswith("wav") else {}
            reader.export_range(tmp_path / name, 0.0, 0.07, channels=["CH2"], **options)
            loaded = load_any(tmp_path / name)
            y = next(iter(loaded.traces.values())).y
            expected = whole["CH2"].y
            if name == "y.wav":  # sound files cannot hold nan: the last value goes on
                gap = np.isnan(expected)
                assert gap[30_000:40_000].all() and gap.sum() == 10_000
                expected = np.where(gap, expected[29_999], expected)
            np.testing.assert_allclose(y, expected, atol=1e-6)

        # A cut keeps the raw data and the gap.
        reader.export_range(tmp_path / "cut.s6rec", 0.02, 0.05)
        with pytest.raises(FileError, match="own file"):
            reader.save_range(path, 0, 1)
        with pytest.raises(FileError, match="no samples"):
            reader.save_range(tmp_path / "none.s6rec", 5.0, 6.0)
        assert not (tmp_path / "none.s6rec").exists()
        created = reader.created
    with RecordingReader(tmp_path / "cut.s6rec") as cut:
        assert cut.samples == 20_000
        assert cut.t_stop == pytest.approx(0.03)
        assert cut.gaps[0].duration == pytest.approx(0.01, abs=1e-4)
        np.testing.assert_array_equal(cut.raw(0, 0, 20_000), data[20_000:40_000])
        assert cut.created == pytest.approx(created + 0.02)


def test_import_of_a_recording(path):
    record(path, [(ramp(5000), True, None, 0), (ramp(5000), True, None, 0.01)])
    result = import_file(path)
    assert result.kind == "recording"
    assert result.frame["CH1"].dt == 1e-6
    assert "gaps" in result.notices[0]


def test_corrupted_headers_never_crash(path):
    record(path, [(ramp(5000), True, None, 0)])
    original = path.read_bytes()
    rng = np.random.default_rng(1)
    for _ in range(60):
        data = bytearray(original)
        for position in rng.integers(0, len(data), 3):
            data[position] ^= int(rng.integers(1, 256))
        path.write_bytes(data)
        try:
            with RecordingReader(path) as reader:
                reader.frame(0, 1)
        except FileError:
            pass


def test_throughput(path):
    """24 MS/s must be far below what the writer can do, and the tap must return at once."""
    block = np.random.default_rng(0).integers(0, 256, (131_072, 2), dtype=np.uint8)
    p = make_plan(rate=12e6)
    recorder = StreamRecorder(path, min_free_bytes=0, queue_bytes=1 << 29)
    started = time.perf_counter()
    for i in range(400):
        recorder.tap(block, i == 0, p)
    tapped = time.perf_counter() - started
    status = recorder.close()
    total = time.perf_counter() - started
    assert status.dropped_blocks == 0
    assert tapped / 400 < 131_072 / 12e6  # less than the time in which the block was sampled
    assert 400 * block.nbytes / total > 48e6


def test_file_header_layout(path):
    """The documented layout, read without the reader."""
    record(path, [(ramp(1000), True, None, 0)])
    raw = path.read_bytes()
    magic, length, _ = struct.unpack("<8sII", raw[:16])
    assert magic == b"S6REC\r\n\x1a"
    position = 16 + length
    kinds = []
    while raw[position : position + 4] == b"S6CK":
        _, kind, channels, _, marks, first, samples, size, _, _ = struct.unpack(
            "<4sHHIIQQQII", raw[position : position + 48]
        )
        body = raw[position + 48 : position + 48 + size]
        kinds.append(kind)
        if kind == 2:
            assert (channels, marks, first, samples) == (2, 1, 0, 1000)
            data = np.frombuffer(body[28 * marks : 28 * marks + 2000], np.uint8).reshape(-1, 2)
            np.testing.assert_array_equal(data, ramp(1000))
            overview = np.frombuffer(body[28 * marks + 2000 :], np.uint8).reshape(-1, 2, 2)
            assert len(overview) == 4
            np.testing.assert_array_equal(overview[0, :, 0], [20, 219])
        position += 48 + size
    assert kinds == [1, 2, 3]
    assert raw[position + 8 :] == b"S6END\r\n\x1a"


# --------------------------------------------------------------------------------------
# Logger
# --------------------------------------------------------------------------------------


class World:
    """Wall clock and monotonic clock that move together, unless the test says otherwise."""

    def __init__(self, start: float = 1_772_362_800.0) -> None:
        self.wall, self.mono = start, 50.0

    def advance(self, seconds: float) -> None:
        self.wall += seconds
        self.mono += seconds


@pytest.fixture
def world() -> World:
    return World()


def make_logger(path: Path, world: World, columns=("a", Column("b", "V")), **options) -> MeasurementLogger:
    options.setdefault("flush_s", 0.0)
    return MeasurementLogger(path, columns, clock=lambda: world.wall, monotonic=lambda: world.mono, **options)


def rows_of(path: Path, delimiter: str = ",") -> list[list[str]]:
    text = path.read_bytes().decode("utf-8-sig")
    assert text.endswith("\r\n")
    return list(
        csv.reader([x for x in text.split("\r\n") if x and not x.startswith("#")], delimiter=delimiter)
    )


def test_interval_logging(tmp_path, world):
    with make_logger(tmp_path / "log", world, interval_s=2.0, note="line 1\nline 2") as logger:
        for i in range(1, 100):
            world.advance(0.1)
            logger.update({"a": i, "b": -i, "unknown": 5})
            logger.poll()
        assert logger.rows == 4
        series = logger.series()
    assert logger.path.name == "log.csv"
    rows = rows_of(logger.path)
    assert rows[0] == ["Local time", "Elapsed (s)", "Unix time (s)", "a", "b (V)"]
    assert [float(r[1]) for r in rows[1:]] == [2.0, 4.0, 6.0, 8.0, 9.9]  # the rest is written by close()
    assert [r[3:] for r in rows[1:3]] == [["20", "-20"], ["40", "-40"]]
    first = datetime.strptime(rows[1][0], "%Y-%m-%d %H:%M:%S.%f")
    assert first.timestamp() == pytest.approx(1_772_362_802.0, abs=1e-3)
    assert float(rows[1][2]) == pytest.approx(1_772_362_802.0, abs=1e-3)
    np.testing.assert_allclose(series.elapsed, [2, 4, 6, 8], atol=1e-6)
    np.testing.assert_array_equal(series.values["b"], [-20, -40, -60, -80])
    assert "Note: line 2" in logger.path.read_text("utf-8-sig")


@pytest.mark.parametrize(
    ("aggregate", "expected"), [("last", 1.0), ("mean", 2.0), ("min", 1.0), ("max", 3.0)]
)
def test_aggregates_and_missing_values(tmp_path, world, aggregate, expected):
    logger = make_logger(tmp_path / "x.csv", world, aggregate=aggregate)
    for value in (2.0, 3.0, float("nan"), 1.0):
        logger.update({"a": value})
    world.advance(1)
    assert logger.poll()
    world.advance(1)
    assert logger.poll()  # nothing arrived: no stale values
    logger.close()
    rows = rows_of(logger.path)
    assert float(rows[1][3]) == expected
    assert rows[1][4] == ""
    assert rows[2][3:] == ["", ""]


def test_schedule_does_not_drift_and_skips_missed_rows(tmp_path, world):
    logger = make_logger(tmp_path / "x.csv", world, interval_s=1.0)
    times = []
    for _ in range(1000):
        world.advance(0.0137)
        if logger.poll():
            times.append(logger.elapsed)
    np.testing.assert_allclose(times, np.arange(1, 14), atol=0.0138)
    world.advance(1000)  # the PC slept
    assert logger.poll()
    assert not logger.poll()
    logger.close()


def test_every_update(tmp_path, world):
    logger = make_logger(tmp_path / "x.csv", world, interval_s=0)
    for i in range(5):
        world.advance(0.5)
        logger.update({"a": i})
    assert logger.poll() is False
    logger.close()
    assert [r[3] for r in rows_of(logger.path)[1:]] == list("01234")
    with pytest.raises(ValueError):
        logger.start()


def test_clock_changes_do_not_bend_elapsed_time(tmp_path, world):
    logger = make_logger(tmp_path / "x.csv", world)
    for _ in range(3):
        world.advance(1)
        logger.poll()
    world.wall -= 3600  # end of summer time, or a correction by NTP
    world.advance(1)
    logger.poll()
    logger.close()
    assert [float(r[1]) for r in rows_of(logger.path)[1:]] == [1, 2, 3, 4]


def test_german_format(tmp_path, world):
    logger = make_logger(tmp_path / "x.csv", world, separator=";", decimal=",")
    logger.update({"a": 1.5})
    world.advance(1)
    logger.poll()
    logger.close()
    row = rows_of(logger.path, ";")[1]
    assert row[1] == "1,000"
    assert row[3] == "1,5"


def test_resume_repairs_the_cut_line(tmp_path, world):
    path = tmp_path / "x.csv"
    logger = make_logger(path, world)
    for i in range(3):
        logger.update({"a": i})
        world.advance(1)
        logger.poll()
    logger.close()
    with open(path, "ab") as stream:
        stream.write(b"2026-03-01 12:0" + bytes(100_000))
    world.advance(97)
    world.mono = 3.0  # restarted
    logger = make_logger(path, world)
    logger.update({"a": 7})
    world.advance(1)
    logger.poll()
    logger.close()
    assert os.listdir(tmp_path) == ["x.csv"]
    rows = rows_of(path)
    assert [r[3] for r in rows[1:]] == ["0", "1", "2", "7"]
    assert [float(r[1]) for r in rows[1:]] == [1, 2, 3, 101]  # 3 + 97 + 1 seconds after the start


def test_other_columns_start_a_new_file(tmp_path, world):
    path = tmp_path / "x.csv"
    make_logger(path, world).close()
    logger = make_logger(path, world, columns=("a", "c"))
    assert logger.path.name == "x_002.csv"
    logger.close()
    assert make_logger(path, world, columns=("a", "c")).path.name == "x_002.csv"
    assert make_logger(path, world, columns=("a", "c"), append=False).path.name == "x_003.csv"
    path.with_name("y.csv").write_text("my notes")
    assert make_logger(tmp_path / "y.csv", world).path.name == "y_002.csv"
    assert path.with_name("y.csv").read_text() == "my notes"


def test_rotation_by_size(tmp_path, world):
    logger = make_logger(tmp_path / "x.csv", world, rotate_bytes=1000, keep_files=3)
    for i in range(200):
        logger.update({"a": i})
        world.advance(1)
        logger.poll()
    logger.close()
    files = logger.files()
    assert len(files) == 3
    values = []
    for file in files:
        assert file.stat().st_size < 1100
        values += [int(r[3]) for r in rows_of(file)[1:]]
    assert values == list(range(values[0], 200))
    assert not (tmp_path / "x.csv").exists()


def test_rotation_at_midnight(tmp_path):
    midnight = datetime(2026, 3, 2).timestamp()
    world = World(midnight - 2.5)
    logger = make_logger(tmp_path / "x.csv", world, rotate_daily=True)
    for _ in range(5):
        world.advance(1)
        logger.poll()
    logger.close()
    first, second = (rows_of(f)[1:] for f in logger.files())
    assert [r[0][:10] for r in first] == ["2026-03-01"] * 2
    assert [r[0][:10] for r in second] == ["2026-03-02"] * 3
    assert [float(r[1]) for r in first + second] == [1, 2, 3, 4, 5]


def test_rows_survive_an_unreachable_file(tmp_path, world):
    folder = tmp_path / "drive"
    folder.mkdir()
    logger = make_logger(folder / "x.csv", world)
    logger.update({"a": 0})
    world.advance(1)
    logger.poll()
    folder.rename(tmp_path / "gone")
    for i in range(1, 4):
        logger.update({"a": i})
        world.advance(1)
        logger.poll()
    assert "does not exist" in logger.error
    with pytest.raises(FileError):
        logger.flush()
    (tmp_path / "gone").rename(folder)
    world.advance(1)
    logger.poll()
    assert logger.error == ""
    logger.close()
    assert [r[3] for r in rows_of(folder / "x.csv")[1:]] == ["0", "1", "2", "3", ""]


def test_flush_policy(tmp_path, world):
    logger = make_logger(tmp_path / "x.csv", world, flush_s=5.0)
    size = logger.path.stat().st_size
    for _ in range(4):
        world.advance(1)
        logger.poll()
    assert logger.path.stat().st_size == size
    world.advance(1)
    logger.poll()
    assert len(rows_of(logger.path)) == 6
    world.advance(1)
    logger.poll()
    logger.flush()
    assert len(rows_of(logger.path)) == 7


@pytest.mark.parametrize(
    ("limit", "values", "states"),
    [
        (Limit("a", "above", high=5), [4, 5, 6, 7, 5, 6], [None, None, True, None, False, True]),
        (Limit("a", "below", low=5), [6, 4, 5], [None, True, False]),
        (Limit("a", "outside", 1, 2), [1.5, 0, 1.5, 3], [None, True, False, True]),
        (Limit("a", "inside", 1, 2), [0, 1.5, 3], [None, True, False]),
        (Limit("a", "above", high=5, hysteresis=1), [5.5, 4.5, 5.5, 3.9], [True, None, None, False]),
        (Limit("a", "inside", 1, 2, hysteresis=1), [1.5, 2.5, 3.5], [True, None, False]),
        (Limit("a", "above", high=5), [6, float("nan"), 6], [True, None, None]),
        (Limit("a", "above", high=5), [float("inf")], [True]),
    ],
)
def test_alarm_conditions(tmp_path, world, limit, values, states):
    events: list[AlarmEvent] = []
    logger = make_logger(tmp_path / "x.csv", world, limits=[limit], on_alarm=events.append)
    for value, state in zip(values, states, strict=True):
        events.clear()
        logger.update({"a": value})
        assert [e.active for e in events] == ([] if state is None else [state]), value
    logger.close()


def test_alarm_delay_and_log_column(tmp_path, world):
    events = []
    limit = Limit("b", "above", high=5, delay_s=1.0)
    logger = make_logger(tmp_path / "x.csv", world, limits=[limit], on_alarm=events.append)
    for value in (9, 1, 9, 9, 9, 1, 1):
        logger.update({"b": value})
        world.advance(0.5)
        logger.poll()
    logger.close()
    assert [e.active for e in events] == [True, False]
    assert logger.alarm_counts == [(limit, 1)]
    rows = rows_of(logger.path)
    assert rows[0][-1] == "Alarms"
    # Rows after 1, 2 and 3 s; the alarm lasted from 2.0 to 2.5 s and is noted in the third.
    assert [r[-1] for r in rows[1:4]] == ["", "", "b above 5"]
    assert "Alarm: b above 5" in logger.path.read_text("utf-8-sig")


def test_failing_callback_does_not_stop_the_log(tmp_path, world, caplog):
    def fail(_event):
        raise RuntimeError("no beeper")

    logger = make_logger(tmp_path / "x.csv", world, limits=[Limit("a", "above", high=0)], on_alarm=fail)
    logger.update({"a": 1})
    world.advance(1)
    assert logger.poll()
    logger.close()
    assert "callback failed" in caplog.text


@pytest.mark.parametrize(
    "arguments",
    [
        {"columns": ()},
        {"columns": ("a", "a")},
        {"aggregate": "median"},
        {"interval_s": -1},
        {"separator": "x"},
        {"decimal": ","},
        {"limits": [Limit("z", "above", high=1)]},
    ],
)
def test_wrong_arguments(tmp_path, world, arguments):
    with pytest.raises(ValueError):
        make_logger(tmp_path / "x.csv", world, **arguments)
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("arguments", [("a", "near"), ("a", "inside", 2, 1), ("a", "above", 0, float("nan"))])
def test_wrong_limits(arguments):
    with pytest.raises(ValueError):
        Limit(*arguments)


def test_ring_keeps_the_newest_rows(tmp_path, world):
    logger = make_logger(tmp_path / "x.csv", world, ring=10, flush_s=1e9)
    for i in range(25):
        logger.update({"a": i})
        world.advance(1)
        logger.poll()
    series = logger.series()
    np.testing.assert_array_equal(series.values["a"], np.arange(15, 25))
    np.testing.assert_allclose(series.elapsed, np.arange(16, 26))
    np.testing.assert_array_equal(logger.series(3).values["a"], [22, 23, 24])
    logger.close()
    logger.update({"a": 1})  # ignored after closing
    assert len(rows_of(logger.path)) == 26


def test_own_thread(tmp_path):
    with MeasurementLogger(tmp_path / "x.csv", ["a"], interval_s=0.02, flush_s=0.0) as logger:
        logger.start()
        deadline = time.monotonic() + 5
        while logger.rows < 5 and time.monotonic() < deadline:
            logger.update({"a": 1.0})
            time.sleep(0.002)
    elapsed = [float(r[1]) for r in rows_of(tmp_path / "x.csv")[1:]]
    assert len(elapsed) >= 5
    assert elapsed == sorted(elapsed)


def test_a_log_can_be_opened_as_waveform(tmp_path, world):
    logger = make_logger(tmp_path / "x.csv", world, interval_s=0.5, limits=[Limit("a", "above", high=8)])
    for i in range(20):
        logger.update({"a": i, "b": i / 10})
        world.advance(0.5)
        logger.poll()
    logger.close()
    frame = load_any(logger.path)
    assert list(frame.traces) == ["CH1", "CH2"]
    assert (frame["CH1"].dt, frame["CH1"].t0) == (0.5, 0.5)
    assert (frame["CH2"].label, frame["CH2"].unit) == ("b", "V")
    np.testing.assert_allclose(frame["CH2"].y, np.arange(20) / 10, atol=1e-6)


def test_weeks_of_logging_use_little_time(tmp_path, world):
    logger = make_logger(tmp_path / "x.csv", world, interval_s=60.0, flush_s=3600.0, rotate_daily=True)
    started = time.perf_counter()
    for i in range(3 * 7 * 24 * 60):
        world.advance(60)
        logger.update({"a": i})
        logger.poll()
    logger.close()
    assert time.perf_counter() - started < budget(5)
    assert logger.rows == 30_240
    assert 21 <= len(logger.files()) <= 23
    assert sum(len(rows_of(f)) - 1 for f in logger.files()) == 30_240
