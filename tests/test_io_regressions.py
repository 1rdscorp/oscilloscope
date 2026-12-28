# SPDX-License-Identifier: GPL-3.0-or-later
"""Files that must not lose, invent or mix up data in unusual situations."""

from __future__ import annotations

import csv
import ctypes
import errno
import io
import itertools
import os
import re
import threading
import time
import zipfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scopestudio.acquisition.planner import DEFAULT_CAPABILITIES, AcquisitionPlan, plan
from scopestudio.core.types import Frame, ScopeSettings, Trace
from scopestudio.core.units import format_compact, parse_si
from scopestudio.dsp.spectrum import compute_spectrum
from scopestudio.io import exporters, importers, paths, report
from scopestudio.io import logger as logger_module
from scopestudio.io import recorder as recorder_module
from scopestudio.io.exporters import export, export_spectrum
from scopestudio.io.importers import ImportOptions, MissingSampleRate, import_file
from scopestudio.io.logger import Column, Limit, MeasurementLogger
from scopestudio.io.paths import FileError
from scopestudio.io.recorder import RecordingReader, StreamRecorder
from scopestudio.io.session import Session, load_session, save_session, write_npy

NO_SPACE = OSError(errno.ENOSPC, "No space left on device")


def wait_for(condition, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.002)
    return True


# --------------------------------------------------------------------------------------
# Measurement logger
# --------------------------------------------------------------------------------------


class World:
    """Wall clock and monotonic clock that move together."""

    def __init__(self, start: float = 1_772_362_800.0) -> None:
        self.wall, self.mono = start, 50.0

    def advance(self, seconds: float) -> None:
        self.wall += seconds
        self.mono += seconds

    def logger(self, path: Path, columns=("a",), **options) -> MeasurementLogger:
        options.setdefault("flush_s", 0.0)
        return MeasurementLogger(
            path, columns, clock=lambda: self.wall, monotonic=lambda: self.mono, **options
        )

    def fill(self, logger: MeasurementLogger, values, step: float = 1.0) -> None:
        for value in values:
            logger.update({"a": value})
            self.advance(step)
            logger.poll()


@pytest.fixture
def world() -> World:
    return World()


def rows_of(path: Path) -> list[list[str]]:
    text = path.read_bytes().decode("utf-8-sig")
    assert text.endswith("\r\n")
    return list(csv.reader(line for line in text.split("\r\n") if line and not line.startswith("#")))[1:]


def test_logs_with_similar_names_are_not_mixed(tmp_path, world):
    for name in ("load_100.csv", "load_220.csv"):
        with world.logger(tmp_path / name) as logger:
            world.fill(logger, [100])
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with world.logger(tmp_path / "load.csv") as logger:
        world.fill(logger, [5])
        assert logger.path.name == "load.csv"
        assert logger.files() == [tmp_path / "load.csv"]
    assert [row[1] for row in rows_of(tmp_path / "load.csv")] == ["1.000"]
    with world.logger(tmp_path / "load.csv", append=False, rotate_bytes=400, keep_files=2) as logger:
        world.fill(logger, range(40))
        assert logger.files()[0].name > "load_004.csv"
        assert len(logger.files()) == 2
    for name, data in before.items():
        assert (tmp_path / name).read_bytes() == data


def test_rotation_deletes_and_overwrites_only_files_of_the_log(tmp_path, world):
    foreign = {"log_2025.csv": "my archive of 2025", "log_002.csv": "notes", "log_20260201.csv": "1,2\r\n"}
    for name, text in foreign.items():
        (tmp_path / name).write_bytes(text.encode())
    with world.logger(tmp_path / "log.csv", rotate_daily=True, keep_files=3) as logger:
        assert logger.path.name == "log.csv"
        world.fill(logger, range(20), step=43_200.0)
    assert [p.name for p in logger.files()] == ["log_010.csv", "log_011.csv", "log_012.csv"]
    for name, text in foreign.items():
        assert (tmp_path / name).read_bytes() == text.encode()


def test_a_rotated_log_is_continued_without_its_first_file(tmp_path, world):
    with world.logger(tmp_path / "x.csv", rotate_bytes=400, keep_files=2) as logger:
        world.fill(logger, range(40))
    newest = logger.path
    assert not (tmp_path / "x.csv").exists()
    # A copy that somebody has renamed is not a part of the log.
    (tmp_path / "x_900.csv").write_bytes(newest.read_bytes())
    world.advance(10)
    with world.logger(tmp_path / "x.csv") as logger:
        assert logger.path == newest
        world.fill(logger, [1])
    elapsed = [float(row[1]) for row in rows_of(newest)]
    assert elapsed[-2:] == [40, 51]  # counted from the start of the log, not of this file
    with world.logger(tmp_path / "x.csv", append=False) as logger:
        assert int(re.search(r"_(\d+)", logger.path.name)[1]) == int(re.search(r"_(\d+)", newest.name)[1]) + 1


def test_names_differ_only_in_case_on_windows(tmp_path, world, monkeypatch):
    monkeypatch.setattr(logger_module, "normcase", str.lower)
    with world.logger(tmp_path / "Load.csv") as logger:
        world.fill(logger, [1])
    with world.logger(tmp_path / "load.csv") as logger:
        world.fill(logger, [2])
    assert os.listdir(tmp_path) == ["Load.csv"]
    assert [row[3] for row in rows_of(tmp_path / "Load.csv")] == ["1", "2"]


def test_a_moved_log_file_is_begun_again_with_its_header(tmp_path, world):
    logger = world.logger(tmp_path / "x.csv")
    world.fill(logger, [1])
    logger.path.rename(tmp_path / "saved.csv")
    world.fill(logger, [2])
    logger.close()
    assert [row[3] for row in rows_of(tmp_path / "x.csv")] == ["2"]
    assert logger.files() == [tmp_path / "x.csv"]


def test_daily_files_after_a_restart(tmp_path):
    world = World(datetime(2026, 3, 1, 12).timestamp())
    with world.logger(tmp_path / "x.csv", rotate_daily=True) as logger:
        world.fill(logger, [1])
    world.advance(86_400)
    with world.logger(tmp_path / "x.csv", rotate_daily=True) as logger:
        world.fill(logger, [2, 3])
    assert [[row[3] for row in rows_of(p)] for p in logger.files()] == [["1"], ["2", "3"]]


class FullDisk(io.FileIO):
    """Takes ``room`` more bytes, then reports a full disk; the rest of a write is lost."""

    room = 0
    stuck = False  # not even shortening the file works

    def write(self, data) -> int:
        data = bytes(data)
        if len(data) <= FullDisk.room:
            FullDisk.room -= len(data)
            return super().write(data)
        if FullDisk.room:
            count = super().write(data[: FullDisk.room])
            FullDisk.room = 0
            return count
        raise NO_SPACE

    def truncate(self, size=None) -> int:
        if FullDisk.stuck:
            raise NO_SPACE
        return super().truncate(size)


@pytest.fixture
def full_disk(monkeypatch):
    def fake_open(path, mode="r", buffering=-1, **options):
        if mode not in ("ab", "r+b", "xb"):
            return open(path, mode, buffering, **options)
        raw = FullDisk(path, mode.replace("b", ""))
        if buffering == 0:
            return raw
        return io.BufferedRandom(raw) if "+" in mode else io.BufferedWriter(raw)

    FullDisk.room, FullDisk.stuck = 10**9, False
    monkeypatch.setattr(logger_module, "open", fake_open, raising=False)
    return FullDisk


@pytest.mark.parametrize("stuck", [False, True])
@pytest.mark.parametrize("room", [0, 7, 60, 130])
def test_a_full_disk_leaves_no_torn_or_repeated_rows(tmp_path, world, full_disk, room, stuck):
    logger = world.logger(tmp_path / "x.csv")
    world.fill(logger, range(3))
    full_disk.room, full_disk.stuck = room, stuck
    world.fill(logger, range(3, 8))
    assert "disk is full" in logger.error
    if not stuck:
        present = [int(row[3]) for row in rows_of(logger.path)]
        assert present == list(range(3 + room // 48))
    full_disk.room, full_disk.stuck = 10**9, False
    world.fill(logger, range(8, 100))
    assert (logger.error, logger.lost_rows) == ("", 0)
    logger.close()
    assert [int(row[3]) for row in rows_of(logger.path)] == list(range(100))
    assert len(import_file(logger.path).frame["CH1"].y) == 100


def test_a_full_disk_leaves_no_empty_files_on_rotation(tmp_path, world, full_disk):
    logger = world.logger(tmp_path / "x.csv", rotate_bytes=500)
    world.fill(logger, range(3))
    full_disk.room = 200  # enough for rows, but not for the next header
    world.fill(logger, range(3, 30))
    assert logger.error
    full_disk.room = 10**9
    world.fill(logger, range(30, 100))
    logger.close()
    names = [p.name for p in logger.files()]
    assert (
        names
        == sorted(os.listdir(tmp_path))
        == ["x.csv", *(f"x_{i:03d}.csv" for i in range(2, len(names) + 1))]
    )
    assert [int(row[3]) for p in logger.files() for row in rows_of(p)] == list(range(100))


class SlowShare:
    """Opening a file for writing takes until ``back`` is set, and then fails or not."""

    def __init__(self, monkeypatch) -> None:
        self.entered, self.back = threading.Event(), threading.Event()
        self.attempts: list[float] = []
        self.away = False
        self.clock = time.monotonic
        monkeypatch.setattr(logger_module, "open", self.open, raising=False)

    def open(self, path, mode="r", *args, **options):
        if self.away and mode == "ab":
            self.attempts.append(self.clock())
            self.entered.set()
            self.back.wait(20)
            if self.away:
                raise OSError(errno.EHOSTUNREACH, "The network path was not found")
        return open(path, mode, *args, **options)


@pytest.mark.parametrize("interval", [0.0, 0.01])
def test_updates_never_wait_for_the_file(tmp_path, monkeypatch, interval):
    share = SlowShare(monkeypatch)
    logger = MeasurementLogger(tmp_path / "x.csv", ["a"], interval_s=interval, flush_s=0.0)
    if interval:
        logger.start()
    share.away = True
    pause, count = threading.Event(), [0]

    def feed() -> None:
        while not pause.wait(0.001):
            count[0] += 1
            logger.update({"a": count[0]})

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    try:
        assert share.entered.wait(5)
        seen, rows = count[0], logger.rows
        assert wait_for(lambda: count[0] > seen + 50)
        assert wait_for(lambda: logger.rows > rows + 5)  # rows are still produced, in memory
    finally:
        share.away = False
        share.back.set()
        pause.set()
        feeder.join(5)
        logger.close()
    assert not feeder.is_alive()
    assert len(rows_of(logger.path)) == logger.rows
    assert logger.lost_rows == 0
    elapsed = [float(row[1]) for row in rows_of(logger.path)]
    assert elapsed == sorted(elapsed)


def test_attempts_become_rarer_while_the_share_is_away(tmp_path, world, monkeypatch):
    share = SlowShare(monkeypatch)
    share.back.set()
    share.clock = lambda: world.mono
    logger = world.logger(tmp_path / "x.csv", flush_s=1.0)
    share.away = True
    world.fill(logger, range(600))
    pauses = np.diff(share.attempts)
    assert pauses[:4].tolist() == [1, 2, 4, 8]
    assert set(pauses[6:]) == {60}
    assert "network path was not found" in logger.error
    share.away = False
    world.fill(logger, range(600, 700))
    assert logger.error == ""
    assert [int(row[3]) for row in rows_of(logger.path)] == list(range(700))
    logger.close()


def test_closing_tells_about_rows_that_are_lost(tmp_path, world, monkeypatch):
    share = SlowShare(monkeypatch)
    share.back.set()
    logger = world.logger(tmp_path / "x.csv")
    share.away = True
    world.fill(logger, range(5))
    logger.close()
    assert logger.lost_rows == 5
    assert "network path was not found" in logger.error
    assert "5" in logger.error


@pytest.mark.parametrize("interval", [1.0, 0.0])
def test_a_log_continues_after_the_clock_was_set_back(tmp_path, world, interval):
    path = tmp_path / "x.csv"
    logger = world.logger(path, interval_s=interval)
    world.fill(logger, range(100))
    logger.close()
    world.wall -= 7200
    logger = world.logger(path, interval_s=interval)
    if not interval:
        logger.update({"a": 100})  # at the very moment at which the log was opened
        world.advance(0.5)
    world.fill(logger, range(101, 106))
    logger.close()
    elapsed = np.array([float(row[1]) for row in rows_of(path)])
    assert (np.diff(elapsed) > 0).all()
    assert elapsed[-1] < 110
    result = import_file(path)
    assert result.frame["CH1"].y[-1] == 105
    assert not any("left out" in notice for notice in result.notices)


def test_elapsed_time_of_a_long_interval_goes_on(tmp_path, world):
    """The first row does not come at the start of the log, but one interval later."""
    path = tmp_path / "x.csv"
    for _ in range(3):
        with world.logger(path, interval_s=3600.0) as logger:
            world.fill(logger, [1, 2], step=3600.0)
    elapsed = [float(row[1]) for row in rows_of(path)]
    np.testing.assert_allclose(elapsed, 3600.0 * np.arange(1, 7), atol=0.01)


def test_a_log_whose_time_jumps_back_is_read_up_to_there(tmp_path, world):
    path = tmp_path / "x.csv"
    with world.logger(path) as logger:
        world.fill(logger, range(50))
    lines = path.read_text("utf-8-sig").splitlines()
    path.write_text("\r\n".join([*lines, *lines[-50:-40]]) + "\r\n", "utf-8", newline="")
    result = import_file(path)
    np.testing.assert_array_equal(result.frame["CH1"].y, np.arange(50))
    assert any(notice.startswith("10 rows were left out") for notice in result.notices)


# --------------------------------------------------------------------------------------
# Gaps in WAV and sigrok files
# --------------------------------------------------------------------------------------


def gap_frame(n: int = 5000, **flags) -> Frame:
    level = np.full(n, 3.07, np.float32)
    level[1000:2500] = np.nan
    ramp = np.arange(n, dtype=np.float32)
    ramp[:1200] = np.nan  # undefined from the beginning, across the first block
    return Frame(0, {"CH1": Trace("CH1", level, 1e-6), "CH2": Trace("CH2", ramp, 1e-6)}, 1e6, **flags)


@pytest.mark.parametrize("name", ["x.wav", "x.sr"])
def test_gaps_hold_the_last_value_and_are_reported(tmp_path, monkeypatch, name):
    monkeypatch.setattr(exporters, "BLOCK", 128)
    monkeypatch.setattr(exporters, "SIGROK_CHUNK", 4096)
    frame = gap_frame(overrun=True)
    options = {"wav_format": "float32", "wav_normalize": True} if name == "x.wav" else {}
    result = export(tmp_path / name, frame, **options)
    assert [n for n in result.notices if "missing" in n] == [
        "CH1: 1500 samples are missing (gaps or undefined values); the last value was held.",
        "CH2: 1200 samples are missing (gaps or undefined values); the last value was held.",
    ]
    loaded = import_file(result.path).frame
    np.testing.assert_allclose(loaded["CH1"].y, 3.07, rtol=1e-6)
    np.testing.assert_allclose(loaded["CH2"].y, np.maximum(np.arange(5000), 1200), rtol=1e-6)
    assert loaded.overrun
    assert np.isnan(frame["CH1"].y).sum() == 1500


def test_undefined_trace_and_infinities_in_wav(tmp_path):
    y = np.full(100, np.nan)
    trace = Trace("CH1", y, 1e-3)
    path = export(tmp_path / "x.wav", Frame(0, {"CH1": trace}, 1e3)).path
    np.testing.assert_array_equal(import_file(path).frame["CH1"].y, np.zeros(100))
    y = np.array([1.0, np.inf, 2.0, -np.inf])
    result = export(tmp_path / "x.wav", Frame(0, {"CH1": replace(trace, y=y)}, 1e3), wav_format="float32")
    np.testing.assert_allclose(import_file(result.path).frame["CH1"].y, [1, 1, 2, 2])


class CountingArray:
    """Like the samples of a long recording: only slices can be read."""

    dtype = np.dtype(np.float32)

    def __init__(self, y: np.ndarray) -> None:
        self.y, self.read = y, 0

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, part: slice) -> np.ndarray:
        assert isinstance(part, slice)
        self.read += len(self.y[part])
        return self.y[part]


@pytest.mark.parametrize("name", ["x.wav", "x.sr"])
def test_resampling_reads_only_what_it_needs(tmp_path, name):
    n = 1_000_000
    rng = np.random.default_rng(3)
    y = rng.normal(size=n).astype(np.float32)
    slow = rng.normal(size=n // 3).astype(np.float32)
    lazy, lazy_slow = CountingArray(y), CountingArray(slow)
    traces = {
        "CH1": Trace("CH1", y, 1e-6, 0.0),
        "CH2": Trace("CH2", lazy, 1e-6, 0.3e-6),
        "MATH1": Trace("MATH1", lazy_slow, 3e-6, -5e-6),
    }
    options = (
        {"wav_format": "float32", "wav_normalize": False} if name == "x.wav" else {"sigrok_logic": False}
    )
    loaded = import_file(export(tmp_path / name, Frame(0, traces, 1e6), **options).path).frame
    t = loaded["CH1"].t
    for key, source in (("CH2", y), ("MATH1", slow)):
        trace = traces[key]
        expected = np.interp((t - trace.t0) / trace.dt, np.arange(len(source)), source)
        np.testing.assert_allclose(loaded[key].y, expected, atol=1e-5)
    assert lazy.read < 1.01 * n
    assert lazy_slow.read < 1.01 * n / 3


def make_plan(rate: float = 1e6) -> AcquisitionPlan:
    base = plan(ScopeSettings(), DEFAULT_CAPABILITIES)
    return replace(base, sample_rate=rate, channels=("CH1", "CH2"), range_ch1=1, range_ch2=1, block=0)


def test_long_recording_with_deskew_becomes_a_wav(tmp_path, monkeypatch):
    settings = ScopeSettings()
    settings.ch2.deskew_s = 0.2e-6
    codes = (np.arange(60_000) % 200 + 20).astype(np.uint8)
    path = tmp_path / "r.s6rec"
    recorder = StreamRecorder(path, settings=settings, min_free_bytes=0)
    recorder.tap(np.column_stack((codes, codes)), True, make_plan())
    recorder.close()
    options = {"wav_format": "float32", "wav_normalize": False}
    with RecordingReader(path) as reader:
        reader.export_range(tmp_path / "a.wav", 0, 1, **options)
        monkeypatch.setattr(recorder_module, "MAX_TRACE", 1000)
        reader.export_range(tmp_path / "b.wav", 0, 1, **options)
    a, b = (import_file(tmp_path / name).frame for name in ("a.wav", "b.wav"))
    for key in ("CH1", "CH2"):
        np.testing.assert_array_equal(a[key].y, b[key].y)


# --------------------------------------------------------------------------------------
# Units and times of text files
# --------------------------------------------------------------------------------------


def unit_frame(unit: str, n: int = 2000) -> Frame:
    y = 1000 + np.arange(n) % 7
    traces = {
        "CH1": Trace("CH1", np.sin(np.arange(n) / 9).astype(np.float32), 1e-6, -1e-3),
        "MATH1": Trace("MATH1", y.astype(np.float32), 1e-6, -1e-3, unit),
    }
    return Frame(0, traces, 1e6, settings=ScopeSettings())


@pytest.mark.parametrize("key", ["csv", "tsv"])
@pytest.mark.parametrize("unit", ["Hz", "s", "S", "h", "min", "mV", "", "V\N{MIDDLE DOT}s", "V (rms)", "%"])
def test_own_tables_keep_every_unit(tmp_path, key, unit):
    frame = unit_frame(unit)
    result = import_file(export(tmp_path / f"x.{key}", frame).path)
    assert list(result.frame.traces) == ["CH1", "MATH1"]
    assert result.notices == []
    trace = result.frame["MATH1"]
    assert (trace.unit, trace.t0, trace.dt) == (unit, -1e-3, 1e-6)
    np.testing.assert_array_equal(trace.y, frame["MATH1"].y)

    alone = import_file(export(tmp_path / f"y.{key}", frame, traces=["MATH1"]).path).frame
    assert [(k, t.label, t.unit) for k, t in alone.traces.items()] == [("CH1", "MATH1", unit)]
    np.testing.assert_array_equal(alone["CH1"].y, frame["MATH1"].y)

    untimed = import_file(export(tmp_path / f"z.{key}", frame, traces=["MATH1"], time_column=False).path)
    assert (untimed.frame["CH1"].unit, untimed.frame["CH1"].dt) == (unit, 1e-6)
    np.testing.assert_array_equal(untimed.frame["CH1"].y, frame["MATH1"].y)


@pytest.mark.parametrize("unit", ["Hz", "s"])
def test_own_tables_without_header(tmp_path, unit):
    frame = unit_frame(unit)
    result = import_file(export(tmp_path / "x.csv", frame, header=False).path)
    assert [(k, t.unit) for k, t in result.frame.traces.items()] == [("CH1", "V"), ("MATH1", unit)]
    np.testing.assert_array_equal(result.frame["MATH1"].y, frame["MATH1"].y)


def test_own_tables_with_several_time_columns(tmp_path):
    frame = unit_frame("s")
    frame.traces["CH2"] = Trace("CH2", np.arange(500, dtype=np.float32), 4e-6, -1e-3 + 1e-7, "Hz")
    frame.traces["MATH2"] = Trace("MATH2", np.full(2000, np.nan, np.float32), 1e-6, -1e-3, "s")
    frame["MATH1"].y[1500:] = np.nan
    result = import_file(export(tmp_path / "x.tsv", frame).path)
    loaded = result.frame.traces
    assert {k: (t.unit, t.t0, t.dt, len(t.y)) for k, t in loaded.items()} == {
        "CH1": ("V", -1e-3, 1e-6, 2000),
        "CH2": ("Hz", pytest.approx(-0.9999e-3), pytest.approx(4e-6), 500),
        "MATH1": ("s", -1e-3, 1e-6, 2000),
        "MATH2": ("s", -1e-3, 1e-6, 2000),
    }
    for key, trace in frame.traces.items():
        np.testing.assert_allclose(loaded[key].y, trace.y, atol=1e-6)


@pytest.mark.parametrize("separator", [",", ";", "\t"])
def test_logs_keep_every_column(tmp_path, world, separator):
    columns = [
        Column("Frequency CH1", "Hz"), Column("RMS CH2", "V"), Column("Period, mean (n = 5)", "s"),
        Column("Conductance", "S"), Column("Time", "s"), Column("RMS CH2 max", "V"), Column("Rare", "Hz"),
    ]  # fmt: skip
    decimal = "," if separator == ";" else "."
    logger = world.logger(tmp_path / "x.csv", columns, separator=separator, decimal=decimal,
                          limits=[Limit("Time", "above", high=1e9)])  # fmt: skip
    for i in range(3000):
        values = {c.name: 10 * k + i % 7 + 0.5 for k, c in enumerate(columns[:-1])}
        logger.update(values | ({"Rare": 5.5} if i == 1234 else {}))
        world.advance(1)
        logger.poll()
    logger.close()
    result = import_file(logger.path)
    assert result.notices == []
    traces = list(result.frame.traces.values())
    assert [(t.label, t.unit) for t in traces] == [(c.name, c.unit) for c in columns]
    for k, trace in enumerate(traces[:-1]):
        assert (trace.t0, trace.dt) == (1.0, 1.0)
        np.testing.assert_allclose(trace.y, 10 * k + np.arange(3000) % 7 + 0.5)
    assert np.flatnonzero(np.isfinite(traces[-1].y)).tolist() == [1234]


def test_own_spectrum_is_no_waveform(tmp_path):
    settings = ScopeSettings().spectrum
    spectrum = compute_spectrum(unit_frame("V")["CH1"], settings)
    path = export_spectrum(tmp_path / "x.csv", {"CH1": spectrum})
    with pytest.raises(FileError, match="holds a spectrum") as caught:
        import_file(path)
    assert not isinstance(caught.value, MissingSampleRate)


def foreign(tmp_path: Path, titles: str, columns: list, units: str = "") -> Path:
    path = tmp_path / "foreign.csv"
    rows = "".join(",".join(f"{v:.9g}" for v in row) + "\n" for row in zip(*columns, strict=True))
    path.write_text(titles + "\n" + (units + "\n" if units else "") + rows, "utf-8")
    return path


def test_foreign_tables_with_frequencies_and_periods(tmp_path):
    n = 300
    t, wave, jitter = np.arange(n) * 1e-3, np.sin(np.arange(n)), 1000.0 + np.arange(n) % 5
    result = import_file(
        foreign(tmp_path, "Time (s),CH1 (V),Frequency (Hz),Period (s)", [t, wave, jitter, 1 / jitter])
    )
    assert [(x.label or k, x.unit) for k, x in result.frame.traces.items()] == [
        ("CH1", "V"), ("Frequency", "Hz"), ("Period", "s"),
    ]  # fmt: skip
    np.testing.assert_allclose(result.frame["CH2"].y, jitter)

    # A second time axis goes on being one, and an OpenHantek spectrum is announced.
    path = foreign(tmp_path, "t / s,CH1 / V,t / s,CH2 / V,f / Hz,CH1 / dB",
                   [t, wave, 2 * t, wave, np.arange(n) * 12.5, wave])  # fmt: skip
    result = import_file(path)
    assert {k: x.dt for k, x in result.frame.traces.items()} == {
        "CH1": pytest.approx(1e-3),
        "CH2": pytest.approx(2e-3),
    }
    assert result.notices == ["The spectrum in the last 2 columns was left out."]

    path = foreign(tmp_path, "Width (s),Level (V)", [1 / jitter, wave])
    with pytest.raises(MissingSampleRate):
        import_file(path)
    result = import_file(path, ImportOptions(sample_rate=1e3))
    assert [x.unit for x in result.frame.traces.values()] == ["s", "V"]


def test_capital_s_is_siemens_unless_it_is_a_time(tmp_path):
    t, y = np.arange(50) * 0.5, np.arange(50) % 3 + 1.0
    result = import_file(foreign(tmp_path, "Time (mS),G (S),U1 (min),U1 (max)", [t, y, y, y]))
    assert result.frame["CH1"].dt == pytest.approx(0.5e-3)
    assert [x.unit for x in result.frame.traces.values()] == ["S", "min", "max"]
    for trace in result.frame.traces.values():
        np.testing.assert_allclose(trace.y, y)
    result = import_file(foreign(tmp_path, "TIME,CH1,CH2", [t, y, y], units="S,V,mS"))
    assert result.frame["CH1"].dt == pytest.approx(0.5)
    assert result.frame["CH2"].unit == "S"
    np.testing.assert_allclose(result.frame["CH2"].y, y * 1e-3)
    assert import_file(foreign(tmp_path, "Uptime (h),CH1", [t, y])).frame["CH1"].dt == pytest.approx(1800)


def test_a_single_extreme_is_a_signal(tmp_path):
    t, y = np.arange(50) * 0.5, np.arange(50) % 3 + 1.0
    result = import_file(foreign(tmp_path, "Time (s),CH1 (V),CH1 max (V)", [t, y, y + 1]))
    np.testing.assert_allclose(result.frame["CH2"].y, y + 1)
    assert result.frame["CH2"].label == "CH1 max"


@pytest.mark.parametrize("name", ["x.csv", "x.tsv", "x.wav", "x.sr", "x.json", "x.s6022"])
def test_flags_survive_every_format(tmp_path, name):
    y = np.sin(np.arange(1000) / 9).astype(np.float32)
    traces = {
        "CH1": Trace("CH1", y, 1e-6, clipped_low=True, clipped_high=True, label="clock, main: 1"),
        "CH2": Trace("CH2", y, 1e-6, clipped_high=np.bool_(True)),
        "MATH1": Trace("MATH1", y, 1e-6),
    }
    frame = Frame(0, traces, 1e6, overrun=True, settings=ScopeSettings())
    loaded = import_file(export(tmp_path / name, frame).path).frame
    assert loaded.overrun
    assert [(t.clipped_low, t.clipped_high) for t in loaded.traces.values()] == [
        (True, True), (False, True), (False, False),
    ]  # fmt: skip
    if name != "x.sr":
        assert loaded["CH1"].label == "clock, main: 1"

    # A trace that gets another name takes its flags along.
    alone = Frame(0, {"REF1": Trace("REF1", y, 1e-6), "MATH2": replace(traces["CH2"], name="MATH2")}, 1e6)
    loaded = import_file(export(tmp_path / name, alone).path).frame
    assert not loaded.overrun
    assert [(t.clipped_low, t.clipped_high) for t in loaded.traces.values()] == [
        (False, False),
        (False, True),
    ]


@pytest.mark.parametrize("separator", [",", ";"])
def test_own_table_saved_again_by_a_spreadsheet(tmp_path, separator):
    frame = unit_frame("S")
    frame["CH1"].label = "a, b; c"
    frame["CH1"].clipped_low = frame["MATH1"].clipped_high = frame.overrun = True
    lines = export(tmp_path / "x.csv", frame).path.read_text("utf-8").splitlines()
    rows = [[line] if line.startswith("#") else line.split(",") for line in lines]
    with open(tmp_path / "y.csv", "w", newline="", encoding="utf-8-sig") as stream:
        csv.writer(stream, delimiter=separator).writerows([*row, "", "", ""] for row in rows)
    result = import_file(tmp_path / "y.csv")
    traces = result.frame.traces
    assert [(k, t.unit, t.label) for k, t in traces.items()] == [("CH1", "V", "a, b; c"), ("MATH1", "S", "")]
    assert (traces["CH1"].clipped_low, traces["MATH1"].clipped_high, result.frame.overrun) == (
        True,
        True,
        True,
    )
    assert result.settings is not None


def test_clipping_without_a_direction_means_both(tmp_path):
    path = export(tmp_path / "x.csv", unit_frame("V")).path
    text = path.read_text("utf-8").replace("# Triggered: no", "# Triggered: no\n# Clipped: CH1, MATH1")
    path.write_text(text, "utf-8")
    assert all(t.clipped_low and t.clipped_high for t in import_file(path).frame.traces.values())


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------


@pytest.fixture
def drawn(monkeypatch) -> list[tuple[float, float, str]]:
    """Position and text of everything written into the plots of a report."""
    texts: list[tuple[float, float, str]] = []
    original = report.Fonts.draw

    def draw(self, canvas, x, y, text, size, **options):
        texts.append((x, y, text.replace("\N{MINUS SIGN}", "-")))
        original(self, canvas, x, y, text, size, **options)

    monkeypatch.setattr(report.Fonts, "draw", draw)
    return texts


def axis_values(drawn: list[tuple[float, float, str]], caption: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Positions and values of the labels above the caption that begins with ``caption``."""
    index, (_, _, title) = next((i, d) for i, d in enumerate(drawn) if d[2].startswith(caption))
    row = itertools.takewhile(lambda d: d[1] == drawn[index - 1][1], reversed(drawn[:index]))
    labels = [(x, float(text)) for x, _, text in row][::-1]
    prefix = re.match(rf"{re.escape(caption)}\((.?)(?:s|Hz)\)", title)[1]
    factor = {"": 1.0, "m": 1e-3, "\N{MICRO SIGN}": 1e-6, "n": 1e-9, "k": 1e3, "M": 1e6}[prefix]
    offset = re.search(r"\) ([+-]) ([\d.]+) s", title)
    start = float(offset[1] + offset[2]) if offset else 0.0
    x, values = np.array(labels).T
    return x, start + values * factor, title


@pytest.mark.parametrize(
    ("start", "span"),
    [
        (104.80, 10e-3), (12.3456, 10e-3), (3600.0, 10e-3), (3600.0, 10e-6), (-3600.0, 25e-6), (0.0, 1e-3),
        (-5e-3, 10e-3), (104.80037, 10e-3), (7200.0, 5000.0), (0.0, 2.5e-7), (999.9, 0.2), (0.0, 1 / 3),
    ],
)  # fmt: skip
def test_time_axis_of_a_report(tmp_path, drawn, start, span):
    n = 1000
    trace = Trace("CH1", np.sin(np.arange(n) / 9).astype(np.float32), span / n, start)
    data = report.ReportData(Frame(0, {"CH1": trace}, n / span), time_range=(start, start + span))
    report.create_report(tmp_path / "r.pdf", data)
    _, values, title = axis_values(drawn, "Time ")
    np.testing.assert_allclose(values, np.linspace(start, start + span, 11), rtol=0, atol=2e-3 * span)
    assert "ks" not in title


@pytest.mark.parametrize(("center", "span"), [(1e6, 240.0), (50.0, 100.0), (4.9999e6, 100.0), (2.5e6, 5e6)])
def test_frequency_axis_of_a_report(tmp_path, drawn, center, span):
    settings = ScopeSettings()
    settings.spectrum.start_hz, settings.spectrum.stop_hz = center - span / 2, center + span / 2
    y = np.sin(np.arange(1 << 18) * 0.6).astype(np.float32)
    trace = Trace("CH1", y, 1e-7)
    spectrum = compute_spectrum(trace, settings.spectrum)
    frame = Frame(0, {"CH1": trace}, 1e7, settings=settings)
    report.create_report(tmp_path / "r.pdf", report.ReportData(frame, spectra={"CH1": spectrum}))
    x, values, _ = axis_values(drawn, "Frequency ")
    assert len(set(values)) == len(values) >= 4
    paper = report.A4[0] - 2 * report._MARGIN
    left, _, width, _ = report._SpectrumPlot(paper, {"CH1": spectrum}, settings.spectrum).area
    stop = min(settings.spectrum.stop_hz, float(spectrum.freq[-1]))
    first = settings.spectrum.start_hz
    expected = first + (x - left) / width * (stop - first)
    np.testing.assert_allclose(values, expected, rtol=0, atol=6e-3 * span)


def test_level_axis_of_a_report(tmp_path, drawn):
    settings = ScopeSettings()
    settings.ch1.volts_per_div, settings.ch1.position_div = 0.5, 0.3
    trace = Trace("CH1", np.zeros(100, np.float32), 1e-5)
    report.create_report(
        tmp_path / "r.pdf", report.ReportData(Frame(0, {"CH1": trace}, 1e5, settings=settings))
    )
    levels = [float(text) for _, _, text in drawn if re.fullmatch(r"-?\d+\.\d\d", text)]
    np.testing.assert_allclose(levels, [(i - 4 - 0.3) * 0.5 for i in range(9)], atol=1e-9)


# --------------------------------------------------------------------------------------
# Recorder
# --------------------------------------------------------------------------------------


class SmallDrive(io.FileIO):
    """Like FAT32, but with a much smaller limit."""

    limit = 0

    def write(self, data) -> int:
        room = SmallDrive.limit - self.tell()
        if room <= 0:
            raise OSError(errno.EFBIG, "File too large")
        return super().write(memoryview(data)[:room])


def feed(recorder: StreamRecorder, clock: list[float], blocks: int, gap_before: int = -1) -> None:
    block = np.full((10_000, 2), 99, np.uint8)
    for i in range(blocks):
        clock[0] += 0.01 + 0.005 * (i == gap_before)
        recorder.tap(block, i in (0, gap_before), make_plan())
        wait_for(lambda: not recorder.recording or recorder.status.queue_fill == 0)


def limit_file_size(monkeypatch, limit: int) -> None:
    SmallDrive.limit = limit

    def fake_open(path, mode="r", *args, **options):
        if "w" in mode or "+" in mode:
            raw = SmallDrive(path, mode.replace("b", ""))
            return io.BufferedRandom(raw) if "+" in mode else io.BufferedWriter(raw)
        return open(path, mode, *args, **options)

    monkeypatch.setattr(recorder_module, "open", fake_open, raising=False)


def test_a_recording_that_hits_a_limit_tells_what_was_saved(tmp_path, monkeypatch):
    limit_file_size(monkeypatch, 1_000_000)
    clock = [0.0]
    finished = []
    path = tmp_path / "r.s6rec"
    recorder = StreamRecorder(
        path, min_free_bytes=0, chunk_bytes=100_000, clock=lambda: clock[0], on_finished=finished.append
    )
    feed(recorder, clock, 100, gap_before=10)
    status = recorder.close()
    assert finished == [status]
    with RecordingReader(path) as reader:
        assert reader.complete
        assert (status.samples, status.gaps) == (reader.samples, reader.gap_count)
        assert status.seconds == pytest.approx(reader.t_stop) == pytest.approx(reader.samples * 1e-6 + 0.005)
        assert 400_000 < reader.samples < 500_000
    assert status.state == "error"
    assert "not saved" not in status.reason
    assert "does not allow files of this size" in status.reason
    assert f"The first {status.seconds * 1e3:.0f} ms were saved." in status.reason.replace(".0 ms", " ms")
    received = recorder._accepted
    assert status.dropped_samples == received - status.samples > 0


def test_a_recording_of_which_nothing_was_stored(tmp_path, monkeypatch):
    limit_file_size(monkeypatch, 20_000)
    recorder = StreamRecorder(tmp_path / "r.s6rec", min_free_bytes=0, chunk_bytes=100_000)
    feed(recorder, [0.0], 10)
    status = recorder.close()
    assert (status.state, status.samples, status.seconds) == ("error", 0, 0.0)
    assert "r.s6rec was not saved" in status.reason
    assert status.dropped_samples > 0


def test_file_system_of_a_windows_drive(tmp_path, monkeypatch):
    class Kernel:
        def GetVolumePathNameW(self, path, buffer, size):
            assert (path, size) == (str(tmp_path), len(buffer))
            buffer.value = "E:\\"
            return 1

        def GetVolumeInformationW(self, root, *others):
            *unused, name, size = others
            assert (root.value, len(unused), size) == ("E:\\", 5, len(name))
            name.value = "FAT32"
            return 1

    monkeypatch.setattr(paths.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=Kernel()), raising=False)
    assert paths.largest_file(tmp_path) == 2**32 - 1


def test_fat_drives_end_a_recording_in_time(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "_file_system", lambda _folder: "FAT32")
    assert paths.largest_file(tmp_path) == 2**32 - 1
    monkeypatch.setattr(recorder_module, "largest_file", lambda _folder: 1_000_000)
    recorder = StreamRecorder(tmp_path / "r.s6rec", min_free_bytes=0, chunk_bytes=100_000)
    feed(recorder, [0.0], 100)
    status = recorder.close()
    assert status.state == "finished"
    assert "FAT32" in status.reason
    assert 900_000 < recorder.path.stat().st_size <= 1_000_000
    assert status.dropped_samples == 0

    recorder = StreamRecorder(tmp_path / "s.s6rec", min_free_bytes=0, chunk_bytes=100_000, max_bytes=500_000)
    feed(recorder, [0.0], 100)
    assert "size limit" in recorder.close().reason
    monkeypatch.setattr(paths, "_file_system", lambda _folder: "NTFS")
    assert paths.largest_file(tmp_path) == 0


# --------------------------------------------------------------------------------------
# Numbers with units
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "unit", "value"),
    [
        ("2 min", "s", 120), ("1.5min", "s", 90), ("1 h", "s", 3600), ("2 d", "s", 172_800),
        ("5 msec", "s", 5e-3), ("5 ms", "s", 5e-3), ("5 MS", "s", 5e-3), ("3 \N{GREEK SMALL LETTER MU}s", "s", 3e-6),
        ("20 mhz", "Hz", 20e6), ("20 MHz", "Hz", 20e6), ("20 mHz", "Hz", 20e-3), ("10 KHZ", "Hz", 1e4),
        ("10 kHz", "S/s", 1e4), ("48 MSa/s", "S/s", 48e6), ("48 msps", "S/s", 48e6), ("1M", "S/s", 1e6),
        ("10 kOhm", "\N{GREEK CAPITAL LETTER OMEGA}", 1e4), ("10k\N{OHM SIGN}", "\N{GREEK CAPITAL LETTER OMEGA}", 1e4),
        ("3 volts", "V", 3), ("5 mA", "V", 5e-3), ("5 mv", "V", 5e-3), ("1,250 V", "V", 1.25), ("10,000", "Hz", 10),
        ("200 mV", "/div", 0.2), ("200 mV/div", "/div", 0.2), ("200 mV", "V/div", 0.2), ("200 mV/div", "V/div", 0.2),
        ("100 mV", "V/A", 0.1), ("5 kHz", "", 5000), ("5 m", "m", 5), ("5 mm", "m", 5e-3), ("40", "%", 40),
        ("9.6 kBd", "Bd", 9600), ("5 nf", "F", 5e-9),
    ],
)  # fmt: skip
def test_parse_si_understands(text, unit, value):
    assert parse_si(text, unit) == pytest.approx(value)


@pytest.mark.parametrize(
    ("text", "unit"),
    [
        ("20 megahertz", "Hz"), ("5 per div", "V"), ("2 min", ""), ("2 min", "V"), ("2 mins", "s"), ("5 mA", "Hz"),
        ("20 ms", "Hz"), ("5 V", "%"), ("5 mV", "%"), ("1 nonsense", "s"), ("1.234,5", "V"), ("3 fish", ""),
        ("5 kg", "V"), ("5 mV", "\N{DEGREE SIGN}C"),
    ],
)  # fmt: skip
def test_parse_si_refuses(text, unit):
    with pytest.raises(ValueError):
        parse_si(text, unit)


@pytest.mark.parametrize(
    "unit",
    [
        "V",
        "A",
        "Hz",
        "S/s",
        "s",
        "\N{GREEK CAPITAL LETTER OMEGA}",
        "S",
        "F",
        "V/div",
        "/div",
        "",
        "m",
        "T",
        "%",
    ],
)
def test_parse_si_reads_what_format_compact_writes(unit):
    for exponent in range(-14, 14):
        for mantissa in (1, 2.5, 47.11, 999.9, 999.96):
            value = mantissa * 10.0**exponent
            assert parse_si(format_compact(value, unit), unit) == pytest.approx(value, rel=1e-3)


def test_format_compact_carries_into_the_next_prefix():
    assert format_compact(999.96, "V") == "1 kV"
    assert format_compact(0.99999999e-3, "s") == "1 ms"
    assert format_compact(-999.96e-6, "s") == "-1 ms"


# --------------------------------------------------------------------------------------
# Sessions from strangers
# --------------------------------------------------------------------------------------


def test_repeated_arrays_count_every_time(tmp_path, monkeypatch):
    path = tmp_path / "x.s6022"
    y = np.arange(100_000, dtype=np.float32)
    session = Session(frame=Frame(0, {"CH1": Trace("CH1", y, 1e-6)}, 1e6))
    session.history = [session.frame] * 3
    save_session(path, session)
    assert len(load_session(path).history) == 3
    assert load_session(path).warnings == []

    entry = '{"traces": {"CH1": {"file": "a.npy", "min": "a.npy", "max": "a.npy", "dt": 1e-6}}}'
    with zipfile.ZipFile(path, "w") as archive:
        write_npy(archive, "a.npy", y)
        text = f'{{"format": "scopestudio-session", "history": [{", ".join([entry] * 50)}]}}'
        archive.writestr("manifest.json", text)
        archive.writestr("settings.json", "{}")
    loaded = []
    original = np.frombuffer
    monkeypatch.setattr(
        np, "frombuffer", lambda data, *a, **k: loaded.append(len(data)) or original(data, *a, **k)
    )
    session = load_session(path)
    assert sum(loaded) <= path.stat().st_size + y.nbytes
    assert len(session.warnings) == 1
    assert "several times" in session.warnings[0]


def test_archives_of_arrays_have_a_size_limit(tmp_path, monkeypatch):
    np.savez(tmp_path / "x.npz", CH1=np.zeros(5000), CH2=np.zeros(5000), dt=1e-6)
    frame = Frame(0, {f"CH{i}": Trace(f"CH{i}", np.zeros(5000, np.float32), 1e-6) for i in (1, 2)}, 1e6)
    export(tmp_path / "x.sr", frame)
    for name in ("x.npz", "x.sr"):
        assert len(import_file(tmp_path / name).frame.traces) == 2
    monkeypatch.setattr(importers, "MAX_TOTAL_BYTES", 30_000, raising=False)
    for name in ("x.npz", "x.sr"):
        with pytest.raises(FileError, match="too much"):
            import_file(tmp_path / name)


def test_session_too_large_for_the_memory(tmp_path, monkeypatch):
    path = save_session(tmp_path / "x", Session(frame=unit_frame("V")))

    def fail(*_args, **_options):
        raise MemoryError

    monkeypatch.setattr("scopestudio.io.session.read_npy", fail)
    with pytest.raises(FileError, match="memory"):
        load_session(path)


def test_causes_read_like_a_sentence():
    for error in (
        NO_SPACE,
        OSError(errno.EFBIG, "x"),
        PermissionError(13, "x"),
        FileNotFoundError(2, "x"),
        OSError("odd"),
    ):
        cause = paths.write_cause(error)
        assert cause and not cause.endswith(".")
    assert str(paths.write_error(Path("x.csv"), NO_SPACE)) == "x.csv was not saved: the disk is full."
