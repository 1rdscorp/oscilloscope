# SPDX-License-Identifier: GPL-3.0-or-later
"""Folders, atomic writes and session files."""

from __future__ import annotations

import errno
import io
import json
import os
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from scopestudio.core.types import Frame, ScopeSettings, Trace, TriggerType, to_dict
from scopestudio.decoders.base import Annotation
from scopestudio.io import paths
from scopestudio.io.paths import FileError, atomic_path, safe_filename, unique_path, write_text
from scopestudio.io.session import (
    Session,
    annotation_from_json,
    json_ready,
    load_session,
    save_session,
    settings_from_json,
)

# --------------------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------------------


def test_home_override_moves_every_folder(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_HOME, str(tmp_path / "home"))
    folders = [
        f() for f in (paths.config_dir, paths.data_dir, paths.log_dir, paths.calibration_dir,
                      paths.preset_dir, paths.export_dir)
    ]  # fmt: skip
    assert len(set(folders)) == len(folders)
    for folder in folders:
        assert folder.is_dir()
        assert (tmp_path / "home") in folder.parents


@pytest.mark.skipif(sys.platform == "win32", reason="XDG applies elsewhere")
def test_xdg_folders(tmp_path, monkeypatch):
    monkeypatch.delenv(paths.ENV_HOME, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", "relative/is/invalid")
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    assert paths.config_dir() == tmp_path / "cfg" / "scopestudio6022"
    assert paths.data_dir() == tmp_path / ".local" / "share" / "scopestudio6022"
    assert paths.log_dir() == tmp_path / ".local" / "state" / "scopestudio6022" / "logs"
    assert paths.export_dir() == tmp_path / "Scope Studio 6022"
    (tmp_path / "Documents").mkdir()
    assert paths.export_dir() == tmp_path / "Documents" / "Scope Studio 6022"


def test_windows_folders(tmp_path, monkeypatch):
    monkeypatch.delenv(paths.ENV_HOME, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(paths, "_known_folder_documents", lambda: tmp_path / "OneDrive")
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    assert paths.config_dir() == tmp_path / "Roaming" / "ScopeStudio6022"
    assert paths.data_dir() == tmp_path / "Local" / "ScopeStudio6022"
    assert paths.log_dir() == tmp_path / "Local" / "ScopeStudio6022" / "logs"
    assert paths.calibration_dir() == tmp_path / "Roaming" / "ScopeStudio6022" / "calibration"
    assert paths.export_dir() == tmp_path / "OneDrive" / "Scope Studio 6022"


def test_portable_mode_needs_the_flag_beside_the_program(tmp_path, monkeypatch):
    monkeypatch.delenv(paths.ENV_HOME, raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "ScopeStudio6022.exe"))
    assert paths.portable_root() is None
    (tmp_path / "portable.flag").touch()
    assert paths.portable_root() == tmp_path / "data"
    assert paths.config_dir() == tmp_path / "data" / "config"
    monkeypatch.setenv(paths.ENV_HOME, str(tmp_path / "elsewhere"))
    assert paths.config_dir() == tmp_path / "elsewhere" / "config"


def test_folder_that_cannot_be_created_is_explained(tmp_path, monkeypatch):
    (tmp_path / "file").touch()
    monkeypatch.setenv(paths.ENV_HOME, str(tmp_path / "file"))
    with pytest.raises(FileError, match="cannot be created") as caught:
        paths.config_dir()
    assert paths.ENV_HOME in caught.value.hint


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("My preset", "My preset"),
        ("a/b\\c:d*?", "a_b_c_d__"),
        ("..", "x"),
        ("CON", "_CON"),
        ("com1.backup", "_com1.backup"),
        ("name. . ", "name"),
        ("", "x"),
        ("\x00\n", "__"),
        ("x" * 300, "x" * 100),
    ],
)
def test_safe_filename(name, expected):
    assert safe_filename(name, "x") == expected


def test_unique_path(tmp_path):
    path = tmp_path / "a.csv"
    assert unique_path(path) == path
    path.touch()
    assert unique_path(path).name == "a_002.csv"
    (tmp_path / "a_002.csv").touch()
    assert unique_path(path).name == "a_003.csv"


def test_atomic_write_keeps_the_old_file_on_failure(tmp_path):
    target = tmp_path / "x.txt"
    write_text(target, "old")
    with pytest.raises(RuntimeError), atomic_path(target) as temporary:
        temporary.write_text("half")
        raise RuntimeError
    assert target.read_text() == "old"
    assert os.listdir(tmp_path) == ["x.txt"]
    write_text(target, "new\n")
    assert target.read_bytes() == b"new\n"


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (OSError(errno.ENOSPC, "x"), "disk is full"),
        (PermissionError(errno.EACCES, "x"), "cannot be written"),
        (OSError(errno.EFBIG, "x"), "size"),
        (FileNotFoundError(errno.ENOENT, "x"), "does not exist"),
        (OSError(errno.EIO, "I/O trouble"), "I/O trouble"),
    ],
)
def test_disk_errors_become_messages(tmp_path, error, message):
    with pytest.raises(FileError, match=message), atomic_path(tmp_path / "x"):
        raise error
    assert os.listdir(tmp_path) == []


def test_replace_waits_for_a_virus_scanner(tmp_path, monkeypatch):
    calls, original = [], os.replace

    def busy(source, target):
        calls.append(source)
        if len(calls) < 3:
            raise PermissionError(errno.EACCES, "in use")
        original(source, target)

    monkeypatch.setattr(os, "replace", busy)
    write_text(tmp_path / "x", "content")
    assert len(calls) == 3
    assert (tmp_path / "x").read_text() == "content"


# --------------------------------------------------------------------------------------
# sessions
# --------------------------------------------------------------------------------------


def make_frame(seq: int = 7, settings: ScopeSettings | None = None) -> Frame:
    rng = np.random.default_rng(seq)
    y = rng.normal(size=1000).astype(np.float32)
    traces = {
        "CH1": Trace("CH1", y, 1 / 3e6, -1.25e-4, "V", "Clock µ", y - 1, y + 1, 0.0404, True, False, 2.5),
        "MATH1": Trace("MATH1", rng.normal(size=500), 2e-6, 1e-3, "W"),
    }
    return Frame(seq, traces, 3e6, True, 1.7e9, 12.5, False, 2, 5, 16, True, settings)


def assert_same_trace(a: Trace, b: Trace) -> None:
    for name in ("y", "y_min", "y_max"):
        x, z = getattr(a, name), getattr(b, name)
        if x is None:
            assert z is None
        else:
            assert z.dtype == x.dtype
            np.testing.assert_array_equal(x, z)
    for name in ("name", "dt", "t0", "unit", "label", "lsb", "clipped_low", "clipped_high", "enob_gain"):
        assert getattr(a, name) == getattr(b, name)


def test_round_trip_of_everything(tmp_path):
    settings = ScopeSettings()
    settings.ch1.probe = 10.0
    settings.trigger.type = TriggerType.RUNT
    old = settings.copy()
    old.timebase.seconds_per_div = 1e-6
    session = Session(
        settings=settings,
        frame=make_frame(7, settings),
        history=[make_frame(i, old if i % 2 else settings) for i in range(4)],
        references={"REF2": Trace("REF2", np.arange(10.0), 0.5)},
        annotations=[
            [
                Annotation(
                    0.0, 1e-3, "data", "0x55", "55", 0x55, "data", False, {"raw": b"\x55", "n": np.int64(3)}
                )
            ],
            [],
            [Annotation(1.0, 2.0, "error", "CRC", error=True)],
        ],
        notes="Ripple ±5 mV\r\nnext line",
        title="Test",
        device="Hantek 6022BE",
        extra={"layout": [1, 2], "nan": float("nan")},
    )
    path = save_session(tmp_path / "s", session)
    assert path.name == "s.s6022"
    loaded = load_session(path)

    assert loaded.warnings == []
    assert to_dict(loaded.settings) == to_dict(settings)
    assert set(loaded.frame.traces) == {"CH1", "MATH1"}
    for key in ("CH1", "MATH1"):
        assert_same_trace(session.frame[key], loaded.frame[key])
    for name in ("seq", "sample_rate", "triggered", "wall_time", "stream_time", "roll", "segment",
                 "segments", "averages", "overrun"):  # fmt: skip
        assert getattr(loaded.frame, name) == getattr(session.frame, name), name
    assert [f.seq for f in loaded.history] == [0, 1, 2, 3]
    assert loaded.history[1].settings.timebase.seconds_per_div == 1e-6
    assert loaded.history[2].settings.timebase.seconds_per_div == settings.timebase.seconds_per_div
    assert_same_trace(session.history[3]["CH1"], loaded.history[3]["CH1"])
    assert_same_trace(session.references["REF2"], loaded.references["REF2"])
    first = loaded.annotations[0][0]
    assert (first.t_stop, first.kind, first.text, first.short, first.value) == (
        1e-3,
        "data",
        "0x55",
        "55",
        0x55,
    )
    assert first.detail == {"raw": "55", "n": 3}
    assert loaded.annotations[1] == []
    assert loaded.annotations[2][0].error is True
    assert loaded.notes == session.notes
    assert (loaded.title, loaded.device) == ("Test", "Hantek 6022BE")
    assert loaded.extra == {"layout": [1, 2], "nan": None}
    assert loaded.created > 1.7e9
    assert load_session(path, history=False).history == []


def test_is_a_plain_zip_with_one_array_per_trace(tmp_path):
    path = save_session(tmp_path / "s.s6022", Session(frame=make_frame()))
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        names = set(archive.namelist())
        assert {
            "manifest.json",
            "settings.json",
            "traces/CH1.npy",
            "traces/CH1.min.npy",
            "traces/MATH1.npy",
        } <= names
        y = np.load(io.BytesIO(archive.read("traces/CH1.npy")), allow_pickle=False)
        np.testing.assert_array_equal(y, make_frame()["CH1"].y)
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["version"] == 1
        # Frames that share settings do not repeat them.
        assert manifest["frame_settings"] == []


def test_settings_only(tmp_path):
    loaded = load_session(save_session(tmp_path / "s", Session()))
    assert loaded.frame is None
    assert loaded.warnings == []


def test_failed_save_leaves_the_old_session(tmp_path, monkeypatch):
    path = save_session(tmp_path / "s", Session(notes="old"))

    def fail(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(np.lib.format, "write_array", fail)
    with pytest.raises(FileError, match="disk is full"):
        save_session(path, Session(notes="new", frame=make_frame()))
    monkeypatch.undo()
    assert load_session(path).notes == "old"
    assert os.listdir(tmp_path) == ["s.s6022"]


def rewrite(path: Path, changes: dict[str, bytes | None]) -> Path:
    """Copy of a session with members replaced, added, or removed (None)."""
    target = path.with_name("changed.s6022")
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(target, "w") as archive:
        for name in source.namelist():
            if name not in changes:
                archive.writestr(name, source.read(name))
        for name, data in changes.items():
            if data is not None:
                archive.writestr(name, data)
    return target


@pytest.fixture
def saved(tmp_path) -> Path:
    return save_session(tmp_path / "good", Session(frame=make_frame(), history=[make_frame(1)]))


def npy(array: np.ndarray) -> bytes:
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=True)
    return stream.getvalue()


class Bomb:
    executed = False

    def __reduce__(self):
        return (setattr, (Bomb, "executed", True))


def test_pickles_are_never_executed(saved):
    data = npy(np.array([Bomb()], dtype=object))
    with pytest.raises(ValueError):
        np.load(io.BytesIO(data))
    pickle.dumps(Bomb())
    loaded = load_session(rewrite(saved, {"traces/CH1.npy": data}))
    assert Bomb.executed is False
    assert set(loaded.frame.traces) == {"MATH1"}
    assert "CH1" in loaded.warnings[0]


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"garbage",
        npy(np.zeros(1000, np.float32))[:-7],
        npy(np.zeros((10, 10))),
        npy(np.zeros(3, np.complex128)),
        npy(np.array(["a"])),
        None,
    ],
    ids=["empty", "garbage", "truncated", "2d", "complex", "text", "missing"],
)
def test_damaged_traces_are_left_out(saved, data):
    loaded = load_session(rewrite(saved, {"traces/CH1.npy": data}))
    assert set(loaded.frame.traces) == {"MATH1"}
    assert len(loaded.warnings) == 1
    assert loaded.history[0]["CH1"].label == "Clock µ"


def test_huge_header_does_not_allocate(saved):
    stream = io.BytesIO()
    np.lib.format.write_array_header_1_0(stream, {"descr": "<f8", "fortran_order": False, "shape": (2**60,)})
    loaded = load_session(rewrite(saved, {"traces/CH1.npy": stream.getvalue()}))
    assert set(loaded.frame.traces) == {"MATH1"}


def test_size_limit(saved):
    with pytest.raises(FileError, match="memory"):
        load_session(saved, max_bytes=1000)


def test_path_traversal_is_harmless(saved, tmp_path):
    manifest = json.loads(zipfile.ZipFile(saved).read("manifest.json"))
    manifest["frame"]["traces"]["CH1"]["file"] = "../../../../etc/passwd"
    manifest["frame"]["traces"]["../evil"] = manifest["frame"]["traces"]["MATH1"]
    before = sorted(tmp_path.rglob("*"))
    changed = rewrite(saved, {"manifest.json": json.dumps(manifest).encode(), "../outside.txt": b"x"})
    loaded = load_session(changed)
    assert "CH1" not in loaded.frame.traces
    assert sorted(tmp_path.rglob("*")) == sorted([*before, changed])
    # A trace with a strange name can be saved again, inside its folder.
    again = save_session(tmp_path / "again", loaded)
    assert all(".." not in name for name in zipfile.ZipFile(again).namelist())
    assert "../evil" in load_session(again).frame.traces


def test_newer_files(saved):
    manifest = json.loads(zipfile.ZipFile(saved).read("manifest.json"))
    manifest.update(version=2, future={"x": 1})
    settings = to_dict(ScopeSettings())
    settings["unknown"] = 1
    settings["trigger"]["type"] = "telepathy"
    changes = {"manifest.json": json.dumps(manifest).encode(), "settings.json": json.dumps(settings).encode()}
    loaded = load_session(rewrite(saved, changes))
    assert "newer version" in loaded.warnings[0]
    assert loaded.settings.trigger.type is TriggerType.EDGE
    assert len(loaded.frame["CH1"].y) == 1000

    manifest.update(min_reader=2, app_version="9.9")
    with pytest.raises(FileError, match=r"9\.9"):
        load_session(rewrite(saved, {"manifest.json": json.dumps(manifest).encode()}))


def test_missing_settings_fall_back_to_defaults(saved):
    loaded = load_session(rewrite(saved, {"settings.json": b"{broken"}))
    assert to_dict(loaded.settings) == to_dict(ScopeSettings())
    assert loaded.warnings


def test_files_that_are_no_sessions(tmp_path):
    text = tmp_path / "text.s6022"
    text.write_text("hello")
    with pytest.raises(FileError, match="not a session"):
        load_session(text)
    other = tmp_path / "other.s6022"
    with zipfile.ZipFile(other, "w") as archive:
        archive.writestr("a", "b")
    with pytest.raises(FileError, match="not a session"):
        load_session(other)
    with pytest.raises(FileError, match="does not exist"):
        load_session(tmp_path / "nothing")


def test_truncated_file(saved):
    saved.write_bytes(saved.read_bytes()[:-100])
    with pytest.raises(FileError, match="damaged"):
        load_session(saved)


@pytest.mark.parametrize("field", ["frame", "history", "references", "frame_settings", "extra", "title"])
@pytest.mark.parametrize("value", [None, 5, "x", [1, None, {}], {"a": 1, "traces": [3]}])
def test_nonsense_in_the_manifest_never_crashes(saved, field, value):
    manifest = json.loads(zipfile.ZipFile(saved).read("manifest.json"))
    manifest[field] = value
    load_session(rewrite(saved, {"manifest.json": json.dumps(manifest).encode()}))


def test_settings_from_json_is_always_complete():
    settings = settings_from_json(
        {"math": [{"expression": "CH1"}, 7], "references": [], "measurements": [3, {}]}
    )
    assert [m.expression for m in settings.math][:2] == ["CH1", "CH1 + CH2"]
    assert len(settings.math) == len(settings.references) == 4
    assert len(settings.measurements) == 1
    assert to_dict(settings_from_json("rubbish")) == to_dict(ScopeSettings())
    damaged = settings_from_json(
        json.loads('{"acquisition": {"segments": Infinity, "average_count": 1e999}}')
    )
    assert damaged.acquisition == ScopeSettings().acquisition


def test_json_ready():
    value = {1: np.float32(0.5), "a": float("inf"), "b": (np.int8(3), np.array([1.0, np.nan])), "c": {1}}
    assert json_ready(value) == {"1": 0.5, "a": None, "b": [3, [1.0, None]], "c": [1]}


@pytest.mark.parametrize(
    "data", [None, [], {}, {"t_start": "a", "t_stop": 1}, {"t_start": 10**400, "t_stop": 1}]
)
def test_bad_annotations_are_dropped(data):
    assert annotation_from_json(data) is None


def test_large_session_is_quick(tmp_path):
    codes = np.random.default_rng(0).integers(0, 256, 2_000_000)
    y = (codes * 0.04).astype(np.float32)
    frame = Frame(1, {"CH1": Trace("CH1", y, 1e-6)}, 1e6)
    path = save_session(tmp_path / "big", Session(frame=frame))
    assert path.stat().st_size < y.nbytes / 2
    np.testing.assert_array_equal(load_session(path).frame["CH1"].y, y)
