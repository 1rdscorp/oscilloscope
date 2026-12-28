# SPDX-License-Identifier: GPL-3.0-or-later
"""Export to and import from the formats of other programs."""

from __future__ import annotations

import configparser
import csv
import io
import json
import math
import struct
import time
import wave
import zipfile
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest

from scopestudio.core.types import Frame, ScopeSettings, SpectrumSettings, Trace, to_dict
from scopestudio.decoders.base import Annotation
from scopestudio.dsp.bode import BodePoint, BodeResult
from scopestudio.dsp.spectrum import compute_spectrum
from scopestudio.io import exporters, importers
from scopestudio.io.exporters import (
    EXPORTERS,
    ExportCancelled,
    MeasurementRow,
    clipboard_text,
    export,
    export_annotations,
    export_bode,
    export_measurements,
    export_spectrum,
    reduce_trace,
)
from scopestudio.io.importers import ImportOptions, MissingSampleRate, file_filters, import_file, load_any
from scopestudio.io.paths import FileError
from timing import budget

RATE = 1e6
N = 2000


def make_frame(n: int = N, rate: float = RATE, **kwargs) -> Frame:
    t = np.arange(n) / rate - 0.5e-3
    settings = ScopeSettings()
    settings.ch1.probe = 10.0
    settings.ch2.label = "clock"
    y1 = (2.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    y2 = np.where(np.arange(n) // 100 % 2 == 0, 0.0, 3.3).astype(np.float32)
    traces = {
        "CH1": Trace("CH1", y1, 1 / rate, float(t[0]), lsb=0.0404),
        "CH2": Trace("CH2", y2, 1 / rate, float(t[0]), label="clock"),
    }
    return Frame(3, traces, rate, True, 1_750_000_000.5, settings=settings, **kwargs)


def table(path: Path, delimiter: str = ",") -> tuple[list[str], list[str], np.ndarray]:
    """(comment lines, titles, numbers) read with the csv module; empty cells are nan."""
    text = path.read_bytes().decode("utf-8-sig")
    lines = text.split("\r\n")
    assert lines[-1] == ""
    comments = [line for line in lines if line.startswith("#")]
    rows = list(csv.reader(lines[len(comments) : -1], delimiter=delimiter))
    return comments, rows[0], np.array([[float(c or "nan") for c in row] for row in rows[1:]])


# --------------------------------------------------------------------------------------
# Selection and general behaviour
# --------------------------------------------------------------------------------------


def test_registry_is_consistent():
    for key, exporter in EXPORTERS.items():
        assert exporter.key == key
        assert exporter.suffix.startswith(".")
        assert exporter.suffix in exporter.file_filter
    assert len({e.suffix for e in EXPORTERS.values()}) == len(EXPORTERS)
    assert "*.csv" in file_filters()


def test_format_follows_the_suffix(tmp_path):
    assert export(tmp_path / "a.JSON", make_frame()).path.read_bytes().startswith(b"{")
    assert export(tmp_path / "b", make_frame(), "csv").path.name == "b.csv"
    assert b"\t" in export(tmp_path / "c.txt", make_frame()).path.read_bytes()
    with pytest.raises(FileError, match="unknown"):
        export(tmp_path / "a.docx", make_frame())
    with pytest.raises(FileError, match="Unknown export format"):
        export(tmp_path / "a", make_frame(), "docx")


@pytest.mark.parametrize("key", list(EXPORTERS))
def test_failures_leave_the_old_file(tmp_path, key):
    path = tmp_path / ("x" + EXPORTERS[key].suffix)
    path.write_text("precious")
    with pytest.raises(FileError, match="nothing to export"):
        export(path, make_frame(), traces=[])
    with pytest.raises(FileError, match="CH9"):
        export(path, make_frame(), traces=["CH9"])
    with pytest.raises(FileError, match="nothing to export"):
        export(path, make_frame(), t_start=5.0, t_stop=6.0)
    assert path.read_text() == "precious"
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


@pytest.mark.parametrize("key", ["csv", "tsv", "json", "wav", "sr", "xlsx"])
def test_cancel(tmp_path, key):
    path = tmp_path / "x"
    fractions = []

    def progress(fraction: float) -> bool:
        fractions.append(fraction)
        return len(fractions) < 2

    with pytest.raises(ExportCancelled):
        export(path, make_frame(600_000), key, progress=progress)
    assert list(tmp_path.iterdir()) == []
    assert 0 < fractions[0] < fractions[1] <= 1


@pytest.mark.parametrize(
    "options",
    [
        {"separator": ",", "decimal": ","},
        {"separator": "."},
        {"separator": "ab"},
        {"separator": "5"},
        {"decimal": "x"},
        {"digits": 30},
        {"wav_format": "mp3"},
        {"xlsx_overflow": "drop"},
    ],
)
def test_bad_options_are_refused(tmp_path, options):
    with pytest.raises(FileError):
        export(tmp_path / "x.csv", make_frame(), **options)


def test_missing_folder(tmp_path):
    with pytest.raises(FileError, match="does not exist"):
        export(tmp_path / "no" / "x.csv", make_frame())


# --------------------------------------------------------------------------------------
# CSV and TSV
# --------------------------------------------------------------------------------------


def test_csv_content(tmp_path):
    frame = make_frame()
    path = export(
        tmp_path / "x.csv",
        frame,
        device="Hantek 6022BE",
        notes="first\nsecond",
        measurements=[MeasurementRow("Peak-peak", "CH1", 5.0, "V")],
        annotations=[Annotation(0.0, 1e-3, "data", "0x41", row="data")],
    ).path
    comments, titles, data = table(path)
    assert titles == ["Time (s)", "CH1 (V)", "CH2 (V)"]
    assert data.shape == (N, 3)
    np.testing.assert_allclose(data[:, 0], np.arange(N) * 1e-6 - 0.5e-3, atol=1e-13)
    np.testing.assert_allclose(data[:, 1], frame["CH1"].y, rtol=1e-6, atol=1e-9)
    assert set(np.unique(data[:, 2])) == {0.0, 3.3}
    text = "\n".join(comments)
    for part in ("Hantek 6022BE", "Sample interval: 1e-06 s", "Peak-peak CH1 = 5 V", "0x41", "Notes: second",
                 "CH2 label: clock", "10 V/div, DC, probe ×10"):  # fmt: skip
        assert part in text
    settings = json.loads(next(c for c in comments if "Settings:" in c).partition("Settings: ")[2])
    assert settings == to_dict(frame.settings)


def test_csv_for_continental_europe(tmp_path):
    path = export(tmp_path / "x.csv", make_frame(), separator=";", decimal=",", header=False).path
    lines = path.read_text().splitlines()
    assert lines[0] == "Time (s);CH1 (V);CH2 (V)"
    time_text, _, level = lines[151].split(";")
    assert time_text == "-0,0003500000"
    assert level == "3,3"
    assert "." not in "".join(lines[1:])


def test_csv_time_range_and_traces(tmp_path):
    path = export(tmp_path / "x.csv", make_frame(), traces=["CH2"], t_start=0.0, t_stop=1e-5).path
    _, titles, data = table(path)
    assert titles == ["Time (s)", "CH2 (V)"]
    np.testing.assert_allclose(data[:, 0], np.arange(11) * 1e-6, atol=1e-13)
    # Swapped limits mean the same range; no time column if it is not wanted.
    path = export(
        tmp_path / "y.csv", make_frame(), traces=["CH2"], t_start=1e-5, t_stop=0.0, time_column=False
    ).path
    assert table(path)[2].shape == (11, 1)


def test_csv_envelope_and_different_axes(tmp_path):
    frame = make_frame()
    frame["CH1"].y_min, frame["CH1"].y_max = frame["CH1"].y - 1, frame["CH1"].y + 1
    frame.traces["REF1"] = Trace("REF1", np.array([1.0, np.nan, 3.0]), 0.25, 10.0, "A")
    _, titles, data = table(export(tmp_path / "x.csv", frame).path)
    assert titles == [
        "Time (s)",
        "CH1 (V)",
        "CH1 min (V)",
        "CH1 max (V)",
        "CH2 (V)",
        "Time 2 (s)",
        "REF1 (A)",
    ]
    np.testing.assert_allclose(data[:, 3] - data[:, 2], 2, atol=1e-5)
    np.testing.assert_array_equal(data[:3, 5], [10.0, 10.25, 10.5])
    np.testing.assert_array_equal(data[:3, 6], [1.0, np.nan, 3.0])
    assert np.isnan(data[3:, 5:]).all()
    assert "CH1 min" not in table(export(tmp_path / "y.csv", frame, envelope=False).path)[1][2]


@pytest.mark.parametrize("dt", [1 / 3e6, 1 / 24e6, 2e-8, 0.37, 1000.0])
def test_time_column_resolves_the_sample_interval(tmp_path, dt):
    t0 = -1234.5 * dt
    frame = Frame(0, {"CH1": Trace("CH1", np.zeros(5000, np.float32), dt, t0)}, 1 / dt)
    _, _, data = table(export(tmp_path / "x.csv", frame).path)
    assert np.abs(data[:, 0] - (t0 + np.arange(5000) * dt)).max() < 1e-3 * dt


def test_digits(tmp_path):
    y = np.random.default_rng(0).normal(size=1000).astype(np.float32)
    frame = Frame(0, {"CH1": Trace("CH1", y, 1.0)}, 1.0)
    _, _, data = table(export(tmp_path / "x.csv", frame, digits=9).path)
    np.testing.assert_array_equal(data[:, 1].astype(np.float32), y)
    _, _, data = table(export(tmp_path / "x.csv", frame, digits=3).path)
    assert np.abs(data[:, 1] / y - 1).max() <= 0.51e-2


def test_tsv_for_excel(tmp_path):
    frame = make_frame()
    frame["CH1"].unit = "µA"
    frame["CH1"].y[5] = np.nan
    path = export(tmp_path / "x.tsv", frame).path
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t"))
    start = rows.index(["Time (s)", "CH1 (µA)", "CH2 (V)"])
    assert ["Sample rate", "1 MS/s"] in rows[:start]
    assert rows[start + 6][1] == ""
    assert len(rows) - start - 1 == N


def test_clipboard():
    text = clipboard_text(make_frame(), t_start=0.0, t_stop=2e-6)
    rows = [line.split("\t") for line in text.splitlines()]
    assert rows[0] == ["Time (s)", "CH1 (V)", "CH2 (V)"]
    assert len(rows) == 4


def test_a_million_samples_in_three_seconds(tmp_path):
    frame = make_frame(1_000_000)
    started = time.perf_counter()
    path = export(tmp_path / "x.csv", frame).path
    assert time.perf_counter() - started < budget(3.0)
    with open(path, "rb") as stream:
        assert sum(1 for line in stream if not line.startswith(b"#")) == 1_000_001


# --------------------------------------------------------------------------------------
# JSON, NumPy, MATLAB
# --------------------------------------------------------------------------------------


def test_json(tmp_path):
    frame = make_frame()
    frame["CH1"].y[3], frame["CH1"].y[4], frame["CH1"].y[1999] = np.nan, np.inf, -np.inf
    path = export(tmp_path / "x.json", frame).path
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=pytest.fail)
    trace = data["traces"]["CH1"]
    assert (trace["dt"], trace["t0"], trace["unit"], len(trace["y"])) == (1e-6, -0.5e-3, "V", N)
    assert trace["y"][3] is trace["y"][4] is trace["y"][1999] is None
    np.testing.assert_allclose(trace["y"][5:1999], frame["CH1"].y[5:1999], rtol=1e-6)
    assert data["settings"]["ch1"]["probe"] == 10.0


def test_json_across_blocks(tmp_path):
    y = np.arange(3 * exporters.BLOCK + 5, dtype=np.float64)
    path = export(tmp_path / "x.json", Frame(0, {"CH1": Trace("CH1", y, 1.0)}, 1.0)).path
    np.testing.assert_array_equal(json.loads(path.read_text())["traces"]["CH1"]["y"], y)


def test_npz_and_mat(tmp_path):
    from scipy.io import loadmat

    frame = make_frame()
    frame.traces["REF1"] = Trace("REF1", np.arange(5.0), 0.1, 1.0, "A")
    with np.load(export(tmp_path / "x.npz", frame).path, allow_pickle=False) as archive:
        content = dict(archive)
    matlab = loadmat(export(tmp_path / "x.mat", frame).path)
    for data in (content, {k: np.squeeze(v) for k, v in matlab.items() if not k.startswith("__")}):
        np.testing.assert_array_equal(data["CH1"], frame["CH1"].y)
        np.testing.assert_allclose(data["time"], frame["CH1"].t)
        np.testing.assert_allclose(data["REF1_time"], 1 + 0.1 * np.arange(5))
        assert float(data["CH2_dt"]) == 1e-6
    assert float(matlab["fs"][0, 0]) == pytest.approx(1e6)


# --------------------------------------------------------------------------------------
# WAV
# --------------------------------------------------------------------------------------


def test_wav_pcm_is_read_by_the_standard_library(tmp_path):
    result = export(tmp_path / "x.wav", make_frame(), wav_rate=48000)
    with wave.open(str(result.path)) as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (2, 2, 48000)
        data = np.frombuffer(audio.readframes(audio.getnframes()), "<i2").reshape(-1, 2)
    assert len(data) == N
    # Both channels are in volts and share the scale: 3.3 V is full scale.
    assert data[:, 1].max() == 32767
    np.testing.assert_allclose(data[:, 0], make_frame()["CH1"].y * 32767 / 3.3, atol=0.51)
    assert any("20.83 times slower" in n for n in result.notices)
    assert any("3.3" in n for n in result.notices)


def test_wav_float_without_normalisation(tmp_path):
    result = export(tmp_path / "x.wav", make_frame(), wav_format="float32", wav_normalize=False)
    raw = result.path.read_bytes()
    assert raw[:4] == b"RIFF"
    assert struct.unpack("<I", raw[4:8])[0] == len(raw) - 8
    code, channels, rate, byte_rate, align, bits = struct.unpack("<HHIIHH", raw[20:36])
    assert (code, channels, rate, byte_rate, align, bits) == (3, 2, 1_000_000, 8_000_000, 8, 32)
    data = np.frombuffer(raw[-N * 8 :], "<f4").reshape(-1, 2)
    np.testing.assert_array_equal(data[:, 0], make_frame()["CH1"].y)
    assert any("384 kHz" in n for n in result.notices)


def test_wav_clipping_and_silence(tmp_path):
    result = export(tmp_path / "x.wav", make_frame(), wav_normalize=False, traces=["CH2"])
    assert any(n.startswith("1000 samples") for n in result.notices)
    silence = Frame(0, {"CH1": Trace("CH1", np.array([0.0, np.nan, 0.0]), 1e-3)}, 1e3)
    with wave.open(str(export(tmp_path / "y.wav", silence).path)) as audio:
        assert audio.readframes(3) == bytes(6)


def test_wav_rate_limits(tmp_path):
    slow = Frame(0, {"CH1": Trace("CH1", np.ones(10), 10.0)}, 0.1)
    with pytest.raises(FileError, match="sample rate"):
        export(tmp_path / "x.wav", slow)
    assert export(tmp_path / "x.wav", slow, wav_rate=8000).path.exists()


def test_common_axis_resamples_and_crops(tmp_path):
    frame = make_frame()
    # A deskewed channel, and a reference with another rate that starts later.
    frame["CH2"].t0 += 0.25e-6
    t = np.arange(300) * 5e-6
    frame.traces["REF1"] = Trace("REF1", 1000 * t, 5e-6, 0.0)
    result = export(tmp_path / "x.wav", frame, wav_format="float32", wav_normalize=False)
    assert any("CH2, REF1: resampled" in n for n in result.notices)
    data = np.frombuffer(result.path.read_bytes()[-12 * 1495 :], "<f4").reshape(-1, 3)
    # Overlap: from 0 to the end of REF1 at 1.495 ms, on the axis of CH1.
    np.testing.assert_allclose(data[:, 2], np.arange(1495) * 1e-6 * 1000 + data[0, 2], atol=1e-6)
    np.testing.assert_allclose(data[:, 0], frame["CH1"].y[500 + round(data[0, 2] * 1000) :][:1495], atol=1e-6)
    apart = Frame(
        0, {"CH1": Trace("CH1", np.ones(10), 1.0), "CH2": Trace("CH2", np.ones(10), 1.0, 50.0)}, 1.0
    )
    with pytest.raises(FileError, match="overlap"):
        export(tmp_path / "x.wav", apart, wav_rate=8000)


# --------------------------------------------------------------------------------------
# VCD
# --------------------------------------------------------------------------------------


def parse_vcd(text: str) -> tuple[float, dict[str, list[tuple[int, str]]], list[int]]:
    """Minimal reader after IEEE 1364: timescale in s, changes per signal, all time stamps."""
    header, _, body = text.partition("$enddefinitions $end\n")
    number, unit = header.split("$timescale ")[1].split(" $end")[0].split()
    scale = int(number) * {"s": 1, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "ps": 1e-12, "fs": 1e-15}[unit]
    names = {}
    for line in header.splitlines():
        if line.startswith("$var "):
            kind, width, mark, name, end = line.split()[1:]
            assert (kind, width, end) == ("wire", "1", "$end")
            names[mark] = name
    changes: dict[str, list[tuple[int, str]]] = {name: [] for name in names.values()}
    now, stamps = 0, []
    for line in body.splitlines():
        if line.startswith("#"):
            now = int(line[1:])
            stamps.append(now)
        elif not line.startswith("$"):
            changes[names[line[1:]]].append((now, line[0]))
    return scale, changes, stamps


def test_vcd(tmp_path):
    result = export(tmp_path / "x.vcd", make_frame())
    scale, changes, stamps = parse_vcd(result.path.read_text())
    assert set(changes) == {"CH1", "CH2_clock"}
    assert stamps == sorted(set(stamps))
    assert stamps[-1] * scale == pytest.approx((N - 1) * 1e-6)
    clock = changes["CH2_clock"]
    assert clock[0] == (0, "0")
    # The level changes between samples 99 and 100, 199 and 200 ...
    assert len(clock) == N // 100
    for index, (tick, level) in enumerate(clock[1:], 1):
        assert index * 100 - 1 <= tick * scale / 1e-6 <= index * 100
        assert level == str(index % 2)
    assert result.notices == ()


def test_vcd_thresholds_and_constant_signals(tmp_path):
    frame = make_frame()
    result = export(tmp_path / "x.vcd", frame, logic_thresholds={"CH2": 5.0, "CH1": 2.0})
    _, changes, _ = parse_vcd(result.path.read_text())
    assert changes["CH2_clock"] == [(0, "0")]
    assert "CH2" in result.notices[0]
    # Sine of 2.5 V: above 2.0 V for acos(0.8)/pi of the time.
    scale, _, _ = parse_vcd(result.path.read_text())
    ups = [t for t, level in changes["CH1"][1:] if level == "1"]
    downs = [t for t, level in changes["CH1"][1:] if level == "0"]
    width = (downs[1] - ups[1]) * scale
    assert width == pytest.approx(math.acos(0.8) / math.pi * 1e-3, rel=0.03)


# --------------------------------------------------------------------------------------
# sigrok
# --------------------------------------------------------------------------------------


def read_sigrok(path: Path) -> dict:
    """Independent reader that follows session_file.c and session_driver.c of libsigrok."""
    with zipfile.ZipFile(path) as archive:
        assert int(archive.read("version")) == 2
        meta = configparser.ConfigParser(interpolation=None)
        meta.optionxform = str
        meta.read_string(archive.read("metadata").decode())
        device = meta["device 1"]
        keys = list(device)
        # Channel numbers are only valid if the counts were read before.
        if "total probes" in keys:
            assert keys.index("total probes") < keys.index("total analog") < keys.index("probe1")
        logic_count, analog_count = int(device.get("total probes", 0)), int(device["total analog"])

        def chunks(base: str) -> bytes:
            assert base not in archive.namelist()
            number, data = 1, b""
            while f"{base}-{number}" in archive.namelist():
                data += archive.read(f"{base}-{number}")
                number += 1
            assert number > 1
            return data

        out = {"rate": device["samplerate"], "analog": {}, "logic": {}}
        if logic_count:
            assert device["unitsize"] == "1"
            packed = np.frombuffer(chunks(device["capturefile"]), np.uint8)
            for i in range(logic_count):
                out["logic"][device[f"probe{i + 1}"]] = packed >> i & 1
        for i in range(analog_count):
            number = logic_count + i + 1
            out["analog"][device[f"analog{number}"]] = np.frombuffer(chunks(f"analog-1-{number}"), "<f4")
        return out


def test_sigrok_session(tmp_path):
    frame = make_frame()
    data = read_sigrok(export(tmp_path / "x.sr", frame).path)
    assert data["rate"] == "1 MHz"
    np.testing.assert_array_equal(data["analog"]["CH1"], frame["CH1"].y)
    np.testing.assert_array_equal(data["analog"]["CH2 clock"], frame["CH2"].y)
    np.testing.assert_array_equal(data["logic"]["D CH2 clock"], frame["CH2"].y > 1.65)
    analog = read_sigrok(export(tmp_path / "y.sr", frame, sigrok_logic=False).path)
    assert analog["logic"] == {}
    np.testing.assert_array_equal(analog["analog"]["CH1"], frame["CH1"].y)


@pytest.mark.parametrize(
    ("rate", "text"),
    [(1, "1 Hz"), (999, "999 Hz"), (31500, "31.5 kHz"), (1_000_000, "1 MHz"), (12_500_000, "12.5 MHz"),
     (1_000_001, "1.000001 MHz"), (48_000_000, "48 MHz"), (3_000_000_000, "3 GHz")],
)  # fmt: skip
def test_sigrok_rate_text(rate, text):
    assert exporters._sigrok_rate(rate) == text


def test_sigrok_splits_long_data(tmp_path, monkeypatch):
    monkeypatch.setattr(exporters, "SIGROK_CHUNK", 1000)
    frame = make_frame()
    path = export(tmp_path / "x.sr", frame).path
    names = zipfile.ZipFile(path).namelist()
    assert "logic-1-2" in names
    assert "analog-1-3-8" in names
    np.testing.assert_array_equal(read_sigrok(path)["analog"]["CH1"], frame["CH1"].y)


# --------------------------------------------------------------------------------------
# Excel
# --------------------------------------------------------------------------------------

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_xlsx(path: Path) -> dict[str, list[list]]:
    relation = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    with zipfile.ZipFile(path) as archive:
        types = ElementTree.fromstring(archive.read("[Content_Types].xml"))
        parts = {e.get("PartName") for e in types if e.get("PartName")}
        assert parts <= {"/" + n for n in archive.namelist()}
        targets = {
            e.get("Id"): e.get("Target")
            for e in ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        }
        ElementTree.fromstring(archive.read("xl/styles.xml"))
        ElementTree.fromstring(archive.read("_rels/.rels"))
        book = {}
        for sheet in ElementTree.fromstring(archive.read("xl/workbook.xml")).iterfind(".//m:sheet", _NS):
            root = ElementTree.fromstring(archive.read("xl/" + targets[sheet.get(relation)]))
            rows = []
            for row in root.iterfind(".//m:row", _NS):
                cells = []
                for cell in row.iterfind("m:c", _NS):
                    if cell.get("t") == "inlineStr":
                        cells.append(cell.find("m:is/m:t", _NS).text)
                    else:
                        value = cell.find("m:v", _NS)
                        cells.append(None if value is None else float(value.text))
                rows.append(cells)
            book[sheet.get("name")] = rows
        return book


def test_xlsx(tmp_path):
    frame = make_frame()
    frame["CH1"].y[7] = np.nan
    rows = [MeasurementRow("Peak-peak", "CH1", 5.0, "V", 4.9, 4.8, 5.1, 0.1, 12)]
    items = [Annotation(0.0, 1e-3, "data", "<&\x00=1+1", value=65), Annotation(0.0, 1.0, "x", "y")]
    path = export(tmp_path / "x.xlsx", frame, measurements=rows, annotations=items, notes="µ & <b>").path
    book = read_xlsx(path)
    assert list(book) == ["Waveform", "Measurements", "Decoded", "Information"]
    assert book["Waveform"][0] == ["Time (s)", "CH1 (V)", "CH2 (V)"]
    assert len(book["Waveform"]) == N + 1
    assert book["Waveform"][8][1] is None
    assert book["Waveform"][101][2] == 3.3
    assert book["Measurements"][1] == ["Peak-peak", "CH1", 5.0, "V", 4.9, 4.8, 5.1, 0.1, 12.0]
    assert book["Decoded"][1][6] == "<&\ufffd=1+1"
    assert book["Decoded"][1][7:9] == [65.0, "0x41"]
    assert ["Notes", "µ & <b>"] in book["Information"]


def test_xlsx_row_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(exporters, "XLSX_ROWS", 800)
    frame = make_frame()
    result = export(tmp_path / "x.xlsx", frame)
    book = read_xlsx(result.path)
    assert [len(book[n]) for n in ("Waveform", "Waveform 2", "Waveform 3")] == [800, 800, 403]
    joined = [row for name in ("Waveform", "Waveform 2", "Waveform 3") for row in book[name][1:]]
    np.testing.assert_allclose([row[1] for row in joined], frame["CH1"].y, rtol=1e-6)
    assert "3 sheets" in result.notices[0]

    result = export(tmp_path / "y.xlsx", frame, xlsx_overflow="reduce")
    book = read_xlsx(result.path)
    assert "3 samples" in result.notices[0]
    assert book["Waveform"][0][1:4] == ["CH1 (V)", "CH1 min (V)", "CH1 max (V)"]
    assert len(book["Waveform"]) == 1 + math.ceil(N / 3)
    row = book["Waveform"][34]  # samples 99, 100 and 101 of the clock: 0, 3.3, 3.3
    assert row[4:] == [pytest.approx(2.2), 0.0, pytest.approx(3.3)]


def test_reduce_trace_keeps_extremes():
    y = np.zeros(1003, np.float32)
    y[500] = 7
    trace = reduce_trace(Trace("CH1", y, 1.0), 10)
    assert len(trace.y) == 101
    assert trace.y_max[50] == 7
    assert trace.y[50] == pytest.approx(0.7)
    assert (trace.dt, trace.t0) == (10.0, 4.5)


# --------------------------------------------------------------------------------------
# Decoded data, spectra, Bode, measurements
# --------------------------------------------------------------------------------------


def test_annotation_table(tmp_path):
    items = [
        Annotation(1e-6, 3e-6, "data", 'say "hi", ok', value=255),
        Annotation(2e-3, 3e-3, "error", "=cmd|' /C calc'!A0", error=True, value=-1),
        Annotation(3e-3, 4e-3, "data", "-12.5 V"),
        Annotation(3e-3, 4e-3, "data", "=", value=2**70),
    ]
    path = export_annotations(tmp_path / "x.csv", {"UART": items[:3], "SPI": items[3:]})
    rows = list(csv.DictReader(io.StringIO(path.read_bytes().decode("utf-8-sig"))))
    assert [r["Decoder"] for r in rows] == ["UART"] * 3 + ["SPI"]
    assert float(rows[0]["Start (s)"]) == 1e-6
    assert float(rows[0]["Duration (s)"]) == pytest.approx(2e-6)
    assert (rows[0]["Text"], rows[0]["Value"], rows[0]["Value (hex)"]) == ('say "hi", ok', "255", "0xff")
    assert rows[1]["Text"].startswith("'=cmd")  # must not run as a formula
    assert (rows[1]["Error"], rows[1]["Value (hex)"]) == ("error", "-0x1")
    assert rows[2]["Text"] == "-12.5 V"
    assert (rows[3]["Text"], rows[3]["Value"]) == ("=", str(2**70))
    german = export_annotations(tmp_path / "y.csv", items, separator=";", decimal=",").read_text("utf-8-sig")
    assert ";1e-06;3e-06;2e-06;data;" in german
    assert ";0,002;0,003;0,001;" in german


def test_measurement_table(tmp_path):
    rows = [
        MeasurementRow("Frequency", "CH1", 1000.5, "Hz"),
        MeasurementRow("RMS", "CH2", math.nan, "V", count=3),
    ]
    text = export_measurements(tmp_path / "x.csv", rows).read_text("utf-8-sig").splitlines()
    assert text[1] == "Frequency,CH1,1000.5,Hz,,,,,0"
    assert text[2] == "RMS,CH2,,V,,,,,3"


def test_spectrum(tmp_path):
    t = np.arange(4096) / 4096
    tone = Trace("CH1", np.sqrt(2) * np.sin(2 * np.pi * 512 * t), 1 / 4096)
    short = Trace("CH2", tone.y[:1024], 1 / 4096)
    settings = SpectrumSettings(window="hann", units="dBV")
    spectra = {"CH2": compute_spectrum(short, settings), "CH1": compute_spectrum(tone, settings)}
    path = export_spectrum(tmp_path / "x.csv", spectra)
    comments, titles, data = table(path)
    assert titles == ["Frequency (Hz)", "CH1 (dBV)", "Frequency 2 (Hz)", "CH2 (dBV)"]
    assert len(data) == 2049
    peak = int(np.argmax(data[:, 1]))
    assert data[peak, 0] == pytest.approx(512)
    assert data[peak, 1] == pytest.approx(0.0, abs=1e-6)  # 1 V rms
    assert np.isfinite(data[:513, 2:]).all()
    assert np.isnan(data[513:, 2:]).all()
    assert any("window hann" in c for c in comments)
    with pytest.raises(FileError):
        export_spectrum(tmp_path / "y.csv", {})


def test_bode(tmp_path):
    points = [BodePoint(f, 1 / (1 + 1j * f / 1000), 1.0, 0.5) for f in (100.0, 1000.0, 10000.0)]
    points.append(BodePoint(1e5, complex(math.nan, math.nan), message="no signal"))
    path = export_bode(tmp_path / "x.csv", BodeResult(points), note="RC low pass")
    text = path.read_text("utf-8-sig")
    assert "RC low pass" in text
    rows = list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))
    assert float(rows[1]["Gain (dB)"]) == pytest.approx(-3.0103, abs=1e-4)
    assert float(rows[1]["Phase (deg)"]) == pytest.approx(-45)
    assert float(rows[1]["Real"]) == pytest.approx(0.5)
    assert float(rows[1]["Imaginary"]) == pytest.approx(-0.5)
    assert (rows[3]["Gain (dB)"], rows[3]["Remark"]) == ("", "no signal")


def test_measurement_rows_use_the_unit_of_the_trace():
    from scopestudio.core.types import MeasurementRequest
    from scopestudio.dsp.statistics import RunningStats

    stats = RunningStats()
    stats.add_many(np.array([1.0, 3.0]))
    frame = make_frame()
    frame["CH1"].unit = "A"
    values = [
        SimpleNamespace(request=MeasurementRequest("slew_rise", "CH1"), value=3.0, stats=stats),
        SimpleNamespace(
            request=MeasurementRequest("delay_rr", "CH1", "CH2"), value=1e-6, stats=RunningStats()
        ),
    ]
    rows = exporters.measurement_rows(values, frame)
    assert (rows[0].unit, rows[0].mean, rows[0].minimum, rows[0].maximum, rows[0].count) == (
        "A/s",
        2.0,
        1.0,
        3.0,
        2,
    )
    assert (rows[1].unit, rows[1].source) == ("s", "CH1 to CH2")


# --------------------------------------------------------------------------------------
# Round trips through the importer
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["csv", "tsv", "json", "npz", "mat", "wav", "sr", "s6022"])
def test_round_trip(tmp_path, key):
    frame = make_frame()
    options = {"wav_format": "float32"} if key == "wav" else {}
    path = export(tmp_path / ("x" + EXPORTERS[key].suffix), frame, **options).path
    # The name must not matter.
    renamed = path.rename(tmp_path / "waveform.dat")
    result = import_file(renamed)
    loaded = result.frame
    assert list(loaded.traces) == ["CH1", "CH2"]
    for name in ("CH1", "CH2"):
        a, b = frame[name], loaded[name]
        assert len(a.y) == len(b.y)
        assert b.dt == pytest.approx(a.dt, rel=1e-9)
        assert b.t0 == pytest.approx(a.t0, abs=1e-3 * a.dt)
        assert b.unit == "V"
        np.testing.assert_allclose(b.y, a.y, atol=2e-6)
    if key != "sr":  # sigrok has no place for them
        assert loaded["CH2"].label == "clock"
        assert loaded.wall_time == pytest.approx(frame.wall_time, abs=1e-3)
    if key not in ("sr", "wav"):
        assert to_dict(result.settings) == to_dict(frame.settings)
        assert loaded.triggered is True


@pytest.mark.parametrize("key", ["csv", "json", "npz", "mat", "s6022"])
def test_round_trip_of_the_envelope(tmp_path, key):
    frame = make_frame()
    frame["CH1"].y_min, frame["CH1"].y_max = frame["CH1"].y - 1, frame["CH1"].y + 1
    loaded = load_any(export(tmp_path / ("x" + EXPORTERS[key].suffix), frame).path)
    assert list(loaded.traces) == ["CH1", "CH2"]
    np.testing.assert_allclose(loaded["CH1"].y_max, frame["CH1"].y_max, atol=2e-6)
    np.testing.assert_allclose(loaded["CH1"].y_min, frame["CH1"].y_min, atol=2e-6)
    assert loaded["CH2"].y_min is None


def test_round_trip_with_decimal_comma_and_two_axes(tmp_path):
    frame = make_frame()
    frame.traces["REF1"] = Trace("REF1", np.array([1.0, 2.0, 4.0], np.float32), 0.25, 10.0, "A")
    for options in (
        {"separator": ";", "decimal": ","},
        {"separator": "\t", "decimal": ","},
        {"separator": "|"},
    ):
        loaded = load_any(export(tmp_path / "x.csv", frame, **options).path)
        assert list(loaded.traces) == ["CH1", "CH2", "REF1"]
        np.testing.assert_allclose(loaded["CH1"].y, frame["CH1"].y, atol=2e-6)
        np.testing.assert_array_equal(loaded["REF1"].y, [1.0, 2.0, 4.0])
        assert (loaded["REF1"].dt, loaded["REF1"].t0, loaded["REF1"].unit) == (0.25, 10.0, "A")


def test_wav_pcm_restores_volts(tmp_path):
    frame = make_frame()
    loaded = load_any(export(tmp_path / "x.wav", frame, wav_rate=48000).path)
    np.testing.assert_allclose(loaded["CH1"].y, frame["CH1"].y, atol=3.3 / 32767)
    assert loaded["CH1"].dt == 1e-6  # the playback rate does not change the time axis


def test_edited_wav_does_not_use_the_stale_description(tmp_path):
    raw = export(tmp_path / "x.wav", make_frame(), wav_rate=48000).path.read_bytes()
    edited = bytearray(raw)
    edited[24:28] = struct.pack("<I", 44100)  # resampled by an audio editor that kept the comment
    (tmp_path / "y.wav").write_bytes(edited)
    frame = load_any(tmp_path / "y.wav")
    assert frame["CH1"].dt == 1 / 44100
    assert frame["CH1"].label == "Left"


# --------------------------------------------------------------------------------------
# Text files of other programs
# --------------------------------------------------------------------------------------


def write(tmp_path: Path, text: str, encoding: str = "utf-8") -> Path:
    path = tmp_path / "file.txt"
    path.write_bytes(text.encode(encoding))
    return path


@pytest.mark.parametrize("separator", [",", ";", "\t", "|", " ", "   "])
@pytest.mark.parametrize("header", ["", "t{0}CH1{0}CH2\n"])
def test_plain_tables(tmp_path, separator, header):
    rows = "".join(separator.join((f"{i * 0.5:.2f}", f"{i * i:.1f}", f"{-i}")) + "\n" for i in range(50))
    frame = load_any(write(tmp_path, header.format(separator) + rows))
    assert list(frame.traces) == ["CH1", "CH2"]
    assert (frame["CH1"].dt, frame["CH1"].t0) == (0.5, 0.0)
    np.testing.assert_allclose(frame["CH1"].y, np.arange(50.0) ** 2)
    np.testing.assert_allclose(frame["CH2"].y, -np.arange(50.0))


@pytest.mark.parametrize("separator", [";", "\t", " "])
def test_decimal_comma(tmp_path, separator):
    rows = "\r\n".join(f"{i * 0.5:.2f}{separator}{i * 0.25:.3f}".replace(".", ",") for i in range(50))
    frame = load_any(write(tmp_path, rows))
    assert frame["CH1"].dt == 0.5
    np.testing.assert_allclose(frame["CH1"].y, np.arange(50) * 0.25)


@pytest.mark.parametrize(
    ("titles", "time_factor", "value_factor", "unit"),
    [
        ("Time (ms),Voltage (mV)", 1e-3, 1e-3, "V"),
        ("t [us],I [A]", 1e-6, 1.0, "A"),
        ("t / ns,P / W", 1e-9, 1.0, "W"),
        ("time in ms,x in kV", 1e-3, 1e3, "V"),
        ("Zeit (s),Temperatur (°C)", 1.0, 1.0, "°C"),
        ('"Time (µs)","CH2 (V)"', 1e-6, 1.0, "V"),
    ],
)
def test_units_in_titles(tmp_path, titles, time_factor, value_factor, unit):
    rows = "".join(f"{i * 0.2:.3f},{i * 0.1:.3f}\n" for i in range(100))
    frame = load_any(write(tmp_path, titles + "\n" + rows))
    trace = next(iter(frame.traces.values()))
    assert trace.dt == pytest.approx(0.2 * time_factor)
    assert trace.unit == unit
    np.testing.assert_allclose(trace.y, np.arange(100) * 0.1 * value_factor, rtol=1e-5)


def test_units_in_their_own_row(tmp_path):
    rows = "".join(f"{i * 1e-6:.7f},{i % 7}\n" for i in range(100))
    frame = load_any(write(tmp_path, "Time,Probe\nms,mV\n" + rows))
    trace = frame["CH1"]
    assert trace.label == "Probe"
    assert trace.dt == pytest.approx(1e-9)
    assert trace.y.max() == pytest.approx(6e-3)


@pytest.mark.parametrize("count", [1, 2, 3, 11])
def test_fewer_samples_than_header_lines(tmp_path, count):
    frame = make_frame()
    path = export(tmp_path / "x.csv", frame, t_start=0.0, t_stop=(count - 1) * 1e-6).path
    loaded = load_any(path)
    np.testing.assert_allclose(loaded["CH1"].y, frame["CH1"].y[500 : 500 + count], atol=2e-6)
    assert loaded["CH2"].dt == pytest.approx(1e-6)


def test_x_is_only_a_time_if_it_increases(tmp_path):
    rows = "".join(f"{math.cos(i / 5):.4f},{math.sin(i / 5):.4f}\n" for i in range(50))
    frame = load_any(write(tmp_path, "x,y\n" + rows), ImportOptions(sample_rate=10.0))
    assert [t.label for t in frame.traces.values()] == ["x", "y"]


def test_missing_time_stamps(tmp_path):
    lines = [f"{i * 0.1:.1f},{i}" for i in range(50)]
    lines[7] = ",7"
    trace = load_any(write(tmp_path, "Time (min),A\n" + "\n".join(lines)))["CH1"]
    assert trace.dt == pytest.approx(6.0)
    np.testing.assert_array_equal(trace.y, np.arange(50))


def test_table_without_time(tmp_path):
    path = write(tmp_path, "".join(f"{math.sin(i):.5f}\n" for i in range(100)))
    with pytest.raises(MissingSampleRate, match="how fast"):
        load_any(path)
    frame = load_any(path, ImportOptions(sample_rate=2e6))
    assert frame["CH1"].dt == 0.5e-6
    np.testing.assert_allclose(frame["CH1"].y, np.sin(np.arange(100)), atol=1e-5)


@pytest.mark.parametrize(
    "line",
    ["Sample Rate: 2 MSa/s", "sampling frequency = 2000000", "Sample Interval,5.0E-07", "dt=0.5us", "# fs = 2e6",
     "Sampling Interval (s): 5e-7", "Horizontal Interval;0.5 us"],
)  # fmt: skip
def test_time_from_the_header(tmp_path, line):
    path = write(tmp_path, "Some instrument\n" + line + "\n" + "".join(f"{i % 9}.25\n" for i in range(100)))
    assert load_any(path)["CH1"].dt == pytest.approx(0.5e-6)


def test_irregular_cells(tmp_path):
    lines = ["Time (s),A (V),B (V)"] + [f"{i * 0.1:.1f},{i},{i * 2}" for i in range(100)]
    lines[11] = "1.0,,20"  # missing value
    lines[21] = "remark in the middle"
    lines[100] = "9.9,99"  # cut off
    result = import_file(write(tmp_path, "\n".join(lines)))
    y = result.frame["CH1"].y
    assert np.isnan(y[10])
    assert y[9] == 9
    assert "1 lines" in result.notices[0]


def test_ltspice_with_variable_steps(tmp_path):
    rng = np.random.default_rng(1)
    t = np.concatenate(([0.0], np.cumsum(rng.uniform(1e-7, 3e-6, 3000))))
    lines = ["time\tV(out)\tI(R1)"]
    lines += [f"{x:.15e}\t{np.sin(2e3 * x):.6e}\t{x:.6e}" for x in t]
    result = import_file(write(tmp_path, "\n".join(lines)))
    a, b = result.frame["CH1"], result.frame["CH2"]
    assert (a.label, a.unit, b.label, b.unit) == ("V(out)", "V", "I(R1)", "A")
    assert a.dt < 1e-6
    np.testing.assert_allclose(a.y, np.sin(2e3 * a.t), atol=2e-5)
    np.testing.assert_allclose(b.y, b.t, atol=1e-8)
    assert "evenly" in result.notices[0]


def test_ltspice_steps(tmp_path):
    text = "time\tV(a)\n"
    for run in range(2):
        text += f"Step Information: R={run + 1}K  (Run: {run + 1}/2)\n"
        text += "".join(f"{i * 1e-3:.6e}\t{run + 5}.0\n" for i in range(20))
    result = import_file(write(tmp_path, text))
    np.testing.assert_array_equal(result.frame["CH1"].y, np.full(20, 5.0))
    assert "first of 2" in result.notices[0]
    with pytest.raises(FileError, match="frequency response"):
        load_any(write(tmp_path, "Freq.\tV(out)\n1.0e0\t(1.0e0dB,2.0e0°)\n"))


def test_rigol(tmp_path):
    rows = "".join(f"{i},{i * 0.01:.4e},{-i * 0.01:.4e},,\n" for i in range(200))
    text = "X,CH1,CH2,Start,Increment,\nSequence,Volt,Volt,-6.000000E-04,1.000000E-06\n" + rows
    frame = load_any(write(tmp_path, text))
    assert list(frame.traces) == ["CH1", "CH2"]
    assert (frame["CH1"].dt, frame["CH1"].t0) == (1e-6, -6e-4)
    np.testing.assert_allclose(frame["CH2"].y, -np.arange(200) * 0.01, atol=1e-6)


def test_rigol_new(tmp_path):
    rows = "".join(f"{i * 0.01:.4e},{-i * 0.01:.4e},,\n" for i in range(200))
    frame = load_any(write(tmp_path, "CH1V,CH2V,t0 =-5.000000e-03, tInc = 2.000000e-09,\n" + rows))
    assert (frame["CH1"].dt, frame["CH1"].t0, frame["CH1"].unit) == (2e-9, -5e-3, "V")
    assert len(frame["CH2"].y) == 200


def test_siglent(tmp_path):
    header = (
        "Record Length,Analog:200\nSample Interval,Analog:2.0E-09\nVertical Units,CH1:V,CH2:A\n"
        "Vertical Scale,CH1:1.00,CH2:0.50\nHorizontal Units,s\nModel Number,SDS1104X-E\n"
        "Source,CH1,CH2\nSecond,Volt,Ampere\n"
    )
    rows = "".join(f"{i * 2e-9 - 1e-7:.12f},{i * 0.01:.5f},{i * 0.02:.5f}\n" for i in range(200))
    frame = load_any(write(tmp_path, header + rows))
    assert (frame["CH1"].dt, frame["CH1"].unit, frame["CH2"].unit) == (pytest.approx(2e-9), "V", "A")
    assert frame["CH1"].t0 == pytest.approx(-1e-7)
    assert frame["CH2"].y[-1] == pytest.approx(3.98)


def test_tektronix(tmp_path):
    side = ["Record Length,2.5e+03,Points", "Sample Interval,4.0e-06,s", "Trigger Point,1.25e+03,Samples"]
    lines = [f"{side[i] if i < 3 else ',,'},{i * 4e-6 - 1e-3:.6f},{i * 0.02:.5f}," for i in range(250)]
    frame = load_any(write(tmp_path, "\n".join(lines)))
    assert len(frame["CH1"].y) == 250
    assert frame["CH1"].dt == pytest.approx(4e-6)
    assert frame["CH1"].y[1] == pytest.approx(0.02)


def test_openhantek(tmp_path):
    text = '"t / s","CH1 / V","CH2 / V","f / Hz","CH1 / dB"\n'
    text += "".join(
        f"{i * 1e-7:.10f},{i * 0.1:.10f},{i * 0.2:.10f}"
        + (f",{i * 50:.10f},{-60:.10f}" if i < 100 else ",,")
        + "\n"
        for i in range(200)
    )
    frame = load_any(write(tmp_path, text))
    assert list(frame.traces) == ["CH1", "CH2"]
    assert frame["CH1"].dt == pytest.approx(1e-7)
    assert frame["CH2"].y[199] == pytest.approx(39.8)


def test_hantek_single_channel(tmp_path):
    head = "#CHANNEL:CH1\n#CLOCK=0.000001000\n#SIZE=4000\n#PROBE=1\n#VOLTDIV=1.0000\n#UNITS:V\n\n"
    values = np.round(np.sin(np.arange(4000) / 50), 4)
    result = import_file(write(tmp_path, head + "".join(f"{v:.4f}\n" for v in values)))
    assert list(result.frame.traces) == ["CH1"]
    assert result.frame["CH1"].dt == 1e-6
    np.testing.assert_allclose(result.frame["CH1"].y, values, atol=1e-6)
    assert "experimental" in result.notices[0]


def test_hantek_variants(tmp_path):
    head = "#CLOCK=2.5us\r\n#VDIV=0.5\r\n#UNITS:mV\r\nCH1\tCH2\r\n"
    rows = "".join(f"{i}.5\t{-i}.0\r\n" for i in range(100))
    frame = load_any(write(tmp_path, head + rows))
    assert list(frame.traces) == ["CH1", "CH2"]
    assert frame["CH1"].dt == pytest.approx(2.5e-6)
    assert frame["CH1"].y[10] == pytest.approx(10.5e-3)
    blocks = "".join(
        f"#CHANNEL:{ch}\n#CLOCK=0.001\n#VOLTDIV=1\n" + f"{level}.2500\n" * 50
        for ch, level in (("CH1", 1), ("CH2", 2))
    )
    frame = load_any(write(tmp_path, blocks))
    assert [float(t.y.mean()) for t in frame.traces.values()] == [1.25, 2.25]
    codes = import_file(write(tmp_path, "#CLOCK=0.001\n" + "128\n130\n" * 50))
    assert any("converter codes" in n for n in codes.notices)
    with pytest.raises(MissingSampleRate):
        load_any(write(tmp_path, "#CHANNEL:CH1\n" + "1.0\n" * 50))


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "cp1252"])
def test_encodings(tmp_path, encoding):
    text = "Time (µs);Strom (µA)\r\n" + "".join(f"{i};{i / 4:.2f}\r\n".replace(".", ",") for i in range(50))
    trace = load_any(write(tmp_path, text, encoding))["CH1"]
    assert trace.dt == pytest.approx(1e-6)
    assert (trace.unit, trace.label) == ("A", "Strom")
    assert trace.y[4] == pytest.approx(1e-6)


def test_many_columns(tmp_path):
    names = ["t"] + [f"sensor{i}" for i in range(20)]
    rows = "".join(",".join([str(k)] + [str(i + k) for i in range(20)]) + "\n" for k in range(30))
    result = import_file(write(tmp_path, ",".join(names) + "\n" + rows))
    keys = list(result.frame.traces)
    assert keys[:6] == ["CH1", "CH2", "REF1", "REF2", "REF3", "REF4"]
    assert result.frame["REF1"].label == "sensor2"
    assert len(keys) == 16
    assert "16 of 20" in result.notices[0]


def test_big_text_file_is_quick(tmp_path):
    path = export(tmp_path / "x.csv", make_frame(300_000)).path
    started = time.perf_counter()
    assert len(load_any(path)["CH2"].y) == 300_000
    assert time.perf_counter() - started < budget(4.0)


# --------------------------------------------------------------------------------------
# Binary files of other programs
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_wav_widths(tmp_path, width):
    full = 2 ** (8 * width - 1)
    codes = np.array([0, full // 2, -full // 2, full - 1, -full], np.int64)
    if width == 1:
        data = (codes + 128).astype(np.uint8).tobytes()
    else:
        data = b"".join(int(c).to_bytes(width, "little", signed=True) for c in codes)
    path = tmp_path / "x.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(width)
        audio.setframerate(44100)
        audio.writeframes(data)
    result = import_file(path)
    np.testing.assert_allclose(result.frame["CH1"].y, codes / full, atol=1e-7)
    assert result.frame["CH1"].dt == 1 / 44100
    assert "voltage scale" in result.notices[0]


def riff(code: int, bits: int, data: bytes, extra: bytes = b"", size: int | None = None) -> bytes:
    layout = struct.pack("<HHIIHH", code, 1, 8000, 8000 * bits // 8, bits // 8, bits) + extra
    body = b"fmt " + struct.pack("<I", len(layout)) + layout + b"junk" + struct.pack("<I", 3) + b"abc\0"
    body += b"data" + struct.pack("<I", len(data) if size is None else size) + data
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + body


def test_wav_odd_files(tmp_path):
    path = tmp_path / "x.wav"
    values = np.array([0.5, -0.25, 1.5])
    path.write_bytes(riff(3, 64, values.astype("<f8").tobytes()))
    np.testing.assert_array_equal(load_any(path)["CH1"].y, values)
    extension = struct.pack("<HHI", 22, 32, 4) + struct.pack("<H", 3) + b"\0" * 14
    path.write_bytes(riff(0xFFFE, 32, values.astype("<f4").tobytes(), extension))
    np.testing.assert_array_equal(load_any(path)["CH1"].y, values)
    # A recorder that crashed leaves size 0 or a size beyond the end of the file.
    for size in (0, 10**6, 0xFFFFFFFF):
        path.write_bytes(riff(1, 16, struct.pack("<3h", 1, 2, 3), size=size))
        assert len(load_any(path)["CH1"].y) == 3
    path.write_bytes(riff(7, 8, b"abc"))
    with pytest.raises(FileError, match="law"):
        load_any(path)
    path.write_bytes(b"RIFF\0\0\0\0WAVEfmt ")
    with pytest.raises(FileError, match="damaged"):
        load_any(path)


def test_sigrok_logic_only(tmp_path):
    """As written by sigrok-cli for a logic analyser with 16 channels, 2 of them enabled."""
    metadata = (
        "[global]\nsigrok version=0.5.2\n\n[device 1]\ncapturefile=logic-1\ntotal probes=16\n"
        "samplerate=24 MHz\ntotal analog=0\nprobe1=SCL\nprobe10=SDA\nunitsize=2\n"
    )
    first = np.arange(100) % 2
    second = np.arange(100) // 10 % 2
    words = (first | second << 9).astype("<u2").tobytes()
    path = tmp_path / "x.sr"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("version", "2")
        archive.writestr("metadata", metadata)
        archive.writestr("logic-1-1", words[:50])
        archive.writestr("logic-1-2", words[50:])
    result = import_file(path)
    assert [t.label for t in result.frame.traces.values()] == ["SCL", "SDA"]
    np.testing.assert_array_equal(result.frame["CH1"].y, first)
    np.testing.assert_array_equal(result.frame["CH2"].y, second)
    assert result.frame["CH1"].dt == pytest.approx(1 / 24e6)
    # Older files have a single member without chunk number.
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("version", "1")
        archive.writestr("metadata", metadata)
        archive.writestr("logic-1", words)
    np.testing.assert_array_equal(load_any(path)["CH2"].y, second)


def test_foreign_npz_and_npy(tmp_path):
    t = np.arange(1000) * 1e-3
    np.savez(tmp_path / "a.npz", time=t, voltage=np.sin(t), note=np.array("text"))
    frame = load_any(tmp_path / "a.npz")
    assert frame["CH1"].label == "voltage"
    assert frame["CH1"].dt == pytest.approx(1e-3)
    np.savez(tmp_path / "b.npz", data=np.stack((np.sin(t), np.cos(t))), fs=5000)
    frame = load_any(tmp_path / "b.npz")
    assert frame["CH2"].dt == pytest.approx(1 / 5000)
    np.testing.assert_allclose(frame["CH2"].y, np.cos(t), atol=1e-6)
    np.save(tmp_path / "c.npy", np.sin(t).astype(np.float32))
    with pytest.raises(MissingSampleRate):
        load_any(tmp_path / "c.npy")
    assert load_any(tmp_path / "c.npy", ImportOptions(1e3))["CH1"].dt == 1e-3
    np.save(tmp_path / "d.npy", np.column_stack((t, np.sin(t))))
    assert load_any(tmp_path / "d.npy")["CH1"].dt == pytest.approx(1e-3)


class Bomb:
    executed = False

    def __reduce__(self):
        return (setattr, (Bomb, "executed", True))


def test_no_pickles(tmp_path):
    array = np.array([Bomb()], dtype=object)
    np.save(tmp_path / "x.npy", array, allow_pickle=True)
    np.savez(tmp_path / "x.npz", CH1=array, info_json=array)
    for name in ("x.npy", "x.npz"):
        with pytest.raises(FileError):
            load_any(tmp_path / name)
    assert Bomb.executed is False


def test_foreign_mat(tmp_path):
    from scipy.io import savemat

    # Variable names of PicoScope
    y = np.sin(np.arange(500) / 10).astype(np.float32)
    savemat(tmp_path / "x.mat", {"A": y, "B": -y, "Tinterval": 8e-9, "Tstart": -1e-6, "Length": 500.0})
    frame = load_any(tmp_path / "x.mat")
    assert (frame["CH1"].dt, frame["CH1"].t0) == (8e-9, -1e-6)
    np.testing.assert_array_equal(frame["CH2"].y, -y)
    assert [t.label for t in frame.traces.values()] == ["A", "B"]


@pytest.mark.parametrize("compress", [False, True])
def test_mat_reader_against_scipy(tmp_path, compress):
    from scipy.io import savemat

    values = {
        "f8": np.linspace(-1, 1, 101),
        "f4": np.arange(12, dtype=np.float32).reshape(3, 4),
        "u1": np.arange(7, dtype=np.uint8),
        "i2": np.array([[-300, 5]], np.int16),
        "i8": np.array([2**60, -1]),
        "empty": np.zeros((0, 3)),
        "scalar": 5.0,
        "cube": np.arange(24.0).reshape(2, 3, 4),
        "text": "µV, long enough",
        "short": "ab",
        "a_name_that_is_longer_than_eight": np.arange(3.0),
    }
    others = {"record": {"a": 1.0}, "cells": np.array([1, "x"], object), "complex": np.array([1j, 2.0])}
    savemat(tmp_path / "x.mat", {**others, **values}, do_compression=compress)
    found = dict(importers._mat_variables((tmp_path / "x.mat").read_bytes()))
    assert set(found) == set(values)
    for name, value in values.items():
        if isinstance(value, str):
            assert found[name] == value
        else:
            np.testing.assert_array_equal(found[name], np.atleast_2d(value))


def test_mat_big_endian():
    def element(kind: int, data: bytes) -> bytes:
        return struct.pack(">II", kind, len(data)) + data + bytes(-len(data) % 8)

    small_name = struct.pack(">HH", 2, 1) + b"ab\0\0"
    matrix = element(6, struct.pack(">II", 6, 0)) + element(5, struct.pack(">ii", 1, 3)) + small_name
    matrix += element(3, struct.pack(">3h", 1, -2, 300))  # doubles stored as 16-bit integers
    data = b"MATLAB 5.0 MAT-file".ljust(124) + b"\x01\x00MI" + element(14, matrix)
    ((name, value),) = importers._mat_variables(data)
    assert name == "ab"
    np.testing.assert_array_equal(value, [[1, -2, 300]])


def test_damaged_mat_does_not_crash(tmp_path):
    """SciPy's reader ends the process with a segmentation fault on some of these."""
    data = export(tmp_path / "x.mat", make_frame(50)).path.read_bytes()
    rng = np.random.default_rng(0)
    for _ in range(500):
        broken = bytearray(data)
        for position in rng.integers(120, len(broken), 6):
            broken[position] = rng.integers(0, 256)
        (tmp_path / "y.mat").write_bytes(broken)
        try:
            load_any(tmp_path / "y.mat")
        except FileError:
            pass


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "empty"),
        (b"\x89HDF\r\n\x1a\n....", "-v7"),
        (b"%PDF-1.4", "document"),
        (b"\x00\x01\x02binary", "unknown"),
        (b"just some words\nand more words\n", "No columns"),
        (b"$date today $end\n$timescale 1 ns $end\n", "VCD"),
        (b'{"a": 1}', "another program"),
        (b"{broken", "damaged"),
        (b"MATLAB 5.0 MAT-file, broken" + b" " * 200, "damaged"),
        (b"\x93NUMPYbroken", "damaged"),
        (b"PK\x03\x04broken", "damaged"),
        (b"Time (s),CH1 (V)\n", "No columns"),
    ],
    ids=lambda v: v.decode("latin-1")[:12] if isinstance(v, bytes) else None,
)
def test_friendly_errors(tmp_path, content, message):
    path = tmp_path / "x.csv"
    path.write_bytes(content)
    with pytest.raises(FileError) as caught:
        load_any(path)
    assert message in f"{caught.value} {caught.value.hint}"


def test_other_zip_files(tmp_path):
    path = export(tmp_path / "x.xlsx", make_frame()).path
    with pytest.raises(FileError, match="Excel"):
        load_any(path)
    with zipfile.ZipFile(tmp_path / "y.zip", "w") as archive:
        archive.writestr("a.txt", "x")
    with pytest.raises(FileError, match="ZIP"):
        load_any(tmp_path / "y.zip")
    with pytest.raises(FileError, match="does not exist"):
        load_any(tmp_path / "nothing")


@pytest.mark.parametrize("seed", range(30))
def test_random_damage_never_escapes(tmp_path, seed):
    """Truncated and altered files give a frame or a FileError, nothing else."""
    rng = np.random.default_rng(seed)
    key = ["csv", "json", "npz", "mat", "wav", "sr", "s6022", "tsv"][seed % 8]
    path = export(tmp_path / ("x" + EXPORTERS[key].suffix), make_frame(300)).path
    data = bytearray(path.read_bytes())
    for position in rng.integers(0, len(data), 8):
        data[position] = rng.integers(0, 256)
    path.write_bytes(data[: rng.integers(len(data) // 2, len(data) + 1)])
    try:
        load_any(path)
    except FileError as error:
        assert str(error)
