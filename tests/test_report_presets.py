# SPDX-License-Identifier: GPL-3.0-or-later
"""PDF reports, presets and the autosaved state."""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scopestudio.acquisition.planner import DEFAULT_CAPABILITIES, plan
from scopestudio.core.types import (
    VOLTS_PER_DIV,
    AcqMode,
    Coupling,
    Frame,
    ScopeSettings,
    SpectrumSettings,
    Trace,
    TriggerMode,
    TriggerType,
    from_dict,
    to_dict,
)
from scopestudio.decoders.base import Annotation
from scopestudio.dsp.spectrum import UNITS, WINDOWS, compute_spectrum, quality
from scopestudio.io import paths, presets, report
from scopestudio.io.exporters import MeasurementRow
from scopestudio.io.paths import FileError
from scopestudio.io.presets import BUILTIN, Preset, PresetStore, StateStore
from scopestudio.io.report import Fonts, ReportData, create_report

VERA = [("Vera.ttf", "VeraBd.ttf")]


def make_frame(n: int = 20_000, settings: ScopeSettings | None = None) -> Frame:
    t = np.arange(n) * 1e-6 - n * 0.5e-6
    y = (2 * np.sin(2 * np.pi * 1e3 * t)).astype(np.float32)
    traces = {
        "CH1": Trace("CH1", y, 1e-6, float(t[0])),
        "CH2": Trace("CH2", -y, 1e-6, float(t[0]), label="µ"),
    }
    return Frame(1, traces, 1e6, True, settings=settings)


def check_pdf(path: Path) -> int:
    """Basic structure of the file; returns the number of pages."""
    data = path.read_bytes()
    assert data.startswith(b"%PDF-1.")
    assert data.rstrip().endswith(b"%%EOF")
    start = int(re.search(rb"startxref\s+(\d+)\s+%%EOF", data).group(1))
    assert data[start : start + 4] == b"xref"
    return len(re.findall(rb"/Type /Page\b", data))


def pdf_text(path: Path) -> str:
    if shutil.which("pdftotext") is None:
        pytest.skip("pdftotext is not installed")
    return subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"], capture_output=True, check=True
    ).stdout.decode()


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------


def full_report() -> ReportData:
    settings = ScopeSettings()
    settings.spectrum.stop_hz = 50e3
    frame = make_frame(settings=settings)
    spectrum = compute_spectrum(frame["CH1"], settings.spectrum)
    items = [
        Annotation(i * 1e-4 - 5e-3, i * 1e-4 - 4.95e-3, "data", f"byte {i}", f"{i}", i) for i in range(100)
    ]
    items += [
        Annotation(0.0, 1e-6, "bit", "never shown", row="bits"),
        Annotation(5e-3, 6e-3, "crc", "bad", error=True),
    ]
    return ReportData(
        frame,
        title="Amplifier – 4 Ω load",
        author="Jörg",
        device="Hantek 6022BE",
        facts=[("Test object", "Board C")],
        notes="Ripple ±5 mV at 25 °C\n\n<b>& more</b>",
        measurements=[
            MeasurementRow("Peak-peak", "CH1", 4.0, "V", 4.01, 3.9, 4.1, 0.01, 100),
            MeasurementRow("Frequency", "CH1", float("nan"), "Hz"),
        ],
        spectra={"CH1": spectrum},
        quality={"CH1": quality(spectrum)},
        annotations={"UART": items},
        max_annotations=60,
    )


def test_full_report(tmp_path):
    path = create_report(tmp_path / "r", full_report())
    assert path.name == "r.pdf"
    assert check_pdf(path) >= 2
    data = path.read_bytes()
    assert b"/FontFile2" in data  # the font is embedded
    assert b"/Subtype /Image" not in data  # vectors only
    text = pdf_text(path)
    for part in ("Amplifier – 4 Ω load", "Jörg", "Hantek 6022BE", "Board C", "±5 mV at 25 °C", "<b>& more</b>",
                 "Peak-peak", "4.010 V", "1.00000 kHz", "Page 1 of", "40 further items", "Time (ms), 1 ms/div",
                 "Trigger", "1 V/div", "Frequency (kHz)", "byte 59"):  # fmt: skip
        assert part in text, part
    assert "byte 60" not in text
    assert "never shown" not in text


def test_minimal_reports(tmp_path):
    assert check_pdf(create_report(tmp_path / "a.pdf", ReportData(make_frame()))) == 1
    assert check_pdf(create_report(tmp_path / "b.pdf", ReportData(make_frame(), paper="Letter"))) == 1


@pytest.mark.parametrize(
    "trace",
    [
        Trace("CH1", np.zeros(1), 1e-6),
        Trace("CH1", np.full(100, 3.3), 1e-6),
        Trace("CH1", np.full(100, np.nan), 1e-6),
        Trace("CH1", np.where(np.arange(5000) % 9 < 3, np.nan, 1.0), 1e-6),
        Trace("CH1", np.array([1e30, -1e30, 0.0]), 1e3),
        Trace("MATH1", np.arange(12.0), 1e-9, 5.0, ""),
        Trace("odd name", np.arange(30) % 2, 1e-3),
        Trace("CH1", np.arange(5000.0), 1e-3, y_min=np.arange(5000.0) - 9, y_max=np.arange(5000.0) + 9),
    ],
    ids=["one", "constant", "nan", "holes", "huge", "no unit", "other key", "envelope"],
)
@pytest.mark.parametrize("settings", [None, ScopeSettings()], ids=["plain", "settings"])
def test_unusual_traces(tmp_path, trace, settings):
    frame = Frame(0, {trace.name: trace}, trace.sample_rate, settings=settings)
    assert check_pdf(create_report(tmp_path / "x.pdf", ReportData(frame))) == 1


def test_selection_and_errors(tmp_path):
    frame = make_frame()
    text = pdf_text(
        create_report(tmp_path / "x.pdf", ReportData(frame, traces=["CH2"], time_range=(0.0, 1e-3)))
    )
    assert "CH1" not in text
    assert "100 µs/div" in text
    with pytest.raises(FileError, match="no waveform"):
        create_report(tmp_path / "y.pdf", ReportData(frame, traces=["CH7"]))
    with pytest.raises(FileError, match="paper"):
        create_report(tmp_path / "y.pdf", ReportData(frame, paper="A0"))
    with pytest.raises(FileError, match="does not exist"):
        create_report(tmp_path / "no" / "y.pdf", ReportData(frame))
    assert os.listdir(tmp_path) == ["x.pdf"]


def test_ten_traces_with_long_labels(tmp_path):
    frame = make_frame()
    for i in range(8):
        frame.traces[f"REF{i}"] = Trace(f"REF{i}", frame["CH1"].y, 1e-6, label="a rather long label " * 3)
    assert check_pdf(create_report(tmp_path / "x.pdf", ReportData(frame))) >= 1


@pytest.mark.parametrize("units", UNITS)
@pytest.mark.parametrize("log", [False, True])
def test_spectrum_units(tmp_path, units, log):
    settings = ScopeSettings()
    settings.spectrum = SpectrumSettings(units=units, log_frequency=log, start_hz=100.0)
    frame = make_frame(settings=settings)
    spectra = {k: compute_spectrum(t, settings.spectrum) for k, t in frame.traces.items()}
    assert check_pdf(create_report(tmp_path / "x.pdf", ReportData(frame, spectra=spectra))) >= 1


def test_long_report_is_quick_and_small(tmp_path):
    n = 4_000_000
    y = np.random.default_rng(0).normal(size=n).astype(np.float32)
    frame = Frame(0, {"CH1": Trace("CH1", y, 1e-6), "CH2": Trace("CH2", y, 1e-6)}, 1e6)
    path = create_report(tmp_path / "x.pdf", ReportData(frame))
    assert path.stat().st_size < 600_000


def test_time_window_follows_the_screen():
    settings = ScopeSettings()
    settings.timebase.seconds_per_div = 1e-3
    settings.trigger.position = 0.2
    traces = {"CH1": Trace("CH1", np.zeros(20_000), 1e-6, -5e-3)}
    assert report._time_window(traces, settings, None) == (-2e-3, 8e-3)
    assert report._time_window(traces, settings, (1.0, 2.0)) == (1.0, 2.0)
    settings.timebase.view_offset_s = 7e-3  # moved along a stopped record
    assert report._time_window(traces, settings, None) == (pytest.approx(5e-3), pytest.approx(15e-3))
    # Without settings, or with unrelated ones, a round graticule encloses the record.
    settings.timebase.seconds_per_div = 1.0
    for s in (None, settings):
        start, stop = report._time_window(traces, s, None)
        step = (stop - start) / 10
        assert step == pytest.approx(2.5e-3)
        assert start == pytest.approx(-5e-3)


def test_vertical_scale():
    settings = ScopeSettings()
    settings.ch1.probe, settings.ch1.volts_per_div, settings.ch1.position_div = 10.0, 0.5, -2.0
    trace = Trace("CH1", np.array([10.0, 20.0]), 1.0)
    assert report._vertical_scale("CH1", trace, settings) == (5.0, -2.0)
    scale, position = report._vertical_scale("CH1", trace, None)
    assert scale == 2.0  # 10 V in at most six divisions
    assert all(-4 <= v / scale + position <= 4 for v in (10, 20))


@pytest.mark.parametrize(
    ("span", "step"), [(1.0, 0.1), (1.1, 0.2), (30, 5), (0, 1), (float("inf"), 1), (1e-9, 1e-10)]
)
def test_nice_step(span, step):
    assert report._nice_step(span, 10) == pytest.approx(step)


def test_axis_scale():
    assert report._axis_scale(0.005) == (pytest.approx(1000), "m")
    assert report._axis_scale(2e6) == (pytest.approx(1e-6), "M")
    assert report._axis_scale(0) == (1.0, "")


def test_user_colour_must_be_readable_on_paper():
    settings = ScopeSettings()
    default = report._color("CH1")
    settings.ch1.color = "#FFFF00"
    assert report._color("CH1", settings) == default
    settings.ch1.color = "nonsense"
    assert report._color("CH1", settings) == default
    settings.ch1.color = "#800000"
    assert report._color("CH1", settings).red == pytest.approx(0.5, abs=0.01)


def test_bundled_font_has_the_technical_signs():
    """Vera comes with ReportLab, so this holds on every computer."""
    fonts = Fonts(VERA, [])
    text = "µ Ω ± ° ² × √ ≤ ≥ ∞ – — … ä ß €"
    assert list(fonts.runs(text)) == [(fonts.regular, text)]
    # Signs that it lacks are replaced or spelled out, never lost.
    assert (
        "".join(part for _, part in fonts.runs("\u03bc \u2126 \u0394t \u03c3 \u2192 日"))
        == "µ Ω ∆t sigma -> ?"
    )
    assert "".join(part for _, part in fonts.runs("a\x00b\x1b")) == "a b "
    assert fonts.bold != fonts.regular
    assert fonts.width("WW", 10) == pytest.approx(2 * fonts.width("W", 10))
    assert list(fonts.runs("")) == []


def test_missing_characters_come_from_another_font():
    other = next((f for f in ("DejaVuSans.ttf", "arial.ttf") if _can_load(f)), None)
    if other is None:
        pytest.skip("no second font")
    fonts = Fonts([("missing.ttf", "missing.ttf"), *VERA], ["nothing.ttf", other])
    runs = list(fonts.runs("Δt σ"))
    assert "".join(part for _, part in runs) == "Δt σ"
    assert runs[0][0] != fonts.regular
    assert runs[1] == (fonts.regular, "t ")
    assert re.fullmatch(r'<font name="Extra\d+">Δ</font>t &amp; &lt;', fonts.markup("Δt & <"))


def _can_load(name: str) -> bool:
    from reportlab.pdfbase.ttfonts import TTFError, TTFont

    try:
        TTFont("probe", name)
    except (TTFError, OSError):
        return False
    return True


def test_without_any_truetype_font(tmp_path, monkeypatch):
    fonts = Fonts([("missing.ttf", "missing.ttf")], [])
    assert fonts.regular == "Helvetica"
    assert "".join(p for _, p in fonts.runs("10 µV ±1 Ω √2")) == "10 µV ±1 Ohm sqrt2"
    monkeypatch.setattr(report, "fonts", lambda: fonts)
    assert check_pdf(create_report(tmp_path / "x.pdf", full_report())) >= 2


def test_windows_font_candidates(monkeypatch):
    monkeypatch.setattr(report.os, "name", "nt")
    monkeypatch.setenv("SystemRoot", "D:\\Win")
    families, others = report._font_files()
    assert families[0][0].startswith("D:\\Win")
    assert families[0][0].endswith("segoeui.ttf")
    assert families[-1] == ("Vera.ttf", "VeraBd.ttf")
    assert others


# --------------------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path) -> PresetStore:
    return PresetStore(tmp_path / "presets")


def test_built_in_presets_are_there(store):
    names = {p.name for p in store.presets()}
    assert {"Default", "Audio", "Mains", "Digital 5 V", "Digital 3.3 V", "UART", "I2C", "CAN", "Probe compensation",
            "Power supply ripple"} <= names  # fmt: skip
    assert len(names) == len(BUILTIN)
    assert all(p.builtin and p.description and p.group for p in BUILTIN)


def check_known(patch, defaults, path=""):
    """Every key of a patch must exist in the settings, or it would silently do nothing."""
    for key, value in patch.items():
        if key == "units_per_div" and path in ("ch1", "ch2"):
            continue
        assert key in defaults, f"{path}.{key}"
        if isinstance(value, dict) and isinstance(defaults[key], dict) and defaults[key]:
            check_known(value, defaults[key], key)


@pytest.mark.parametrize("preset", BUILTIN, ids=lambda p: p.name)
def test_built_in_preset_is_valid(preset):
    from scopestudio.decoders import REGISTRY as DECODERS
    from scopestudio.dsp.measurements import REGISTRY as MEASUREMENTS

    check_known(preset.patch, to_dict(ScopeSettings()))
    settings = preset.apply(ScopeSettings())
    # Nothing was replaced by a default because of a wrong type or name.
    assert to_dict(from_dict(ScopeSettings, to_dict(settings))) == to_dict(settings)
    for section, values in preset.patch.items():
        if isinstance(values, dict):
            applied = to_dict(settings)[section]
            for key, value in values.items():
                if key != "units_per_div" and not isinstance(value, dict):
                    assert applied[key] == value, f"{section}.{key}"
    for m in settings.measurements:
        assert m.kind in MEASUREMENTS
        assert MEASUREMENTS[m.kind].two_channel == bool(m.source2)
    for d in settings.decoders:
        decoder = DECODERS[d.protocol]
        assert set(d.sources) <= {line.key for line in decoder.lines}
        needed = {line.key for line in decoder.lines if not line.optional}
        assert needed <= set(d.sources) or len(decoder.lines) == 2
        assert set(d.options) <= {o.key for o in decoder.options}
        assert all(settings.channel(source).enabled for source in d.sources.values())
    assert settings.spectrum.window in WINDOWS
    assert settings.spectrum.units in UNITS
    # The trigger level has to be on the screen, and the hardware must be able to do it.
    source = settings.channel(settings.trigger.source)
    assert source.enabled
    if source.coupling is Coupling.DC and preset.name not in ("Mains", "LIN"):
        assert abs(settings.trigger.level / source.units_per_div + source.position_div) < 4
    acquisition = plan(settings, DEFAULT_CAPABILITIES)
    assert acquisition.record_samples > 0


def test_built_in_preset_keeps_what_belongs_to_the_bench():
    settings = ScopeSettings()
    settings.ch1.probe, settings.ch1.label, settings.ch1.user_offset_v = 10.0, "TP7", 0.01
    settings.ch1.invert, settings.ch1.filter.high_hz = True, 5.0
    settings.display.theme = "light"
    settings.device.transfer_size = 4096
    settings.math[2].enabled = True
    settings.decoders = [{}]  # type: ignore[list-item]
    before = to_dict(settings)
    result = PresetStore.get(PresetStore("."), "digital 5 v").apply(settings)
    assert to_dict(settings) == before  # the argument is not changed
    assert (result.ch1.probe, result.ch1.label, result.ch1.user_offset_v) == (10.0, "TP7", 0.01)
    assert result.display.theme == "light"
    assert result.device.transfer_size == 4096
    assert result.ch1.invert is False
    assert result.ch1.filter.high_hz == ScopeSettings().ch1.filter.high_hz
    assert result.math[2].enabled is False
    assert result.decoders == []
    # 2 V/div on the screen are 0.2 V/div at the input behind a x10 probe.
    assert result.ch1.volts_per_div == 0.2
    assert result.ch1.units_per_div == pytest.approx(2.0)
    assert result.ch2.volts_per_div == 2.0


@pytest.mark.parametrize("probe", [0.1, 1.0, 10.0, 100.0, 7.0])
def test_scale_is_always_a_step_of_the_instrument(probe):
    settings = ScopeSettings()
    settings.ch1.probe = probe
    for preset in BUILTIN:
        result = preset.apply(settings)
        assert result.ch1.volts_per_div in VOLTS_PER_DIV
        wanted = preset.patch.get("ch1", {}).get("units_per_div")
        if wanted and result.ch1.volts_per_div < VOLTS_PER_DIV[-1]:
            assert result.ch1.units_per_div >= wanted * 0.999


def test_save_get_rename_delete(store):
    settings = ScopeSettings()
    settings.trigger.type = TriggerType.RUNT
    settings.device.cal_frequency_hz = 5000.0
    saved = store.save("  My / Setup? ", settings, "for µC boards")
    assert saved.name == "My / Setup?"
    assert saved.path.name == "My _ Setup_.s6preset"
    found = store.get("my / setup?")
    assert found.description == "for µC boards"
    assert to_dict(found.apply(ScopeSettings())) == to_dict(settings)
    with pytest.raises(FileError, match="already"):
        store.save("MY / SETUP?", settings)
    settings.trigger.mode = TriggerMode.NORMAL
    store.save("MY / SETUP?", settings, overwrite=True)
    assert len(store.user_presets()) == 1
    assert store.get("my / setup?").apply(ScopeSettings()).trigger.mode is TriggerMode.NORMAL

    other = store.save("My : Setup?", settings)  # another name, but the same file name
    assert other.path != saved.path
    assert [p.name for p in store.user_presets()] == ["MY / SETUP?", "My : Setup?"]
    assert store.rename("My : Setup?", "Second").name == "Second"
    assert store.rename("second", "SECOND").name == "SECOND"
    with pytest.raises(FileError, match="already"):
        store.rename("Second", "my / setup?")
    store.delete("Second")
    with pytest.raises(KeyError):
        store.get("Second")
    with pytest.raises(KeyError):
        store.delete("Second")
    assert len(list(store.directory.iterdir())) == 1


def test_built_in_presets_are_protected(store):
    with pytest.raises(FileError, match="built-in"):
        store.save("audio", ScopeSettings(), overwrite=True)
    with pytest.raises(FileError, match="built in"):
        store.delete("Audio")
    with pytest.raises(FileError, match="built in"):
        store.rename("Audio", "x")
    with pytest.raises(FileError, match="name"):
        store.save("  ", ScopeSettings())


def test_damaged_presets_are_skipped(store, caplog):
    store.save("Good", ScopeSettings())
    for name, text in (("a", "{"), ("b", "[]"), ("c", '{"format": "scopestudio-presets", "presets": [1]}'),
                       ("d", "\x00\x01")):  # fmt: skip
        (store.directory / f"{name}.s6preset").write_text(text)
    assert [p.name for p in store.user_presets()] == ["Good"]
    assert caplog.text.count("ignored") == 4


def test_partial_and_newer_preset(store):
    store.directory.mkdir()
    data = {
        "format": "scopestudio-presets", "version": 99,
        "presets": [{"name": "X", "settings": {"ch1": {"probe": 100.0, "new": 1}, "acquisition": {"mode": "?"}}}],
    }  # fmt: skip
    (store.directory / "x.s6preset").write_text(json.dumps(data))
    settings = ScopeSettings()
    settings.ch2.probe = 5.0
    result = store.get("X").apply(settings)
    assert (result.ch1.probe, result.ch2.probe) == (100.0, 5.0)
    assert result.acquisition.mode is AcqMode.SAMPLE


def test_exchange_with_another_computer(store, tmp_path):
    settings = ScopeSettings()
    settings.ch1.probe = 100.0
    store.save("One", settings)
    store.save("Two", settings)
    everything = store.export_file(tmp_path / "all")
    assert everything.name == "all.s6preset"
    audio = store.export_file(tmp_path / "audio", ["Audio"])

    other = PresetStore(tmp_path / "other")
    assert [p.name for p in other.import_file(everything)] == ["One", "Two"]
    assert other.get("One").apply(ScopeSettings()).ch1.probe == 100.0
    assert [p.name for p in other.import_file(everything)] == ["One 2", "Two 2"]
    assert [p.name for p in other.import_file(everything, overwrite=True)] == ["One", "Two"]
    assert len(other.user_presets()) == 4
    (imported,) = other.import_file(audio)
    assert imported.name == "Audio 2"
    expected = to_dict(store.get("Audio").apply(ScopeSettings()))
    assert to_dict(imported.apply(ScopeSettings())) == expected
    with pytest.raises(FileError, match="no presets"):
        PresetStore(tmp_path / "none").export_file(tmp_path / "x")
    (tmp_path / "text").write_text("hello")
    with pytest.raises(FileError, match="not a preset file"):
        other.import_file(tmp_path / "text")
    with pytest.raises(FileError, match="does not exist"):
        other.import_file(tmp_path / "missing")


def test_math_entries_can_be_patched_one_by_one():
    settings = ScopeSettings()
    settings.math[1].expression = "CH2 * 2"
    patch = {"math": {"0": {"enabled": True, "expression": "CH1 * CH2"}, "9": {}, "x": {}}}
    result = Preset("x", patch).apply(settings)
    assert [m.expression for m in result.math[:2]] == ["CH1 * CH2", "CH2 * 2"]
    assert result.math[0].enabled
    assert len(result.math) == 4


def test_default_folder(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_HOME, str(tmp_path))
    PresetStore().save("A", ScopeSettings())
    assert (tmp_path / "config" / "presets" / "A.s6preset").is_file()
    StateStore().save(ScopeSettings())
    assert (tmp_path / "config" / "state.json").is_file()


# --------------------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------------------


@pytest.fixture
def state(tmp_path) -> StateStore:
    return StateStore(tmp_path / "config")


def with_probe(probe: float) -> ScopeSettings:
    settings = ScopeSettings()
    settings.ch1.probe = probe
    return settings


def test_first_start(state):
    loaded = state.load()
    assert loaded.source == "default"
    assert to_dict(loaded.settings) == to_dict(ScopeSettings())


def test_save_and_restore(state):
    state.save(with_probe(10.0), {"window": "abc", "recent": ["µ.s6022"]})
    loaded = state.load()
    assert loaded.source == "file"
    assert loaded.settings.ch1.probe == 10.0
    assert loaded.extra == {"window": "abc", "recent": ["µ.s6022"]}
    assert loaded.saved > 1.7e9


@pytest.mark.parametrize("locked_for", [2, 1000])
def test_a_file_that_cannot_be_read_is_not_damaged(state, monkeypatch, locked_for):
    """A virus scanner holds a new file for a moment."""
    state.save(with_probe(1.0))
    state.save(with_probe(10.0))
    real, attempts = presets._read_json, []

    def read(path):
        if path == state.path:
            attempts.append(path)
            if len(attempts) <= locked_for:
                raise FileError("state.json is used by another program.")
        return real(path)

    monkeypatch.setattr(presets, "_read_json", read)
    loaded = state.load()
    assert (loaded.source, loaded.settings.ch1.probe) == (
        ("file", 10.0) if locked_for == 2 else ("backup", 1.0)
    )
    assert state.path.exists() and not state.damaged.exists()


@pytest.mark.parametrize("damage", [b"", b"{", b"\x00" * 5000, b"[1, 2]", b'{"format": "x"}', b"\xff\xfe{}"])
def test_backup_is_used_for_a_damaged_file(state, damage):
    state.save(with_probe(10.0))
    state.save(with_probe(20.0))
    state.path.write_bytes(damage)
    loaded = state.load()
    assert (loaded.source, loaded.settings.ch1.probe) == ("backup", 10.0)
    assert state.damaged.read_bytes() == damage
    # A damaged file never replaces the good backup.
    state.path.write_bytes(damage)
    state.save(with_probe(30.0))
    state.path.write_bytes(damage)
    assert state.load().settings.ch1.probe == 10.0


def test_both_files_damaged(state):
    state.save(with_probe(10.0))
    state.save(with_probe(20.0))
    state.path.write_bytes(b"x")
    state.backup.write_bytes(b"y")
    assert state.load().source == "default"


def test_failed_save_keeps_the_old_state(state, monkeypatch):
    state.save(with_probe(10.0))

    def fail(*_args):
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(FileError, match="full"):
        state.save(with_probe(20.0))
    monkeypatch.undo()
    assert state.load().settings.ch1.probe == 10.0
