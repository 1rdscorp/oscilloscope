# SPDX-License-Identifier: GPL-3.0-or-later
"""Calibration files, OpenHantek import/export, the two calibrators and the EEPROM."""

from __future__ import annotations

import itertools
import json
import math
import re
import threading
from pathlib import Path

import numpy as np
import pytest

from scopestudio.device import calibration as cal
from scopestudio.device import demo, emulator, hantek, protocol
from scopestudio.device.base import RANGES, Calibration, DeviceConfig, DeviceError
from scopestudio.device.calibration import (
    CalibrationCancelled,
    CalibrationStore,
    GainCalibrator,
    OffsetCalibrator,
    from_openhantek_ini,
    restore_eeprom,
    to_openhantek_ini,
    write_to_eeprom,
)
from scopestudio.device.demo import DemoDevice

BOTH = ("CH1", "CH2")


@pytest.fixture
def device():
    d = DemoDevice(time_scale=math.inf)
    d.open()
    connect(d, 0.0)
    yield d
    d.close()


def connect(device: DemoDevice, volts: float) -> None:
    for channel in BOTH:
        device.set_signal(channel, "dc", voltage=volts)


def example() -> Calibration:
    result = Calibration(source="user")
    for c, channel in enumerate(BOTH):
        for i, gain in enumerate(RANGES):
            result.offset[channel][gain] = 1.25 * i - 2.5 * c
            result.gain[channel][gain] = 1 + 0.01 * i - 0.02 * c
    result.offset_hs = {"CH1": {g: -float(g) for g in RANGES}}
    return result


def same(a: Calibration, b: Calibration, tolerance: float = 1e-9) -> bool:
    return all(
        abs(getattr(a, name)[ch][g] - getattr(b, name)[ch][g]) <= tolerance
        for name in ("offset", "gain")
        for ch in BOTH
        for g in RANGES
    )


# --------------------------------------------------------------------------------------
# Store
# --------------------------------------------------------------------------------------


def test_store_round_trip(tmp_path: Path) -> None:
    store = CalibrationStore(tmp_path / "new" / "calibration")
    assert store.load("6022ABC") is None
    assert store.serials() == []
    path = store.save("6022ABC", example())
    assert path.name == "6022ABC.json"
    loaded = store.load("6022ABC")
    assert same(loaded, example())
    assert loaded.offset_hs == example().offset_hs
    assert loaded.source == "file"
    assert store.serials() == ["6022ABC"]
    assert not list(tmp_path.rglob("*.tmp"))


def test_store_undo_and_delete(tmp_path: Path) -> None:
    store = CalibrationStore(tmp_path)
    assert store.undo("X") is None
    first, second = example(), example()
    second.offset["CH1"][1] = 9.0
    store.save("X", first)
    assert same(store.undo("X"), first)  # nothing older: keeps what is there
    store.save("X", second)
    assert store.undo("X").offset["CH1"][1] == first.offset["CH1"][1]
    assert store.undo("X").offset["CH1"][1] == 9.0  # undo twice is redo
    store.delete("X")
    assert store.load("X") is None
    store.delete("X")


@pytest.mark.parametrize("serial", ["", "..", "../../etc/passwd", "a b:c*?", "ÄÖ"])
def test_store_never_leaves_its_directory(tmp_path: Path, serial: str) -> None:
    store = CalibrationStore(tmp_path)
    path = store.save(serial, example())
    assert path.parent == tmp_path
    assert re.fullmatch(r"[\w.-]+\.json", path.name)
    assert same(store.load(serial), example())


def test_damaged_files_are_ignored(tmp_path: Path) -> None:
    store = CalibrationStore(tmp_path)
    good = json.loads(store.save("X", example()).read_text())
    broken: list[object] = [[], 5, {"format": "other"}]
    for change in (
        lambda d: d.pop("offset"),
        lambda d: d["offset"].pop("CH2"),
        lambda d: d["gain"]["CH1"].pop("5"),
        lambda d: d["gain"]["CH1"].update({"5": 3.0}),
        lambda d: d["gain"]["CH1"].update({"5": "high"}),
        lambda d: d["offset"]["CH1"].update({"5": None}),
        lambda d: d["offset"]["CH1"].update({"5": float("nan")}),
        lambda d: d.update({"offset": [1, 2]}),
    ):
        damaged = json.loads(json.dumps(good))
        change(damaged)
        broken.append(damaged)
    for content in broken:
        store.path("X").write_text(json.dumps(content))
        assert store.load("X") is None
    store.path("X").write_bytes(b"\xff\xfe{")
    assert store.load("X") is None
    store.save("X", example())
    assert store.load("X") is not None


def test_eeprom_backups_are_never_overwritten(tmp_path: Path) -> None:
    store = CalibrationStore(tmp_path)
    paths = [store.backup_eeprom("X", bytes([i]) * 256) for i in range(3)]
    assert len(set(paths)) == 3
    assert set(store.eeprom_backups("X")) == set(paths)
    assert paths[1].read_bytes() == b"\x01" * 256
    assert store.eeprom_backups("Y") == []
    assert store.serials() == []


# --------------------------------------------------------------------------------------
# OpenHantek files
# --------------------------------------------------------------------------------------

# As written by calibrate_6022.py: header, width-padded numbers, one factor per V/div.
_CALIBRATE_6022 = """;OpenHantek calibration file: DSO-6022BE_0123456789AB_calibration.ini
;Created by tool 'calibrate_6022.py'

[offset]
ch0\\20mV=  7.64
ch0\\50mV=  7.64
ch0\\100mV=  7.64
ch0\\200mV=  2.50
ch0\\500mV= -1.25
ch0\\1000mV= -3.00
ch0\\2000mV= -3.00
ch0\\5000mV= -3.00
ch1\\20mV= -0.52

[gain]
ch0\\20mV=1.0400
ch0\\50mV=1.0400
ch0\\100mV=1.0400
ch1\\500mV=0.9800

[eeprom]
replace_eeprom=true
"""


def test_import_of_a_calibrate_6022_file() -> None:
    result = from_openhantek_ini(_CALIBRATE_6022, eeprom=example())
    assert result.offset["CH1"] == {10: pytest.approx(7.64), 5: 2.5, 2: -1.25, 1: -3.0}
    assert result.offset["CH2"] == {10: -0.52, 5: 0.0, 2: 0.0, 1: 0.0}
    assert result.gain["CH1"] == {10: pytest.approx(1.04), 5: 1.0, 2: 1.0, 1: 1.0}
    assert result.gain["CH2"][2] == 0.98
    assert result.offset_hs == {}
    assert result.source == "file"


def test_import_on_top_of_the_eeprom() -> None:
    text = _CALIBRATE_6022.replace("replace_eeprom=true", "replace_eeprom=false")
    base = example()
    result = from_openhantek_ini(text, eeprom=base)
    assert result.offset["CH1"][10] == pytest.approx(base.offset["CH1"][10] + 7.64)
    assert result.offset_hs["CH1"][10] == pytest.approx(-10 + 7.64)
    assert result.gain["CH1"][10] == pytest.approx(base.gain["CH1"][10] * 1.04)
    assert result.gain["CH2"][1] == base.gain["CH2"][1]
    assert base.offset["CH1"][10] == example().offset["CH1"][10]  # the argument is not modified
    # Without the [eeprom] part OpenHantek assumes false.
    assert same(from_openhantek_ini(text.split("[eeprom]")[0], eeprom=base), result)


def test_import_is_tolerant_about_the_layout() -> None:
    text = (
        "\ufeff"
        + _CALIBRATE_6022.replace("  7.64", '"7,64"').replace("\n", "\r\n")
        + "\r\n[other]\r\nx=1\r\n"
    )
    assert from_openhantek_ini(text).offset["CH1"][10] == pytest.approx(7.64)
    commented = _CALIBRATE_6022.replace("  2.50", "2.5   ; counts")
    assert from_openhantek_ini(commented).offset["CH1"][5] == 2.5
    # Different values for the V/div settings of one hardware range are averaged.
    mixed = "[offset]\nch0\\20mV=1\nch0\\50mV=2\nch0\\100mV=6\n[eeprom]\nreplace_eeprom=true\n"
    assert from_openhantek_ini(mixed).offset["CH1"][10] == pytest.approx(3)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "no \\[offset\\]"),
        ("hello", "not an OpenHantek"),
        ("[other]\nx=1\n", "no \\[offset\\]"),
        ("[offset]\nch0\\20mV=high\n", "not a number"),
        ("[offset]\nch0\\20mV=nan\n", "not a number"),
        ("[offset]\nch0\\20mV=500\n", "not plausible"),
        ("[gain]\nch1\\200mV=2\n", "not plausible"),
    ],
)
def test_import_of_wrong_files(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        from_openhantek_ini(text)


def test_export_has_the_format_openhantek_reads() -> None:
    text = to_openhantek_ini(example())
    section, values = "", {}
    for line in text.splitlines():  # reads like QSettings: comments only at the start of a line
        if line.startswith("["):
            section = line.strip("[]")
        elif line and not line.startswith(";"):
            key, _, value = line.partition("=")
            values[section, key] = value
    names = [f"ch{c}\\{mv}mV" for c in (0, 1) for mv in (20, 50, 100, 200, 500, 1000, 2000, 5000)]
    assert [k for s, k in values if s == "offset"] == names
    assert [k for s, k in values if s == "gain"] == names
    assert values["eeprom", "replace_eeprom"] == "true"
    assert float(values["offset", "ch0\\200mV"]) == example().offset["CH1"][5]
    assert float(values["gain", "ch1\\2000mV"]) == pytest.approx(example().gain["CH2"][1])
    assert same(from_openhantek_ini(text), example(), 1e-4)
    assert cal.openhantek_file_name("0123") == "DSO-6022BE_0123_calibration.ini"


# --------------------------------------------------------------------------------------
# Offset calibration
# --------------------------------------------------------------------------------------


def test_offset_calibration_finds_the_true_offsets(device: DemoDevice) -> None:
    progress: list[tuple[float, str]] = []
    report = OffsetCalibrator(device, progress=lambda f, m: progress.append((f, m))).run()
    assert report.ok
    assert not report.problems
    assert len(report.results) == 12  # 4 ranges x 2 channels, and CH1 at 30 MS/s
    for r in report.results:
        truth = (demo._OFFSET_HS if r.high_speed else demo._OFFSET)[r.channel][r.gain_code]
        assert r.offset == pytest.approx(truth, abs=0.03)
        assert abs(r.residual) < 0.04
        assert r.previous == round(truth)
        assert abs(r.error_after) <= abs(r.error_before) + 1e-3
        assert 0.6 < r.noise < 0.9
    fractions = [f for f, _ in progress]
    assert fractions == sorted(fractions)
    assert (fractions[0], fractions[-1]) == (0.0, 1.0)
    assert not device.streaming
    assert report.connected_voltage("CH1") == 0.0

    before = device.calibration
    merged = report.merged(before)
    assert merged.source == "user"
    assert merged.offset["CH2"][10] == pytest.approx(8.68, abs=0.03)
    assert merged.offset_hs["CH1"][10] == pytest.approx(-9.45, abs=0.03)
    assert merged.gain == before.gain
    assert before.offset["CH2"][10] == 9.0
    # The merged calibration is what the next report calls "previous".
    device.calibration = merged
    again = OffsetCalibrator(device, averages=2, high_speed=False, verify=False).run()
    assert len(again.results) == 8
    assert max(abs(r.offset - r.previous) for r in again.results) < 0.1
    assert all(math.isnan(r.residual) for r in again.results)


def test_offset_calibration_rejects_connected_signals(device: DemoDevice) -> None:
    device.set_signal("CH2", "sine", frequency=50, amplitude=0.2)
    report = OffsetCalibrator(device, averages=2, verify=False).run()
    assert not report.ok
    good = {(r.channel, r.gain_code) for r in report.results if r.accepted}
    assert {("CH1", g) for g in RANGES} <= good
    assert ("CH2", 10) not in good
    assert ("CH2", 5) not in good
    assert any("CH2" in p and "not quiet" in p for p in report.problems)
    merged = report.merged(device.calibration)
    assert merged.offset["CH2"][10] == device.calibration.offset["CH2"][10]  # keeps the old value
    assert merged.offset["CH1"][10] != device.calibration.offset["CH1"][10]


def test_offset_calibration_rejects_voltage_and_overload(device: DemoDevice) -> None:
    connect(device, 0.3)
    report = OffsetCalibrator(device, averages=1, verify=False, high_speed=False).run()
    problems = {(r.channel, r.gain_code): r.problem for r in report.results}
    assert "0.2" in problems["CH1", 10] or "0.3" in problems["CH1", 10]
    assert "voltage" in problems["CH1", 10]
    connect(device, 4.0)
    report = OffsetCalibrator(device, averages=1, verify=False, high_speed=False).run()
    assert "overloaded" in {(r.channel, r.gain_code): r.problem for r in report.results}["CH2", 10]
    untouched = report.merged(device.calibration)
    assert untouched.source == "eeprom"


def test_small_forgotten_voltage_is_recognised(device: DemoDevice) -> None:
    device.set_signal("CH1", "dc", voltage=0.05)
    report = OffsetCalibrator(device, averages=2, verify=False, high_speed=False).run()
    assert report.ok  # each range on its own looks like an offset of up to 12 counts
    assert report.connected_voltage("CH1") == pytest.approx(0.05, abs=0.003)
    assert report.connected_voltage("CH2") == 0.0


def test_slow_drift_is_rejected(device: DemoDevice) -> None:
    device.set_signal("CH1", "ramp", frequency=0.5, amplitude=0.06, flyback=1e-3)
    report = OffsetCalibrator(device, averages=8, verify=False, high_speed=False).run()
    results = {(r.channel, r.gain_code): r for r in report.results}
    assert not results["CH1", 10].accepted
    assert results["CH2", 10].accepted


def true_offset(result: cal.OffsetResult) -> float:
    return (demo._OFFSET_HS if result.high_speed else demo._OFFSET)[result.channel][result.gain_code]


@pytest.mark.parametrize("volts", [0.07, 0.3], ids=["70 mV", "300 mV"])
@pytest.mark.parametrize("grounded_first", [False, True])
def test_input_that_changes_during_the_calibration(
    device: DemoDevice, grounded_first: bool, volts: float
) -> None:
    """A short circuit that comes late or falls off: at no moment may a wrong zero slip through."""
    steps = 16  # 4 ranges, 2 sample rates, 2 passes
    for change_at in range(1, steps):
        connect(device, 0.0 if grounded_first else volts)
        step = itertools.count()

        def progress(fraction: float, message: str, step=step, change_at=change_at) -> None:
            if next(step) == change_at:
                connect(device, volts if grounded_first else 0.0)

        report = OffsetCalibrator(device, averages=1, progress=progress).run()
        for channel in BOTH:
            results = [r for r in report.results if r.channel == channel]
            wrong = [r for r in results if abs(r.offset - true_offset(r)) > 1.0]
            assert all(math.isfinite(r.residual) for r in results)
            if any(r.accepted for r in wrong):
                # All ranges saw the same voltage twice; that is for the user to decide.
                assert report.connected_voltage(channel) == pytest.approx(volts, rel=0.05), change_at
        assert not report.ok and report.problems
        if volts == 0.07 and change_at < steps - 1:
            assert any("CH1: the input changed" in p for p in report.problems), change_at


def test_input_that_changes_within_a_range() -> None:
    bus = emulator.EmulatedBus(speed=10)
    ends = [math.inf]
    bus.add_device(
        state=protocol.FirmwareState.READY,
        noise_counts=0.5,
        signal=lambda channel, start, n, rate: np.where((start + np.arange(n)) / rate < ends[0], 0.07, 0.0),
    )
    scope = hantek.Hantek6022(backend=bus)
    scope.open()
    before = scope.calibration
    for seconds in (0.6, 1.4, 3.1):
        ends[0] = bus.now() + seconds
        report = OffsetCalibrator(scope, averages=5).run()
        assert not report.ok
        merged = report.merged(before)
        for channel in BOTH:
            for gain in RANGES:
                assert merged.offset[channel][gain] == pytest.approx(
                    emulator.DEFAULT_OFFSETS[channel][gain], abs=0.2
                )
    scope.close()


def test_slow_warming_up_is_tolerated(device: DemoDevice) -> None:
    """Less than one count from the first to the second pass is no change of the input."""
    step = itertools.count()

    def progress(fraction: float, message: str) -> None:
        connect(device, next(step) * 0.0002)  # 0.05 counts per step in the most sensitive range

    report = OffsetCalibrator(device, averages=1, progress=progress).run()
    assert report.ok
    assert max(abs(r.residual) for r in report.results) > 0.2


def test_noise_in_one_range_does_not_spoil_the_others(device: DemoDevice) -> None:
    device.set_signal("CH2", "sine", frequency=50, amplitude=0.1)
    report = OffsetCalibrator(device, averages=2).run()
    accepted = {r.gain_code: r.accepted for r in report.results if r.channel == "CH2"}
    assert accepted == {10: False, 5: False, 2: True, 1: True}
    assert all(r.accepted for r in report.results if r.channel == "CH1")


def test_calibration_can_be_cancelled() -> None:
    device = DemoDevice()  # real time: would take several seconds
    device.open()
    connect(device, 0.0)
    calibrator = OffsetCalibrator(device)
    timer = threading.Timer(0.2, calibrator.cancel)
    timer.start()
    with pytest.raises(CalibrationCancelled):
        calibrator.run()
    timer.join()
    assert not device.streaming
    device.close()


class _Silent(DemoDevice):
    """A device whose stream never delivers anything, or fails at once."""

    failure: DeviceError | None = None

    def start(self, on_data, on_error) -> None:
        if self.failure is not None:
            on_error(self.failure)


def test_device_problems_end_the_calibration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cal, "_NO_DATA_SECONDS", 0.1)
    device = _Silent()
    device.open()
    with pytest.raises(DeviceError, match="no data"):
        OffsetCalibrator(device).run()
    device.failure = DeviceError("The scope was unplugged.")
    with pytest.raises(DeviceError, match="unplugged"):
        GainCalibrator(device).measure(1, 4.0)


def test_windows_are_gapless() -> None:
    collector = cal._Collector(channels=1, window=100, count=2, skip=50)

    def feed(value: int, n: int, discontinuity: bool = False) -> None:
        collector.on_data(np.full((n, 1), value, np.uint8), discontinuity)

    feed(1, 50, True)  # skipped while the input settles
    feed(2, 60)
    feed(3, 99, True)  # a gap: the 60 samples before it do not count
    assert not collector.done.is_set()
    feed(4, 130)
    assert collector.done.is_set()
    feed(5, 1000)  # late data is ignored
    first, second = collector.histograms[0]
    assert (first[3], first[4], first.sum()) == (99, 1, 100)
    assert (second[4], second.sum()) == (100, 100)


def test_reading_statistics() -> None:
    random = np.random.default_rng(1)
    raw = np.clip(np.round(random.normal(130.4, 2.0, (4, 10_000))), 0, 255).astype(np.uint8)
    histograms = np.stack([np.bincount(w, minlength=256) for w in raw])
    reading = cal._Reading.from_histograms(histograms)
    assert reading.mean == pytest.approx(raw.mean())
    assert reading.noise == pytest.approx(raw.std())
    assert reading.drift == pytest.approx(np.ptp(raw.mean(axis=1)))
    assert reading.spread == pytest.approx(2 * 3.09 * 2.02, abs=1)
    assert not reading.clipped
    histograms[0, 255] += 10
    assert cal._Reading.from_histograms(histograms).clipped


# --------------------------------------------------------------------------------------
# Gain calibration
# --------------------------------------------------------------------------------------


def test_gain_calibration_finds_the_true_factors(device: DemoDevice) -> None:
    device.calibration = OffsetCalibrator(device, averages=3, verify=False).run().merged(Calibration())
    calibrator = GainCalibrator(device)
    for gain, volts in cal.REFERENCE_VOLTS.items():
        sign = -1 if gain == 2 else 1
        connect(device, sign * volts)
        results = calibrator.measure(gain, sign * volts)
        assert [r.channel for r in results] == ["CH1", "CH2"]
        for r in results:
            assert r.accepted, r.problem
            assert r.gain == pytest.approx(demo._GAIN[r.channel][gain], abs=0.0015)
            assert r.previous == 1.0
            assert r.reading == pytest.approx(sign * volts / r.gain, rel=1e-3)
    merged = calibrator.merged()
    assert merged.gain["CH2"][10] == pytest.approx(1.036, abs=0.0015)
    assert merged.offset == device.calibration.offset
    assert merged.source == "user"
    assert calibrator.merged(example()).offset == example().offset


def test_gain_calibration_rejects_wrong_references(device: DemoDevice) -> None:
    calibrator = GainCalibrator(device, averages=1)
    connect(device, 4.0)
    assert "too high" in calibrator.measure(10, 4.0, channels=("CH1",))[0].problem
    assert "instead of 2 V" in calibrator.measure(1, 2.0, channels=("CH1",))[0].problem
    assert "instead of -4 V" in calibrator.measure(1, -4.0, channels=("CH1",))[0].problem
    connect(device, 0.4)
    assert "too small" in calibrator.measure(1, 0.4, channels=("CH2",))[0].problem
    device.set_signal("CH1", "sine", offset=3.5, amplitude=1)
    assert "not stable" in calibrator.measure(1, 3.5, channels=("CH1",))[0].problem
    assert calibrator.merged().source == "eeprom"  # nothing was accepted
    connect(device, 0.0)
    calibrator.measure(5, 0.8)
    assert calibrator.merged().gain == device.calibration.gain
    for gain, volts in ((3, 1.0), (1, 0.0), (1, math.nan)):
        with pytest.raises(ValueError):
            calibrator.measure(gain, volts)


# --------------------------------------------------------------------------------------
# EEPROM
# --------------------------------------------------------------------------------------


def test_eeprom_write_backup_and_restore(device: DemoDevice, tmp_path: Path) -> None:
    store = CalibrationStore(tmp_path)
    original = device.read_eeprom(0, 256)
    wanted = OffsetCalibrator(device, averages=2, verify=False).run().merged(device.calibration)
    backup = write_to_eeprom(device, wanted, store)
    assert backup.read_bytes() == original
    assert store.eeprom_backups(device.info.serial) == [backup]
    image = device.read_eeprom(0, 256)
    assert image[:8] == original[:8]
    assert image[88:] == original[88:]
    stored = protocol.decode_calibration(image)
    assert same(stored, wanted, 0.0021)
    assert stored.offset_hs["CH1"][5] == pytest.approx(wanted.offset_hs["CH1"][5], abs=0.0021)
    device.close()
    device.open()
    assert same(device.calibration, stored)

    restored = restore_eeprom(device, backup)
    assert device.read_eeprom(0, 256) == original
    assert restored.offset["CH1"][10] == -6.0


def test_eeprom_write_refuses_bad_values_and_devices(device: DemoDevice, tmp_path: Path) -> None:
    store = CalibrationStore(tmp_path)
    original = device.read_eeprom(0, 256)
    bad = example()
    bad.gain["CH1"][1] = 1.4
    with pytest.raises(DeviceError, match="cannot be stored"):
        write_to_eeprom(device, bad, store)
    assert device.read_eeprom(0, 256) == original
    assert store.eeprom_backups(device.info.serial) == []

    wrong = tmp_path / "note.bin"
    wrong.write_bytes(b"hello")
    with pytest.raises(DeviceError, match="not an EEPROM backup"):
        restore_eeprom(device, wrong)

    device._eeprom[0] = 0xFF  # the firmware does not report a failed read
    with pytest.raises(DeviceError, match="could not be read"):
        write_to_eeprom(device, example(), store)


def test_eeprom_write_is_verified(
    device: DemoDevice, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(device, "write_eeprom", lambda offset, data: None)
    with pytest.raises(DeviceError, match="did not store") as failure:
        write_to_eeprom(device, example(), CalibrationStore(tmp_path))
    assert "is saved in" in failure.value.hint


def test_calibrated_readings_are_right_in_every_range(device: DemoDevice) -> None:
    """The whole way: calibrate, apply, then measure a voltage that was not used before."""
    device.calibration = OffsetCalibrator(device, averages=3).run().merged(device.calibration)
    for gain, full_scale in RANGES.items():
        value = 0.37 * full_scale
        connect(device, value)
        readings = GainCalibrator(device, averages=2)._measure(
            DeviceConfig(100e3, BOTH, range_ch1=gain, range_ch2=gain), 2, 0.0
        )
        for channel in BOTH:
            counts = readings[channel].mean - device.calibration.zero(channel, gain, 100e3)
            volts = counts * device.calibration.volts_per_count(channel, gain)
            assert volts == pytest.approx(value, rel=2.5e-3)


def test_calibration_through_the_usb_driver(tmp_path: Path) -> None:
    """The same procedure on the real driver with an emulated scope."""
    level = {"volts": 0.0}
    offsets = {"CH1": {1: 1.4, 2: -0.7, 5: 3.3, 10: -4.6}, "CH2": {1: -2.8, 2: 1.2, 5: -2.1, 10: 5.3}}
    errors = {"CH1": {1: 1.05, 2: 0.97, 5: 1.0, 10: 1.08}, "CH2": {1: 0.94, 2: 1.0, 5: 1.03, 10: 0.99}}
    bus = emulator.EmulatedBus(speed=10)
    bus.add_device(
        signal=lambda channel, start, n, rate: np.full(n, level["volts"]),
        offsets=offsets,
        gain_errors=errors,
        noise_counts=0.7,
    )
    scope = hantek.Hantek6022(backend=bus)
    scope.open()
    try:
        report = OffsetCalibrator(scope, averages=2).run()
        assert report.ok, report.problems
        assert any(r.high_speed for r in report.results)
        for r in report.results:
            assert r.offset == pytest.approx(offsets[r.channel][r.gain_code], abs=0.05)
        calibrator = GainCalibrator(scope, report.merged(scope.calibration), averages=2)
        for gain, volts in cal.REFERENCE_VOLTS.items():
            level["volts"] = volts
            for r in calibrator.measure(gain, volts):
                assert r.gain == pytest.approx(1 / errors[r.channel][gain], abs=0.002)
        write_to_eeprom(scope, calibrator.merged(), CalibrationStore(tmp_path))
        stored = protocol.decode_calibration(scope.read_eeprom(0, 256))
        assert same(stored, calibrator.merged(), 0.0021)
    finally:
        scope.close()
