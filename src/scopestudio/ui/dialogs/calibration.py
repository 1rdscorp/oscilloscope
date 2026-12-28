# SPDX-License-Identifier: GPL-3.0-or-later
"""Guided calibration of zero and gain, and what can be done with the result.

The acquisition is stopped while the window is open, because calibrating needs the scope alone.  All
measuring runs on a worker thread through ``engine.call_device``.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QHideEvent, QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from scopestudio.core.units import format_si
from scopestudio.device import protocol
from scopestudio.device.base import (
    COUNTS_PER_VOLT,
    RANGES,
    Calibration,
    DeviceConfig,
    DeviceError,
    ScopeDevice,
)
from scopestudio.device.calibration import (
    CHANNELS,
    MAX_OFFSET,
    REFERENCE_VOLTS,
    CalibrationCancelled,
    CalibrationStore,
    GainCalibrator,
    GainResult,
    OffsetCalibrator,
    OffsetReport,
    from_openhantek_ini,
    openhantek_file_name,
    restore_eeprom,
    to_openhantek_ini,
    write_to_eeprom,
)
from scopestudio.io import paths
from scopestudio.io.paths import FileError
from scopestudio.ui import theme
from scopestudio.ui.dialogs.help import Dialog, Notice, label, scrolled
from scopestudio.ui.docks.common import row_height
from scopestudio.ui.files import ask_open_path, ask_save_path, remember_folder
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    Lamp,
    NumberField,
    Segmented,
    action_button,
    set_role,
)

log = logging.getLogger(__name__)

_GAINS = tuple(sorted(RANGES, reverse=True))  # most sensitive range first
_LIVE_INTERVAL = 600  # ms between two looks at the inputs
_LIVE_RATE = 100e3
_LIVE_SAMPLES = 5000  # 50 ms, at least two periods of hum
_LIVE_SETTLE = 2000
_QUIET_COUNTS = 10.0
_MEASURE_TIMEOUT = 180.0  # s


def range_text(gain: int) -> str:
    return f"±{RANGES[gain]:g} V"


def millivolts(volts: float) -> str:
    """Fixed unit and decimals, so that columns can be compared at a glance."""
    return f"{volts * 1000:+.2f} mV" if math.isfinite(volts) else "-"


# --------------------------------------------------------------------------------------
# Live check of the inputs
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class InputReading:
    """What an input shows in the most sensitive range."""

    volts: float  # with the calibration in use
    offset: float  # ADC counts from the middle, without any calibration
    peak_peak: float  # V
    overloaded: bool

    @property
    def shorted(self) -> bool:
        """Small and quiet enough to be the zero error of the scope."""
        scale = COUNTS_PER_VOLT[_GAINS[0]]
        return (
            not self.overloaded and abs(self.offset) <= MAX_OFFSET and self.peak_peak * scale <= _QUIET_COUNTS
        )

    @property
    def text(self) -> str:
        if self.overloaded:
            return f"more than {RANGES[_GAINS[0]]:g} V: something is connected"
        values = f"{millivolts(self.volts)}, noise {format_si(self.peak_peak, 'V', 2)} peak-peak"
        return f"{values}: {'ready' if self.shorted else 'not connected to ground'}"


def read_inputs(device: ScopeDevice) -> dict[str, InputReading]:
    """Look at both inputs for 50 ms.  Raises DeviceError if the scope delivers nothing."""
    gain = _GAINS[0]
    device.configure(DeviceConfig(_LIVE_RATE, CHANNELS, range_ch1=gain, range_ch2=gain))
    parts: list[np.ndarray] = []
    errors: list[DeviceError] = []
    done = threading.Event()
    wanted = _LIVE_SETTLE + _LIVE_SAMPLES

    def on_data(samples: np.ndarray, _discontinuity: bool) -> None:
        if not done.is_set():
            parts.append(samples.copy())
            if sum(len(p) for p in parts) >= wanted:
                done.set()

    def on_error(error: DeviceError) -> None:
        errors.append(error)
        done.set()

    device.start(on_data, on_error)
    try:
        finished = done.wait(3.0)
    finally:
        device.stop()
    if errors:
        raise errors[0]
    if not finished:
        raise DeviceError("The scope delivers no data.", "Unplug it, plug it in and open this window again.")
    raw = np.concatenate(parts)[_LIVE_SETTLE:wanted].astype(np.float64)
    result = {}
    for column, channel in enumerate(CHANNELS):
        codes = raw[:, column]
        low, high = np.percentile(codes, (0.1, 99.9))
        mean = float(codes.mean())
        zero = device.calibration.zero(channel, gain, _LIVE_RATE)
        result[channel] = InputReading(
            volts=(mean - zero) * device.calibration.volts_per_count(channel, gain),
            offset=mean - 128.0,
            peak_peak=float(high - low) / COUNTS_PER_VOLT[gain],
            overloaded=bool(np.mean((codes == 0) | (codes == 255)) > 1e-3),
        )
    return result


# --------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------


def make_table(headers: list[str], name: str) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setAccessibleName(name)
    table.verticalHeader().hide()
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    table.setAlternatingRowColors(True)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    for column, title in enumerate(headers):  # like the cells below, see fill_table()
        words = column == 0 or title == "Result"
        side = Qt.AlignmentFlag.AlignLeft if words else Qt.AlignmentFlag.AlignRight
        table.horizontalHeaderItem(column).setTextAlignment(side | Qt.AlignmentFlag.AlignVCenter)
    header.setSectionResizeMode(len(headers) - 1, QHeaderView.ResizeMode.Stretch)
    return table


def fill_table(table: QTableWidget, rows: list[list[str]], *, fit: bool = False) -> None:
    """Names in the first column, numbers right-aligned in fixed pitch, remarks starting with a sign.

    ``fit`` makes the table as high as its rows.
    """
    table.setRowCount(len(rows))
    mono = theme.mono_font()
    for r, cells in enumerate(rows):
        for c, text in enumerate(cells):
            item = QTableWidgetItem(text)
            item.setToolTip(text)
            if c and text[:1] not in ("✓", "!"):
                item.setFont(mono)
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            table.setItem(r, c, item)
    height = row_height(table)
    for r in range(len(rows)):
        table.setRowHeight(r, height)
    if fit:
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setFixedHeight(height * len(rows) + table.horizontalHeader().sizeHint().height() + 4)


class _Page(QWidget):
    title = ""

    def __init__(self, wizard: CalibrationWizard) -> None:
        super().__init__()
        self.wizard = wizard
        self.column = QVBoxLayout(self)
        self.column.setContentsMargins(16, 0, 12, 0)
        self.column.setSpacing(12)
        self.column.addWidget(label(self.title, "heading"))
        self.build()

    def build(self) -> None:
        raise NotImplementedError

    def activated(self) -> None:
        """The page becomes visible."""

    def set_busy(self, busy: bool) -> None:
        """A measurement or an access to the scope begins or ends."""


class OverviewPage(_Page):
    title = "Calibration"

    def build(self) -> None:
        self.column.addWidget(
            label(
                "The inputs of this scope show a few millivolts when nothing is connected, and their gain may be "
                "wrong by some percent. Calibration measures both and corrects them by calculation."
            )
        )
        steps = label(
            '<ol style="margin-left:-20px"><li><b>Zero</b> needs no tools and takes about ten seconds. Do this '
            "first.</li><li><b>Gain</b> is optional and needs a DC voltage that you know exactly.</li>"
            "<li><b>Store</b> writes the result into the scope, if you want that, and exchanges it with "
            "OpenHantek.</li></ol>"
        )
        self.column.addWidget(steps)
        self.column.addWidget(label("Let the scope warm up for 15 minutes before you begin.", "dim"))
        self.source = label("")
        self.column.addWidget(self.source)
        self.table = make_table(
            ["Range", "CH1 zero", "CH1 gain", "CH2 zero", "CH2 gain"], "Calibration in use"
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.column.addWidget(self.table)
        self.column.addStretch(1)

    def activated(self) -> None:
        device = self.wizard.device
        self.table.setVisible(device is not None)
        if device is None:
            self.source.setText("No oscilloscope is connected. Connect one, then open this window again.")
            return
        calibration = device.calibration
        names = {
            "default": "No calibration was found. Nominal values are in use:",
            "eeprom": "The factory values from the memory of the scope are in use:",
            "file": "Your own calibration, stored on this PC, is in use:",
            "user": "Your own calibration, stored on this PC, is in use:",
        }
        self.source.setText(names.get(calibration.source, "In use:"))
        rows = []
        for gain in _GAINS:
            row = [range_text(gain)]
            for channel in CHANNELS:
                row.append(millivolts(calibration.offset[channel][gain] / COUNTS_PER_VOLT[gain]))
                row.append(f"{(calibration.gain[channel][gain] - 1) * 100:+.2f} %")
            rows.append(row)
        fill_table(self.table, rows, fit=True)


class ZeroPage(_Page):
    title = "Zero"

    def build(self) -> None:
        self.report: OffsetReport | None = None
        self._calibrator: OffsetCalibrator | None = None
        self._looking = False
        self.column.addWidget(
            label(
                "Connect <b>both</b> inputs to ground: plug shorting caps onto the BNC sockets, or plug in the probes "
                "and clip each ground clip to the tip of its own probe."
            )
        )
        self.simulate = QCheckBox("Short the inputs of the demo device")
        self.simulate.setToolTip("The demo device has no real inputs. This switches its signals off")
        self.simulate.toggled.connect(lambda on: self.wizard.simulate_voltage(0.0 if on else None))
        self.column.addWidget(self.simulate)
        self.column.addLayout(self._make_live())
        row = QHBoxLayout()
        self.start_button = action_button(
            "Measure zero",
            "Measures all ranges of both channels, about ten seconds",
            self.start,
            emphasis="primary",
        )
        self.cancel_button = action_button("Cancel", "Stop the measurement. Nothing is changed", self.cancel)
        self.cancel_button.hide()
        self.step = label("", "dim", wrap=False)
        row.addWidget(self.start_button)
        row.addWidget(self.cancel_button)
        row.addWidget(self.step)
        row.addStretch(1)
        self.column.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setAccessibleName("Progress of the measurement")
        self.progress.hide()
        self.column.addWidget(self.progress)
        self.table = make_table(["Channel and range", "Before", "After", "Noise", "Result"], "Zero error")
        self.table.setToolTip("Reading with the inputs at ground, with the old and with the new calibration")
        self.table.hide()
        self.column.addWidget(self.table, 1)
        self.confirm = QCheckBox("The inputs really are connected to ground. Use the values.")
        self.confirm.setToolTip("Only tick this if you have checked the connections")
        self.confirm.toggled.connect(lambda _: self._update_apply())
        self.confirm.hide()
        self.column.addWidget(self.confirm)
        self.apply_button = action_button(
            "Use these values",
            "Correct the zero from now on and remember it for this scope",
            self.apply,
            emphasis="primary",
        )
        self.apply_button.hide()
        self.column.addWidget(self.apply_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.column.addStretch(0)
        self._timer = QTimer(self, interval=_LIVE_INTERVAL)
        self._timer.timeout.connect(self._look)

    def _make_live(self) -> QGridLayout:
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        self.lamps: dict[str, Lamp] = {}
        self.readings: dict[str, QLabel] = {}
        for row, channel in enumerate(CHANNELS):
            self.lamps[channel] = Lamp("Green: ready. Yellow: not at ground")
            self.lamps[channel].set_color(theme.current().dim)
            self.readings[channel] = label("looking…")
            self.readings[channel].setAccessibleName(f"{channel} now")
            grid.addWidget(self.lamps[channel], row, 0)
            grid.addWidget(label(f"<b>{channel}</b>", wrap=False), row, 1)
            grid.addWidget(self.readings[channel], row, 2)
        grid.setColumnStretch(2, 1)
        return grid

    # -- live check --------------------------------------------------------------------

    def activated(self) -> None:
        self.simulate.setVisible(self.wizard.is_demo)
        if self.wizard.is_demo:
            self.simulate.setChecked(True)
            self.wizard.simulate_voltage(0.0)
        self._timer.start()
        self._look()

    def hideEvent(self, event: QHideEvent) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def _look(self) -> None:
        if self._looking or self.wizard.busy or self.wizard.device is None:
            return
        self._looking = True
        self.wizard.on_device(read_inputs, self._show_readings, self._look_failed)

    def _show_readings(self, readings: dict[str, InputReading]) -> None:
        self._looking = False
        t = theme.current()
        for channel, reading in readings.items():
            self.readings[channel].setText(reading.text)
            self.lamps[channel].set_color(t.ok if reading.shorted else t.warn)

    def _look_failed(self, error: Exception) -> None:
        self._looking = False
        for channel in CHANNELS:
            self.readings[channel].setText(str(error))
            self.lamps[channel].set_color(theme.current().error)

    # -- measuring ---------------------------------------------------------------------

    def start(self) -> None:
        if self.wizard.busy or self.wizard.device is None:
            return
        self.report = None
        self.table.hide()
        self.confirm.hide()
        self.apply_button.hide()
        self.wizard.begin(self.cancel)

        def work(device: ScopeDevice) -> OffsetReport:
            self._calibrator = OffsetCalibrator(device, progress=self.wizard.progressed.emit)
            return self._calibrator.run()

        self.wizard.on_device(work, self._finished, self._failed)

    def cancel(self) -> None:
        if self._calibrator is not None:
            self._calibrator.cancel()

    def show_progress(self, fraction: float, text: str) -> None:
        self.progress.setValue(round(fraction * 1000))
        self.step.setText(text)

    def _finished(self, report: OffsetReport) -> None:
        self.wizard.end()
        self.report = report
        fill_table(self.table, [_zero_row(r) for r in report.results])
        self.table.show()
        suspects = {c: report.connected_voltage(c) for c in CHANNELS}
        suspects = {c: v for c, v in suspects.items() if v}
        accepted = sum(r.accepted for r in report.results)
        self.confirm.setChecked(False)
        self.confirm.setVisible(bool(suspects) and accepted > 0)
        self.apply_button.setVisible(accepted > 0)
        notice = self.wizard.notice
        if report.problems:
            title = "Some ranges could not be measured." if accepted else "The zero could not be measured."
            notice.show_message("warn", title, "\n".join(report.problems[:3]))
        elif suspects:
            values = " and ".join(f"{c} shows {format_si(v, 'V', 2)}" for c, v in suspects.items())
            notice.show_message(
                "warn", f"{values} in every range.",
                "That looks like a small voltage at the input, not like an error of the scope. Check the ground "
                "connection and measure again, or confirm that it is right.",
            )  # fmt: skip
        else:
            notice.show_message(
                "ok", "All ranges were measured.", "Press Use these values to correct the zero."
            )
        self._update_apply()

    def _failed(self, error: Exception) -> None:
        self.wizard.end()
        if isinstance(error, CalibrationCancelled):
            self.wizard.notice.show_message("info", "The measurement was cancelled. Nothing was changed.")
        else:
            self.wizard.notice.show_error(error)

    def _update_apply(self) -> None:
        self.apply_button.setEnabled(
            self.report is not None and (self.confirm.isHidden() or self.confirm.isChecked())
        )

    def apply(self) -> None:
        device = self.wizard.device
        if self.report is None or device is None:
            return
        if self.wizard.use(self.report.merged(device.calibration)):
            self.apply_button.setEnabled(False)
            self.wizard.notice.show_message(
                "ok", "The zero is corrected from now on.", "Go on with Gain, or finish here."
            )

    def set_busy(self, busy: bool) -> None:
        self.start_button.setEnabled(not busy)
        self.simulate.setEnabled(not busy)
        self.cancel_button.setVisible(busy)
        self.progress.setVisible(busy)
        self.progress.setValue(0)
        self.step.clear()


def _zero_row(result: Any) -> list[str]:
    speed = " at 30 MS/s" if result.high_speed else ""
    noise = result.noise / COUNTS_PER_VOLT[result.gain_code]
    return [
        f"{result.channel}, {range_text(result.gain_code)}{speed}",
        millivolts(result.error_before),
        millivolts(result.error_after),
        millivolts(noise).lstrip("+"),
        "✓ good" if result.accepted else "! not used",
    ]


class GainPage(_Page):
    title = "Gain (optional)"

    def build(self) -> None:
        self._calibrator: GainCalibrator | None = None
        self.column.addWidget(
            label(
                "Connect a steady DC voltage directly to the inputs, without a ×10 probe. Measure it at the same time "
                "with a good multimeter and type its value. Each range has its own suggestion; you can leave ranges "
                "out. Measure the zero first."
            )
        )
        self.simulate = QCheckBox("Let the demo device produce the voltage")
        self.simulate.setToolTip("The demo device has no real inputs. It gives exactly the typed voltage")
        self.column.addWidget(self.simulate)
        self.channels = Segmented([("both", "Both channels"), ("CH1", "CH1"), ("CH2", "CH2")])
        self.channels.set_data("both")
        self.channels.setToolTip("Channels that the voltage is connected to")
        self._chosen = "both"
        self.channels.picked.connect(self._channels_picked)
        self.column.addWidget(self.channels)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        for column, title in enumerate(("Range", "Voltage", "", "CH1", "CH2")):
            grid.addWidget(label(title, "dim", wrap=False), 0, column)
        self.fields: dict[int, NumberField] = {}
        self.buttons: dict[int, QPushButton] = {}
        self.results: dict[tuple[str, int], QLabel] = {}
        for row, gain in enumerate(_GAINS, 1):
            self._add_range(grid, row, gain)
        grid.setColumnStretch(3, 1)
        grid.setColumnStretch(4, 1)
        self.column.addLayout(grid)
        self.apply_button = action_button(
            "Use these values",
            "Correct the gain from now on and remember it for this scope",
            self.apply,
            emphasis="primary",
        )
        self.apply_button.setEnabled(False)
        self.column.addWidget(self.apply_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.column.addStretch(1)

    def _add_range(self, grid: QGridLayout, row: int, gain: int) -> None:
        full = RANGES[gain]
        field = self.fields[gain] = NumberField("V", -full, full, digits=6)
        field.setValue(REFERENCE_VOLTS[gain])
        field.setAccessibleName(f"Voltage for the {range_text(gain)} range")
        field.setToolTip(
            f"Voltage at the input according to your multimeter. Best about {REFERENCE_VOLTS[gain]:g} V, "
            f"at most {full:g} V"
        )
        button = self.buttons[gain] = action_button(
            "Measure", f"Measure the {range_text(gain)} range, about one second", partial(self.measure, gain)
        )
        button.setAccessibleName(f"Measure the {range_text(gain)} range")
        grid.addWidget(label(range_text(gain), wrap=False), row, 0)
        grid.addWidget(field, row, 1)
        grid.addWidget(button, row, 2)
        for column, channel in enumerate(CHANNELS, 3):
            result = self.results[channel, gain] = label("not measured", "dim")
            result.setAccessibleName(f"{channel}, {range_text(gain)}")
            grid.addWidget(result, row, column)

    def activated(self) -> None:
        self.simulate.setVisible(self.wizard.is_demo)
        self.simulate.setChecked(self.wizard.is_demo)
        self.set_busy(self.wizard.busy)

    def _channels_picked(self, choice: str) -> None:
        self._chosen = choice

    def measure(self, gain: int, *_: object) -> None:
        device = self.wizard.device
        if self.wizard.busy or device is None:
            return
        if self._calibrator is None:
            self._calibrator = GainCalibrator(device)
        calibrator, volts = self._calibrator, self.fields[gain].value()
        channels = CHANNELS if self._chosen == "both" else (self._chosen,)
        if self.simulate.isVisible() and self.simulate.isChecked():
            self.wizard.simulate_voltage(volts)
        self.wizard.begin(calibrator.cancel)
        self.wizard.notice.show_message("info", f"Measuring the {range_text(gain)} range…")
        self.wizard.on_device(
            lambda _: calibrator.measure(gain, volts, channels), self._finished, self._failed
        )

    def _finished(self, results: list[GainResult]) -> None:
        self.wizard.end()
        problems = []
        for result in results:
            text = self.results[result.channel, result.gain_code]
            if result.accepted:
                text.setText(f"✓ read {result.reading:.4g} V, gain {(result.gain - 1) * 100:+.2f}\u00a0%")
                set_role(text, "")
            else:
                problems.append(result.problem)
                text.setText("! not used")
                set_role(text, "warn")
        accepted = any(r.accepted for r in self._calibrator.results.values())
        self.apply_button.setEnabled(accepted)
        if problems:
            self.wizard.notice.show_message("warn", "This range was not accepted.", "\n".join(problems))
        else:
            self.wizard.notice.show_message(
                "ok", "Measured.", "Go on with the next range, or press Use these values."
            )

    def _failed(self, error: Exception) -> None:
        self.wizard.end()
        self.wizard.notice.show_error(error)

    def apply(self) -> None:
        device = self.wizard.device
        if self._calibrator is None or device is None:
            return
        if self.wizard.use(self._calibrator.merged(device.calibration)):
            self._calibrator = None
            self.apply_button.setEnabled(False)
            self.wizard.notice.show_message("ok", "The gain is corrected from now on.")

    def set_busy(self, busy: bool) -> None:
        for widget in (*self.buttons.values(), *self.fields.values(), self.channels, self.simulate):
            widget.setEnabled(not busy and self.wizard.device is not None)


class StorePage(_Page):
    title = "Store and exchange"

    def build(self) -> None:
        self.file_text = label("")
        self.undo_button = action_button("Take back", "Use the calibration before the last change", self.undo)
        self.factory_button = action_button(
            "Factory values", "Forget your calibration and use the values in the scope", self.use_factory
        )
        self._section("On this PC", self.file_text, self.undo_button, self.factory_button)
        self.eeprom_text = label(
            "The scope has a small memory for calibration values. Other programs such as OpenHantek read it too, "
            "and it moves with the scope to another PC. The old content is saved in a file on this PC before "
            "anything is written. If the USB cable is pulled during this second, the calibration in the memory may be "
            "damaged; the backup brings it back."
        )
        self.consent = QCheckBox("I want to replace the calibration in the memory of the scope")
        self.consent.setToolTip("Needed before anything is written")
        self.consent.toggled.connect(lambda _: self._update())
        self.write_button = action_button(
            "Write to the scope", "Save a backup, write, and read back", self.write
        )
        self.backups = ComboBox()
        self.backups.setToolTip("Backups of the memory of this scope, newest first")
        self.backups.setAccessibleName("Backups of the memory")
        self.restore_button = action_button("Restore", "Write this backup into the scope", self.restore)
        row = QHBoxLayout()
        row.addWidget(self.write_button)
        row.addSpacing(16)
        self.backup_label = label("Backup", wrap=False)
        row.addWidget(self.backup_label)
        row.addWidget(self.backups)
        row.addWidget(self.restore_button)
        row.addStretch(1)
        self._section("In the scope", self.eeprom_text)
        self.column.addWidget(self.consent)
        self.column.addLayout(row)
        self.import_button = action_button(
            "Import…", "Read a calibration file of OpenHantek", self.import_file
        )
        self.export_button = action_button(
            "Export…", "Write a calibration file for OpenHantek", self.export_file
        )
        text = label(
            "OpenHantek6022 keeps its calibration in a file named after the scope. You can take over its values, or "
            "give it yours."
        )
        self._section("OpenHantek", text, self.import_button, self.export_button)
        self.column.addStretch(1)

    def _section(self, title: str, text: QLabel, *buttons: QPushButton) -> None:
        self.column.addWidget(label(f"<b>{title}</b>"))
        self.column.addWidget(text)
        if buttons:
            row = QHBoxLayout()
            for button in buttons:
                row.addWidget(button)
            row.addStretch(1)
            self.column.addLayout(row)

    # -- state -------------------------------------------------------------------------

    def activated(self) -> None:
        device = self.wizard.device
        if device is None:
            self.file_text.setText("No oscilloscope is connected.")
            self._update()
            return
        store, serial = self.wizard.store, device.info.serial
        path = store.path(serial)
        if path.exists():
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))
            self.file_text.setText(f"Your calibration of this scope was saved on {when} in {path}.")
        else:
            self.file_text.setText("There is no calibration of your own for this scope yet.")
        backups = list(reversed(store.eeprom_backups(serial)))
        self.backups.set_items(
            [(p, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))) for p in backups]
        )
        if backups:
            self.backups.setCurrentIndex(0)
        self._update()

    def _update(self) -> None:
        device, idle = self.wizard.device, not self.wizard.busy
        ready = idle and device is not None
        eeprom = ready and device.capabilities.eeprom
        own = device is not None and self.wizard.store.path(device.info.serial).exists()
        before = (
            device is not None and self.wizard.store.path(device.info.serial).with_suffix(".bak").exists()
        )
        self.undo_button.setEnabled(ready and before)
        self.factory_button.setEnabled(eeprom and own)
        self.consent.setEnabled(eeprom)
        self.write_button.setEnabled(eeprom and self.consent.isChecked())
        has_backup = self.backups.count() > 0
        for widget in (self.backup_label, self.backups, self.restore_button):
            widget.setVisible(has_backup)
        self.restore_button.setEnabled(eeprom and self.consent.isChecked())
        self.import_button.setEnabled(ready)
        self.export_button.setEnabled(ready)

    def set_busy(self, busy: bool) -> None:
        self._update()

    def _run(self, text: str, work: Callable[[ScopeDevice], Any], done: Callable[[Any], None]) -> None:
        self.wizard.begin(None)
        self.wizard.notice.show_message("info", text)

        def finished(outcome: Any) -> None:
            self.wizard.end()
            done(outcome)
            self.activated()

        def failed(error: Exception) -> None:
            self.wizard.end()
            self.wizard.notice.show_error(error)
            self.activated()

        self.wizard.on_device(work, finished, failed)

    # -- this PC -----------------------------------------------------------------------

    def undo(self) -> None:
        device = self.wizard.device
        assert device is not None
        calibration = self.wizard.store.undo(device.info.serial)
        if calibration is None:
            self.wizard.notice.show_message("warn", "The previous calibration cannot be read.")
        else:
            self.wizard.use(calibration, save=False)
            self.wizard.notice.show_message(
                "ok",
                "The previous calibration is in use.",
                "Press Take back again to return to the newer one.",
            )
        self.activated()

    def use_factory(self) -> None:
        question = "Forget your calibration of this scope and use the values in its memory?"
        if not _confirm(self, "Factory values", question):
            return
        device = self.wizard.device
        assert device is not None

        def done(calibration: Calibration) -> None:
            self.wizard.store.delete(device.info.serial)
            self.wizard.use(calibration, save=False)
            self.wizard.notice.show_message("ok", "The values in the memory of the scope are in use.")

        self._run("Reading the memory of the scope…", _read_factory, done)

    # -- EEPROM ------------------------------------------------------------------------

    def write(self) -> None:
        store = self.wizard.store

        def done(backup: Path) -> None:
            self.consent.setChecked(False)
            self.wizard.notice.show_message(
                "ok", "The calibration is stored in the scope and was read back correctly.",
                f"The old content is saved as {backup.name}.",
            )  # fmt: skip

        self._run(
            "Writing to the scope. Do not unplug it…",
            lambda device: write_to_eeprom(device, device.calibration, store),
            done,
        )

    def restore(self) -> None:
        path, device = self.backups.currentData(), self.wizard.device
        if path is None or device is None:
            return

        def done(calibration: Calibration) -> None:
            self.consent.setChecked(False)
            self.wizard.store.delete(device.info.serial)
            self.wizard.use(calibration, save=False)
            self.wizard.notice.show_message(
                "ok", "The backup is in the scope again, and its values are in use."
            )

        self._run("Writing to the scope. Do not unplug it…", lambda d: restore_eeprom(d, path), done)

    # -- OpenHantek --------------------------------------------------------------------

    def import_file(self) -> None:
        path = ask_open_path(
            self.wizard.state, self, "Import a calibration of OpenHantek",
            "OpenHantek calibration (*.ini);;All files (*)",
        )  # fmt: skip
        if path is not None:
            self.import_from(path)

    def import_from(self, path: Path) -> None:
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as error:
            self.wizard.notice.show_error(paths.read_error(path, error))
            return

        def done(factory: Calibration) -> None:
            try:
                calibration = from_openhantek_ini(text, factory)
            except ValueError as error:
                self.wizard.notice.show_message("error", str(error), "Nothing was changed.")
                return
            if self.wizard.use(calibration):
                self.wizard.notice.show_message("ok", f"The values of {path.name} are in use.")

        # Files of OpenHantek may be relative to the values in the memory.
        self._run("Reading the memory of the scope…", _read_factory, done)

    def export_file(self) -> None:
        device = self.wizard.device
        assert device is not None
        name = openhantek_file_name(device.info.serial)
        path = ask_save_path(
            self.wizard.state, self, "Export for OpenHantek", name, "OpenHantek calibration (*.ini)"
        )
        if path is not None:
            self.export_to(path)

    def export_to(self, path: Path) -> None:
        device = self.wizard.device
        assert device is not None
        try:
            paths.write_text(path, to_openhantek_ini(device.calibration))
        except FileError as error:
            self.wizard.notice.show_error(error)
            return
        remember_folder(self.wizard.state, path)
        self.wizard.notice.show_message(
            "ok", f"{path.name} is saved.",
            r"OpenHantek looks for it in %APPDATA%\OpenHantek, on Linux in ~/.config/OpenHantek.",
        )  # fmt: skip


def _read_factory(device: ScopeDevice) -> Calibration:
    if not device.capabilities.eeprom:
        return Calibration()
    return protocol.decode_calibration(device.read_eeprom(0, protocol.EEPROM_SIZE))


def _confirm(parent: QWidget, title: str, question: str) -> bool:
    buttons = QMessageBox.StandardButton
    return QMessageBox.question(parent, title, question, buttons.Yes | buttons.No, buttons.No) == buttons.Yes


# --------------------------------------------------------------------------------------
# Wizard
# --------------------------------------------------------------------------------------


class CalibrationWizard(Dialog):
    """Steps on the left, one page each.  ``page`` is "overview", "zero", "gain" or "store"."""

    help_anchor = "calibration"
    calibrated = Signal()  # new values are in use
    progressed = Signal(float, str)  # from the worker thread

    PAGES: dict[str, type[_Page]] = {
        "overview": OverviewPage,
        "zero": ZeroPage,
        "gain": GainPage,
        "store": StorePage,
    }

    def __init__(self, state: AppState, parent: QWidget | None = None, *, page: str = "overview") -> None:
        super().__init__(state, "Calibration", (860, 620), parent)
        self.setModal(True)  # nothing else may use the scope meanwhile
        self.busy = False
        self.store = CalibrationStore(paths.calibration_dir())
        self._cancel: Callable[[], None] | None = None
        self._closing = False
        self._was_running: bool | None = None
        self._demo_signals: Any = None  # to restore
        self.notice = Notice()
        self.steps = QListWidget()
        self.steps.setAccessibleName("Steps")
        self.steps.setToolTip("Steps of the calibration. You can go to any of them")
        self.steps.setStyleSheet("QListView::item { padding: 4px 8px; }")
        self.stack = QStackedWidget()
        self.pages: dict[str, _Page] = {}
        for number, (key, factory) in enumerate(self.PAGES.items(), 1):
            self.pages[key] = factory(self)
            self.steps.addItem(f"{number}  {factory.title.removesuffix(' (optional)')}")
            self.stack.addWidget(scrolled(self.pages[key]))
        self.steps.setFixedWidth(self.fontMetrics().horizontalAdvance("4  Store and exchange") + 40)
        row = QHBoxLayout()
        row.setSpacing(0)
        row.addWidget(self.steps)
        row.addWidget(self.stack, 1)
        self.body.addLayout(row, 1)
        self.body.addWidget(self.notice)
        self._make_buttons()
        self.steps.currentRowChanged.connect(self._page_changed)
        self.progressed.connect(self.pages["zero"].show_progress)
        self.show_page(page)

    def _make_buttons(self) -> None:
        action = QDialogButtonBox.ButtonRole.ActionRole
        self.back_button = self.add_button("Back", action, "To the previous step")
        self.back_button.clicked.connect(lambda: self.steps.setCurrentRow(self.steps.currentRow() - 1))
        self.next_button = self.add_button("Next", action, "To the next step")
        self.next_button.clicked.connect(lambda: self.steps.setCurrentRow(self.steps.currentRow() + 1))
        self.close_button = self.add_close_button("Finish")

    def show_page(self, key: str) -> None:
        self.steps.setCurrentRow(list(self.PAGES).index(key))

    @property
    def page(self) -> _Page:
        return self.pages[list(self.PAGES)[self.steps.currentRow()]]

    def _page_changed(self, row: int) -> None:
        self.stack.setCurrentIndex(row)
        self.notice.clear()
        self._update_buttons()
        if self.isVisible():
            self.page.activated()

    def _update_buttons(self) -> None:
        row = self.steps.currentRow()
        self.back_button.setEnabled(row > 0 and not self.busy)
        self.next_button.setEnabled(row < self.steps.count() - 1 and not self.busy)
        self.steps.setEnabled(not self.busy)

    # -- device ------------------------------------------------------------------------

    @property
    def device(self) -> ScopeDevice | None:
        return self.state.instrument.device

    @property
    def is_demo(self) -> bool:
        return self.device is not None and self.device.info.is_demo

    def on_device(
        self,
        work: Callable[[ScopeDevice], Any],
        done: Callable[[Any], None],
        failed: Callable[[Exception], None],
    ) -> None:
        """Run ``work(device)`` on a worker thread with exclusive access."""
        engine = self.state.instrument.engine
        self.run_in_background(lambda: engine.call_device(work, _MEASURE_TIMEOUT), done, failed)

    def begin(self, cancel: Callable[[], None] | None) -> None:
        self.busy = True
        self._cancel = cancel
        self.notice.clear()
        self._update_buttons()
        for page in self.pages.values():
            page.set_busy(True)

    def end(self) -> None:
        self.busy = False
        self._cancel = None
        self._update_buttons()
        for page in self.pages.values():
            page.set_busy(False)
        if self._closing:
            self._closing = False
            super().reject()

    def use(self, calibration: Calibration, *, save: bool = True) -> bool:
        """Correct with ``calibration`` from now on; ``save`` also stores it for this scope."""
        instrument, device = self.state.instrument, self.device
        if device is None:
            self.notice.show_message("error", "The scope was disconnected.", "Connect it and try again.")
            return False
        device.calibration = calibration
        try:
            if save:
                instrument.calibration_changed()
            else:
                instrument.engine.update_settings(self.state.settings)
                instrument.reprocess()
        except (FileError, OSError) as error:
            log.warning("the calibration was not saved: %s", error)
            self.notice.show_message(
                "warn",
                "The values are in use, but could not be saved.",
                getattr(error, "hint", "") or str(error),
            )
            return False
        self.calibrated.emit()
        return True

    # -- demo --------------------------------------------------------------------------

    def simulate_voltage(self, volts: float | None) -> None:
        """Connect both inputs of the demo device to a DC voltage; None = its signals again."""
        device = self.device
        if device is None or not self.is_demo:
            return
        if volts is None:
            self._restore_signals()
            return
        if self._demo_signals is None:
            self._demo_signals = device.save_signals()
        for channel in CHANNELS:
            device.set_signal(channel, "dc", voltage=volts)

    def _restore_signals(self) -> None:
        signals, self._demo_signals = self._demo_signals, None
        if signals is not None and self.is_demo:
            self.device.restore_signals(signals)

    # -- window ------------------------------------------------------------------------

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if self._was_running is None:
            self._was_running = self.state.instrument.running
            self.state.instrument.stop()
            self.page.activated()

    def reject(self) -> None:
        if not self.busy:
            super().reject()
        elif self._cancel is not None:
            self._closing = True
            self._cancel()

    def done(self, result: int) -> None:
        self._restore_signals()
        was_running, self._was_running = self._was_running, None
        instrument = self.state.instrument
        # A scope that was unplugged meanwhile goes on when it is back.
        if was_running and (instrument.device is not None or instrument.reconnecting):
            try:
                instrument.run()
            except DeviceError as error:
                self.state.error.emit(error)
        super().done(result)

    def closeEvent(self, event: Any) -> None:
        if self.busy:
            event.ignore()
            self.reject()
            return
        super().closeEvent(event)
