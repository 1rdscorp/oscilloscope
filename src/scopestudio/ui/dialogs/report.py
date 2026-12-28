# SPDX-License-Identifier: GPL-3.0-or-later
"""PDF report of the present record."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QLocale, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialogButtonBox,
    QFormLayout,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from scopestudio.io import exporters
from scopestudio.ui.dialogs.export import (
    FileField,
    RangePicker,
    TracePicker,
    add_row,
    decoded_groups,
    device_text,
    make_form,
    shown_result,
)
from scopestudio.ui.dialogs.help import Dialog, Notice, scrolled
from scopestudio.ui.files import open_path, remember_folder, timestamp
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import ComboBox

_FILTER = "PDF document (*.pdf)"


class ReportDialog(Dialog):
    """Title block, content and file of a report.

    Author, paper size and "open afterwards" are remembered.  The data are those of the moment the
    window was opened.
    """

    help_anchor = "pdf-report"
    created = Signal(object)  # Path

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, "PDF report", (640, 620), parent)
        self.setModal(True)
        self.result = shown_result(state)
        self._running = False
        self._last_path: Path | None = None
        self._make_inputs()
        self._content = QWidget()
        column = QVBoxLayout(self._content)
        column.setContentsMargins(0, 0, 8, 0)
        column.addLayout(self._make_form())
        column.addStretch(1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setAccessibleName("The report is being written")
        self.progress.hide()
        self.notice = Notice()
        self.body.addWidget(scrolled(self._content), 1)
        self.body.addWidget(self.progress)
        self.body.addWidget(self.notice)
        self._make_buttons()
        self._load()

    # -- construction ------------------------------------------------------------------

    def _make_inputs(self) -> None:
        self.title = self._line("Title at the top of the report")
        self.author = self._line("Your name. It is remembered for the next report")
        self.object = self._line("What was measured, e.g. board, serial number, test point")
        self.notes = QPlainTextEdit()
        self.notes.setTabChangesFocus(True)
        self.notes.setToolTip("Text below the measurements")
        self.notes.setFixedHeight(self.fontMetrics().height() * 5 + 12)
        self.traces = TracePicker()
        self.traces.changed.connect(self._check)
        self.range = RangePicker()
        self.settings = self._check_box("Settings of the scope", "Scales, time base and trigger")
        self.measurements = self._check_box("Measurements", "Table with statistics")
        self.spectrum = self._check_box("Spectrum", "Diagram, peaks and distortion figures")
        self.decoded = self._check_box("Decoded data", "Table of the chosen time range, up to 500 rows")
        self.paper = ComboBox([("A4", "A4"), ("Letter", "Letter")])
        self.paper.setToolTip("Paper size")
        self.open_after = QCheckBox("Open the report when it is finished")
        self.open_after.setToolTip("Shows it in the PDF program of this PC")
        self.file = FileField(self.state, "report")

    @staticmethod
    def _line(tooltip: str) -> QLineEdit:
        edit = QLineEdit()
        edit.setToolTip(tooltip)
        return edit

    @staticmethod
    def _check_box(text: str, tooltip: str) -> QCheckBox:
        box = QCheckBox(text)
        box.setToolTip(tooltip)
        box.setChecked(True)
        return box

    def _make_form(self) -> QFormLayout:
        form = make_form()
        for caption, widget in (
            ("Title", self.title),
            ("Author", self.author),
            ("Test object", self.object),
            ("Notes", self.notes),
            ("Traces", self.traces),
            ("Time range", self.range),
            ("Include", self.settings),
            ("", self.measurements),
            ("", self.spectrum),
            ("", self.decoded),
            ("Paper", self.paper),
            ("File", self.file),
            ("", self.open_after),
        ):
            add_row(form, caption, widget, tall=widget is self.notes)
        self._form = form
        return form

    def _make_buttons(self) -> None:
        self.open_button = self.add_button(
            "Open report", QDialogButtonBox.ButtonRole.ActionRole, "Show the report that was just written"
        )
        self.open_button.clicked.connect(self._open)
        self.open_button.hide()
        self.create_button = self.add_button(
            "Create report", QDialogButtonBox.ButtonRole.AcceptRole, "Write the PDF file", primary=True
        )
        self.create_button.clicked.connect(self.create)
        self.add_close_button()

    def _load(self) -> None:
        stored = self.state.preferences.value
        self.title.setText("Oscilloscope measurement")
        self.title.selectAll()
        self.author.setText(str(stored("report/author", "") or ""))
        metric = QLocale().measurementSystem() == QLocale.MeasurementSystem.MetricSystem
        self.paper.set_data(str(stored("report/paper", "A4" if metric else "Letter")))
        self.open_after.setChecked(stored("report/open", True, bool))
        result = self.result
        moment = result.frame.wall_time if result is not None else time.time()
        self.file.propose(f"Report {timestamp(moment)}", ".pdf", _FILTER)
        if result is not None:
            self.traces.set_result(result)
            self.range.set_result(result)
            self.range.pick("screen")
            self._form.setRowVisible(self.measurements, bool(result.measurements))
            self._form.setRowVisible(self.spectrum, bool(result.spectra))
            self._form.setRowVisible(self.decoded, any(result.annotations))
        self._check()

    # -- actions -----------------------------------------------------------------------

    def _check(self) -> None:
        if self.result is None:
            self.notice.show_message(
                "info", "There is no waveform yet.", "Close this window and press Run or Single first."
            )
        elif not self.traces.chosen():
            self.notice.show_message("warn", "No trace is selected.", "Tick at least one trace.")
        else:
            self.notice.clear()
        self.create_button.setEnabled(self.result is not None and bool(self.traces.chosen()))
        self._content.setEnabled(self.result is not None)

    def _remember(self) -> None:
        store = self.state.preferences.setValue
        store("report/author", self.author.text().strip())
        store("report/paper", self.paper.currentData())
        store("report/open", self.open_after.isChecked())

    def create(self) -> None:
        result = self.result
        if self._running or result is None:
            return
        path = self.file.confirmed()
        if path is None:
            if not self.file.edit.text().strip():
                self.notice.show_message("warn", "The file has no name.", "Type one, or press Browse.")
            return
        self._remember()
        path = path if path.suffix else path.with_suffix(".pdf")
        start, stop = self.range.limits()
        if start is None or stop is None:
            start, stop = self.range.start.value(), self.range.stop.value()
        content = {
            "frame": result.frame,
            "settings": result.settings,
            "title": self.title.text().strip() or "Oscilloscope measurement",
            "author": self.author.text().strip(),
            "device": device_text(self.state),
            "notes": self.notes.toPlainText(),
            "traces": self.traces.chosen(),
            "time_range": (start, stop),
            "paper": self.paper.currentData(),
        }
        if self.object.text().strip():
            content["facts"] = [("Test object", self.object.text().strip())]
        if self.measurements.isChecked():
            content["measurements"] = exporters.measurement_rows(result.measurements, result.frame)
        if self.spectrum.isChecked():
            content["spectra"], content["quality"] = result.spectra, result.quality
        if self.decoded.isChecked():
            content["annotations"] = decoded_groups(result)

        def work() -> Path:
            from scopestudio.io.report import ReportData, create_report  # ReportLab loads slowly

            return create_report(path, ReportData(**content))

        self._set_running(True)
        self.run_in_background(work, self._finished, self._failed)

    def _finished(self, path: Path) -> None:
        self._set_running(False)
        self._last_path = path
        remember_folder(self.state, path)
        self.notice.show_message("ok", f"{path.name} is finished.", str(path.parent))
        self.open_button.show()
        self.created.emit(path)
        if self.open_after.isChecked():
            self._open()

    def _failed(self, error: Exception) -> None:
        self._set_running(False)
        self.notice.show_error(error)

    def _set_running(self, running: bool) -> None:
        self._running = running
        self.progress.setVisible(running)
        self.create_button.setEnabled(not running)
        if running:
            self.notice.clear()

    def _open(self) -> None:
        if self._last_path is not None and not open_path(self._last_path):
            self.notice.show_message(
                "warn", "No program for PDF files was found.", f"The report is saved as {self._last_path}."
            )
