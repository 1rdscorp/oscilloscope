# SPDX-License-Identifier: GPL-3.0-or-later
"""Export of waveforms, results and pictures, and the parts it shares with the report dialog."""

from __future__ import annotations

import math
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QGuiApplication, QImage, QPixmap, QShowEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from scopestudio.core.types import CHANNELS, H_DIVS, Frame, ScopeSettings, Trace
from scopestudio.core.units import format_compact, format_si
from scopestudio.decoders.base import Annotation
from scopestudio.instrument import AnalysisResult
from scopestudio.io import exporters, paths
from scopestudio.io.exporters import EXPORTERS, ExportCancelled, ExportOptions, ExportResult
from scopestudio.io.paths import FileError
from scopestudio.ui import theme
from scopestudio.ui.dialogs.help import Dialog, Notice, label, scrolled
from scopestudio.ui.docks.common import shown_window
from scopestudio.ui.files import folder, open_path, remember_folder, size_text, timestamp
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    CountField,
    NumberField,
    Segmented,
    SiSpinBox,
    action_button,
)

_CLIPBOARD_ROWS = 100_000  # more makes spreadsheets and the clipboard stall
_PREVIEW_LINES = 4
_PREVIEW_SAMPLES = (400, 2000)  # lengths of the two trial exports that give the size of the file


# --------------------------------------------------------------------------------------
# Names
# --------------------------------------------------------------------------------------


class FileField(QWidget):
    """Path of the file to write, with a Browse button."""

    changed = Signal()

    def __init__(self, state: AppState, what: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self._filter = ""
        self.edit = QLineEdit()
        self.edit.setAccessibleName(f"File of the {what}")
        self.edit.setToolTip(f"Name and folder of the {what}")
        self.edit.textEdited.connect(lambda _: self.changed.emit())
        self.browse = action_button("Browse…", "Choose folder and name", self._browse)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.edit, 1)
        row.addWidget(self.browse)

    def path(self) -> Path | None:
        """The path, below the export folder if only a name was typed; None if it is empty."""
        text = self.edit.text().strip()
        if not text:
            return None
        path = Path(text).expanduser()
        return path if path.is_absolute() else folder(self._state) / path

    def set_path(self, path: Path) -> None:
        self.edit.setText(str(path))

    def set_suffix(self, suffix: str, file_filter: str) -> None:
        """Another format was chosen: adapt the name and the filter of the file dialog."""
        self._filter = file_filter
        path = self.path()
        if path is not None:
            self.set_path(path.with_name(path.stem + suffix))

    def propose(self, stem: str, suffix: str, file_filter: str) -> None:
        self._filter = file_filter
        self.set_path(folder(self._state) / f"{stem}{suffix}")

    def _browse(self) -> None:
        chosen, _ = QFileDialog.getSaveFileName(
            self, "Save as", str(self.path() or folder(self._state)), self._filter,
            options=QFileDialog.Option.DontConfirmOverwrite,
        )  # fmt: skip
        if chosen:
            self.set_path(Path(chosen))
            self.changed.emit()

    def confirmed(self) -> Path | None:
        """The path if it can be used.  Asks before an existing file is replaced."""
        path = self.path()
        if path is None:
            return None
        if path.exists():
            answer = QMessageBox.question(
                self, "Replace file", f"{path.name} exists already. Replace it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )  # fmt: skip
            if answer != QMessageBox.StandardButton.Yes:
                return None
        return path


# --------------------------------------------------------------------------------------
# Choosing traces and a time range
# --------------------------------------------------------------------------------------


def visible_traces(result: AnalysisResult) -> list[str]:
    """Traces that are on the screen; a channel that only feeds math is not."""
    settings = result.settings
    return [
        key for key in result.frame.traces if key not in CHANNELS or settings.channel(key).enabled
    ]  # fmt: skip


class TracePicker(QWidget):
    """One check box per trace of a frame."""

    changed = Signal()
    COLUMNS = 5

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._boxes: dict[str, QCheckBox] = {}
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(16)
        self._grid.setVerticalSpacing(4)
        self._grid.setColumnStretch(self.COLUMNS, 1)
        self._settings: ScopeSettings | None = None
        theme.notifier.changed.connect(self._recolor)

    def set_result(self, result: AnalysisResult) -> None:
        """Offer the traces of ``result``; those on the screen are chosen, earlier choices are kept."""
        earlier = {key: box.isChecked() for key, box in self._boxes.items()}
        for box in self._boxes.values():
            self._grid.removeWidget(box)
            box.deleteLater()
        self._boxes = {}
        self._settings = result.settings
        visible = visible_traces(result)
        for index, (key, trace) in enumerate(result.frame.traces.items()):
            box = QCheckBox(f"{key} {trace.label}".strip() if trace.label != key else key)
            box.setChecked(earlier.get(key, key in visible))
            box.setToolTip(f"Include {key}: {len(trace.y):,} samples")
            box.toggled.connect(lambda _: self.changed.emit())
            self._boxes[key] = box
            self._grid.addWidget(box, index // self.COLUMNS, index % self.COLUMNS)
        self._recolor()

    def _recolor(self, *_: object) -> None:
        for key, box in self._boxes.items():
            # A trace is known by its colour everywhere else in the program.
            box.setStyleSheet(f"QCheckBox {{ color: {theme.trace_color(self._settings, key).name()}; }}")

    def box(self, key: str) -> QCheckBox:
        return self._boxes[key]

    def chosen(self) -> list[str]:
        return [key for key, box in self._boxes.items() if box.isChecked()]


def record_range(frame: Frame) -> tuple[float, float]:
    """Time of the first and of the last sample of all traces."""
    traces = [t for t in frame.traces.values() if len(t.y)]
    if not traces:
        return 0.0, 0.0
    return min(t.t0 for t in traces), max(t.t0 + (len(t.y) - 1) * t.dt for t in traces)


def shown_result(state: AppState) -> AnalysisResult | None:
    """The newest result, with the part of the record that is looked at now.

    Moving the screen, the zoom window or a cursor along a stopped record does not make a new result.
    """
    result = state.latest
    if result is None:
        return None
    settings, now = result.settings.copy(), state.settings
    settings.cursors = now.cursors
    for name in ("view_offset_s", "zoom_enabled", "zoom_center", "zoom_seconds_per_div"):
        setattr(settings.timebase, name, getattr(now.timebase, name))
    return replace(result, settings=settings)


class RangePicker(QWidget):
    """Whole record, screen, zoom window, between the cursors, or typed times."""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ranges: dict[str, tuple[float, float]] = {}
        self.choice = ComboBox()
        self.choice.setAccessibleName("Time range")
        self.choice.setToolTip("Part of the record to use")
        self.choice.picked.connect(self._picked)
        self.start = NumberField("s", digits=8)
        self.stop = NumberField("s", digits=8)
        for box, name in ((self.start, "From"), (self.stop, "To")):
            box.setAccessibleName(name)
            box.setToolTip(f"{name}, in seconds relative to the trigger, e.g. -2m or 150us")
            box.valueChanged.connect(self._typed)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.choice)
        row.addWidget(label("from", "dim", wrap=False))
        row.addWidget(self.start)
        row.addWidget(label("to", "dim", wrap=False))
        row.addWidget(self.stop)
        row.addStretch(1)

    def set_result(self, result: AnalysisResult) -> None:
        settings, frame = result.settings, result.frame
        self._ranges = {"record": record_range(frame), "screen": shown_window(settings)}
        items = [("record", "Whole record"), ("screen", "Screen")]
        if settings.timebase.zoom_enabled:
            half = settings.timebase.zoom_seconds_per_div * H_DIVS / 2
            center = settings.timebase.zoom_center
            self._ranges["zoom"] = (center - half, center + half)
            items.append(("zoom", "Zoom window"))
        if settings.cursors.mode in ("time", "both", "track"):
            cursors = sorted((settings.cursors.t1, settings.cursors.t2))
            self._ranges["cursors"] = (cursors[0], cursors[1])
            items.append(("cursors", "Between the cursors"))
        items.append(("custom", "Typed times"))
        self.choice.set_items(items)
        self._show_times()

    def pick(self, key: str) -> None:
        self.choice.set_data(key)
        self._picked()

    def _picked(self, *_: object) -> None:
        self._show_times()
        self.changed.emit()

    def _typed(self, _: float) -> None:
        self.choice.set_data("custom")
        self.changed.emit()

    def _show_times(self) -> None:
        limits = self._ranges.get(self.choice.currentData())
        if limits is not None:
            self.start.setValue(limits[0])
            self.stop.setValue(limits[1])

    def limits(self) -> tuple[float | None, float | None]:
        """Start and stop time; None = no limit."""
        if self.choice.currentData() == "record":
            return None, None
        return self.start.value(), self.stop.value()


def decoded_groups(result: AnalysisResult) -> dict[str, list[Annotation]]:
    """Decoded data of the whole record by the name of the decoder; equal names are numbered."""
    groups: dict[str, list[Annotation]] = {}
    for number, (decoder, items) in enumerate(
        zip(result.settings.decoders, result.annotations, strict=False), 1
    ):
        if items:
            name = decoder.label or decoder.protocol.upper()
            groups[f"{name} ({number})" if name in groups else name] = items
    return groups


# --------------------------------------------------------------------------------------
# What can be exported
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Job:
    """A prepared export; ``run`` is called on a worker thread."""

    run: Callable[[Path, Callable[[float], bool]], ExportResult]
    #: Table text for the clipboard, None if this cannot be copied as text.
    copy: Callable[[], str] | None = None
    #: Shortened exports for the preview; None if there is no preview.
    trial: Callable[[Path, int], ExportResult] | None = None
    samples: int = 0
    summary: str = ""
    #: Work that has to be done on the GUI thread just before ``run``.
    prepare: Callable[[], None] | None = None


class ExportPage(QWidget):
    """Options of one kind of content."""

    changed = Signal()
    stem = ""

    def __init__(self) -> None:
        super().__init__()
        self.result: AnalysisResult | None = None

    def set_result(self, result: AnalysisResult | None) -> None:
        self.result = result

    def problem(self) -> str:
        """Why there is nothing to export, "" if there is."""
        return ""

    def suffix(self) -> str:
        return ".csv"

    def file_filter(self) -> str:
        return "CSV text (*.csv)"

    def job(self) -> Job:
        """Read all widgets.  Raises FileError if the choice is impossible."""
        raise NotImplementedError


def wide_label(role: str = "") -> QLabel:
    """A label that uses the whole width of a form before it wraps."""
    text = label("", role)
    policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    policy.setHeightForWidth(True)
    text.setSizePolicy(policy)
    return text


def make_form() -> QFormLayout:
    """Form with the label column on the left and fields at their natural width."""
    form = QFormLayout()
    form.setHorizontalSpacing(16)
    form.setVerticalSpacing(8)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
    return form


def add_row(form: QFormLayout, caption: str, widget: QWidget, *, tall: bool = False) -> None:
    """A row whose caption is centred beside ``widget``, or at its top if it is ``tall``."""
    text = QLabel(caption)
    text.setBuddy(widget)
    if not tall:
        text.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
    form.addRow(text, widget)
    if caption and not widget.accessibleName():
        widget.setAccessibleName(caption)


def _separator_box() -> ComboBox:
    box = ComboBox([(",", "Comma"), (";", "Semicolon"), ("\t", "Tab")])
    box.setAccessibleName("Column separator")
    box.setToolTip("Sign between two columns")
    return box


def _decimal_box() -> ComboBox:
    box = ComboBox([(".", "Point (1.25)"), (",", "Comma (1,25)")])
    box.setAccessibleName("Decimal sign")
    box.setToolTip("Excel with German or French settings expects a comma")
    return box


class _CsvStyle:
    """Separator and decimal sign, which must differ and are remembered for the next export."""

    def __init__(self, state: AppState, changed: Callable[[], None]) -> None:
        self._preferences = state.preferences
        self.separator, self.decimal = _separator_box(), _decimal_box()
        self.separator.set_data(state.preference("export/separator", ","))
        self.decimal.set_data(state.preference("export/decimal", "."))
        self._changed = changed
        self.separator.picked.connect(self._picked)
        self.decimal.picked.connect(self._picked)
        self._keep_apart()

    def _keep_apart(self) -> None:
        if self.separator.currentData() == self.decimal.currentData():
            self.separator.set_data(";")

    def _picked(self, _: Any) -> None:
        self._keep_apart()
        self._preferences.setValue("export/separator", self.separator.currentData())
        self._preferences.setValue("export/decimal", self.decimal.currentData())
        self._changed()

    def options(self) -> dict[str, str]:
        return {"separator": self.separator.currentData(), "decimal": self.decimal.currentData()}


#: Options that each format understands.
_FIELDS: dict[str, tuple[str, ...]] = {
    "csv": ("separator", "decimal", "digits", "header", "time_column", "envelope", "results", "notes"),
    "tsv": ("decimal", "digits", "header", "time_column", "envelope", "results", "notes"),
    "xlsx": ("overflow", "header", "time_column", "envelope", "results", "notes"),
    "json": ("digits", "header", "envelope", "results", "notes"),
    "npz": ("header", "time_column", "envelope", "results", "notes"),
    "mat": ("header", "time_column", "envelope", "results", "notes"),
    "wav": ("wav_format", "wav_rate", "wav_normalize"),
    "vcd": ("threshold",),
    "sr": ("sigrok_logic", "threshold"),
    "s6022": ("results", "notes"),
}
_FORMAT_HINTS = {
    "csv": "Text table for almost every program.",
    "tsv": "Text table that Excel opens with a double click.",
    "xlsx": "Workbook with waveforms, measurements and decoded data on separate sheets.",
    "json": "Structured text for scripts, with all settings.",
    "npz": "Arrays for Python: numpy.load(file)['CH1'].",
    "mat": "Variables for MATLAB and Octave: load(file).",
    "wav": "Sound file. The traces become the channels.",
    "vcd": "Logic levels for GTKWave and other logic viewers.",
    "sr": "For PulseView and sigrok-cli.",
    "s6022": "Opens in this program with waveforms and settings.",
}


class WaveformPage(ExportPage):
    """Traces of the record in one of the formats of :data:`EXPORTERS`."""

    stem = "Waveform"

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self._state = state
        self.format = ComboBox([(e.key, f"{e.label} ({e.suffix})") for e in EXPORTERS.values()])
        self.format.setToolTip("File format")
        self.format.set_data(state.preference("export/format", "csv"))
        self.format.picked.connect(self._format_picked)
        self.hint = wide_label("dim")
        self.traces = TracePicker()
        self.traces.changed.connect(self.changed)
        self.range = RangePicker()
        self.range.changed.connect(self.changed)
        self._make_options()
        form = self._layout = make_form()
        form.setContentsMargins(0, 0, 0, 0)
        if state.instrument.running:
            form.addRow(_running_hint())
        add_row(form, "Format", self.format)
        add_row(form, "", self.hint)
        add_row(form, "Traces", self.traces)
        add_row(form, "Time range", self.range)
        for name, caption, widget in self._options:
            add_row(form, caption, widget)
            widget.setProperty("option", name)
        self.setLayout(form)
        self._show_options()

    def _make_options(self) -> None:
        self.style = _CsvStyle(self._state, self.changed.emit)
        self.digits = CountField(0, 17, special="Automatic")
        self.digits.setToolTip("Significant digits of the samples, 1 to 17. Automatic keeps all that matter")
        self.header = self._check("Settings, time and device in front of the data", True)
        self.time_column = self._check("Time of every sample", True)
        self.envelope = self._check("Minimum and maximum of peak-detect and envelope records", True)
        self.results = self._check("Measurements and decoded data", True)
        self.wav_format = ComboBox([("pcm16", "16 bit"), ("float32", "32 bit float")])
        self.wav_format.setToolTip("Every audio program reads 16 bit; float keeps the exact values")
        self.wav_rate = SiSpinBox("Hz", 0, 4e9, sequence=None, special={0.0: "As sampled"})
        self.wav_rate.setToolTip(
            "Sample rate written to the file. 48 kHz makes fast signals audible, but slower"
        )
        self.wav_normalize = self._check("Raise the signal to full level (otherwise 1 V is full level)", True)
        self.sigrok_logic = self._check("Add the logic levels as digital channels", True)
        self.overflow = ComboBox([("split", "More sheets"), ("reduce", "Fewer rows with mean, min and max")])
        self.overflow.setToolTip("An Excel sheet holds 1,048,576 rows")
        self.threshold = ThresholdField()
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("Written into the file")
        self.notes.setToolTip("Free text, e.g. what was measured")
        self.notes.setMinimumWidth(320)
        for signal in (
            self.digits.valueChanged, self.wav_rate.valueChanged, self.threshold.changed,
            self.notes.textEdited, self.wav_format.picked, self.overflow.picked,
        ):  # fmt: skip
            signal.connect(lambda *_: self.changed.emit())
        self._options: list[tuple[str, str, QWidget]] = [
            ("separator", "Column separator", self.style.separator),
            ("decimal", "Decimal sign", self.style.decimal),
            ("digits", "Digits", self.digits),
            ("wav_format", "Sample format", self.wav_format),
            ("wav_rate", "Playback rate", self.wav_rate),
            ("overflow", "Long records", self.overflow),
            ("threshold", "Logic level", self.threshold),
            ("header", "Include", self.header),
            ("time_column", "", self.time_column),
            ("envelope", "", self.envelope),
            ("results", "", self.results),
            ("wav_normalize", "Level", self.wav_normalize),
            ("sigrok_logic", "Include", self.sigrok_logic),
            ("notes", "Notes", self.notes),
        ]

    def _check(self, text: str, on: bool) -> QCheckBox:
        box = QCheckBox(text)
        box.setChecked(on)
        box.setToolTip(text)
        box.toggled.connect(lambda _: self.changed.emit())
        return box

    def _format_picked(self, key: str) -> None:
        self._state.preferences.setValue("export/format", key)
        self._show_options()
        self.changed.emit()

    def _show_options(self) -> None:
        key = self.format.currentData()
        self.hint.setText(_FORMAT_HINTS[key])
        result = self.result
        traces = result.frame.traces.values() if result is not None else ()
        available = {
            "envelope": any(t.y_min is not None for t in traces),
            "results": result is not None and bool(result.measurements or any(result.annotations)),
        }
        for name, _, widget in self._options:
            shown = name in _FIELDS[key] and available.get(name, True)
            self._layout.setRowVisible(widget, shown)

    def set_result(self, result: AnalysisResult | None) -> None:
        super().set_result(result)
        if result is not None:
            self.traces.set_result(result)
            self.range.set_result(result)
        self._show_options()

    def problem(self) -> str:
        if self.result is None or not any(len(t.y) for t in self.result.frame.traces.values()):
            return "There is no waveform yet. Close this window and press Run or Single first."
        return ""

    def suffix(self) -> str:
        return EXPORTERS[self.format.currentData()].suffix

    def file_filter(self) -> str:
        return EXPORTERS[self.format.currentData()].file_filter

    def options(self) -> ExportOptions:
        key, result = self.format.currentData(), self.result
        assert result is not None
        shown = _FIELDS[key]
        start, stop = self.range.limits()
        traces = self.traces.chosen()
        options = ExportOptions(
            traces=traces,
            t_start=start,
            t_stop=stop,
            header=self.header.isChecked(),
            time_column=self.time_column.isChecked(),
            envelope=self.envelope.isChecked(),
            decimal=self.style.decimal.currentData() if "decimal" in shown else ".",
            digits=self.digits.value() if "digits" in shown else 0,
            device=device_text(self._state),
            wav_format=self.wav_format.currentData(),
            wav_normalize=self.wav_normalize.isChecked(),
            wav_rate=round(self.wav_rate.value()),
            sigrok_logic=self.sigrok_logic.isChecked(),
            xlsx_overflow=self.overflow.currentData(),
        )
        if "separator" in shown:
            options.separator = self.style.separator.currentData()
        elif options.decimal == ",":
            options.separator = ";"  # the tab-separated format does not use it, but it is checked
        if "threshold" in shown and self.threshold.value() is not None:
            options.logic_thresholds = dict.fromkeys(traces, self.threshold.value())
        if "notes" in shown:
            options.notes = self.notes.text().strip()
        if "results" in shown and self.results.isChecked():
            options.measurements = exporters.measurement_rows(result.measurements, result.frame)
            decoded = [a for items in result.annotations for a in items]
            options.annotations = exporters.annotations_between(decoded, start, stop)  # also in the preview
        return options

    def job(self) -> Job:
        assert self.result is not None
        frame, options, key = self.result.frame, self.options(), self.format.currentData()
        exporters.check_options(options)
        chosen = exporters.select(frame, options)
        longest = max(len(t.y) for t in chosen.traces.values())

        def run(path: Path, progress: Callable[[float], bool]) -> ExportResult:
            return exporters.export(path, frame, key, options, progress=progress)

        def trial(path: Path, samples: int) -> ExportResult:
            short = replace(chosen, traces={k: _first(t, samples) for k, t in chosen.traces.items()})
            return exporters.export(path, short, key, options, t_start=None, t_stop=None)

        def copy() -> str:
            if longest > _CLIPBOARD_ROWS:
                raise FileError(
                    f"{longest:,} rows are too many for the clipboard.",
                    f"Choose a time range with at most {_CLIPBOARD_ROWS:,} samples, or export a file.",
                )
            return exporters.clipboard_text(frame, options, header=False)

        first, last = record_range(chosen)
        count = len(chosen.traces)
        summary = (
            f"{count} trace{'s' if count != 1 else ''}, {longest:,} samples each, "
            f"{format_si(first, 's', 4)} to {format_si(last, 's', 4)}"
        )
        return Job(run, copy, trial, longest, summary)


def _running_hint() -> QLabel:
    text = wide_label("dim")
    text.setText(
        "The scope is running, so only the part on the screen is available. Stop it before you open this "
        "window to export everything in its memory."
    )
    return text


class ThresholdField(QWidget):
    """Automatic logic threshold, or a fixed one for all traces."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.choice = ComboBox([("auto", "Automatic for every trace"), ("fixed", "Fixed")])
        self.choice.setToolTip("Voltage above which a trace is high")
        self.choice.setAccessibleName("Logic level")
        self.level = SiSpinBox("V", step=0.1)
        self.level.setValue(1.5)
        self.level.setEnabled(False)
        self.level.setAccessibleName("Fixed logic level")
        self.level.setToolTip("Voltage above which a trace is high, e.g. 1.5 V for 3.3 V logic")
        self.choice.picked.connect(self._picked)
        self.level.valueChanged.connect(lambda _: self.changed.emit())
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.choice)
        row.addWidget(self.level)

    def _picked(self, key: str) -> None:
        self.level.setEnabled(key == "fixed")
        self.changed.emit()

    def value(self) -> float | None:
        return self.level.value() if self.choice.currentData() == "fixed" else None


def _first(trace: Trace, samples: int) -> Trace:
    return replace(
        trace,
        y=trace.y[:samples],
        y_min=None if trace.y_min is None else trace.y_min[:samples],
        y_max=None if trace.y_max is None else trace.y_max[:samples],
    )


def device_text(state: AppState) -> str:
    info = state.instrument.device_info
    return f"{info.model} {info.serial}".strip() if info is not None else ""


class TablePage(ExportPage):
    """A CSV table of results: measurements, decoded data or spectra."""

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.style = _CsvStyle(state, self.changed.emit)
        self.summary = wide_label()
        form = make_form()
        form.setContentsMargins(0, 0, 0, 0)
        add_row(form, "Content", self.summary)
        add_row(form, "Column separator", self.style.separator)
        add_row(form, "Decimal sign", self.style.decimal)
        self.setLayout(form)

    def describe(self) -> str:
        raise NotImplementedError

    def write(self) -> Callable[[Path, dict[str, str]], Path]:
        """A function that writes the present results; it must not touch widgets."""
        raise NotImplementedError

    def set_result(self, result: AnalysisResult | None) -> None:
        super().set_result(result)
        self.summary.setText(self.problem() or self.describe())

    def job(self) -> Job:
        write, options = self.write(), self.style.options()

        def run(path: Path, _progress: Callable[[float], bool]) -> ExportResult:
            return ExportResult(write(path, options))

        def copy() -> str:
            with tempfile.TemporaryDirectory(prefix="scopestudio-") as folder:
                path = write(Path(folder) / "table.csv", {**options, "separator": "\t"})
                return path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")

        return Job(run, copy, lambda path, _samples: run(path, lambda _: True), 0, self.describe())


class MeasurementsPage(TablePage):
    stem = "Measurements"

    def problem(self) -> str:
        if self.result is None or not self.result.measurements:
            return "No measurement is switched on. Add one in the Measurements window (F5)."
        return ""

    def describe(self) -> str:
        assert self.result is not None
        count = len(self.result.measurements)
        return f"{count} measurement{'s' if count != 1 else ''} with mean, minimum, maximum and deviation"

    def write(self) -> Callable[[Path, dict[str, str]], Path]:
        assert self.result is not None
        rows = exporters.measurement_rows(self.result.measurements, self.result.frame)
        return lambda path, options: exporters.export_measurements(path, rows, **options)


class DecodedPage(TablePage):
    stem = "Decoded data"

    def problem(self) -> str:
        if self.result is None or not any(self.result.annotations):
            return "There is no decoded data. Add a decoder in the Decoder window (F6)."
        return ""

    def describe(self) -> str:
        assert self.result is not None
        groups = decoded_groups(self.result)
        return ", ".join(f"{name}: {len(items):,} items" for name, items in groups.items())

    def write(self) -> Callable[[Path, dict[str, str]], Path]:
        assert self.result is not None
        groups = decoded_groups(self.result)
        return lambda path, options: exporters.export_annotations(path, groups, **options)


class SpectrumPage(TablePage):
    stem = "Spectrum"

    def problem(self) -> str:
        if self.result is None or not self.result.spectra:
            return "There is no spectrum. Close this window and bring the Spectrum panel to the front first (F2)."
        return ""

    def describe(self) -> str:
        assert self.result is not None
        return ", ".join(
            f"{key}: {len(s.freq):,} lines of {format_compact(float(f'{s.df:.4g}'), 'Hz')}"
            for key, s in self.result.spectra.items()
        )

    def write(self) -> Callable[[Path, dict[str, str]], Path]:
        assert self.result is not None
        spectra = dict(self.result.spectra)
        return lambda path, options: exporters.export_spectrum(path, spectra, **options)


class PictureSource(Protocol):
    """What the page needs from ``ScopeArea``."""

    def render_image(
        self, width: int, height: int, theme_name: str | None = None, scale: float = 1.0
    ) -> QImage: ...

    def render_svg(
        self, path: str | Path, width: int = 1280, height: int = 800, theme_name: str | None = None
    ) -> None: ...


class PicturePage(ExportPage):
    """The oscilloscope screen as PNG or SVG."""

    stem = "Screen"
    SIZES = ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160))
    #: Pictures are laid out for this size and enlarged, so that text stays readable in large ones.
    LAYOUT = (1280, 720)
    PREVIEW_WIDTH = 440

    def __init__(self, source: PictureSource | None) -> None:
        super().__init__()
        self._source = source
        self.format = ComboBox([("png", "PNG picture (.png)"), ("svg", "SVG drawing (.svg)")])
        self.format.setToolTip("SVG can be enlarged without loss, e.g. for a document")
        self.size = ComboBox([(size, f"{size[0]} x {size[1]}") for size in self.SIZES])
        self.size.setToolTip("Size of the picture in pixels")
        names = [("", "As on the screen")] + [(t.name, t.label) for t in theme.THEMES.values()]
        self.theme = ComboBox(names)
        self.theme.set_data("print")
        self.theme.setToolTip("White background saves ink and suits documents")
        self.preview = QLabel()
        self.preview.setAccessibleName("Preview of the picture")
        for box in (self.format, self.size, self.theme):
            box.picked.connect(self._picked)
        form = self._layout = make_form()
        form.setContentsMargins(0, 0, 0, 0)
        for caption, widget in (("Format", self.format), ("Colours", self.theme), ("Size", self.size)):
            add_row(form, caption, widget)
        add_row(form, "Preview", self.preview, tall=True)
        self.setLayout(form)

    def _picked(self, _: Any) -> None:
        self._layout.setRowVisible(self.size, self.format.currentData() == "png")
        self._show_preview()
        self.changed.emit()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._show_preview()

    def _render(self, pixels: int) -> QImage:
        assert self._source is not None
        width, height = self.LAYOUT
        return self._source.render_image(width, height, self.theme.currentData() or None, pixels / width)

    def _show_preview(self) -> None:
        if self._source is not None:
            ratio = self.devicePixelRatioF()
            image = self._render(round(self.PREVIEW_WIDTH * ratio))
            image.setDevicePixelRatio(ratio)
            self.preview.setPixmap(QPixmap.fromImage(image))

    def problem(self) -> str:
        return "" if self._source is not None else "The oscilloscope screen is not open."

    def suffix(self) -> str:
        return f".{self.format.currentData()}"

    def file_filter(self) -> str:
        return "PNG picture (*.png)" if self.format.currentData() == "png" else "SVG drawing (*.svg)"

    def image(self) -> QImage:
        """The picture in the chosen size."""
        image = self._render(self.size.currentData()[0])
        image.setDevicePixelRatio(1.0)
        return image

    def _drawing(self) -> bytes:
        assert self._source is not None
        with tempfile.TemporaryDirectory(prefix="scopestudio-") as folder:
            path = Path(folder) / "screen.svg"
            self._source.render_svg(path, *self.LAYOUT, self.theme.currentData() or None)
            return path.read_bytes()

    def job(self) -> Job:
        vector = self.format.currentData() == "svg"
        rendered: list[QImage | bytes] = []

        def run(path: Path, _progress: Callable[[float], bool]) -> ExportResult:
            content = rendered[0]
            with paths.atomic_path(path) as temporary:
                if isinstance(content, bytes):
                    temporary.write_bytes(content)
                elif not content.save(str(temporary), "PNG"):
                    raise FileError(f"{path.name} was not saved.", "Choose another folder.")
            return ExportResult(path)

        size = self.size.currentData()
        return Job(
            run,
            summary="Drawing that can be enlarged without loss"
            if vector
            else f"{size[0]} x {size[1]} pixels",
            prepare=lambda: rendered.append(self._drawing() if vector else self.image()),
        )


# --------------------------------------------------------------------------------------
# Dialog
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Preview:
    text: str = ""
    size: float = math.nan


def _preview(job: Job, suffix: str) -> _Preview:
    """First lines of the file and an estimate of its size, from two short exports."""
    if job.trial is None:
        return _Preview()
    with tempfile.TemporaryDirectory(prefix="scopestudio-") as folder:
        path = Path(folder) / f"preview{suffix}"
        sizes = []
        for samples in _PREVIEW_SAMPLES if job.samples > _PREVIEW_SAMPLES[0] else _PREVIEW_SAMPLES[:1]:
            job.trial(path, samples)
            sizes.append(path.stat().st_size)
        text = ""
        if suffix in (".csv", ".tsv"):
            with open(path, encoding="utf-8-sig") as stream:
                lines = [line.rstrip("\n") for line in stream if not line.startswith("#")]
            # The Excel format has its description without comment signs, up to an empty line.
            if suffix == ".tsv" and "" in lines:
                lines = lines[lines.index("") + 1 :]
            text = "\n".join(lines[:_PREVIEW_LINES])
    if len(sizes) < 2 or job.samples <= _PREVIEW_SAMPLES[1]:
        return _Preview(text, sizes[-1])
    if suffix == ".vcd":  # grows with the edges, not with the samples
        return _Preview(text)
    first, second = _PREVIEW_SAMPLES
    return _Preview(text, sizes[0] + (sizes[1] - sizes[0]) / (second - first) * (job.samples - first))


@dataclass
class _Task:
    """A running export."""

    path: Path
    cancel: threading.Event = field(default_factory=threading.Event)


class ExportDialog(Dialog):
    """Writes the present record, its results or a picture of the screen to a file.

    The data are those of the moment the window was opened, also if the scope keeps running.
    ``picture_source`` is the ``ScopeArea``; without it, it is looked for in the parent window.
    """

    help_anchor = "exporting-data"
    exported = Signal(object)  # Path

    _progressed = Signal(float)  # from the worker thread

    def __init__(
        self,
        state: AppState,
        parent: QWidget | None = None,
        *,
        picture_source: PictureSource | None = None,
        content: str = "waveform",
    ) -> None:
        super().__init__(state, "Export", (700, 620), parent)
        self.setModal(True)  # the data shown must stay those of the screen behind
        self.result = shown_result(state)
        self._task: _Task | None = None
        self._preview_number = 0
        self._last_path: Path | None = None
        source = picture_source or find_picture_source(parent)
        self.pages: dict[str, ExportPage] = {
            "waveform": WaveformPage(state),
            "measurements": MeasurementsPage(state),
            "decoded": DecodedPage(state),
            "spectrum": SpectrumPage(state),
            "picture": PicturePage(source),
        }
        names = ("Waveform", "Measurements", "Decoded data", "Spectrum", "Picture")
        self.content = Segmented(list(zip(self.pages, names, strict=True)))
        self.content.setAccessibleName("What to export")
        for key, name in zip(self.pages, names, strict=True):
            self.content.button(key).setToolTip(f"Export: {name.lower()}")
        self.content.picked.connect(self.show_page)
        self.stack = QStackedWidget()
        for page in self.pages.values():
            holder = QWidget()
            column = QVBoxLayout(holder)
            column.setContentsMargins(12, 12, 12, 12)
            column.addWidget(page)
            column.addStretch(1)
            self.stack.addWidget(scrolled(holder))
            page.changed.connect(self._option_changed)
        self.file = FileField(state, "export")
        self._make_status()
        self.body.addWidget(self.content)
        self.body.addWidget(self.stack, 1)
        self.body.addLayout(self._file_row())
        self.body.addWidget(self.summary)
        self.body.addWidget(self.sample)
        self.body.addWidget(self.progress)
        self.body.addWidget(self.notice)
        self._make_buttons()
        self._preview_timer = QTimer(self, interval=200, singleShot=True)
        self._preview_timer.timeout.connect(self._start_preview)
        self._progressed.connect(lambda fraction: self.progress.setValue(round(fraction * 1000)))
        for page in self.pages.values():
            page.set_result(self.result)
        self.show_page(content)

    def _file_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        caption = QLabel("File")
        caption.setBuddy(self.file.edit)
        row.addWidget(caption)
        row.addWidget(self.file, 1)
        return row

    def _make_status(self) -> None:
        self.summary = label("", "dim")
        self.sample = QLabel()
        self.sample.setFont(theme.mono_font())
        self.sample.setAccessibleName("First lines of the file")
        self.sample.setTextFormat(Qt.TextFormat.PlainText)
        # Long lines are cut at the edge instead of widening the window.
        self.sample.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setAccessibleName("Progress of the export")
        self.progress.hide()
        self.notice = Notice()

    def _make_buttons(self) -> None:
        action = QDialogButtonBox.ButtonRole.ActionRole
        self.copy_button = self.add_button("Copy", action, "Copy the table or the picture to the clipboard")
        self.copy_button.clicked.connect(self.copy)
        self.folder_button = self.add_button("Open folder", action, "Show the folder of the last export")
        self.folder_button.clicked.connect(self._open_folder)
        self.folder_button.hide()
        accept = QDialogButtonBox.ButtonRole.AcceptRole
        self.export_button = self.add_button("Export", accept, "Write the file", primary=True)
        self.export_button.clicked.connect(self.start_export)
        self.close_button = self.add_close_button()

    # -- choices -----------------------------------------------------------------------

    @property
    def page(self) -> ExportPage:
        return self.pages[self._page_key]

    def show_page(self, key: str) -> None:
        self._page_key = key
        self.content.set_data(key)
        self.stack.setCurrentIndex(list(self.pages).index(key))
        page = self.page
        moment = self.result.frame.wall_time if self.result is not None else time.time()
        self.file.propose(f"{page.stem} {timestamp(moment)}", page.suffix(), page.file_filter())
        self.folder_button.hide()
        self._option_changed()

    def _option_changed(self) -> None:
        page = self.page
        self.file.set_suffix(page.suffix(), page.file_filter())
        problem = page.problem()
        for widget in (self.export_button, self.copy_button, self.file, self.stack):
            widget.setEnabled(not problem)
        if problem:
            self.notice.show_message("info", "Nothing to export here", problem)
            self._show_preview(_Preview(), "")
            return
        self.notice.clear()
        self._preview_timer.start()

    # -- preview -----------------------------------------------------------------------

    def _start_preview(self) -> None:
        self._preview_number += 1
        number = self._preview_number
        try:
            job = self.page.job()
        except FileError as error:
            self.export_button.setEnabled(False)
            self.copy_button.setEnabled(False)
            self.notice.show_message("warn", str(error), error.hint)
            self._show_preview(_Preview(), "")
            return
        suffix = self.page.suffix()

        def done(preview: _Preview) -> None:
            if number == self._preview_number:
                self._show_preview(preview, job.summary)

        def failed(error: Exception) -> None:
            if number == self._preview_number:
                self._show_preview(_Preview(), job.summary)
                self.notice.show_message("warn", str(error), getattr(error, "hint", ""))

        self.run_in_background(lambda: _preview(job, suffix), done, failed)

    def _show_preview(self, preview: _Preview, summary: str) -> None:
        size = f", about {size_text(preview.size)}" if math.isfinite(preview.size) else ""
        self.summary.setText(summary + size)
        self.summary.setVisible(bool(summary))
        self.sample.setText(preview.text.replace("\t", "    "))
        self.sample.setVisible(bool(preview.text))

    # -- export ------------------------------------------------------------------------

    def start_export(self) -> None:
        if self._task is not None or self.page.problem():
            return
        path = self.file.confirmed()
        if path is None:
            if not self.file.edit.text().strip():
                self.notice.show_message("warn", "The file has no name.", "Type one, or press Browse.")
            return
        try:
            job = self.page.job()
            if job.prepare is not None:
                job.prepare()
        except (FileError, OSError) as error:
            self.notice.show_error(error)
            return
        task = self._task = _Task(path)
        last = 0.0

        def progress(fraction: float) -> bool:
            nonlocal last
            now = time.monotonic()
            if now - last > 0.05:
                last = now
                self._progressed.emit(fraction)
            return not task.cancel.is_set()

        self._set_running(True)
        self.run_in_background(lambda: job.run(path, progress), self._finished, self._failed)

    def _finished(self, result: ExportResult) -> None:
        self._set_running(False)
        self._last_path = result.path
        remember_folder(self.state, result.path)
        size = size_text(result.path.stat().st_size) if result.path.exists() else ""
        self.notice.show_message(
            "warn" if result.notices else "ok",
            f"{result.path.name} is saved ({size}).",
            "\n".join(result.notices),
        )
        self.folder_button.show()
        self.exported.emit(result.path)

    def _failed(self, error: Exception) -> None:
        self._set_running(False)
        if isinstance(error, ExportCancelled):
            self.notice.show_message("info", "The export was cancelled. No file was written.")
        else:
            self.notice.show_error(error)

    def _set_running(self, running: bool) -> None:
        if not running:
            self._task = None
        self.progress.setValue(0)
        self.progress.setVisible(running)
        self.stack.setEnabled(not running)
        self.content.setEnabled(not running)
        self.export_button.setEnabled(not running)
        self.copy_button.setEnabled(not running)
        self.close_button.setText("Cancel" if running else "Close")
        if running:
            self.notice.clear()

    def reject(self) -> None:
        if self._task is not None:
            self._task.cancel.set()
        else:
            super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._task is not None:
            self._task.cancel.set()
        super().closeEvent(event)

    def _open_folder(self) -> None:
        if self._last_path is not None:
            open_path(self._last_path.parent)

    def copy(self) -> None:
        page = self.page
        if isinstance(page, PicturePage):
            QGuiApplication.clipboard().setImage(page.image())
            self.notice.show_message("ok", "The picture is in the clipboard.")
            return
        try:
            copy = page.job().copy
        except FileError as error:
            self.notice.show_error(error)
            return
        assert copy is not None

        def done(text: str) -> None:
            QGuiApplication.clipboard().setText(text)
            rows = text.count("\n")
            self.notice.show_message(
                "ok", f"{rows:,} rows are in the clipboard. Paste them into a spreadsheet."
            )

        self.run_in_background(copy, done, self.notice.show_error)


def find_picture_source(parent: QWidget | None) -> PictureSource | None:
    """The scope area of the window that opened the dialog."""
    if parent is None:
        return None
    from scopestudio.ui.scope_view import ScopeArea

    return parent.window().findChild(ScopeArea)
