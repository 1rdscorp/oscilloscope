# SPDX-License-Identifier: GPL-3.0-or-later
"""Recording to disk: the raw sample stream without gaps, and measured values over hours or days."""

from __future__ import annotations

import itertools
import json
import math
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QCoreApplication, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QResizeEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from scopestudio.acquisition.planner import AcquisitionPlan
from scopestudio.core.types import (
    CHANNELS,
    H_DIVS,
    SECONDS_PER_DIV,
    Frame,
    MeasurementRequest,
    RunState,
    ScopeSettings,
    TriggerMode,
)
from scopestudio.core.units import format_si
from scopestudio.device.base import DeviceError, ScopeDevice
from scopestudio.dsp.measurements import REGISTRY, format_value, unit_for
from scopestudio.instrument import AnalysisResult, Instrument
from scopestudio.io import paths
from scopestudio.io.exporters import EXPORTERS, ExportCancelled, ExportResult
from scopestudio.io.logger import AGGREGATES, AlarmEvent, Column, Limit, MeasurementLogger
from scopestudio.io.paths import FileError
from scopestudio.io.recorder import SUFFIX, RecorderStatus, RecordingReader, StreamRecorder
from scopestudio.ui import theme
from scopestudio.ui.borrow import keeper_of, looking_at_file
from scopestudio.ui.docks.base import Panel
from scopestudio.ui.docks.common import (
    AdaptiveSplitter,
    AnalysisPlot,
    EmptyPage,
    FactLine,
    FlowLayout,
    LatestJob,
    SidebarPanel,
    bare_tabs,
    is_low,
    row_height,
)
from scopestudio.ui.files import (
    RECORDING_FOLDER,
    ask_open_path,
    ask_save_path,
    folder,
    open_path,
    size_text,
    timestamp,
)
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    ElidedLabel,
    Lamp,
    LineLabel,
    NumberField,
    action_button,
    dim_label,
    set_emphasis,
    set_role,
)

GIGABYTE = 1e9
#: Columns of the drawn overview; more would not be visible.
_COLUMNS = 1200
_STRIP_COLUMNS = 600


def clock_text(seconds: float, resolution: float = 1.0) -> str:
    """ "1:02:03", or "2:03.5" with a ``resolution`` below one second."""
    decimals = min(6, max(0, math.ceil(-math.log10(resolution) - 1e-9))) if resolution < 1 else 0
    total = round(abs(seconds), decimals)
    hours, rest = divmod(total, 3600)
    minutes, rest = divmod(rest, 60)
    width = 3 + decimals if decimals else 2
    text = f"{int(minutes):02d}:{rest:0{width}.{decimals}f}"
    text = f"{int(hours)}:{text}" if hours else text.removeprefix("0")
    return f"\N{MINUS SIGN}{text}" if seconds < 0 and total else text


def prepare_to_run(state: AppState, what: str) -> None:
    """Set the scope up for ``what`` ("recording"), which needs it to go on until the user stops it."""
    keeper_of(state).back_to_live()  # the settings of a file on display do not belong to the live signal
    s, changes, reasons = state.settings, {}, []
    if s.trigger.mode is TriggerMode.SINGLE:
        changes["trigger.mode"] = TriggerMode.NORMAL
        reasons.append("the trigger mode is Normal instead of Single")
    if s.acquisition.segments > 1:
        changes["acquisition.segments"] = 1
        reasons.append("segments are off")
    if changes:
        state.set_many(changes)
        state.message.emit(
            f"For the {what} the scope has to keep running: {' and '.join(reasons)} now.", 10_000
        )


def standstill(instrument: Instrument) -> str:
    """Why no data arrive and what to do about it, for the end of a sentence."""
    if instrument.reconnecting:
        return "the scope is unplugged. Plug it in again to go on."
    if instrument.device is None:
        return "no scope is connected. Connect one and press Run to go on."
    if instrument.running:
        return "the scope delivers no data."
    if instrument.settings.trigger.mode is TriggerMode.SINGLE:
        return "the scope has stopped after one event. Choose the trigger mode Normal or Auto and press Run."
    return "the scope is stopped. Press Run to go on."


def _time_ticks(values: list[float], spacing: float) -> list[str]:
    """Seconds below two minutes, clock times above; nobody reads "3.6 ks"."""
    if not values or max(abs(v) for v in values) < 120:
        return [format_si(v, "s", 6) if v and abs(v) < 1e-3 else f"{round(v, 9):g} s" for v in values]
    return [clock_text(v, spacing) for v in values]


# --------------------------------------------------------------------------------------
# Recordings in the scope view
# --------------------------------------------------------------------------------------

_frame_numbers = itertools.count(1)
_COPIED = (
    "volts_per_div", "position_div", "probe", "unit", "unit_per_volt", "unit_offset", "invert", "label",
)  # fmt: skip


def signal_source(instrument: Instrument) -> tuple[bool, str] | None:
    """Tells one scope from another one and from the demo device; None if there is none."""
    info = instrument.device_info
    return (info.is_demo, info.serial) if info is not None else None


OTHER_DEVICE = "Another signal source is in use now, so the {} has ended."


def display_changes(reader: RecordingReader, t_start: float, t_stop: float) -> dict[str, Any]:
    """Scope settings that show a range of a recording on the whole screen, scaled as recorded."""
    span = t_stop - t_start
    changes: dict[str, Any] = {
        "timebase.seconds_per_div": min(
            (s for s in SECONDS_PER_DIV if s * H_DIVS >= span), default=SECONDS_PER_DIV[-1]
        ),
        "timebase.zoom_enabled": False,
        "trigger.position": 0.5,
        "trigger.delay_s": 0.0,
    }
    for channel in CHANNELS:
        recorded = channel in reader.channels
        changes[f"{channel.lower()}.enabled"] = recorded
        if recorded:
            source = reader.settings.channel(channel)
            changes |= {f"{channel.lower()}.{name}": getattr(source, name) for name in _COPIED}
    return changes


def centred_frame(reader: RecordingReader, t_start: float, t_stop: float) -> Frame:
    """All samples of a range with t = 0 in its middle."""
    frame = reader.frame(t_start, t_stop)
    centre = 0.5 * (t_start + t_stop)
    traces = {key: replace(trace, t0=trace.t0 - centre) for key, trace in frame.traces.items()}
    # Every range needs its own number, or measurement statistics would take it for the previous one.
    return replace(frame, traces=traces, seq=-next(_frame_numbers))


def show_in_scope(instrument: Instrument, frame: Frame, changes: Mapping[str, Any]) -> None:
    """Stop the scope and show ``frame``.  Blocks for a moment; call it on a worker thread."""
    stopped = threading.Event()
    unsubscribe = instrument.subscribe("state", lambda s: stopped.set() if s is RunState.STOPPED else None)
    try:
        if instrument.running:
            instrument.stop()
            # The last live frame is still on its way and would replace ours.
            stopped.wait(2.0)
        instrument.update_many(dict(changes))
        instrument.show_frame(frame)
    finally:
        unsubscribe()


# --------------------------------------------------------------------------------------
# Viewer
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class View:
    """Drawn part of a recording."""

    t_start: float
    t_stop: float
    curves: dict[str, tuple[np.ndarray, np.ndarray]]
    gaps: np.ndarray  # (n, 2) start and end in seconds


def load_view(reader: RecordingReader, t_start: float, t_stop: float, columns: int) -> View:
    """Curves for ``columns`` pixels.  Its cost does not depend on the length of the range."""
    t_start, t_stop = max(t_start, reader.t_start), min(t_stop, reader.t_stop)
    if t_stop <= t_start:
        return View(t_start, t_stop, {}, np.empty((0, 2)))
    curves = {}
    for channel in reader.channels:
        if (t_stop - t_start) * reader.sample_rate <= 4 * columns:
            trace = reader.trace(channel, t_start, t_stop)
            curves[channel] = trace.t, trace.y
        else:
            overview = reader.overview(channel, t_start, t_stop, columns)
            x = np.repeat(overview.t, 2)
            y = np.column_stack((overview.low, overview.high))
            y[1::2] = y[1::2, ::-1]  # up and down in turn, so that the line does not cross itself
            curves[channel] = x, y.ravel()
    gaps = [(g.t_start, g.t_stop) for g in reader.gaps_between(t_start, t_stop)[:200]]
    return View(t_start, t_stop, curves, np.array(gaps).reshape(-1, 2))


class RecordingPlot(AnalysisPlot):
    """Curves of both channels with the gaps hatched."""

    def __init__(self, caption: str, tooltip: str) -> None:
        self._gaps = None
        super().__init__("s", "V", caption, tooltip)
        self.lines = {channel: self.dense_curve(channel) for channel in CHANNELS}
        self._gaps = pg.BarGraphItem(x0=[], x1=[], y0=[], height=[])
        self._gaps.setZValue(-5)
        self.item.addItem(self._gaps, ignoreBounds=True)
        self.item.vb.setMouseEnabled(x=True, y=False)
        self.x_axis.set_texts(_time_ticks)
        self.restyle(theme.current())

    def restyle(self, t: theme.Theme) -> None:
        super().restyle(t)
        if self._gaps is not None:
            color = QColor(t.warn)
            color.setAlpha(110)
            self._gaps.setOpts(brush=pg.mkBrush(color, style=Qt.BrushStyle.BDiagPattern), pen=pg.mkPen(color))

    def show_view(self, view: View) -> None:
        for channel, line in self.lines.items():
            line.setData(*view.curves.get(channel, (np.empty(0), np.empty(0))))
        if len(view.gaps):
            low, high = self.item.vb.viewRange()[1]
            size = high - low
            self._gaps.setOpts(
                x0=view.gaps[:, 0],
                x1=view.gaps[:, 1],
                y0=low - size,
                height=np.full(len(view.gaps), 3 * size),
            )
        else:
            self._gaps.setOpts(x0=[], x1=[], y0=[], height=[])


class RecordingViewer(QWidget):
    """Browse a recording of any length: the strip shows all of it, the plot below the chosen range."""

    range_changed = Signal(float, float)

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self._state = state
        self.reader: RecordingReader | None = None
        self.strip = RecordingPlot("", "The whole recording. Drag the marked window or its edges")
        self.strip.setAccessibleName("Whole recording")
        self.strip.item.hideAxis("bottom")
        self.strip.item.hideAxis("left")
        self.strip.item.vb.setMouseEnabled(x=False, y=False)
        self.window_marker = pg.LinearRegionItem()
        self.window_marker.setZValue(20)
        self.window_marker.sigRegionChanged.connect(self._window_moved)
        self.strip.item.addItem(self.window_marker, ignoreBounds=True)
        self.plot = RecordingPlot("", "Wheel: zoom at the pointer, drag: move through the recording")
        self.plot.item.vb.sigXRangeChanged.connect(self._range_moved)
        self._loader = LatestJob(state, self)
        theme.notifier.changed.connect(self._restyle)
        self._restyle(theme.current())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.strip)
        layout.addWidget(self.plot, 1)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.strip.setFixedHeight((2 if is_low(self) else 3) * self.fontMetrics().height())

    def _restyle(self, t: theme.Theme) -> None:
        color = QColor(t.accent)
        for edge in self.window_marker.lines:
            edge.setPen(pg.mkPen(color, width=2))
            edge.setHoverPen(pg.mkPen(t.cursor, width=3))
        color.setAlpha(70)
        self.window_marker.setBrush(color)
        color.setAlpha(110)
        self.window_marker.setHoverBrush(color)

    def open(self, reader: RecordingReader) -> None:
        """Take over ``reader`` and show all of it."""
        self.close_file()
        self.reader = reader
        self._show_reader(reader)
        self.show_all()

    def _show_reader(self, reader: RecordingReader) -> None:
        units = {reader.settings.channel(c).unit for c in reader.channels}
        self.plot.set_y_unit(units.pop() if len(units) == 1 else "")
        start, stop = reader.t_start, reader.t_stop
        strip = load_view(reader, start, stop, _STRIP_COLUMNS)
        self.strip.item.setXRange(start, stop, padding=0)
        self.strip.show_view(strip)
        shortest = 20 / reader.sample_rate
        self.plot.item.vb.setLimits(xMin=start, xMax=stop, minXRange=min(shortest, stop - start))
        values = [y[np.isfinite(y)] for _, y in strip.curves.values()]
        low = min((float(v.min()) for v in values if len(v)), default=-1.0)
        high = max((float(v.max()) for v in values if len(v)), default=1.0)
        margin = 0.08 * (high - low) or 1.0
        self.window_marker.setBounds((start, stop))
        self.plot.set_home((start, stop), (low - margin, high + margin))

    def rescale(self, settings: ScopeSettings) -> None:
        """Show the open recording with the probe factors and units of ``settings``."""
        reader = self.reader
        if reader is not None:
            start, stop = self.visible_range
            reader.rescale(settings)
            self._show_reader(reader)
            self.set_range(start, stop)

    def close_file(self) -> None:
        if self.reader is not None:
            self.reader.close()
            self.reader = None
            empty = View(0.0, 1.0, {}, np.empty((0, 2)))
            self.strip.show_view(empty)
            self.plot.show_view(empty)

    def show_all(self) -> None:
        if self.reader is not None:
            self.set_range(self.reader.t_start, self.reader.t_stop)

    @property
    def visible_range(self) -> tuple[float, float]:
        """Seconds since the start of the recording, limited to what was recorded."""
        start, stop = self.plot.item.vb.viewRange()[0]
        return max(start, self.reader.t_start), min(stop, self.reader.t_stop)

    def set_range(self, start: float, stop: float) -> None:
        self.plot.item.setXRange(start, stop, padding=0)
        self._range_moved()

    def _window_moved(self) -> None:
        start, stop = self.window_marker.getRegion()
        if self.reader is not None and stop > start:
            self.plot.item.setXRange(start, stop, padding=0)

    def _range_moved(self, *_: object) -> None:
        if self.reader is None:
            return
        start, stop = self.visible_range
        self.window_marker.blockSignals(True)
        self.window_marker.setRegion((start, stop))
        self.window_marker.blockSignals(False)
        margin = 0.5 * (stop - start)  # so that a drag does not run into emptiness
        self._loader.submit(
            partial(load_view, self.reader, start - margin, stop + margin, 2 * _COLUMNS),
            self._show_view,
            partial(self._failed, self.reader),
        )
        self.range_changed.emit(start, stop)

    def _failed(self, reader: RecordingReader, error: Exception) -> None:
        if reader is self.reader:  # else another file has been opened meanwhile
            self._state.error.emit(error)

    def _show_view(self, view: View) -> None:
        if self.reader is not None:
            self.plot.show_view(view)


# --------------------------------------------------------------------------------------
# Stream recorder
# --------------------------------------------------------------------------------------

_STREAM_FACTS = (
    ("time", "Duration", "Recorded time, gaps included"),
    ("size", "Size", "Bytes written so far"),
    ("rate", "Rate", "Sample rate and number of channels"),
    ("gaps", "Gaps", "Interruptions: lost samples, a new timebase, or a disk that is too slow"),
    ("queue", "Buffer", "Data that wait for the disk; at 100 % samples are lost"),
    ("free", "Free", "Space on the drive, and how long it lasts at this rate"),
)


class StreamPage(SidebarPanel):
    """Records the raw samples and opens recordings."""

    PATIENCE = 1.0  # s without new samples until the recording is called paused

    recording_changed = Signal(bool)
    _finished = Signal(object)  # RecorderStatus, from the writer thread
    _exported = Signal(float)  # progress, from the export thread

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self._recorder: StreamRecorder | None = None
        self._source: tuple[bool, str] | None = None  # which scope is recorded
        self._remove_tap: Callable[[], None] | None = None
        self._progress = 0, 0.0  # samples in the file, and when there were fewer the last time
        self._paused = ""  # why nothing is recorded at the moment
        self._cancel_export = threading.Event()
        self._build_sidebar()
        self._build_main()
        self._timer = QTimer(self)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._show_status)
        self._finished.connect(self._recording_ended)
        self._exported.connect(lambda share: self.progress.setValue(round(100 * share)))
        for prefix in ("timebase", "ch1", "ch2", "device", "acquisition"):
            state.watch(prefix, self._show_rate, now=False)
        for prefix in ("ch1", "ch2"):
            state.watch(prefix, self._scaling_changed, now=False)
        state.device_changed.connect(self._show_rate)
        state.device_changed.connect(self._device_changed)
        self._show_rate()
        self._show_controls()

    # -- building ----------------------------------------------------------------------

    def _build_sidebar(self) -> None:
        state = self.state
        section = self.section("Record")
        self.record_button = QPushButton()
        self.record_button.clicked.connect(self.toggle_recording)
        section.add_wide(self.record_button)
        self.max_time = NumberField("s", 0.0, 1e7, special={0.0: "No limit"})
        self.max_time.setToolTip("Stop after this time, 0 s to 10 Ms (about 115 days); 0 = no limit")
        self.max_time.setValue(state.preference("recorder/max_seconds", 0.0))
        self.max_time.valueChanged.connect(lambda v: state.preferences.setValue("recorder/max_seconds", v))
        section.add("Longest time", self.max_time)
        self.max_size = NumberField("GB", 0.0, 1e5, step=1.0, special={0.0: "No limit"})
        self.max_size.setToolTip(
            "Stop at this file size, 0 to 100000 GB; 0 = no limit.\n"
            "Recording always ends when less than 0.5 GB are free on the drive"
        )
        self.max_size.setValue(state.preference("recorder/max_gigabytes", 0.0))
        self.max_size.valueChanged.connect(lambda v: state.preferences.setValue("recorder/max_gigabytes", v))
        section.add("Largest file", self.max_size)
        self.note = QLineEdit()
        self.note.setPlaceholderText("Optional")
        self.note.setToolTip("Text that is stored in the file")
        section.add("Note", self.note)
        self.folder = FolderRow(state)
        section.add_wide(self.folder)
        self.rate_note = dim_label(wrap=True)
        section.add_wide(self.rate_note)

    def _build_main(self) -> None:
        self.lamp = Lamp("Red: recording, yellow: paused")
        self.facts = FactLine(_STREAM_FACTS)
        line = QHBoxLayout()
        line.setSpacing(8)
        line.addWidget(self.lamp)
        line.addWidget(self.facts, 1)
        self.live = QWidget()
        self.live.setLayout(line)
        line.setContentsMargins(0, 0, 0, 0)
        self.pause_note = LineLabel()
        set_role(self.pause_note, "warn")
        self.pause_note.hide()

        self.open_button = action_button(
            "Open\N{HORIZONTAL ELLIPSIS}", "Open a recording of any size", self.open_recording
        )
        self.all_button = action_button(
            "Show all", "Show the whole recording", lambda: self.viewer.show_all()
        )
        self.scope_button = action_button(
            "Show in scope",
            "Stop the scope and load the visible range into it, for measurements, decoding and spectrum",
            self.show_range_in_scope,
        )
        self.export_button = action_button(
            "Export range\N{HORIZONTAL ELLIPSIS}",
            "Save the visible range as CSV, WAV, NumPy, MATLAB or as a shorter recording",
            self.export_range,
        )
        self.scale_button = action_button(
            "Use channel settings",
            "Show the recording with the probe factor, unit, offset and inversion that CH1 and CH2 have now",
            self.use_channel_settings,
        )
        self.progress = QProgressBar()
        self.progress.setFixedWidth(120)
        self.progress.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.progress.setAccessibleName("Progress of the export")
        self.cancel_button = action_button("Cancel", "Stop the export", self._cancel_export.set)
        self.info = LineLabel()
        set_role(self.info, "dim")
        tools = FlowLayout()
        for widget in (
            self.open_button, self.all_button, self.scope_button, self.export_button, self.scale_button,
            self.progress, self.cancel_button, self.info,
        ):  # fmt: skip
            tools.addWidget(widget)
        for widget in (self.progress, self.cancel_button):
            widget.hide()

        self.viewer = RecordingViewer(self.state)
        self.viewer.range_changed.connect(lambda _a, _b: self._show_info())
        self.empty = EmptyPage("", "")
        self.pages = QStackedWidget()
        self.pages.addWidget(self.empty)
        self.pages.addWidget(self.viewer)
        self.main_layout.addWidget(self.live)
        self.main_layout.addWidget(self.pause_note)
        self.main_layout.addLayout(tools)
        self.main_layout.addWidget(self.pages, 1)

    # -- recording ---------------------------------------------------------------------

    @property
    def recording(self) -> bool:
        return self._recorder is not None

    def toggle_recording(self) -> None:
        if self._recorder is None:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self) -> None:
        """Write the sample stream to a new file until a limit is reached or the user stops it."""
        instrument = self.state.instrument
        device = instrument.device
        if device is None:
            self.state.error.emit(FileError("There is no signal to record.", "Connect a scope first."))
            return
        prepare_to_run(self.state, "recording")
        name = f"Recording {timestamp()}{SUFFIX}"
        try:
            self._recorder = StreamRecorder(
                paths.unique_path(self.folder.path / name),
                calibration=device.calibration,
                settings=self.state.settings,
                device=device.info,
                note=self.note.text().strip(),
                max_seconds=self.max_time.value(),
                max_bytes=int(self.max_size.value() * GIGABYTE),
                on_finished=self._finished.emit,
            )
        except (FileError, OSError) as error:
            self.state.error.emit(error)
            return
        self._source = signal_source(instrument)
        self._remove_tap = instrument.engine.add_stream_tap(self._tap_for(self._recorder, device))
        self._progress, self._paused = (0, time.monotonic()), ""
        self._timer.start()
        self._show_status()
        self._show_controls()
        self.recording_changed.emit(True)
        try:
            instrument.run()  # also if it runs: it may be waiting for a single event
        except DeviceError as error:
            self.state.error.emit(error)

    def _tap_for(self, recorder: StreamRecorder, device: ScopeDevice) -> Callable[..., None]:
        """Passes on the samples of this scope only, also after it has been unplugged and plugged in again."""
        instrument, source = self.state.instrument, self._source

        def tap(samples: np.ndarray, discontinuity: bool, plan: AcquisitionPlan) -> None:
            nonlocal device
            if instrument.device is not device:
                if signal_source(instrument) != source:
                    return
                device = instrument.device
            recorder.tap(samples, discontinuity, plan)

        return tap

    def _device_changed(self, _: object = None) -> None:
        source = signal_source(self.state.instrument)
        if self._recorder is not None and source is not None and source != self._source:
            self.stop_recording(OTHER_DEVICE.format("recording"))

    def _scaling_changed(self) -> None:
        """A probe factor that is corrected while a recording is going on is right for all of it."""
        keeper = keeper_of(self.state)
        if self._recorder is None or keeper.file or signal_source(self.state.instrument) != self._source:
            return
        settings = keeper.untouched
        if not keeper.file:  # else they are those of a file that has just been opened
            self._recorder.follow(settings)

    def stop_recording(self, reason: str = "") -> None:
        """End the recording; the file is opened as soon as it is complete."""
        recorder = self._recorder
        if recorder is not None and self._remove_tap is not None:
            self._detach()
            self.record_button.setEnabled(False)
            threading.Thread(
                target=recorder.close, args=(reason,), name="close recording", daemon=True
            ).start()

    def _detach(self) -> None:
        if self._remove_tap is not None:
            self._remove_tap()
            self._remove_tap = None

    def _recording_ended(self, status: RecorderStatus) -> None:
        recorder = self._recorder
        if recorder is None:
            return
        self._detach()
        self._timer.stop()
        self._show_status()
        self._recorder, self._paused = None, ""
        self.record_button.setEnabled(True)
        self._show_controls()
        self.recording_changed.emit(False)
        if status.state == "error":
            self.state.error.emit(FileError(status.reason, "What was written before can still be opened."))
        else:
            self.state.message.emit(f"{status.reason} Saved to {recorder.path}", 8000)
        if status.samples:
            self.load(recorder.path)

    def _show_status(self) -> None:
        if self._recorder is None:
            return
        status = self._recorder.status
        plan = self.state.instrument.engine.plan
        speed = status.bytes_written / status.seconds if status.seconds > 0 else 0.0
        left = f", lasts {clock_text(status.free_bytes / speed)}" if speed > 0 else ""
        self.facts.show_values(
            {
                "time": clock_text(status.seconds, 0.1),
                "size": size_text(status.bytes_written),
                "rate": f"{format_si(plan.sample_rate, 'S/s', 3)} \N{MULTIPLICATION SIGN} {len(plan.channels)}",
                "gaps": f"{status.gaps:,}",
                "queue": f"{100 * status.queue_fill:.0f} %",
                "free": size_text(status.free_bytes) + left,
            }
        )
        self.facts.mark("gaps", "warn" if status.gaps else "")
        self.facts.mark(
            "queue", "error" if status.dropped_blocks else "warn" if status.queue_fill > 0.5 else ""
        )
        self._watch_progress(status)
        t = theme.current()
        self.lamp.set_color(t.warn if self._paused else t.error)

    def _watch_progress(self, status: RecorderStatus) -> None:
        """The scope can be stopped at any time, by the user, a mask test or a pulled cable.  Say so."""
        now, before = time.monotonic(), self._paused
        if status.samples != self._progress[0] or self._remove_tap is None:
            self._progress, self._paused = (status.samples, now), ""
        elif now - self._progress[1] > self.PATIENCE:
            self._paused = standstill(self.state.instrument)
        if self._paused != before:
            self._show_controls()
            if self._paused and not before:
                self.state.message.emit(f"Recording paused: {self._paused}", 15_000)

    def _show_controls(self) -> None:
        busy = self._recorder is not None
        self.record_button.setText("Stop recording" if busy else "Start recording")
        self.record_button.setToolTip(
            "End the recording and open it" if busy else "Write every sample to a file"
        )
        set_emphasis(self.record_button, "danger" if busy else "primary")
        for widget in (self.max_time, self.max_size, self.note, self.folder):
            widget.setEnabled(not busy)
        self.live.setVisible(busy)
        self.pause_note.setText(f"Paused: {self._paused}")
        self.pause_note.setVisible(bool(self._paused))
        if busy:
            title = "Recording paused" if self._paused else "Recording"
            self.empty.set_texts(title, "The recording opens here as soon as you stop it.")
        else:
            self.empty.set_texts(
                "No recording open",
                "Press Start recording to write every sample to the disk, or open a recording. "
                "It may be larger than the memory of the PC.",
            )
        for button in (self.all_button, self.scope_button, self.export_button, self.scale_button):
            button.setEnabled(self.viewer.reader is not None)

    def _show_rate(self, *_: object) -> None:
        """What the present settings mean for the size of the file."""
        plan = self.state.instrument.engine.plan
        per_hour = plan.sample_rate * len(plan.channels) * 3600
        text = (
            f"{format_si(plan.sample_rate, 'S/s', 3)}, {len(plan.channels)} "
            f"channel{'s' if len(plan.channels) > 1 else ''}: {size_text(per_hour)} per hour. "
            "Timebase and sample rate decide."
        )
        if plan.block:
            text += " This rate works in blocks only, so the recording has gaps between them."
        self.rate_note.setText(text)
        set_role(self.rate_note, "warn" if plan.block else "dim")

    # -- recordings --------------------------------------------------------------------

    def open_recording(self) -> None:
        path = ask_open_path(self.state, self, "Open recording", f"Recording (*{SUFFIX})", RECORDING_FOLDER)
        if path is not None:
            self.load(path)

    def load(self, path: Path) -> None:
        """Open ``path`` in the viewer.  A damaged file needs a moment, so it happens in the background."""
        self.state.run_in_background(partial(RecordingReader, path), self._opened)

    def _opened(self, reader: RecordingReader) -> None:
        self.viewer.open(reader)
        self.pages.setCurrentIndex(1)
        self._show_info()
        self._show_controls()

    def use_channel_settings(self) -> None:
        self.viewer.rescale(self.state.settings)
        self._show_info()
        self.state.message.emit(
            "The recording is shown with the present probe factors and units. The file has not been changed; "
            "Export range saves a recording with them.",
            10_000,
        )

    def _show_info(self) -> None:
        reader = self.viewer.reader
        if reader is None:
            return
        start, stop = self.viewer.visible_range
        count = round((stop - start) * reader.sample_rate)
        gaps = f", {reader.gap_count:,} gaps" if reader.gap_count else ", no gaps"
        self.info.setText(
            f"{format_si(stop - start, 's', 3)} of {format_si(reader.t_stop - reader.t_start, 's', 3)}, "
            f"{count:,} samples at {format_si(reader.sample_rate, 'S/s', 3)}{gaps}"
            + (", probe or unit changed" if reader.rescaled else "")
        )
        facts = [str(reader.path), f"Recorded {datetime.fromtimestamp(reader.created):%Y-%m-%d %H:%M:%S}"]
        self.info.setToolTip("\n".join([*facts, *filter(None, [reader.note]), *reader.warnings]))
        self.info.updateGeometry()

    def show_range_in_scope(self) -> None:
        """Load the visible range into the instrument."""
        reader = self.viewer.reader
        if reader is None:
            return
        start, stop = self.viewer.visible_range
        changes = display_changes(reader, start, stop)
        instrument, looking = self.state.instrument, looking_at_file(self.state)
        self.scope_button.setEnabled(False)

        def work() -> None:
            frame = centred_frame(reader, start, stop)
            with looking:
                show_in_scope(instrument, frame, changes)

        def done(_: None) -> None:
            self.scope_button.setEnabled(True)
            self.state.message.emit(
                "Recording shown in the scope. Press Run to return to the live signal.", 8000
            )

        def failed(error: Exception) -> None:
            self.scope_button.setEnabled(True)
            self.state.error.emit(error)

        self.state.run_in_background(work, done, failed)

    def export_range(self) -> None:
        """Save the visible range in a format of the user's choice."""
        reader = self.viewer.reader
        if reader is None:
            return
        filters = ";;".join([*(e.file_filter for e in EXPORTERS.values()), f"Shorter recording (*{SUFFIX})"])
        target = ask_save_path(self.state, self, "Export range", f"{reader.path.stem} range.csv", filters)
        if target is None:
            return
        start, stop = self.viewer.visible_range
        self._cancel_export.clear()

        def report(share: float) -> bool:
            self._exported.emit(share)
            return not self._cancel_export.is_set()

        self._show_export(True)
        self.state.run_in_background(
            partial(reader.export_range, target, start, stop, progress=report),
            self._export_done,
            self._export_failed,
        )

    def _show_export(self, busy: bool) -> None:
        self.progress.setValue(0)
        self.progress.setVisible(busy)
        self.cancel_button.setVisible(busy)
        for button in (self.export_button, self.open_button):
            button.setEnabled(not busy)

    def _export_done(self, result: ExportResult) -> None:
        self._show_export(False)
        self.state.message.emit(" ".join([f"Saved to {result.path}.", *result.notices]), 8000)

    def _export_failed(self, error: Exception) -> None:
        self._show_export(False)
        if isinstance(error, ExportCancelled):
            self.state.message.emit("Export cancelled, no file was written.", 4000)
        else:
            self.state.error.emit(error)

    def shutdown(self) -> None:
        """Complete the file before the program ends."""
        self._cancel_export.set()
        self._detach()
        if self._recorder is not None:
            self._recorder.close()
        self.viewer.close_file()


class FolderRow(QWidget):
    """Where recordings and logs go, with a button to change it."""

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self._state = state
        self.label = ElidedLabel(Qt.TextElideMode.ElideMiddle)
        choose = action_button("\N{HORIZONTAL ELLIPSIS}", "Choose another folder", self._choose)
        choose.setAccessibleName("Choose folder")
        choose.setMaximumWidth(4 * self.fontMetrics().height())
        show = action_button("Show", "Open the folder", self._show_folder)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        row.addWidget(QLabel("Folder"))
        row.addWidget(self.label, 1)
        row.addWidget(choose)
        row.addWidget(show)
        self._show_path()

    @property
    def path(self) -> Path:
        return folder(self._state, RECORDING_FOLDER)

    def _show_path(self) -> None:
        self.label.setText(str(self.path))
        self.label.setToolTip(str(self.path))

    def _choose(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Folder for recordings", str(self.path))
        if chosen:
            self._state.preferences.setValue(RECORDING_FOLDER, chosen)
            self._show_path()

    def _show_folder(self) -> None:
        open_path(self.path)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._show_path()  # the other page may have changed it


# --------------------------------------------------------------------------------------
# Measurement log
# --------------------------------------------------------------------------------------

_CONDITIONS = (
    ("", "No alarm"),
    ("above", "Above the upper limit"),
    ("below", "Below the lower limit"),
    ("outside", "Outside the limits"),
    ("inside", "Between the limits"),
)
_LOG_FACTS = (
    ("time", "Running", "Time since the start of the log"),
    ("rows", "Rows", "Lines written to the file"),
    ("alarms", "Alarms", "How often a limit was violated"),
    ("file", "File", "The table that is being written"),
)
_TREND_ROWS = 5000


def request_key(request: MeasurementRequest) -> str:
    """Stable name of a measurement for the stored choices."""
    return f"{request.kind}|{request.source}|{request.source2}"


def request_title(request: MeasurementRequest) -> str:
    sources = f"{request.source}, {request.source2}" if request.source2 else request.source
    label = REGISTRY[request.kind].label if request.kind in REGISTRY else request.kind
    return f"{label} {sources}"


@dataclass(frozen=True)
class AlarmRule:
    """Limit of one measurement as the user entered it."""

    condition: str = ""
    low: float = 0.0
    high: float = 1.0
    hysteresis: float = 0.0
    delay_s: float = 0.0

    def limit(self, column: str) -> Limit | None:
        if not self.condition:
            return None
        low, high = sorted((self.low, self.high))
        if self.condition == "above":
            low, high = -math.inf, self.high
        elif self.condition == "below":
            low, high = self.low, math.inf
        return Limit(column, self.condition, low, high, self.hysteresis, self.delay_s)

    def text(self, unit: str) -> str:
        low, high = sorted((self.low, self.high))
        return {
            "above": f"> {format_si(self.high, unit, 3)}",
            "below": f"< {format_si(self.low, unit, 3)}",
            "outside": f"outside {format_si(low, unit, 3)} to {format_si(high, unit, 3)}",
            "inside": f"inside {format_si(low, unit, 3)} to {format_si(high, unit, 3)}",
        }.get(self.condition, "")


class LogPage(SidebarPanel):
    """Writes measured values to a table at a fixed interval and watches limits."""

    PATIENCE = 3.0  # s without new values, besides the length of two records, until the user is told

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self._log: MeasurementLogger | None = None
        self._source: tuple[bool, str] | None = None  # which scope it is about
        self._fed = 0.0  # when the last values came
        self._last_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._units: dict[str, str] = {}
        self._rules: dict[str, AlarmRule] = self._load_rules()
        self._skipped: set[str] = set(json.loads(state.preference("logger/skipped", "[]")))
        self._build_sidebar()
        self._build_main()
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._show_status)
        # Not show_result(): a log must go on while the panel is hidden.
        state.result.connect(self._feed)
        state.device_changed.connect(self._device_changed)
        state.watch("measurements", self._sync)
        self._show_controls()

    # -- building ----------------------------------------------------------------------

    def _build_sidebar(self) -> None:
        state = self.state
        section = self.section("Log")
        self.log_button = QPushButton()
        self.log_button.clicked.connect(self.toggle_log)
        section.add_wide(self.log_button)
        self.interval = NumberField(
            "s", 0.1, 86_400.0, sequence=(0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60, 300, 600, 3600)
        )
        self.interval.setToolTip("Time between two rows, 0.1 s to one day")
        self.interval.setValue(state.preference("logger/interval", 1.0))
        self.interval.valueChanged.connect(lambda v: state.preferences.setValue("logger/interval", v))
        section.add("Interval", self.interval)
        names = {"last": "Last value", "mean": "Mean", "min": "Smallest", "max": "Largest"}
        self.aggregate = ComboBox([(a, names[a]) for a in AGGREGATES])
        self.aggregate.setToolTip("What is written of all values that were measured since the previous row")
        self.aggregate.set_data(state.preference("logger/aggregate", "last"))
        self.aggregate.picked.connect(lambda v: state.preferences.setValue("logger/aggregate", v))
        section.add("Value", self.aggregate)
        self.daily = QCheckBox()
        self.daily.setToolTip("Begin a new file at midnight")
        self.daily.setChecked(state.preference("logger/daily", False))
        self.daily.clicked.connect(lambda v: state.preferences.setValue("logger/daily", v))
        section.add("One file per day", self.daily)
        self.folder = FolderRow(state)
        section.add_wide(self.folder)

        section = self.section("Alarm")
        self.alarm_title = dim_label(wrap=True)
        section.add_wide(self.alarm_title)
        self.condition = ComboBox(_CONDITIONS)
        self.condition.setToolTip("When the selected measurement raises an alarm")
        self.condition.picked.connect(lambda c: self._change_rule(condition=c))
        section.add("Alarm if", self.condition)
        self.low, self.high, self.hysteresis = NumberField(), NumberField(), NumberField("", 0.0)
        self.delay = NumberField("s", 0.0, 3600.0)
        for field, name, attribute, hint in (
            (self.high, "Upper limit", "high", "Highest value without alarm"),
            (self.low, "Lower limit", "low", "Lowest value without alarm"),
            (
                self.hysteresis,
                "Hysteresis",
                "hysteresis",
                "The alarm ends when the value is back by this much",
            ),
            (
                self.delay,
                "Delay",
                "delay_s",
                "The alarm starts after the condition held for this time, 0 to 1 h",
            ),
        ):
            field.setToolTip(hint)
            field.valueChanged.connect(lambda value, a=attribute: self._change_rule(**{a: value}))
            section.add(name, field)
        self.beep = QCheckBox()
        self.beep.setToolTip("Play the warning sound of the system when an alarm begins")
        self.beep.setChecked(state.preference("logger/beep", True))
        self.beep.clicked.connect(lambda v: state.preferences.setValue("logger/beep", v))
        section.add("Beep", self.beep)

    def _build_main(self) -> None:
        self.lamp = Lamp("Green: logging, yellow: no new values, red: alarm, grey: off")
        self.facts = FactLine(_LOG_FACTS)
        line = QHBoxLayout()
        line.setSpacing(8)
        line.addWidget(self.lamp)
        line.addWidget(self.facts, 1)
        self.problem = LineLabel()
        self.problem.hide()

        self.list = QTreeWidget()
        self.list.setHeaderLabels(["Measurement", "Value", "Alarm if"])
        self.list.setRootIsDecorated(False)
        self.list.setAlternatingRowColors(True)
        self.list.setAccessibleName("Measurements to log")
        self.list.setToolTip("Tick what the log should contain. Select a row to see its trend and alarm")
        self.list.setMinimumSize(200, 80)
        header = self.list.header()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.list.itemChanged.connect(self._ticked)
        self.list.currentItemChanged.connect(lambda _new, _old: self._show_selected())
        self.trend = AnalysisPlot("s", "", "Trend", "Logged values of the selected measurement")
        self.trend.x_axis.set_texts(_time_ticks)
        self._curve = self.trend.curve("CH2", connect="finite")
        self._limit_lines = [pg.InfiniteLine(angle=0) for _ in range(2)]
        for limit_line in self._limit_lines:
            limit_line.hide()
            self.trend.item.addItem(limit_line, ignoreBounds=True)
        theme.notifier.changed.connect(self._restyle)
        self._restyle(theme.current())

        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        column.addLayout(line)
        column.addWidget(self.problem)
        column.addWidget(AdaptiveSplitter((self.list, 1), (self.trend, 1)), 1)
        hint = EmptyPage(
            "Nothing to log",
            "Add measurements in the Measurements panel first. The log writes their values to a table.",
            action_button("Add frequency and RMS of CH1", "Measure CH1 and log it", self._add_examples),
        )
        self.pages = QStackedWidget()
        self.pages.addWidget(page)
        self.pages.addWidget(hint)
        self.main_layout.addWidget(self.pages, 1)

    def _restyle(self, t: theme.Theme) -> None:
        for line in self._limit_lines:
            line.setPen(pg.mkPen(t.warn, style=Qt.PenStyle.DashLine))

    def _add_examples(self) -> None:
        present = self.state.settings.copy().measurements
        self.state.set(
            "measurements", [*present, *(MeasurementRequest(kind, "CH1") for kind in ("freq", "vrms"))]
        )

    # -- choices -----------------------------------------------------------------------

    def _load_rules(self) -> dict[str, AlarmRule]:
        with suppress(ValueError, TypeError, AttributeError):
            stored = json.loads(self.state.preference("logger/limits", "{}"))
            return {key: AlarmRule(**values) for key, values in stored.items()}
        return {}

    @property
    def requests(self) -> list[MeasurementRequest]:
        """Active measurements, each only once."""
        active = [r for r in self.state.settings.measurements if r.enabled and r.kind in REGISTRY]
        return list({request_key(r): r for r in active}.values())

    def _sync(self) -> None:
        """Measurements were added or removed."""
        requests = self.requests
        selected = self.list.currentItem()
        chosen = selected.data(0, Qt.ItemDataRole.UserRole) if selected else ""
        self.list.blockSignals(True)
        self.list.clear()
        for request in requests:
            key = request_key(request)
            item = QTreeWidgetItem([request_title(request), "---", ""])
            item.setData(0, Qt.ItemDataRole.UserRole, key)
            ticked = key not in self._skipped
            item.setCheckState(0, Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)
            item.setFont(1, theme.mono_font())
            width = self.fontMetrics().horizontalAdvance(item.text(0)) + 40  # with the check box
            item.setSizeHint(0, QSize(width, row_height(self)))
            self.list.addTopLevelItem(item)
            if key == chosen or self.list.currentItem() is None:
                self.list.setCurrentItem(item)
        self.list.setColumnWidth(1, self.fontMetrics().horizontalAdvance("-000.00 MHz") + 16)
        self.list.blockSignals(False)
        self.pages.setCurrentIndex(0 if requests or self._log else 1)
        self._show_rules()
        self._show_selected()
        self._show_controls()

    def _items(self) -> list[QTreeWidgetItem]:
        return [self.list.topLevelItem(i) for i in range(self.list.topLevelItemCount())]

    @staticmethod
    def _key(item: QTreeWidgetItem) -> str:
        return item.data(0, Qt.ItemDataRole.UserRole)

    def _ticked(self, item: QTreeWidgetItem, column: int) -> None:
        if column != 0:
            return
        if item.checkState(0) == Qt.CheckState.Checked:
            self._skipped.discard(self._key(item))
        else:
            self._skipped.add(self._key(item))
        self.state.preferences.setValue("logger/skipped", json.dumps(sorted(self._skipped)))
        self._show_controls()

    def _selected_key(self) -> str:
        item = self.list.currentItem()
        return self._key(item) if item is not None else ""

    def _change_rule(self, **changes: Any) -> None:
        key = self._selected_key()
        if not key:
            return
        self._rules[key] = replace(self._rules.get(key, AlarmRule()), **changes)
        stored = {k: vars(rule) for k, rule in self._rules.items()}
        self.state.preferences.setValue("logger/limits", json.dumps(stored))
        self._show_rules()
        self._show_selected()

    def _show_rules(self) -> None:
        self.list.blockSignals(True)
        for item in self._items():
            rule = self._rules.get(self._key(item), AlarmRule())
            item.setText(2, rule.text(self._units.get(self._key(item), "")))
        self.list.blockSignals(False)

    def _show_selected(self) -> None:
        """Alarm fields and trend of the selected measurement."""
        item = self.list.currentItem()
        key = self._selected_key()
        rule = self._rules.get(key, AlarmRule())
        unit = self._units.get(key, "")
        self.alarm_title.setText(item.text(0) if item is not None else "Select a measurement in the list.")
        self.condition.set_data(rule.condition)
        for field, value in (
            (self.low, rule.low),
            (self.high, rule.high),
            (self.hysteresis, rule.hysteresis),
        ):
            field.setUnit(unit)
            field.setValue(value)
        self.delay.setValue(rule.delay_s)
        uses_low = rule.condition in ("below", "inside", "outside")
        uses_high = rule.condition in ("above", "inside", "outside")
        editable = self._log is None and bool(key)
        self.condition.setEnabled(editable)
        self.low.setEnabled(editable and uses_low)
        self.high.setEnabled(editable and uses_high)
        for field in (self.hysteresis, self.delay):
            field.setEnabled(editable and bool(rule.condition))
        for line, used, value in zip(
            self._limit_lines, (uses_low, uses_high), (rule.low, rule.high), strict=True
        ):
            line.setVisible(used)
            line.setPos(value)
        self.trend.set_y_unit(unit)
        self._show_trend()

    # -- logging -----------------------------------------------------------------------

    @property
    def logging(self) -> bool:
        return self._log is not None

    def toggle_log(self) -> None:
        if self._log is None:
            self.start_log()
        else:
            self.stop_log()

    def _chosen(self) -> list[MeasurementRequest]:
        return [r for r in self.requests if request_key(r) not in self._skipped]

    def start_log(self) -> None:
        """Write the ticked measurements to a new file."""
        chosen = self._chosen()
        if not chosen:
            return
        prepare_to_run(self.state, "log")
        self._titles = {request_key(r): request_title(r) for r in chosen}
        columns = [Column(self._titles[k], self._units.get(k, "")) for k in self._titles]
        limits = [self._rules[k].limit(title) for k, title in self._titles.items() if k in self._rules]
        path = paths.unique_path(self.folder.path / f"Log {timestamp()}.csv")
        try:
            log = MeasurementLogger(
                path,
                columns,
                interval_s=self.interval.value(),
                aggregate=str(self.aggregate.currentData()),
                limits=[limit for limit in limits if limit is not None],
                on_alarm=self._alarm,
                rotate_daily=self.daily.isChecked(),
            )
        except (FileError, ValueError) as error:
            self.state.error.emit(error)
            return
        log.start()
        self._log, self._source = log, signal_source(self.state.instrument)
        self._last_series, self._fed = {}, time.monotonic()
        with suppress(DeviceError):  # without a device the log starts empty and waits
            self.state.instrument.run()  # also if it runs: it may be waiting for a single event
        self._timer.start()
        self._show_status()
        self._show_controls()
        self._show_selected()

    def _device_changed(self, _: object = None) -> None:
        source = signal_source(self.state.instrument)
        if self._log is None or source is None:
            return
        self._source = self._source or source  # the log had begun without a scope
        if source != self._source:
            self.stop_log(OTHER_DEVICE.format("log"))

    def stop_log(self, reason: str = "") -> None:
        log = self._log
        if log is None:
            return
        self._timer.stop()
        log.close()
        self._show_status()
        self._log = None
        self.problem.hide()
        self._show_rules()
        self.facts.show_values({"alarms": f"{sum(n for _, n in log.alarm_counts):,}"})
        self.facts.mark("alarms", "")
        self._show_controls()
        self._show_selected()
        if log.error:
            self.state.error.emit(FileError(log.error, "Rows that could not be written are lost."))
        else:
            self.state.message.emit(f"{reason} {log.rows:,} rows saved to {log.path}".strip(), 8000)

    def _feed(self, result: AnalysisResult) -> None:
        """Every result, also while the panel is hidden."""
        values, changed = {}, False
        for value in result.measurements:
            key = request_key(value.request)
            trace = result.frame.traces.get(value.request.source)
            unit = unit_for(value.request.kind, trace.unit if trace is not None else "V")
            changed |= self._units.get(key) != unit
            self._units[key] = unit
            values[key] = value.value
        self._fed = time.monotonic()
        same = signal_source(self.state.instrument) in (None, self._source)
        if self._log is not None and same:
            self._log.update({self._titles[k]: v for k, v in values.items() if k in self._titles})
        if changed and self._log is None:
            self._show_rules()
            self._show_selected()

    def show_result(self, result: AnalysisResult) -> None:
        self.list.blockSignals(True)
        for value in result.measurements:
            for item in self._items():
                if self._key(item) == request_key(value.request):
                    trace = result.frame.traces.get(value.request.source)
                    item.setText(
                        1, format_value(value.request.kind, value.value, trace.unit if trace else "V")
                    )
        self.list.blockSignals(False)

    def _alarm(self, event: AlarmEvent) -> None:
        if event.active:
            if self.beep.isChecked():
                QApplication.beep()
            key = next(k for k, title in self._titles.items() if title == event.limit.column)
            text = format_si(event.value, self._units.get(key, ""))
            self.state.message.emit(f"Alarm: {event.limit.column} is {text}", 10_000)
        self._show_status()

    def _show_status(self) -> None:
        log = self._log
        if log is None:
            return
        count = sum(n for _, n in log.alarm_counts)
        active = {limit.column for limit in log.active_alarms}
        self.facts.show_values(
            {
                "time": clock_text(log.elapsed),
                "rows": f"{log.rows:,}",
                "alarms": f"{count:,}" + (" (active now)" if active else ""),
                "file": log.path.name,
            }
        )
        self.facts.mark("alarms", "error" if active else "")
        t = theme.current()
        missing = self._why_no_values()
        self.lamp.set_color(t.error if active or log.error else t.warn if missing else t.ok)
        if log.error:
            text = f"{log.error} The rows are kept in memory until the file can be written again."
        else:
            text = f"The new rows are empty: {missing}" if missing else ""
        set_role(self.problem, "error" if log.error else "warn")
        self.problem.setText(text)
        self.problem.setVisible(bool(text))
        self.list.blockSignals(True)
        for item in self._items():
            alarmed = self._titles.get(self._key(item)) in active
            item.setForeground(1, QColor(t.error if alarmed else t.text))
            rule = self._rules.get(self._key(item), AlarmRule())
            item.setText(2, ("ALARM  " if alarmed else "") + rule.text(self._units.get(self._key(item), "")))
        self.list.blockSignals(False)
        self._keep_series(log)
        self._show_trend()

    def _why_no_values(self) -> str:
        """Reason if no values have come for a while, else ""."""
        instrument = self.state.instrument
        if time.monotonic() - self._fed <= self.PATIENCE + 2 * instrument.engine.plan.duration:
            return ""
        if instrument.state is RunState.ARMED:
            return "the scope waits for a trigger."
        return standstill(instrument)

    def _keep_series(self, log: MeasurementLogger) -> None:
        series = log.series(_TREND_ROWS)
        self._last_series = {name: (series.elapsed, values) for name, values in series.values.items()}

    def _show_trend(self) -> None:
        item = self.list.currentItem()
        title = item.text(0) if item is not None else ""
        x, y = self._last_series.get(title, (np.empty(0), np.empty(0)))
        self._curve.setData(x, y)
        self.trend.set_caption(title or "Trend")
        self.trend.set_message("" if len(x) else "Start the log to see the trend")

    def _show_controls(self) -> None:
        busy = self._log is not None
        self.log_button.setText("Stop log" if busy else "Start log")
        self.log_button.setEnabled(busy or bool(self._chosen()))
        self.log_button.setToolTip("End the log" if busy else "Write the ticked measurements to a CSV file")
        set_emphasis(self.log_button, "danger" if busy else "primary")
        for widget in (self.interval, self.aggregate, self.daily, self.folder):
            widget.setEnabled(not busy)
        self.list.blockSignals(True)  # new flags count as a change of the item
        for item in self._items():
            flags = item.flags()
            box = Qt.ItemFlag.ItemIsUserCheckable
            item.setFlags(flags & ~box if busy else flags | box)
        self.list.blockSignals(False)
        if not busy:
            self.lamp.set_color(theme.current().dim)

    def shutdown(self) -> None:
        """Write the last rows before the program ends."""
        if self._log is not None:
            self._log.close()


# --------------------------------------------------------------------------------------
# Panel
# --------------------------------------------------------------------------------------


class RecorderPanel(Panel):
    """Stream recorder and measurement logger."""

    recording_changed = Signal(bool)

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self.stream, self.log = StreamPage(state), LogPage(state)
        self.stream.recording_changed.connect(self.recording_changed)
        self.tabs = bare_tabs()
        self.tabs.addTab(self.stream, "Samples")
        self.tabs.addTab(self.log, "Measurement log")
        self.tabs.setTabToolTip(0, "Write every sample to the disk and browse recordings")
        self.tabs.setTabToolTip(1, "Write measured values to a table at a fixed interval")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tabs)
        QCoreApplication.instance().aboutToQuit.connect(self.shutdown)

    @property
    def recording(self) -> bool:
        return self.stream.recording

    def toggle_recording(self) -> None:
        """Start or stop the stream recorder, e.g. from a menu."""
        self.stream.toggle_recording()

    def shutdown(self) -> None:
        """Close all files.  Runs by itself when the application quits."""
        self.stream.shutdown()
        self.log.shutdown()
