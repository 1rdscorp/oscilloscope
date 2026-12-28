# SPDX-License-Identifier: GPL-3.0-or-later
"""History of past acquisitions: browse, replay, overlay, search, segmented capture, save."""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QObject,
    QPoint,
    QPointF,
    QRectF,
    QSize,
    Qt,
    QTimer,
)
from PySide6.QtGui import QColor, QHideEvent, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QHeaderView,
    QMenu,
    QProgressBar,
    QSlider,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from scopestudio.acquisition.history import frame_bytes
from scopestudio.core import types as T
from scopestudio.core.units import format_si
from scopestudio.dsp import measurements as M
from scopestudio.dsp.interpolation import decimate_minmax, interleave_minmax
from scopestudio.dsp.math_channels import evaluate_all
from scopestudio.dsp.persistence import PersistenceMap, color_palette
from scopestudio.instrument import AnalysisResult
from scopestudio.io.session import Session, save_session
from scopestudio.trigger.engine import TriggerInput, describe, find_triggers
from scopestudio.ui import icons, theme
from scopestudio.ui.docks.base import Panel, is_seen
from scopestudio.ui.docks.common import (
    NUMBER_ALIGNMENT,
    AdaptiveSplitter,
    Hint,
    LatestJob,
    Throttle,
    ToolRow,
    TraceCombo,
    VerticalScroll,
    bare_tabs,
    mono_width,
    screen_window,
    tidy_table,
)
from scopestudio.ui.docks.measurements import (
    thresholds,
)
from scopestudio.ui.files import (
    SESSION_FOLDER,
    ask_save_path,
    save_in_background,
    timestamp,
)
from scopestudio.ui.plots import ThemedPlot
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    CountField,
    Segmented,
    SiSpinBox,
    action_button,
    dim_label,
    tool_button,
)

SPEEDS = ((2.0, "2 per s"), (5.0, "5 per s"), (10.0, "10 per s"), (25.0, "25 per s"), (0.0, "As recorded"))
CONDITIONS = (
    (">", "above"),
    ("<", "below"),
    ("in", "between"),
    ("out", "outside"),
    ("nan", "not measurable"),
)
THUMBNAIL_COLUMNS = 70


# --------------------------------------------------------------------------------------
# Frames
# --------------------------------------------------------------------------------------


def frame_interval(earlier: T.Frame, later: T.Frame) -> float:
    """Seconds between two triggers: exact within one run, from the PC clock across a restart."""
    seconds = later.stream_time - earlier.stream_time
    by_clock = later.wall_time - earlier.wall_time
    return seconds if seconds > 0 and abs(seconds - by_clock) < 1.0 + 0.1 * abs(by_clock) else by_clock


def time_of_day(unix: float) -> str:
    """Local time of day with microseconds."""
    whole = math.floor(unix)
    return time.strftime("%H:%M:%S", time.localtime(whole)) + f".{int((unix - whole) * 1e6):06d}"


@dataclass(frozen=True)
class Condition:
    """A measured value compared with one or two limits."""

    kind: str
    source: str
    test: str  # key of CONDITIONS
    low: float
    high: float

    def matches(self, value: float) -> bool:
        if not math.isfinite(value):
            return self.test == "nan"
        low, high = sorted((self.low, self.high))
        return {
            ">": value > self.low,
            "<": value < self.low,
            "in": low <= value <= high,
            "out": not low <= value <= high,
            "nan": False,
        }[self.test]


def frame_traces(frame: T.Frame, s: T.ScopeSettings, source: str) -> dict[str, T.Trace]:
    """Traces of a stored frame.  Math is not stored and has to be computed again."""
    if source.startswith("MATH"):
        return {**frame.traces, **evaluate_all(s.math, frame.traces).traces}
    return frame.traces


def search_values(
    frames: Sequence[T.Frame], s: T.ScopeSettings, condition: Condition, levels: tuple[float, float, float]
) -> dict[int, str]:
    """Frame number -> measured value as text, for every frame that satisfies ``condition``."""
    found = {}
    second = "CH1" if condition.source == "CH2" else "CH2"
    request = T.MeasurementRequest(condition.kind, condition.source, second)
    window = screen_window(s)
    for index, frame in enumerate(frames):
        traces = frame_traces(frame, s, condition.source)
        if condition.source not in traces:
            continue
        gated = {
            k: t if frame.roll else t.slice(*window)
            for k, t in traces.items()
            if k in (condition.source, second)
        }
        value = M.measure_many([request], gated, thresholds=levels)[0]
        if condition.matches(value):
            found[index] = M.format_value(condition.kind, value, traces[condition.source].unit)
    return found


def search_events(
    frames: Sequence[T.Frame], s: T.ScopeSettings, units_per_div: Callable[[str], float], *, others_only: bool
) -> dict[int, str]:
    """Frame number -> number of trigger events, for every frame that contains one.

    ``others_only`` leaves out the event at t = 0 that caused the acquisition.
    """
    found = {}
    for index, frame in enumerate(frames):
        traces = frame_traces(frame, s, s.trigger.source)
        reference = traces.get(s.trigger.source) or next(iter(traces.values()), None)
        if reference is None:
            continue
        inputs = TriggerInput(
            {k: t.y for k, t in traces.items() if abs(t.dt - reference.dt) < 1e-6 * reference.dt},
            reference.dt,
            {k: units_per_div(k) for k in traces},
            lsb={k: t.lsb for k, t in traces.items() if t.lsb > 0},
        )
        times = reference.t0 + find_triggers(inputs, s.trigger) * reference.dt
        if others_only:
            times = times[np.abs(times) > 2 * reference.dt]
        if len(times):
            count = f"{len(times)} event" + ("s" if len(times) != 1 else "")
            found[index] = f"{count}, first at {format_si(float(times[0]), 's')}"
    return found


def overlay_image(
    frames: Sequence[T.Frame],
    source: str,
    size: tuple[int, int],
    view: tuple[tuple[float, float], tuple[float, float]],
    color: str,
) -> tuple[np.ndarray, int]:
    """(RGBA picture of all frames on top of each other, number of frames in it)."""
    screen = PersistenceMap(*size, time_constant=math.inf, palette=color_palette(color))
    screen.set_view(*view)
    for frame in frames:
        trace = frame.traces.get(source)
        if trace is not None:
            part = trace.slice(*view[0])
            screen.add(part.t, part.y)
    return screen.image, screen.traces


# --------------------------------------------------------------------------------------
# Table
# --------------------------------------------------------------------------------------


class HistoryModel(QAbstractTableModel):
    """The stored frames, oldest first, optionally only those a search has found."""

    COLUMNS = ("#", "Time", "Interval", "Waveform", "Found")
    WAVEFORM, FOUND = 3, 4

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.frames: list[T.Frame] = []
        self.found: dict[int, str] = {}  # frame.seq -> text
        self.only_found = False
        self.current: int | None = None  # seq of the frame on the screen
        self._rows: list[int] = []  # table row -> index into frames

    def set_frames(self, frames: list[T.Frame]) -> bool:
        """Take over a new list; False if nothing changed."""
        ends = lambda items: (len(items), items[0].seq, items[-1].seq) if items else (0, 0, 0)  # noqa: E731
        if ends(frames) == ends(self.frames):
            return False
        self.beginResetModel()
        self.frames = frames
        self._filter()
        self.endResetModel()
        return True

    def set_found(self, found: dict[int, str], only_found: bool) -> None:
        self.beginResetModel()
        self.found, self.only_found = found, only_found
        self._filter()
        self.endResetModel()

    def _filter(self) -> None:
        keep = self.found if self.only_found else None
        self._rows = [i for i, f in enumerate(self.frames) if keep is None or f.seq in keep]

    def set_current(self, seq: int | None) -> None:
        if seq != self.current:
            self.current = seq
            if self._rows:
                self.dataChanged.emit(self.index(0, 0), self.index(len(self._rows) - 1, self.FOUND))

    def frame_at(self, row: int) -> T.Frame:
        return self.frames[self._rows[row]]

    def row_of(self, index: int) -> int:
        """Table row of a frame, -1 if it is filtered out."""
        return self._rows.index(index) if index in self._rows else -1

    def rowCount(self, parent: QModelIndex | None = None) -> int:
        return 0 if parent is not None and parent.isValid() else len(self._rows)

    def columnCount(self, parent: QModelIndex | None = None) -> int:
        return len(self.COLUMNS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = 0) -> Any:
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self.COLUMNS[section]
        if role == Qt.ItemDataRole.TextAlignmentRole and section in (0, 2):
            return int(NUMBER_ALIGNMENT)
        return None

    def data(self, index: QModelIndex, role: int = 0) -> Any:
        number = self._rows[index.row()]
        frame, column = self.frames[number], index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            return self._text(number, frame, column)
        if role == Qt.ItemDataRole.TextAlignmentRole and column in (0, 2):
            return int(NUMBER_ALIGNMENT)
        if role == Qt.ItemDataRole.FontRole and column != self.WAVEFORM:
            return theme.mono_font(bold=frame.seq == self.current)
        if role == Qt.ItemDataRole.ToolTipRole:
            return self._details(frame)
        if role == Qt.ItemDataRole.UserRole:
            return frame
        return None

    def _text(self, number: int, frame: T.Frame, column: int) -> str:
        if column == 0:
            return ("▶ " if frame.seq == self.current else "") + str(number + 1)
        if column == 1:
            return time_of_day(frame.wall_time)
        if column == 2:
            return format_si(frame_interval(self.frames[number - 1], frame), "s") if number else "---"
        return self.found.get(frame.seq, "") if column == self.FOUND else ""

    @staticmethod
    def _details(frame: T.Frame) -> str:
        date = time.strftime("%Y-%m-%d ", time.localtime(frame.wall_time)) + time_of_day(frame.wall_time)
        length = max((len(t.y) for t in frame.traces.values()), default=0)
        lines = [date, f"{', '.join(frame.traces)}: {length:,} samples".replace(",", " ")]
        lines.append(
            f"{format_si(frame.sample_rate, 'S/s')}, " + ("triggered" if frame.triggered else "not triggered")
        )
        if frame.segments > 1:
            lines.append(f"Segment {frame.segment + 1} of {frame.segments}")
        if frame.overrun:
            lines.append("Samples were lost in or just before this frame")
        return "\n".join(lines)


class ThumbnailDelegate(QStyledItemDelegate):
    """Draws the waveform of a frame.  The reduced curves are kept, so scrolling stays smooth."""

    CACHE = 2000

    def __init__(self, state: AppState, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self._cache: OrderedDict[tuple, list[tuple[str, np.ndarray, np.ndarray]]] = OrderedDict()

    def curves(self, frame: T.Frame) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """(channel, x 0 ... 1, y in divisions) of every channel that is switched on."""
        s = self._state.settings
        window = screen_window(s)
        key = (frame.seq, frame.wall_time, window)
        if key not in self._cache:
            result = []
            for name, trace in frame.traces.items():
                part = trace if frame.roll else trace.slice(*window)
                if name not in T.CHANNELS or len(part.y) < 2:
                    continue
                index, low, high = decimate_minmax(part.y, THUMBNAIL_COLUMNS)
                x, y = interleave_minmax(index / (len(part.y) - 1), low, high)
                result.append((name, x, np.nan_to_num(y)))
            self._cache[key] = result
            while len(self._cache) > self.CACHE:
                self._cache.popitem(last=False)
        return self._cache[key]

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        super().paint(painter, option, index)
        s, t = self._state.settings, theme.current()
        area = QRectF(option.rect).adjusted(3, 2, -3, -2)
        painter.save()
        painter.fillRect(area, QColor(t.screen))
        painter.setClipRect(area)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for name, x, y in self.curves(index.data(Qt.ItemDataRole.UserRole)):
            channel = s.channel(name)
            if not channel.enabled:
                continue
            divisions = y / channel.units_per_div + channel.position_div
            px = area.left() + x * area.width()
            py = area.center().y() - divisions * area.height() / T.V_DIVS
            painter.setPen(QPen(theme.trace_color(s, name), 1))
            painter.drawPolyline(
                QPolygonF([QPointF(a, b) for a, b in zip(px.tolist(), py.tolist(), strict=True)])
            )
        painter.restore()


# --------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------


class OverlayPage(QWidget):
    """All stored acquisitions of one channel on top of each other."""

    def __init__(self, state: AppState, frames: Callable[[], list[T.Frame]]) -> None:
        super().__init__()
        self.state = state
        self._frames = frames
        self._job = LatestJob(state, self)
        self._update = Throttle(self, 500, self._start)
        self.source = ComboBox([(key, key) for key in T.CHANNELS])
        self.source.setToolTip("Channel to overlay")
        self.source.picked.connect(lambda _: self.refresh())
        self.live = QCheckBox("Newest on top")
        self.live.setToolTip("Draw the acquisition on the screen over the picture")
        self.live.setChecked(True)
        self.live.toggled.connect(lambda _: self.show_frame())
        self.count = dim_label()
        row = ToolRow()
        row.add(self.source, "Channel")
        row.add(self.live)
        row.add(self.count)
        self.plot = ThemedPlot("s", "V")
        self.plot.setMinimumSize(160, 60)
        self.plot.setAccessibleName("Overlay of all acquisitions")
        self.plot.item.setMouseEnabled(x=False, y=False)
        self.box: pg.ViewBox = self.plot.item.getViewBox()
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setZValue(-10)
        self.plot.item.addItem(self.image, ignoreBounds=True)
        self.curve = pg.PlotCurveItem()
        self.plot.item.addItem(self.curve, ignoreBounds=True)
        self.hint = Hint(self.plot)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(row)
        layout.addWidget(self.plot, 1)

    def refresh(self) -> None:
        if is_seen(self):
            self._update()

    def _view(self, frames: Sequence[T.Frame]) -> tuple[tuple[float, float], tuple[float, float]]:
        s = self.state.settings
        channel = s.channel(self.source.currentData())
        half = T.V_DIVS / 2
        y = tuple((edge - channel.position_div) * channel.units_per_div for edge in (-half, half))
        times = screen_window(s)
        if frames and frames[-1].roll:
            trace = next(iter(frames[-1].traces.values()))
            times = trace.t0, trace.t0 + max(trace.duration, trace.dt)
        return times, y

    def _start(self) -> None:
        frames, key = self._frames(), self.source.currentData()
        view = self._view(frames)
        self.plot.set_y_unit(self.state.settings.channel(key).unit)
        self.box.setRange(xRange=view[0], yRange=view[1], padding=0)
        size = max(50, int(self.box.width())), max(50, int(self.box.height()))
        color = theme.trace_color(self.state.settings, key).name()
        self._job.submit(partial(overlay_image, frames, key, size, view, color), partial(self._show, view))
        self.show_frame()

    def _show(
        self, view: tuple[tuple[float, float], tuple[float, float]], outcome: tuple[np.ndarray, int]
    ) -> None:
        image, count = outcome
        (x0, x1), (y0, y1) = view
        self.image.setImage(image[::-1], autoLevels=False, levels=(0, 255))
        self.image.setRect(QRectF(x0, y0, x1 - x0, y1 - y0))
        self.count.setText(f"{count} acquisition{'s' if count != 1 else ''}")
        key = self.source.currentData()
        self.hint.show_text("" if count else f"No acquisition with {key} in the history. Press Run.")

    def show_frame(self) -> None:
        """Draw the frame that is on the screen as a line."""
        latest = self.state.latest
        trace = latest.frame.traces.get(self.source.currentData()) if latest is not None else None
        if trace is None or not self.live.isChecked() or not is_seen(self):
            self.curve.setData([], [])
            return
        part = trace.slice(*self.box.viewRange()[0])
        index, low, high = decimate_minmax(part.y, max(100, int(self.box.width())))
        x, y = interleave_minmax(part.t0 + index * part.dt, low, high)
        self.curve.setPen(pg.mkPen(theme.current().cursor, width=1))
        self.curve.setData(x, y, connect="finite")


class SearchPage(QWidget):
    """Finds frames by a measured value or by a trigger condition."""

    def __init__(self, state: AppState, find: Callable[[], None], step: Callable[[int], None]) -> None:
        super().__init__()
        self.state = state
        self.by = Segmented([("value", "Measured value"), ("event", "Trigger event")])
        self.by.button("value").setToolTip("Frames whose measured value satisfies a condition")
        self.by.button("event").setToolTip("Frames that contain what the present trigger settings describe")
        self.by.set_data("value")
        self.by.picked.connect(lambda _: self._show_fields())
        kinds = [(k, f"{d.group}: {d.label}") for k, d in M.REGISTRY.items() if not d.two_channel]
        self.kind = ComboBox(kinds)
        self.kind.setToolTip("Measurement")
        self.kind.set_data("vpp")
        self.kind.currentIndexChanged.connect(lambda _: self._show_fields())
        self.source = TraceCombo(state, "Trace to measure")
        self.source.currentIndexChanged.connect(lambda _: self._show_fields())
        self.test = ComboBox(CONDITIONS)
        self.test.setToolTip("Condition")
        self.test.currentIndexChanged.connect(lambda _: self._show_fields())
        self.low, self.high = SiSpinBox("V"), SiSpinBox("V")
        self.low.setToolTip("Limit, or lower limit")
        self.high.setToolTip("Upper limit")
        self.event_text = dim_label(wrap=True)
        self.others = QCheckBox("Only events besides the trigger itself")
        self.others.setToolTip("Ignore the event at t = 0, which every triggered acquisition has")
        self.others.setChecked(True)
        self.find_button = action_button(
            "Find", "Search all acquisitions in the history", find, emphasis="primary"
        )
        self.previous = tool_button("Previous", "Show the match before this one", partial(step, -1))
        self.next = tool_button("Next", "Show the next match", partial(step, 1))
        self.only = QCheckBox("List matches only")
        self.only.setToolTip("Hide the acquisitions that were not found")
        self.outcome = dim_label(wrap=True)
        self._build_layout()
        state.watch("trigger", self._show_fields)
        self._show_fields()

    def _build_layout(self) -> None:
        for widget, name in ((self.kind, "Measurement"), (self.source, "Source"), (self.test, "Condition")):
            widget.setAccessibleName(name)
        self.low.setAccessibleName("Limit")
        self.high.setAccessibleName("Upper limit")
        self.value_row = ToolRow(self.kind, self.source, self.test, self.low, self.high)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)
        layout.addWidget(ToolRow(self.by))
        layout.addWidget(self.value_row)
        layout.addWidget(self.event_text)
        layout.addWidget(self.others)
        layout.addWidget(ToolRow(self.find_button, self.previous, self.next, self.only))
        layout.addWidget(self.outcome)
        layout.addStretch(1)

    def by_event(self) -> bool:
        return self.by.button("event").isChecked()

    def _show_fields(self) -> None:
        event, test = self.by_event(), self.test.currentData()
        self.value_row.setVisible(not event)
        self.event_text.setVisible(event)
        self.others.setVisible(event)
        self.low.setVisible(test != "nan")
        self.high.setVisible(test in ("in", "out"))
        source, s = self.source.currentData(), self.state.settings
        unit = M.unit_for(self.kind.currentData(), s.channel(source).unit if source in T.CHANNELS else "V")
        self.low.setUnit(unit)
        self.high.setUnit(unit)
        trigger = self.state.settings.trigger
        self.event_text.setText(
            f"Looks for “{describe(trigger)}”. Change the trigger settings to look for something else."
        )
        self.others.setEnabled(trigger.mode != T.TriggerMode.FREE)

    def condition(self) -> Condition:
        return Condition(
            self.kind.currentData(),
            self.source.currentData(),
            self.test.currentData(),
            self.low.value(),
            self.high.value(),
        )


class CapturePage(QWidget):
    """Segmented capture and the size of the history."""

    def __init__(self, state: AppState, clear: Callable[[], None]) -> None:
        super().__init__()
        self.state = state
        self.segments = CountField(1, 10_000, special="Off")
        self.segments.setToolTip(
            "Number of triggers to record one after the other with almost no dead time, 2 to 10 000.\n"
            "They all end up in this history."
        )
        state.bind(self.segments, "acquisition.segments")
        self.start = action_button(
            "Capture segments", "Record that many triggers, then stop", self._capture, emphasis="primary"
        )
        self.progress = QProgressBar()
        self.progress.setFormat("%v of %m")
        self.progress.setAccessibleName("Progress")
        self.progress.hide()
        self.depth = CountField(1, 10_000)
        self.depth.setToolTip(
            "Number of acquisitions that are kept, 1 to 10 000; the memory limit may be reached first"
        )
        state.bind(self.depth, "acquisition.history_depth")
        self.memory = dim_label(wrap=True)
        clear_button = tool_button("Clear history", "Forget all stored acquisitions", clear)
        form = QFormLayout(self)
        form.setContentsMargins(6, 6, 6, 6)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(6)
        form.addRow("Segments", self.segments)
        form.addRow(self.start)
        form.addRow(self.progress)
        form.addRow("Keep", self.depth)
        form.addRow(self.memory)
        form.addRow(clear_button)
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._show_progress)
        state.watch(
            "acquisition.segments",
            lambda: self.start.setEnabled(state.settings.acquisition.segments > 1),
        )
        state.run_state.connect(self._state_changed)

    def _capture(self) -> None:
        try:
            self.state.instrument.single()
        except Exception as error:  # no device: the shell explains it
            self.state.error.emit(error)
            return
        self.progress.setRange(0, self.state.settings.acquisition.segments)
        self.progress.setValue(0)
        self.progress.show()
        self._timer.start()

    def _show_progress(self) -> None:
        self.progress.setValue(self.state.instrument.engine.statistics.segment)

    def _state_changed(self, _: T.RunState) -> None:
        if self._timer.isActive() and not self.state.instrument.running:
            self._timer.stop()
            self.progress.hide()

    def show_memory(self, frames: Sequence[T.Frame]) -> None:
        history = self.state.instrument.engine.history
        used, limit = sum(map(frame_bytes, frames)) / 2**20, history.max_bytes / 2**20
        self.memory.setText(f"{len(frames)} acquisitions use {used:.0f} of {limit:.0f} MB")


# --------------------------------------------------------------------------------------
# Panel
# --------------------------------------------------------------------------------------


class HistoryPanel(Panel):
    REFRESH_MS: ClassVar[int] = 300

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self._job = LatestJob(state, self)
        self._wanted: T.Frame | None = None  # to be shown as soon as the scope has stopped
        self._syncing = False
        self.model = HistoryModel(self)
        self._build_transport()
        self.table = self._build_table()
        self.overlay = OverlayPage(state, lambda: self.model.frames)
        self.search = SearchPage(state, self.find, self.step_match)
        self.search.only.toggled.connect(lambda _: self._apply_search(self.model.found))
        self.capture = CapturePage(state, self.clear)
        self.tabs = bare_tabs()
        self.tabs.addTab(self.overlay, "Overlay")
        self.tabs.addTab(VerticalScroll(self.search), "Search")
        self.tabs.addTab(VerticalScroll(self.capture), "Segments")
        self.tabs.currentChanged.connect(lambda _: self.overlay.refresh())
        self._build_layout()
        self._refresh = Throttle(self, self.REFRESH_MS, self._update_list)
        self._player = QTimer(self)
        self._player.setSingleShot(True)
        self._player.timeout.connect(self._play_next)
        state.run_state.connect(self._state_changed)
        state.watch("", self._settings_changed)
        theme.notifier.changed.connect(self._restyle)
        self._restyle(theme.current())

    # -- construction ------------------------------------------------------------------

    def _build_transport(self) -> None:
        self.first = tool_button("", "Oldest acquisition", lambda: self.show_index(0))
        self.previous = tool_button("", "Previous acquisition", lambda: self.step(-1))
        self.play_button = tool_button("", "Play the history", checkable=True)
        self.play_button.toggled.connect(self._play_toggled)
        self.next = tool_button("", "Next acquisition", lambda: self.step(1))
        self.last = tool_button("", "Newest acquisition", self.show_newest)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimumWidth(100)
        self.slider.setToolTip("Drag through the acquisitions")
        self.slider.setAccessibleName("Position in the history")
        self.slider.valueChanged.connect(self._slider_moved)
        self.position = dim_label("0 / 0")
        self.position.setMinimumWidth(self.position.fontMetrics().horizontalAdvance("0000 / 0000"))
        self.speed = ComboBox(SPEEDS)
        self.speed.setToolTip("Replay speed")
        self.speed.set_data(self.state.preference("history/speed", 10.0))
        self.speed.picked.connect(partial(self.state.preferences.setValue, "history/speed"))
        self.loop = QCheckBox("Loop")
        self.loop.setToolTip("Start again after the newest acquisition")
        self.save_button = tool_button("Save…", "Save the selected acquisitions as a session file", self.save)
        self.toolbar = ToolRow(self.first, self.previous, self.play_button, self.next, self.last)
        self.toolbar.add(self.slider)
        self.toolbar.add(self.position)
        self.toolbar.add(self.speed, "Speed")
        self.toolbar.add(self.loop)
        self.toolbar.add(self.save_button)

    def _transport_buttons(self) -> dict[str, QToolButton]:
        return {
            "first": self.first,
            "previous": self.previous,
            "pause" if self.play_button.isChecked() else "play": self.play_button,
            "next": self.next,
            "last": self.last,
        }

    def _build_table(self) -> QTableView:
        table = QTableView()
        table.setModel(self.model)
        tidy_table(table)
        table.setAccessibleName("Acquisitions")
        table.setMinimumWidth(240)
        table.setItemDelegateForColumn(HistoryModel.WAVEFORM, ThumbnailDelegate(self.state, table))
        table.setSelectionMode(QTableView.SelectionMode.ExtendedSelection)
        table.selectionModel().currentRowChanged.connect(self._row_chosen)
        table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        table.customContextMenuRequested.connect(self._context_menu)
        table.horizontalHeader().setStretchLastSection(True)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        return table

    def _build_layout(self) -> None:
        self.hint = Hint(self.table)
        self.splitter = AdaptiveSplitter((self.table, 4), (self.tabs, 3))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.splitter, 1)

    def _restyle(self, _: theme.Theme) -> None:
        side = self.fontMetrics().height()
        for name, button in self._transport_buttons().items():
            button.setIcon(icons.icon(name))
            button.setIconSize(QSize(side, side))
        for column, sample in ((0, "▶ 0000"), (1, "00:00:00.000000"), (2, "000.0 ms"), (3, "0" * 14)):
            self.table.setColumnWidth(column, mono_width(sample))
        self.table.verticalHeader().setDefaultSectionSize(round(1.9 * self.table.fontMetrics().height()))
        self.overlay.refresh()

    # -- list --------------------------------------------------------------------------

    def activated(self) -> None:
        self._refresh()

    def hideEvent(self, event: QHideEvent) -> None:
        super().hideEvent(event)
        # A replay goes on while another tab or a minimised window covers the list, but not without a panel.
        if not event.spontaneous():
            self.play_button.setChecked(False)

    def show_result(self, result: AnalysisResult) -> None:
        self._refresh()
        self._show_position()

    def _settings_changed(self) -> None:
        if self.seen:
            self.table.viewport().update()
            self.overlay.refresh()

    def _update_list(self) -> None:
        frames = self.state.instrument.engine.history.snapshot()
        selected, here = self._selection()
        bar = self.table.verticalScrollBar()
        position, at_end = bar.value(), bar.value() >= bar.maximum()
        self._syncing = True
        changed = self.model.set_frames(frames)
        if changed:
            self.slider.setRange(0, max(0, len(frames) - 1))
            self._select(selected, here)
            if at_end:  # follow the newest ones unless the user has scrolled away
                self.table.scrollToBottom()
            else:
                bar.setValue(position)
        self._syncing = False
        for widget in (
            self.first,
            self.previous,
            self.play_button,
            self.next,
            self.last,
            self.slider,
            self.save_button,
        ):
            widget.setEnabled(bool(frames))
        self.hint.show_text(
            "" if frames else "No acquisitions yet. Press Run; the newest ones are kept here."
        )
        if self.tabs.currentIndex() == 2:
            self.capture.show_memory(frames)
        if changed or not frames:
            self.overlay.refresh()
        self.overlay.show_frame()
        self._show_position()

    def _selection(self) -> tuple[set[int], int | None]:
        """Selected acquisitions, and the one where the arrow keys go on from."""
        current = self.table.currentIndex()
        here = self.model.frame_at(current.row()).seq if current.isValid() else None
        return {frame.seq for frame in self.selected_frames()}, here

    def _select(self, seqs: set[int], here: int | None) -> None:
        """Restore a selection after the rows have moved."""
        model = self.table.selectionModel()
        flags = model.SelectionFlag
        for row in range(self.model.rowCount()):
            seq = self.model.frame_at(row).seq
            if seq in seqs:
                model.select(self.model.index(row, 0), flags.Select | flags.Rows)
            if seq == here:
                model.setCurrentIndex(self.model.index(row, 0), flags.NoUpdate)

    def selected_frames(self) -> list[T.Frame]:
        rows = sorted(index.row() for index in self.table.selectionModel().selectedRows())
        return [self.model.frame_at(row) for row in rows]

    def current_index(self) -> int:
        """Position of the frame on the screen, -1 if it is not in the history."""
        latest = self.state.latest
        if latest is None:
            return -1
        frame = latest.frame
        for index in range(len(self.model.frames) - 1, -1, -1):
            if self.model.frames[index].seq == frame.seq:
                return index
        return -1

    def _show_position(self) -> None:
        index = self.current_index()
        self.model.set_current(self.model.frames[index].seq if index >= 0 else None)
        count = len(self.model.frames)
        live = self.state.instrument.running
        self.position.setText(f"Live / {count}" if live else f"{index + 1 if index >= 0 else '-'} / {count}")
        self._syncing = True
        if index >= 0 and not self.slider.isSliderDown():
            self.slider.setValue(index)
        self._syncing = False

    # -- showing frames ----------------------------------------------------------------

    def show_index(self, index: int) -> None:
        """Put a stored acquisition on the screen; stops the scope."""
        if not 0 <= index < len(self.model.frames):
            return
        frame = self.model.frames[index]
        if self.state.instrument.running:
            # The engine still delivers its last record after a stop; ours has to come later.
            self._wanted = frame
            self.state.instrument.stop()
        else:
            self._present(frame)
        self._reveal(index)

    def show_newest(self) -> None:
        self._refresh.flush()  # the list is updated a few times a second only
        self.show_index(len(self.model.frames) - 1)

    def _present(self, frame: T.Frame) -> None:
        self._wanted = None
        self.state.instrument.show_frame(frame)

    def _state_changed(self, _: T.RunState) -> None:
        if self._wanted is not None and not self.state.instrument.running:
            self._present(self._wanted)
        elif self.state.instrument.running:
            self.play_button.setChecked(False)

    def _reveal(self, index: int) -> None:
        """Select the row of a frame unless the user has selected several."""
        row = self.model.row_of(index)
        if row < 0 or len(self.table.selectionModel().selectedRows()) > 1:
            return
        self._syncing = True
        self.table.selectRow(row)
        self.table.scrollTo(self.model.index(row, 0))
        self.slider.setValue(index)
        self._syncing = False

    def step(self, steps: int) -> None:
        index = self.current_index()
        if index < 0:
            index = len(self.model.frames) - 1
        self.show_index(min(max(index + steps, 0), len(self.model.frames) - 1))

    def _row_chosen(self, current: QModelIndex, _: QModelIndex) -> None:
        if not self._syncing and current.isValid():
            self.show_index(self.model.frames.index(self.model.frame_at(current.row())))

    def _slider_moved(self, value: int) -> None:
        if not self._syncing:
            self.show_index(value)

    # -- replay ------------------------------------------------------------------------

    def _play_toggled(self, play: bool) -> None:
        self.play_button.setIcon(icons.icon("pause" if play else "play"))
        self.play_button.setToolTip("Pause" if play else "Play the history")
        if not play:
            self._player.stop()
            return
        index = self.current_index()
        self._play_position = 0 if index in (-1, len(self.model.frames) - 1) else index
        self.show_index(self._play_position)
        self._player.start(self._interval(self._play_position))

    _play_position: int = 0

    def _interval(self, index: int) -> int:
        """Milliseconds until the frame after ``index``."""
        speed = self.speed.currentData()
        if speed > 0:
            return round(1000 / speed)
        frames = self.model.frames
        if index + 1 >= len(frames):
            return 500
        return round(1000 * min(max(frame_interval(frames[index], frames[index + 1]), 0.02), 5.0))

    def _play_next(self) -> None:
        self._play_position += 1
        if self._play_position >= len(self.model.frames):
            if not self.loop.isChecked():
                self.play_button.setChecked(False)
                return
            self._play_position = 0
        self.show_index(self._play_position)
        self._player.start(self._interval(self._play_position))

    # -- search ------------------------------------------------------------------------

    def find(self) -> None:
        frames, s = list(self.model.frames), self.state.settings
        if not frames:
            self.search.outcome.setText("The history is empty. Press Run first.")
            return
        if self.search.by_event():
            work = partial(
                search_events,
                frames,
                s,
                self.state.instrument.units_per_div,
                others_only=self.search.others.isChecked(),
            )
        else:
            work = partial(search_values, frames, s, self.search.condition(), thresholds(self.state))
        self.search.outcome.setText("Searching…")
        self.search.find_button.setEnabled(False)
        self._job.submit(work, partial(self._found, frames), self._search_failed)

    def _found(self, frames: list[T.Frame], found: dict[int, str]) -> None:
        self.search.find_button.setEnabled(True)
        self.search.outcome.setText(f"{len(found)} of {len(frames)} acquisitions match.")
        self._apply_search({frames[index].seq: text for index, text in found.items()})

    def _search_failed(self, error: Exception) -> None:
        self.search.find_button.setEnabled(True)
        self.search.outcome.setText(f"The search failed: {error}")

    def _apply_search(self, found: dict[int, str]) -> None:
        selected, here = self._selection()
        self._syncing = True
        self.model.set_found(found, self.search.only.isChecked())
        self._select(selected, here)
        self._syncing = False
        self._show_position()

    def step_match(self, direction: int) -> None:
        """Show the next (1) or previous (-1) frame that was found."""
        matches = [i for i, frame in enumerate(self.model.frames) if frame.seq in self.model.found]
        if not matches:
            self.search.outcome.setText("Nothing found yet. Set a condition and press Find.")
            return
        here = self.current_index()
        ahead = [i for i in matches if (i > here if direction > 0 else i < here)]
        self.show_index((ahead or matches)[0 if direction > 0 else -1])

    # -- files -------------------------------------------------------------------------

    def _context_menu(self, position: QPoint) -> None:
        if not self.selected_frames():
            return
        menu = QMenu(self)
        menu.addAction("Save selected…", self.save)
        menu.addAction("Select all", self.table.selectAll)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.popup(self.table.viewport().mapToGlobal(position))

    def save(self) -> None:
        """Write the selected acquisitions, or all if none is selected, to a session file."""
        frames = self.selected_frames() or list(self.model.frames)
        if not frames:
            return
        name = f"History {timestamp()}.s6022"
        path = ask_save_path(
            self.state, self, "Save acquisitions", name, "Scope Studio session (*.s6022)", SESSION_FOLDER
        )
        if path is not None:
            self.save_to(path, frames)

    def save_to(self, path: Path, frames: list[T.Frame]) -> None:
        info = self.state.instrument.device_info
        session = Session(
            settings=self.state.settings.copy(),
            frame=frames[-1],
            history=frames,
            references=dict(self.state.instrument.references),
            device=f"{info.model} {info.serial}".strip() if info is not None else "",
        )
        save_in_background(self.state, partial(save_session, path, session))

    def clear(self) -> None:
        self.state.instrument.engine.history.clear()
        self.model.set_found({}, self.search.only.isChecked())
        self._update_list()
