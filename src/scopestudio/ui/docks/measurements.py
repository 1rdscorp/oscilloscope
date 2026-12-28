# SPDX-License-Identifier: GPL-3.0-or-later
"""Automatic measurements with statistics, trend and histogram."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, ClassVar

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import (
    QAbstractTableModel,
    QEvent,
    QModelIndex,
    QObject,
    QPoint,
    Qt,
    QTimer,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QHideEvent,
    QKeySequence,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QSizePolicy,
    QStackedWidget,
    QTableView,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from scopestudio.core import types as T
from scopestudio.core.units import format_compact
from scopestudio.dsp import measurements as M
from scopestudio.dsp.statistics import RunningStats, TrendBuffer, histogram
from scopestudio.instrument import AnalysisResult, MeasurementValue
from scopestudio.io import exporters
from scopestudio.ui import theme
from scopestudio.ui.docks.base import Panel
from scopestudio.ui.docks.common import (
    NUMBER_ALIGNMENT,
    AdaptiveSplitter,
    Hint,
    LatestJob,
    Throttle,
    ToolRow,
    TraceCombo,
    available_traces,
    follow,
    missing_trace,
    mono_width,
    row_height,
    shown_window,
    tidy_table,
    trace_icon,
    trace_label,
)
from scopestudio.ui.files import (
    ask_save_path,
    save_in_background,
)
from scopestudio.ui.plots import ThemedPlot
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    Section,
    Segmented,
    SiSpinBox,
    action_button,
    dim_label,
    menu_button,
    set_role,
    tool_button,
)

# --------------------------------------------------------------------------------------
# Measuring
# --------------------------------------------------------------------------------------

#: Kinds that are usually wanted together.
QUICK_SETS: dict[str, tuple[str, ...]] = {
    "Voltage": ("vpp", "vmax", "vmin", "vavg", "vrms", "vrms_ac"),
    "Time": ("freq", "period", "width_pos", "duty_pos", "rise_time", "fall_time"),
    "Two-channel": ("delay_rr", "phase_fft", "ratio"),
    "Audio": ("freq", "vrms_ac", "dbu", "crest_factor", "thd", "thdn"),
}

GATES = (
    ("screen", "Screen"),
    ("zoom", "Zoom window"),
    ("cursors", "Between cursors"),
    ("record", "Whole record"),
)

_Key = tuple[str, str, str]


def request_key(request: T.MeasurementRequest) -> _Key:
    return request.kind, request.source, request.source2


def other_channel(key: str) -> str:
    return "CH1" if key == "CH2" else "CH2"


def gated_traces(state: AppState, frame: T.Frame) -> dict[str, T.Trace]:
    """The part of every trace that measurements look at."""
    return state.instrument.gated_traces(frame)


def thresholds(state: AppState) -> tuple[float, float, float]:
    a = state.settings.analysis
    return a.threshold_low, a.threshold_mid, a.threshold_high


def measure_all(
    traces: dict[str, T.Trace], source: str, source2: str, levels: tuple[float, float, float]
) -> dict[str, float]:
    """Every measurement there is, for one trace (and a second one for the two-channel kinds)."""
    requests = [T.MeasurementRequest(kind, source, source2) for kind in M.REGISTRY]
    return dict(zip(M.REGISTRY, M.measure_many(requests, traces, thresholds=levels), strict=True))


def why_missing(request: T.MeasurementRequest, trace: T.Trace) -> str:
    """What a measurement without a result needs."""
    group = M.REGISTRY[request.kind].group
    if len(trace.y) < 2:
        return "Too few samples in the gate"
    if group == "Two-channel":
        return "Both sources must show edges of the same signal"
    if request.kind.startswith("ripple"):
        return "Needs a DC part"
    if group in ("Time", "Quality") or request.kind.startswith(("cycle", "over", "pre")):
        return "Needs at least one whole cycle"
    return "Cannot be measured on this signal"


@dataclass
class _Series:
    """History of one measurement since its statistics were reset."""

    stats: RunningStats
    trend: TrendBuffer = field(default_factory=lambda: TrendBuffer(5000))


class MeasurementModel(QAbstractTableModel):
    """The requested measurements with the values of the newest result."""

    COLUMNS = ("Measurement", "Source", "Value", "Mean", "Minimum", "Maximum", "σ", "Count", "Note")
    VALUE, COUNT, NOTE = 2, 7, 8

    def __init__(self, state: AppState, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self.requests: list[T.MeasurementRequest] = []
        self._values: dict[_Key, MeasurementValue] = {}
        self._traces: dict[str, T.Trace] = {}

    def set_requests(self, requests: list[T.MeasurementRequest]) -> None:
        requests = [r for r in requests if r.kind in M.REGISTRY]
        if requests != self.requests:
            self.beginResetModel()
            self.requests = requests
            self.endResetModel()

    def set_result(self, result: AnalysisResult) -> None:
        self._values = {request_key(v.request): v for v in result.measurements}
        self._traces = result.frame.traces
        self._remarks = {**result.notes, **result.errors}  # by trace, besides others
        if self.requests:
            last = self.index(len(self.requests) - 1, len(self.COLUMNS) - 1)
            self.dataChanged.emit(self.index(0, 1), last, [Qt.ItemDataRole.DisplayRole])

    def value(self, request: T.MeasurementRequest) -> MeasurementValue | None:
        return self._values.get(request_key(request))

    def unit(self, request: T.MeasurementRequest) -> str:
        trace = self._traces.get(request.source)
        return trace.unit if trace is not None else "V"

    def note(self, request: T.MeasurementRequest) -> str:
        """Anything that makes the value doubtful or impossible."""
        if not request.enabled:
            return "Switched off"
        value = self.value(request)
        if value is None:
            return ""
        needed = [request.source]
        if M.REGISTRY[request.kind].two_channel:
            needed.append(request.source2 or other_channel(request.source))
        for key in needed:
            if key not in self._traces:
                return missing_trace(self._state, key) or f"No data from {key}"
        trace = self._traces[request.source]
        remark = next((self._remarks[key] for key in needed if key in self._remarks), "")
        if not math.isfinite(value.value):
            return remark or why_missing(request, trace)
        clipped = [k for k in needed if self._traces[k].clipped_low or self._traces[k].clipped_high]
        if clipped:
            return f"{clipped[0]} is clipped"
        if request.kind.startswith(("rise_time", "fall_time")) and value.value < 3 * trace.dt:
            return "Fewer than 3 samples per edge"
        return remark

    def cells(self, row: int) -> list[str]:
        """Texts of a row, for the display and the clipboard."""
        request = self.requests[row]
        definition = M.REGISTRY[request.kind]
        source = request.source
        if definition.two_channel:
            source += f" → {request.source2 or other_channel(request.source)}"
        value = self.value(request)
        if value is None:
            return [definition.label, source, "---", "---", "---", "---", "---", "0", self.note(request)]
        stats, unit = value.stats, self.unit(request)
        figures = (value.value, stats.mean, stats.min, stats.max)
        texts = [M.format_value(request.kind, v, unit) for v in figures]
        if definition.group == "Count" and math.isfinite(stats.mean):
            texts[1] = f"{stats.mean:.4g}"
            sigma = f"{stats.std:.3g}" if math.isfinite(stats.std) else "---"
        else:
            sigma = M.format_value(request.kind, stats.std, unit, 3)
        return [definition.label, source, *texts, sigma, str(stats.count), self.note(request)]

    # -- QAbstractTableModel -----------------------------------------------------------

    def rowCount(self, parent: QModelIndex | None = None) -> int:
        return 0 if parent is not None and parent.isValid() else len(self.requests)

    def columnCount(self, parent: QModelIndex | None = None) -> int:
        return len(self.COLUMNS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = 0) -> Any:
        if orientation != Qt.Orientation.Horizontal:
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            return self.COLUMNS[section]
        numeric = self.VALUE <= section <= self.COUNT
        if role == Qt.ItemDataRole.TextAlignmentRole and numeric:
            return int(NUMBER_ALIGNMENT)
        if role == Qt.ItemDataRole.ToolTipRole and section == 6:
            return "Standard deviation of the values since the last reset"
        return None

    def data(self, index: QModelIndex, role: int = 0) -> Any:
        request, column = self.requests[index.row()], index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            return self.cells(index.row())[column]
        if role == Qt.ItemDataRole.DecorationRole and column == 1:
            return trace_icon(self._state, request.source)
        numeric = self.VALUE <= column <= self.COUNT
        if role == Qt.ItemDataRole.TextAlignmentRole and numeric:
            return int(NUMBER_ALIGNMENT)
        if role == Qt.ItemDataRole.FontRole and numeric:
            return theme.mono_font(bold=column == self.VALUE)
        if role == Qt.ItemDataRole.ForegroundRole:
            if column == self.NOTE:
                return QColor(theme.current().warn)
            if column > self.VALUE and numeric:
                return QColor(theme.current().dim)
        if role == Qt.ItemDataRole.ToolTipRole:
            definition = M.REGISTRY[request.kind]
            return (
                self.note(request) if column == self.NOTE else f"{definition.label}: {definition.description}"
            )
        return None


# --------------------------------------------------------------------------------------
# Picker and snapshot
# --------------------------------------------------------------------------------------


class MeasurementTree(QTreeWidget):
    """All measurement kinds in groups, with a text filter and an optional value column."""

    KIND = Qt.ItemDataRole.UserRole

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setHeaderLabels(["Measurement", "Value now"])
        self.headerItem().setTextAlignment(1, NUMBER_ALIGNMENT)
        self.setRootIsDecorated(True)
        self.setUniformRowHeights(True)
        self.setStyleSheet("QTreeView::item { padding: 3px 4px 3px 0; }")
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setAccessibleName("Measurements")
        self._rows: dict[str, QTreeWidgetItem] = {}
        groups: dict[str, QTreeWidgetItem] = {}
        for name in M.GROUPS:
            groups[name] = QTreeWidgetItem(self, [name])
            groups[name].setFlags(Qt.ItemFlag.ItemIsEnabled)
        for kind, definition in M.REGISTRY.items():
            item = QTreeWidgetItem(groups[definition.group], [definition.label, ""])
            item.setData(0, self.KIND, kind)
            item.setToolTip(0, definition.description)
            item.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self._rows[kind] = item
        self.expandAll()
        self.header().setStretchLastSection(True)
        self.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._restyle()
        theme.notifier.changed.connect(self._restyle)

    def _restyle(self) -> None:
        bold = self.font()
        bold.setBold(True)
        for index in range(self.topLevelItemCount()):
            self.topLevelItem(index).setFont(0, bold)
        for item in self._rows.values():
            item.setFont(1, theme.mono_font())

    def filter(self, text: str) -> None:
        """Show the kinds whose name, group or description contains every word of ``text``."""
        words = text.lower().split()
        first = None
        for kind, item in self._rows.items():
            definition = M.REGISTRY[kind]
            haystack = f"{definition.label} {definition.group} {definition.description} {kind}".lower()
            match = all(word in haystack for word in words)
            item.setHidden(not match)
            if match and first is None:
                first = item
        for index in range(self.topLevelItemCount()):
            group = self.topLevelItem(index)
            group.setHidden(all(group.child(i).isHidden() for i in range(group.childCount())))
        if words and first is not None:
            self.setCurrentItem(first)

    def selected_kinds(self) -> list[str]:
        """Selected kinds in menu order."""
        return [kind for kind, item in self._rows.items() if item.isSelected() and not item.isHidden()]

    def select_kind(self, kind: str) -> None:
        self.setCurrentItem(self._rows[kind])

    def set_values(self, values: dict[str, float], unit: str) -> None:
        for kind, value in values.items():
            self._rows[kind].setText(1, M.format_value(kind, value, unit))

    def as_text(self) -> str:
        """The visible values as tab-separated lines."""
        rows = [i for i in self._rows.values() if not i.isHidden()]
        return "\n".join(f"{item.text(0)}\t{item.text(1)}" for item in rows)


class MeasurementBrowser(QDialog):
    """Common part of the picker and the snapshot: the list with its search field and sources."""

    def __init__(self, state: AppState, source: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self._job = LatestJob(state, self)
        self.values: dict[str, float] = {}
        self.unit = "V"
        self.search = QLineEdit()
        self.search.setPlaceholderText(f"Search {len(M.REGISTRY)} measurements")
        self.search.setClearButtonEnabled(True)
        self.search.setToolTip("Words from the name, the group or the description")
        self.search.setAccessibleName("Search")
        self.tree = MeasurementTree()
        self.search.textChanged.connect(self.tree.filter)
        self.search.installEventFilter(self)
        self.source = TraceCombo(state, "Trace that is measured")
        self.source.set_data(source)
        self.source2 = TraceCombo(state, "Second trace of the two-channel measurements")
        self.source2.set_data(other_channel(source))
        for combo in (self.source, self.source2):
            combo.currentIndexChanged.connect(lambda _: self.measure())
        self.description = dim_label(wrap=True)
        self.description.setMinimumHeight(self.fontMetrics().height() * 3)
        self.description.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.tree.currentItemChanged.connect(lambda item, _: self._describe(item))
        self._sources = ToolRow()
        self._sources.add(self.source, "Source")
        self._sources.add(self.source2, "Second source")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addWidget(self._sources)
        layout.addWidget(self.search)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self.description)
        self.buttons = QHBoxLayout()
        self.buttons.setSpacing(8)
        layout.addLayout(self.buttons)
        self.resize(self.fontMetrics().averageCharWidth() * 78, self.fontMetrics().height() * 32)

    def _describe(self, item: QTreeWidgetItem | None) -> None:
        kind = item.data(0, MeasurementTree.KIND) if item is not None else None
        if kind:
            definition = M.REGISTRY[kind]
            self.description.setText(f"{definition.label} ({definition.group}): {definition.description}")
        else:
            self.description.clear()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """The arrow keys move in the list while the search field keeps the focus."""
        if watched is self.search and event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
                QApplication.sendEvent(self.tree, event)
                return True
        return super().eventFilter(watched, event)

    def measure(self) -> None:
        """Fill the value column from the newest frame, on a thread because long records take a while."""
        latest = self.state.latest
        if latest is None:
            return
        source, source2 = self.source.currentData(), self.source2.currentData()
        traces = gated_traces(self.state, latest.frame)
        levels = thresholds(self.state)
        trace = traces.get(source)
        self._job.submit(
            lambda: measure_all(traces, source, source2, levels),
            partial(self._measured, trace.unit if trace is not None else "V"),
        )

    def _measured(self, unit: str, values: dict[str, float]) -> None:
        self.values, self.unit = values, unit
        self.tree.set_values(values, unit)


class MeasurementPicker(MeasurementBrowser):
    """Stays open, so that several measurements can be added in a row."""

    def __init__(
        self,
        state: AppState,
        source: str,
        add: Callable[[Sequence[str], str, str], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(state, source, parent)
        self.setWindowTitle("Add measurements")
        self._add = add
        self.add_button = action_button(
            "Add",
            "Add the selected measurements (Enter or double-click)",
            self._add_selected,
            emphasis="primary",
        )
        self.add_button.setDefault(True)
        self.buttons.addStretch(1)
        self.buttons.addWidget(self.add_button)
        self.buttons.addWidget(action_button("Close", "Close this window (Esc)", self.reject))
        self.tree.itemSelectionChanged.connect(self._selection_changed)
        self.tree.itemDoubleClicked.connect(lambda *_: self._add_selected())
        self.tree.select_kind("vpp")
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self.measure)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.search.setFocus()
        self.measure()
        self._timer.start()

    def hideEvent(self, event: QHideEvent) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def _selection_changed(self) -> None:
        count = len(self.tree.selected_kinds())
        self.add_button.setEnabled(count > 0)
        self.add_button.setText(f"Add {count}" if count > 1 else "Add")

    def _add_selected(self) -> None:
        self._add(self.tree.selected_kinds(), self.source.currentData(), self.source2.currentData())


class SnapshotDialog(MeasurementBrowser):
    """Everything that can be measured on one trace, frozen at the moment of the call."""

    def __init__(self, state: AppState, source: str, parent: QWidget | None = None) -> None:
        super().__init__(state, source, parent)
        self.setWindowTitle("All measurements of one trace")
        self.tree.headerItem().setText(1, "Value")
        for text, tooltip, slot in (
            ("Take again", "Measure the waveform that is on the screen now", self.measure),
            ("Copy", "Copy the listed values as text", self._copy),
            ("Export…", "Save the listed values as CSV", self._export),
        ):
            self.buttons.addWidget(action_button(text, tooltip, slot))
        close = action_button("Close", "Close this window (Esc)", self.reject)
        close.setDefault(True)
        self.buttons.addStretch(1)
        self.buttons.addWidget(close)
        self.measure()

    def _copy(self) -> None:
        QApplication.clipboard().setText(self.tree.as_text())
        self.state.message.emit("Measurements copied", 3000)

    def rows(self) -> list[exporters.MeasurementRow]:
        source, source2 = self.source.currentData(), self.source2.currentData()
        rows = []
        for kind, value in self.values.items():
            definition = M.REGISTRY[kind]
            where = f"{source} to {source2}" if definition.two_channel else source
            rows.append(exporters.MeasurementRow(definition.label, where, value, M.unit_for(kind, self.unit)))
        return rows

    def _export(self) -> None:
        path = ask_save_path(
            self.state, self, "Export measurements", "All measurements.csv", "CSV text (*.csv)"
        )
        if path is not None:
            save_in_background(self.state, partial(exporters.export_measurements, path, self.rows()))


# --------------------------------------------------------------------------------------
# Trend and histogram
# --------------------------------------------------------------------------------------


class TrendView(QWidget):
    """Trend or histogram of the selected measurement."""

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self._job = LatestJob(state, self)
        self._request: T.MeasurementRequest | None = None
        self.plot = ThemedPlot("s", "V")
        self.plot.setMinimumSize(160, 60)
        self.curve = self.plot.curve("CH1", width=1.0, connect="finite")
        self.curve.setDownsampling(auto=False)
        self.curve.setClipToView(False)
        self.mean_line = pg.InfiniteLine(angle=0, movable=False)
        self.plot.item.addItem(self.mean_line, ignoreBounds=True)
        self.hint = Hint(self.plot)
        self.title = QLabel()
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.kind = Segmented([("trend", "Trend"), ("histogram", "Histogram")])
        self.kind.button("trend").setToolTip("Values over time, the newest at the right edge")
        self.kind.button("histogram").setToolTip("How often each value occurred")
        self.kind.set_data("trend")
        self.kind.picked.connect(lambda _: self._redraw())
        self.each_cycle = QCheckBox("Each cycle")
        self.each_cycle.setToolTip(
            "Every single cycle inside the newest record instead of one value per acquisition.\n"
            "The trend then shows the modulation of a PWM or FM signal."
        )
        self.each_cycle.toggled.connect(lambda _: self._redraw())
        self.summary = dim_label()
        self.summary.setFont(theme.mono_font())
        self.summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(self.title, 1)
        top.addWidget(self.each_cycle)
        top.addWidget(self.kind)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(top)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.summary)
        theme.notifier.changed.connect(self._restyle)
        self._restyle(theme.current())

    def _restyle(self, t: theme.Theme) -> None:
        self.mean_line.setPen(pg.mkPen(t.cursor, style=Qt.PenStyle.DashLine))
        self.summary.setFont(theme.mono_font())

    def _is_histogram(self) -> bool:
        return self.kind.button("histogram").isChecked()

    def _redraw(self) -> None:
        self.plot.enableAutoRange()
        self._last = None
        self.show_measurement(self._request, self._series, self._unit)

    _series: _Series | None = None
    _unit: str = "V"
    _last: tuple | None = None

    def show_measurement(
        self, request: T.MeasurementRequest | None, series: _Series | None, unit: str
    ) -> None:
        """Draw what is known about ``request``; cheap if nothing changed."""
        if request != self._request:
            self.plot.enableAutoRange()
            self._job.cancel()  # single cycles of another measurement
        self._request, self._series, self._unit = request, series, unit
        if request is None:
            self.title.clear()
            self._draw(np.empty(0), np.empty(0), "Select a measurement to see how it develops.")
            return
        definition = M.REGISTRY[request.kind]
        per_cycle = request.kind in M.PER_CYCLE_KINDS
        self.each_cycle.setVisible(per_cycle)
        self.title.setText(f"{definition.label}  {request.source}")
        color = theme.trace_color(self.state.settings, request.source)
        self.curve.setPen(pg.mkPen(color, width=1))
        if per_cycle and self.each_cycle.isChecked():
            self._show_cycles(request)
            return
        self._job.cancel()
        if series is None or not len(series.trend):
            self._draw(np.empty(0), np.empty(0), "No values yet. Press Run.")
            return
        times, values = series.trend.arrays()
        self._draw(times - times[-1], values, "" if np.isfinite(values).any() else "Not measurable so far.")

    def _show_cycles(self, request: T.MeasurementRequest) -> None:
        latest = self.state.latest
        trace = gated_traces(self.state, latest.frame).get(request.source) if latest else None
        if trace is None:
            self._job.cancel()
            self._draw(np.empty(0), np.empty(0), missing_trace(self.state, request.source) or "No data yet.")
            return
        levels = thresholds(self.state)
        self._job.submit(
            lambda: M.cycle_values(request.kind, trace, thresholds=levels)[-20_000:],
            self._cycles_ready,
        )

    def _cycles_ready(self, values: np.ndarray) -> None:
        if self.each_cycle.isChecked():
            self._draw(np.arange(1.0, len(values) + 1), values, "" if len(values) else "No whole cycle.")

    def _draw(self, x: np.ndarray, y: np.ndarray, problem: str) -> None:
        self.hint.show_text(problem)
        good = y[np.isfinite(y)]
        self.mean_line.setVisible(good.size > 0 and not self._is_histogram())
        unit = M.unit_for(self._request.kind, self._unit) if self._request else ""
        if self._is_histogram():
            self._draw_histogram(good, unit)
        else:
            cycles = self.each_cycle.isChecked() and self.each_cycle.isVisible()
            self._set_axes("" if cycles else "s", unit)
            self.curve.setData(x, y, stepMode=None, fillLevel=None, connect="finite")
            if good.size:
                self.mean_line.setValue(float(good.mean()))
        self._summarise(good)

    def _draw_histogram(self, values: np.ndarray, unit: str) -> None:
        self._set_axes(unit, "")
        bars = histogram(values)
        color = QColor(theme.trace_color(self.state.settings, self._request.source if self._request else ""))
        color.setAlpha(110)
        if bars.counts.size:
            self.curve.setData(
                bars.edges, bars.counts, stepMode="center", fillLevel=0, fillBrush=pg.mkBrush(color)
            )
        else:
            self.curve.setData(np.empty(0), np.empty(0), stepMode=None, fillLevel=None)

    def _set_axes(self, x_unit: str, y_unit: str) -> None:
        self.plot.x_axis.set_unit(x_unit)
        self.plot.y_axis.set_unit(y_unit)

    def _summarise(self, values: np.ndarray) -> None:
        """Mean, σ and the share of values within 1, 2 and 3 σ (68, 95 and 99.7 % if Gaussian)."""
        if values.size < 2 or self._request is None:
            self.summary.clear()
            return
        mean, sigma = float(values.mean()), float(values.std(ddof=1))
        write = partial(M.format_value, self._request.kind, source_unit=self._unit)
        text = f"n {values.size}  mean {write(value=mean)}  σ {write(value=sigma, digits=3)}"
        if self._is_histogram() and sigma > 0:
            shares = [100 * np.mean(np.abs(values - mean) <= k * sigma) for k in (1, 2, 3)]
            text += "  within 1/2/3 σ " + "/".join(f"{s:.0f}" for s in shares) + " %"
        self.summary.setText(text)
        self.summary.setToolTip(text)


# --------------------------------------------------------------------------------------
# Panel
# --------------------------------------------------------------------------------------


class ThresholdMenu(QMenu):
    """Reference levels for rise time, width, period and delay."""

    PRESETS = ((0.1, 0.5, 0.9), (0.2, 0.5, 0.8), (0.05, 0.5, 0.95))
    PATHS = ("analysis.threshold_low", "analysis.threshold_mid", "analysis.threshold_high")

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        for preset in self.PRESETS:
            text = " / ".join(f"{v * 100:g}" for v in preset) + " %"
            self.addAction(text, partial(self._apply, preset))
        self.addSeparator()
        section = Section("Custom levels")
        section.header.hide()
        self.fields: list[SiSpinBox] = []
        for label, path in zip(("Low", "Middle", "High"), self.PATHS, strict=True):
            box = SiSpinBox("%", 0.0, 100.0, step=5.0)
            box.setToolTip(f"{label} reference level in percent of the amplitude (top - base), 0 to 100 %")
            box.valueChanged.connect(self._typed)
            state.watch(path, partial(self._show, box, path))
            section.add(label, box)
            self.fields.append(box)
        self.error = QLabel()
        set_role(self.error, "error")
        section.add_wide(self.error)
        self.error.hide()
        action = QWidgetAction(self)
        action.setDefaultWidget(section)
        self.addAction(action)

    def _show(self, box: SiSpinBox, path: str) -> None:
        box.setValue(100 * self.state.get(path))

    def _apply(self, levels: Sequence[float]) -> None:
        self.state.set_many(dict(zip(self.PATHS, levels, strict=True)))

    def _typed(self, _: float) -> None:
        low, mid, high = levels = [box.value() / 100 for box in self.fields]
        ordered = low < mid < high
        self.error.setText("" if ordered else "Low < middle < high, please")
        self.error.setVisible(not ordered)
        if ordered:
            self._apply(levels)


class MeasurementsPanel(Panel):
    REFRESH_MS: ClassVar[int] = 100  # numbers that change faster cannot be read

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self._series: dict[_Key, _Series] = {}
        self._collected_seq = -1
        self._picker: MeasurementPicker | None = None
        self.model = MeasurementModel(state, self)
        self.table = self._build_table()
        self.trend = TrendView(state)
        self._build_toolbar()
        self.stack = QStackedWidget()
        self.splitter = AdaptiveSplitter((self.table, 5), (self.trend, 3))
        self.stack.addWidget(self.splitter)
        self.stack.addWidget(self._build_empty_page())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.stack, 1)
        self._refresh = Throttle(self, self.REFRESH_MS, self._show_values)
        state.result.connect(self._collect)
        state.watch("measurements", self._requests_changed)
        state.watch("analysis.statistics", self._show_statistics)

    # -- construction ------------------------------------------------------------------

    def _build_table(self) -> QTableView:
        table = QTableView()
        table.setModel(self.model)
        tidy_table(table)
        table.setAccessibleName("Measurements")
        table.setMinimumWidth(240)
        table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        table.customContextMenuRequested.connect(self._context_menu)
        table.selectionModel().selectionChanged.connect(lambda *_: self._selection_changed())
        for text, shortcut, slot in (
            ("Remove", QKeySequence.StandardKey.Delete, self.remove_selected),
            ("Copy", QKeySequence.StandardKey.Copy, self.copy_table),
        ):
            action = QAction(text, table)
            action.setShortcut(QKeySequence(shortcut))
            action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
            action.triggered.connect(slot)
            table.addAction(action)
        self._size_columns(table)
        follow(theme.notifier.changed, table, partial(self._size_columns, table))
        return table

    def _size_columns(self, table: QTableView) -> None:
        """Fixed widths, so that changing digits never move a column."""
        number, header = mono_width("-000.0 mVs"), table.horizontalHeader()
        for column in range(2, 7):
            table.setColumnWidth(column, number)
        table.setColumnWidth(7, mono_width("0000000"))
        table.resizeColumnToContents(0)
        table.resizeColumnToContents(1)
        header.setMinimumSectionSize(40)
        header.setStretchLastSection(True)
        table.verticalHeader().setDefaultSectionSize(row_height(table))

    def _build_toolbar(self) -> None:
        self.toolbar = ToolRow()
        self.source = TraceCombo(self.state, "Trace for the next measurement or quick set")
        self.toolbar.add(self.source, "Source")
        self.add_button = tool_button("Add…", "Choose from all measurements, with their present values")
        self.add_button.clicked.connect(self.open_picker)
        self.toolbar.add(self.add_button)
        sets = QMenu(self)
        sets.setToolTipsVisible(True)
        for name in QUICK_SETS:
            self._add_quick_set(sets, name)
        self.toolbar.add(menu_button("Quick set", "Add a group of common measurements for the source", sets))
        self.remove_button = tool_button(
            "Remove", "Remove the selected measurements (Del)", self.remove_selected
        )
        self.toolbar.add(self.remove_button)
        gate = ComboBox(GATES)
        gate.setToolTip("Part of the record that is measured")
        self.gate = self.state.bind(gate, "analysis.gate")
        self.toolbar.add(self.gate, "Gate")
        self.levels = menu_button("Levels", "", ThresholdMenu(self.state, self))
        self.toolbar.add(self.levels)
        self.state.watch("analysis", self._show_levels)
        self.reset_button = tool_button("Reset", "Start statistics and trends again", self.reset_statistics)
        self.toolbar.add(self.reset_button)
        self.toolbar.add(
            tool_button("All values…", "Everything that can be measured on one trace", self.open_snapshot)
        )
        self.toolbar.add(
            menu_button("View", "Choose what the table and the plot show", self._build_view_menu())
        )
        save = QMenu(self)
        save.addAction("Copy table\tCtrl+C", self.copy_table)
        save.addAction("Export as CSV…", self.export_table)
        self.toolbar.add(menu_button("Save", "Copy or export the table", save))

    def _build_view_menu(self) -> QMenu:
        menu = QMenu(self)
        self.statistics_action = menu.addAction("Statistics columns")
        self.statistics_action.setCheckable(True)
        self.statistics_action.triggered.connect(lambda on: self.state.set("analysis.statistics", on))
        self.trend_action = menu.addAction("Trend and histogram")
        self.trend_action.setCheckable(True)
        show = self.state.preference("measurements/trend", True)
        self.trend_action.setChecked(show)
        self.trend_action.toggled.connect(self._toggle_trend)
        self.trend.setVisible(show)
        return menu

    def _add_quick_set(self, menu: QMenu, name: str) -> None:
        action = menu.addAction(name, partial(self.add_quick_set, name))
        action.setToolTip(", ".join(M.REGISTRY[kind].label for kind in QUICK_SETS[name]))

    def _build_empty_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(8)
        text = dim_label("No measurements yet. Choose “Add…” or start with a quick set.", wrap=True)
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addStretch(1)
        for name, kinds in QUICK_SETS.items():
            tooltip = "Add " + ", ".join(M.REGISTRY[kind].label for kind in kinds)
            row.addWidget(tool_button(name, tooltip, partial(self.add_quick_set, name)))
        row.addStretch(1)
        layout.addStretch(1)
        layout.addWidget(text)
        layout.addLayout(row)
        layout.addStretch(1)
        return page

    # -- changing the list -------------------------------------------------------------

    def add(self, kinds: Iterable[str], source: str, source2: str = "") -> None:
        """Add measurements that are not in the list yet and select the last one."""
        requests = list(self.state.settings.measurements)
        present = {request_key(r) for r in requests}
        for kind in kinds:
            second = source2 or other_channel(source)
            request = T.MeasurementRequest(kind, source, second if M.REGISTRY[kind].two_channel else "")
            if request_key(request) not in present:
                requests.append(request)
                present.add(request_key(request))
        self.state.set("measurements", requests)
        if self.model.requests:
            self.table.selectRow(len(self.model.requests) - 1)

    def add_quick_set(self, name: str) -> None:
        self.add(QUICK_SETS[name], self.source.currentData())

    def selected_requests(self) -> list[T.MeasurementRequest]:
        rows = sorted({index.row() for index in self.table.selectionModel().selectedRows()})
        return [self.model.requests[row] for row in rows]

    def remove_selected(self) -> None:
        gone = {request_key(r) for r in self.selected_requests()}
        kept = [r for r in self.state.settings.measurements if request_key(r) not in gone]
        self.state.set("measurements", kept)

    def _replace(self, old: T.MeasurementRequest, **changes: Any) -> None:
        requests = [
            T.MeasurementRequest(**{**vars(r), **changes}) if request_key(r) == request_key(old) else r
            for r in self.state.settings.measurements
        ]
        self.state.set("measurements", requests)

    def _context_menu(self, position: QPoint) -> None:
        selected = self.selected_requests()
        if not selected:
            return
        menu = QMenu(self)
        request = selected[0]
        if len(selected) == 1:
            active = menu.addAction("Measure", lambda: self._replace(request, enabled=not request.enabled))
            active.setCheckable(True)
            active.setChecked(request.enabled)
            self._source_menu(menu, "Source", request, "source")
            if M.REGISTRY[request.kind].two_channel:
                self._source_menu(menu, "Second source", request, "source2")
            menu.addSeparator()
        menu.addAction("Remove", self.remove_selected)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.popup(self.table.viewport().mapToGlobal(position))

    def _source_menu(self, menu: QMenu, title: str, request: T.MeasurementRequest, name: str) -> None:
        sources = menu.addMenu(title)
        for key in dict.fromkeys((*T.CHANNELS, *available_traces(self.state))):
            action = sources.addAction(
                trace_icon(self.state, key),
                trace_label(self.state, key),
                partial(self._replace, request, **{name: key}),
            )
            action.setCheckable(True)
            action.setChecked(getattr(request, name) == key)

    # -- dialogs, copy, export -----------------------------------------------------------

    def open_picker(self) -> None:
        if self._picker is None:
            self._picker = MeasurementPicker(self.state, self.source.currentData(), self.add, self)
        self._picker.source.set_data(self.source.currentData())
        self._picker.show()
        self._picker.raise_()
        self._picker.activateWindow()

    def open_snapshot(self) -> None:
        dialog = SnapshotDialog(self.state, self.source.currentData(), self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()

    def copy_table(self) -> None:
        if not self.model.requests:
            self.state.message.emit("There are no measurements to copy.", 4000)
            return
        lines = ["\t".join(self.model.COLUMNS)]
        lines += ["\t".join(self.model.cells(row)) for row in range(len(self.model.requests))]
        QApplication.clipboard().setText("\n".join(lines))
        self.state.message.emit("Measurements copied", 3000)

    def export_table(self) -> None:
        latest = self.state.latest
        if latest is None or not latest.measurements:
            self.state.message.emit("There are no measurements to export. Add one first.", 5000)
            return
        path = ask_save_path(self.state, self, "Export measurements", "Measurements.csv", "CSV text (*.csv)")
        if path is not None:
            rows = exporters.measurement_rows(latest.measurements, latest.frame)
            save_in_background(self.state, partial(exporters.export_measurements, path, rows))

    # -- statistics --------------------------------------------------------------------

    def reset_statistics(self) -> None:
        self.state.instrument.reset_statistics()
        if self.state.latest is not None:
            # The values on the display still refer to the old figures.
            for value in self.state.latest.measurements:
                value.stats.reset()
        self._series.clear()
        self._show_values()

    def _collect(self, result: AnalysisResult) -> None:
        """Keep the trends going while the panel is hidden; that costs only microseconds."""
        if result.stored:
            return  # looking at an old record is not measuring
        fresh = result.frame.seq != self._collected_seq
        self._collected_seq = result.frame.seq
        for value in result.measurements:
            key = request_key(value.request)
            series = self._series.get(key)
            if series is None or series.stats is not value.stats:  # a setting changed: start again
                series = self._series[key] = _Series(value.stats)
            if fresh or not len(series.trend):
                series.trend.add(result.frame.wall_time, value.value)

    # -- display -----------------------------------------------------------------------

    def _requests_changed(self) -> None:
        selected = {request_key(r) for r in self.selected_requests()}
        self.model.set_requests(list(self.state.settings.measurements))
        self.stack.setCurrentIndex(0 if self.model.requests else 1)
        self.table.resizeColumnToContents(0)
        self.table.resizeColumnToContents(1)
        rows = [i for i, r in enumerate(self.model.requests) if request_key(r) in selected]
        for row in rows or ([0] if self.model.requests else []):
            self.table.selectRow(row)
        self._selection_changed()

    def _selection_changed(self) -> None:
        self.remove_button.setEnabled(bool(self.selected_requests()))
        self._show_trend()

    def _show_levels(self) -> None:
        low, mid, high = (100 * v for v in thresholds(self.state))
        self.levels.setToolTip(
            f"Reference levels for rise time, width, period and delay: {low:g} / {mid:g} / {high:g} %"
        )

    def _show_statistics(self) -> None:
        show = self.state.settings.analysis.statistics
        self.statistics_action.setChecked(show)
        for column in range(3, 8):
            self.table.setColumnHidden(column, not show)

    def _toggle_trend(self, show: bool) -> None:
        self.trend.setVisible(show)
        self.state.preferences.setValue("measurements/trend", show)
        self._show_trend()

    def _show_trend(self) -> None:
        if self.trend.isHidden():
            return
        selected = self.selected_requests()
        if not selected:
            self.trend.show_measurement(None, None, "V")
            return
        request = selected[0]
        self.trend.show_measurement(request, self._series.get(request_key(request)), self.model.unit(request))

    def show_result(self, result: AnalysisResult) -> None:
        self._refresh()

    def _show_values(self) -> None:
        if self.state.latest is not None:
            self.model.set_result(self.state.latest)
        self._show_gate()
        self._show_trend()

    def _show_gate(self) -> None:
        """The gate in numbers, because "screen" alone does not say what was measured."""
        s = self.state.settings
        if s.analysis.gate == "screen":
            start, stop = shown_window(s)
        elif s.analysis.gate == "cursors":
            start, stop = sorted((s.cursors.t1, s.cursors.t2))
        elif s.analysis.gate == "zoom" and s.timebase.zoom_enabled:
            half = s.timebase.zoom_seconds_per_div * T.H_DIVS / 2
            start, stop = s.timebase.zoom_center - half, s.timebase.zoom_center + half
        else:
            text = "The zoom window is off, so the screen is measured." if s.analysis.gate == "zoom" else ""
            self.gate.setToolTip(f"Part of the record that is measured. {text}".strip())
            return
        self.gate.setToolTip(
            f"Part of the record that is measured: {format_compact(start, 's')} to {format_compact(stop, 's')}"
        )
