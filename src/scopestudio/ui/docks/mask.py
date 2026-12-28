# SPDX-License-Identifier: GPL-3.0-or-later
"""Mask (limit) test: create and edit a mask, count passed and failed waveforms, act on failures."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from scopestudio.core.types import Frame, Trace
from scopestudio.core.units import format_si
from scopestudio.decoders.base import Option
from scopestudio.dsp.interpolation import decimate_minmax, interleave_minmax
from scopestudio.dsp.mask import TEMPLATES, Mask, MaskResult, MaskTemplate
from scopestudio.instrument import AnalysisResult, MaskCounters
from scopestudio.io import paths
from scopestudio.io.paths import FileError
from scopestudio.ui import theme
from scopestudio.ui.docks.common import (
    AdaptiveSplitter,
    AnalysisPlot,
    Facts,
    FlowLayout,
    ParameterForm,
    SidebarPanel,
    Throttle,
    TraceCombo,
    Verdict,
    VerticalScroll,
    labelled,
    missing_trace,
)
from scopestudio.ui.files import (
    ask_open_path,
    ask_save_path,
    folder,
    open_path,
)
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    CountField,
    NumberField,
    action_button,
    dim_label,
    set_role,
)

FILE_FILTER = "Mask (*.json)"
#: More support points than this cannot be moved one by one in any useful way.
EDITABLE_POINTS = 200
_COARSE_POINTS = 40
_PREVIEW_POINTS = 1200


# --------------------------------------------------------------------------------------
# Mask editing, independent of the widgets
# --------------------------------------------------------------------------------------


def coarser(mask: Mask, points: int) -> Mask:
    """The mask with at most ``points`` support points.  It only becomes wider, never narrower."""
    n = len(mask.t)
    if n <= points:
        return mask
    knots = np.unique(np.linspace(0, n - 1, points).round().astype(np.int64))
    # Every knot takes the extreme of both neighbouring intervals, so no line cuts into the band.
    top = np.maximum.reduceat(mask.upper, knots[:-1])
    bottom = np.minimum.reduceat(mask.lower, knots[:-1])
    top[-1], bottom[-1] = max(top[-1], mask.upper[-1]), min(bottom[-1], mask.lower[-1])
    upper = np.maximum(np.append(top, -np.inf), np.insert(top, 0, -np.inf))
    lower = np.minimum(np.append(bottom, np.inf), np.insert(bottom, 0, np.inf))
    return replace(mask, t=mask.t[knots], upper=upper, lower=lower)


def moved(mask: Mask, point: int, t: float | None, upper: float | None, lower: float | None) -> Mask:
    """The mask with new values for one support point, kept between its neighbours and its other limit."""
    times, high, low = mask.t.copy(), mask.upper.copy(), mask.lower.copy()
    if t is not None:
        first = times[point - 1] if point > 0 else -math.inf
        last = times[point + 1] if point + 1 < len(times) else math.inf
        times[point] = min(max(t, first), last)
    if upper is not None:
        high[point] = max(upper, low[point])
    if lower is not None:
        low[point] = min(lower, high[point])
    return replace(mask, t=times, upper=high, lower=low)


def with_point_after(mask: Mask, point: int) -> Mask:
    """A further support point half-way to the next one; the limits do not change."""
    point = min(point, len(mask.t) - 2)
    middle = 0.5 * (mask.t[point] + mask.t[point + 1])

    def insert(line: np.ndarray) -> np.ndarray:
        # Infinity stands for "no limit" and must not be averaged into nan.
        a, b = line[point], line[point + 1]
        return np.insert(line, point + 1, 0.5 * (a + b) if math.isfinite(a + b) else a)

    return replace(
        mask, t=np.insert(mask.t, point + 1, middle), upper=insert(mask.upper), lower=insert(mask.lower)
    )


def without_point(mask: Mask, point: int) -> Mask:
    if len(mask.t) <= 2:
        return mask
    return replace(
        mask,
        t=np.delete(mask.t, point),
        upper=np.delete(mask.upper, point),
        lower=np.delete(mask.lower, point),
    )


def template_options(template: MaskTemplate) -> list[Option]:
    """Form fields of a template; the limits are what its function accepts."""
    limits = {"Hz": (1e-3, 24e6), "s": (1e-9, 1e4), "V": (-1e4, 1e4), "%": (0.0, 100.0), "": (0.01, 0.99)}
    return [
        Option(key, label, float(default), minimum=limits[unit][0], maximum=limits[unit][1], unit=unit)
        for key, label, default, unit in template.parameters
    ]


# --------------------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------------------


class LimitHandles(pg.ScatterPlotItem):
    """Points of the limit lines that can be dragged."""

    dragged = Signal(int, bool, float, float, bool)  # point, is upper line, t, y, finished
    picked = Signal(int)

    def __init__(self) -> None:
        super().__init__(size=8, symbol="s", hoverable=True, tip=None)
        self._held: tuple[int, bool] | None = None
        self.sigClicked.connect(self._clicked)

    @property
    def dragging(self) -> bool:
        return self._held is not None

    def _clicked(self, _item: object, points: list[Any], _event: object) -> None:
        self.picked.emit(points[0].data()[0])

    def mouseDragEvent(self, event: Any) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        if event.isStart():
            hit = self.pointsAt(event.buttonDownPos())
            self._held = hit[0].data() if len(hit) else None
        if self._held is None:
            event.ignore()  # the plot is moved instead
            return
        event.accept()
        point, is_upper = self._held
        position = event.pos()
        self.dragged.emit(point, is_upper, position.x(), position.y(), event.isFinish())
        if event.isFinish():
            self._held = None


class MaskPlot(AnalysisPlot):
    """The mask with its forbidden areas and the newest waveform."""

    def __init__(self) -> None:
        self._ready = False
        super().__init__("s", "V", "", "Shaded: the waveform must not go there")
        self._mask: Mask | None = None
        self._points = False
        self._selected = 0
        self._extent = (-1.0, 1.0)  # of the trace
        self._limits = [pg.PlotCurveItem() for _ in range(2)]
        self._areas: list[pg.PlotCurveItem] = []
        for item in self._limits:
            self.item.addItem(item, ignoreBounds=True)
        self._traces = {key: self.dense_curve(key) for key in ("CH1", "CH2", "MATH1", "REF1")}
        self._violations = pg.ScatterPlotItem(symbol="x", size=11)
        self.item.addItem(self._violations, ignoreBounds=True)
        self.handles = LimitHandles()
        self.item.addItem(self.handles, ignoreBounds=True)
        self._ready = True
        self.restyle(theme.current())

    def restyle(self, t: theme.Theme) -> None:
        super().restyle(t)
        if not self._ready:
            return
        shade = QColor(t.dim)
        shade.setAlpha(60)
        for item in (*self._limits, *self._areas):
            item.setPen(pg.mkPen(t.dim, width=1.5))
            item.setBrush(pg.mkBrush(shade))
        self._violations.setPen(pg.mkPen(t.error, width=2.5))
        self.show_handles(self._points, self._selected)

    def show_mask(self, mask: Mask | None) -> None:
        self._mask = mask
        for area in self._areas:
            self.item.removeItem(area)
        self._areas = []
        if mask is not None:
            for polygon in mask.polygons:
                closed = np.vstack([polygon, polygon[:1]])
                area = pg.PlotCurveItem(closed[:, 0], closed[:, 1], fillLevel="enclosed")
                self.item.addItem(area, ignoreBounds=True)
                self._areas.append(area)
        self.restyle(theme.current())
        self._draw_limits()

    def _draw_limits(self) -> None:
        mask = self._mask
        if mask is None or not len(mask.t):
            for item in self._limits:
                item.setData([], [])
        if mask is None:
            return
        finite = np.concatenate([mask.upper, mask.lower, *(p[:, 1] for p in mask.polygons), self._extent])
        finite = finite[np.isfinite(finite)]
        low, high = float(finite.min()), float(finite.max())
        margin = 0.12 * (high - low) or 1.0
        far = 20 * (high - low + margin)
        if len(mask.t):
            # "No limit" is drawn as a line far outside the view, where the shade has no height.
            for item, line, edge in zip(
                self._limits, (mask.upper, mask.lower), (high + far, low - far), strict=True
            ):
                item.setData(mask.t, np.where(np.isfinite(line), line, edge), fillLevel=edge)
        start, stop = mask.span
        self.set_home((start, stop), (low - margin, high + margin))

    def show_trace(self, trace: Trace | None, result: MaskResult | None) -> None:
        for key, curve in self._traces.items():
            if trace is None or key[:-1] != trace.name[:-1] or (key[:2] == "CH" and key != trace.name):
                curve.setData([], [])
                continue
            part = trace if self._mask is None else trace.slice(*self._mask.span)
            index, low, high = decimate_minmax(part.y, _PREVIEW_POINTS)
            curve.setData(*interleave_minmax(part.t0 + index * part.dt, low, high))
            if len(low) and np.isfinite(low).any():
                self._grow(float(np.nanmin(low)), float(np.nanmax(high)))
            self.set_y_unit(trace.unit)
        self._show_violations(trace, result)

    def _grow(self, low: float, high: float) -> None:
        """Keep the whole waveform in view, without following every bit of noise."""
        span = self._extent[1] - self._extent[0]
        inside = self._extent[0] <= low and high <= self._extent[1] and high - low > 0.5 * span
        if not inside:
            margin = 0.1 * (high - low)
            self._extent = (low - margin, high + margin)
            self._draw_limits()

    def _show_violations(self, trace: Trace | None, result: MaskResult | None) -> None:
        if trace is None or result is None or not len(result.ranges):
            self._violations.setData([], [])
            return
        middle = result.ranges[:100].mean(axis=1).round().astype(np.int64)
        middle = np.minimum(middle, len(trace.y) - 1)
        self._violations.setData(trace.t0 + middle * trace.dt, trace.y[middle])

    def show_handles(self, on: bool, selected: int = 0) -> None:
        self._points, self._selected = on, selected
        mask = self._mask
        if not on or mask is None:
            self.handles.setData([], [])
            return
        t = theme.current()
        spots = []
        for is_upper, line in ((True, mask.upper), (False, mask.lower)):
            for k in np.flatnonzero(np.isfinite(line)).tolist():
                fill = t.cursor if k == selected else t.screen
                spots.append(
                    {
                        "pos": (mask.t[k], line[k]),
                        "data": (k, is_upper),
                        "brush": pg.mkBrush(fill),
                        "pen": pg.mkPen(t.cursor, width=1.5),
                    }
                )
        self.handles.setData(spots=spots)


# --------------------------------------------------------------------------------------
# Editor row
# --------------------------------------------------------------------------------------


class PointEditor(QWidget):
    """Numeric fields for one support point of the mask."""

    edited = Signal(object, int)  # new Mask, selected point

    def __init__(self) -> None:
        super().__init__()
        self._mask: Mask | None = None
        self.number = CountField(1, 1)
        self.number.setPrefix("Point ")
        self.number.setToolTip("Support point of the limit lines. You can also click or drag it in the plot")
        self.number.setAccessibleName("Support point")
        self.number.valueChanged.connect(lambda _n: self._show())
        self.time = NumberField("s")
        self.upper = NumberField("V", special={math.inf: "No limit"})
        self.lower = NumberField("V", special={-math.inf: "No limit"})
        for field, name, hint in (
            (self.time, "Time", "Time of the point relative to the trigger"),
            (self.upper, "Upper limit", 'Highest level allowed here. Type "no limit" for none'),
            (self.lower, "Lower limit", 'Lowest level allowed here. Type "no limit" for none'),
        ):
            field.setAccessibleName(name)
            field.setToolTip(hint)
        self.time.valueChanged.connect(lambda v: self._change(t=v))
        self.upper.valueChanged.connect(lambda v: self._change(upper=v))
        self.lower.valueChanged.connect(lambda v: self._change(lower=v))
        self.insert = action_button("Insert", "Add a point after this one", self._insert)
        self.delete = action_button("Delete", "Remove this point", self._delete)
        self.reduce = action_button(
            f"Reduce to {_COARSE_POINTS} points",
            "Fewer support points can be moved by hand. The mask becomes slightly wider",
            self._reduce,
        )
        self.reduce_text = QLabel()
        layout = FlowLayout(self, 6)
        for part in (self.reduce_text, self.reduce, self.number):
            layout.addWidget(part)
        for name, field in (("Time", self.time), ("Upper", self.upper), ("Lower", self.lower)):
            layout.addWidget(labelled(name, field))
        layout.addWidget(self.insert)
        layout.addWidget(self.delete)

    @property
    def selected(self) -> int:
        return self.number.value() - 1

    @property
    def editable(self) -> bool:
        return self._mask is not None and 2 <= len(self._mask.t) <= EDITABLE_POINTS

    def show_mask(self, mask: Mask | None, selected: int | None = None) -> None:
        self._mask = mask
        count = len(mask.t) if mask is not None else 0
        self.number.blockSignals(True)
        self.number.setRange(1, max(1, count))
        self.number.setSuffix(f" of {count}")
        if selected is not None:
            self.number.setValue(selected + 1)
        self.number.blockSignals(False)
        for field in (self.number, self.insert, self.delete, *(f.parentWidget() for f in self._fields())):
            field.setVisible(self.editable)
        self.reduce.setVisible(count > EDITABLE_POINTS)
        self.reduce_text.setVisible(not self.editable)
        self.reduce_text.setText(
            f"This mask has {count} points." if count else "This mask consists of areas only; edit its file."
        )
        self.delete.setEnabled(count > 2)
        self._show()

    def _fields(self) -> tuple[NumberField, NumberField, NumberField]:
        return self.time, self.upper, self.lower

    def _show(self) -> None:
        if not self.editable:
            return
        k = self.selected
        for field in (self.upper, self.lower):
            field.setUnit(self._mask.unit)
        for field, line in zip(
            self._fields(), (self._mask.t, self._mask.upper, self._mask.lower), strict=True
        ):
            field.setValue(float(line[k]))
        self.edited.emit(None, k)

    def _change(self, t: float | None = None, upper: float | None = None, lower: float | None = None) -> None:
        self.edited.emit(moved(self._mask, self.selected, t, upper, lower), self.selected)

    def _insert(self) -> None:
        self.edited.emit(with_point_after(self._mask, self.selected), self.selected + 1)

    def _delete(self) -> None:
        self.edited.emit(without_point(self._mask, self.selected), max(0, self.selected - 1))

    def _reduce(self) -> None:
        self.edited.emit(coarser(self._mask, _COARSE_POINTS), 0)


# --------------------------------------------------------------------------------------
# Saving of failures
# --------------------------------------------------------------------------------------


class FailureSaver:
    """Stores failed waveforms as session files, one at a time and at most ``LIMIT`` per run.

    A signal that always fails would otherwise fill the disk within minutes.
    """

    LIMIT = 100

    def __init__(self, state: AppState, changed: Callable[[], None]) -> None:
        self._state, self._changed = state, changed
        self._busy = False
        self._given_up = False  # the disk refused a file
        self.saved = 0
        self.skipped = 0

    def folder(self) -> Path:
        return folder(self._state) / "Mask failures"

    def reset(self) -> None:
        self.saved = self.skipped = 0
        self._given_up = False

    def save(self, frame: Frame, mask: Mask | None) -> None:
        if self._busy or self._given_up or self.saved >= self.LIMIT:
            self.skipped += 1
            return
        self._busy = True
        settings = (frame.settings or self._state.settings).copy()
        info = self._state.instrument.device_info
        self._state.run_in_background(
            partial(_save_failure, self.folder(), frame, settings, mask, info.model if info else ""),
            self._done,
            self._failed,
        )

    def _done(self, _path: Path) -> None:
        self._busy = False
        self.saved += 1
        self._changed()

    def _failed(self, error: Exception) -> None:
        self._busy = False
        # One message is enough: the next hundred attempts would fail in the same way.
        self._given_up = True
        self._state.error.emit(error)
        self._changed()


def _save_failure(folder: Path, frame: Frame, settings: Any, mask: Mask | None, device: str) -> Path:
    from scopestudio.io.session import Session, pack_mask, save_session

    paths.make_dir(folder)
    moment = datetime.fromtimestamp(frame.wall_time)
    name = f"mask_fail_{moment:%Y%m%d_%H%M%S}_{moment.microsecond // 1000:03d}.s6022"
    session = Session(
        settings=settings,
        frame=frame,
        title="Mask test failure",
        notes=f'Failed mask "{mask.name}"' if mask else "",
        device=device,
        extra=pack_mask(mask),
    )
    return save_session(paths.unique_path(folder / name), session)


# --------------------------------------------------------------------------------------
# Panel
# --------------------------------------------------------------------------------------

_FACTS = (
    (
        "tested",
        "Tested",
        "Waveforms compared since the last reset. Every trigger counts, not only what is drawn",
    ),
    ("passed", "Passed", "Waveforms that stayed inside the limits"),
    ("failed", "Failed", "Waveforms that left them at least once"),
    ("rate", "Pass rate", "Passed / tested"),
    ("margin", "Margin", "Smallest distance to a limit in the waveform shown; negative: violated"),
    ("at", "Margin at", "Where the margin is smallest"),
    ("coverage", "Coverage", "Part of the mask that the record covers"),
    ("saved", "Files saved", "Failed waveforms saved in this run"),
)


class MaskPanel(SidebarPanel):
    """Compare every waveform with a mask."""

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self._shown_mask: Mask | None = None
        self._last_beep = 0.0
        self.saver = FailureSaver(state, self._show_counters)
        self._build_sidebar()
        self._build_main()
        self._update_counters = Throttle(self, 100, self._show_counters)
        self._update_plot = Throttle(self, 100, self._show_waveform)
        state.mask_changed.connect(self._counted)
        state.mask_failed.connect(self._waveform_failed)
        state.watch("mask", self._sync, now=False)
        self._use_template(self.template.currentData())
        self._show_mask(0)
        self._sync()
        self._show_counters()

    # -- building ----------------------------------------------------------------------

    def _build_sidebar(self) -> None:
        state = self.state
        section = self.section("Mask")
        self.source = TraceCombo(state, "Trace that is compared with the mask")
        section.add("Source", state.bind(self.source, "mask.source"))
        self.x_div = NumberField("div", 0.0, 5.0, step=0.05)
        self.x_div.setToolTip("Tolerance in time on both sides, 0 to 5 divisions")
        self.y_div = NumberField("div", 0.0, 8.0, step=0.05)
        self.y_div.setToolTip("Tolerance in level on both sides, 0 to 8 divisions")
        state.bind(self.x_div, "mask.x_div")
        state.bind(self.y_div, "mask.y_div")
        section.add("Time tolerance", self.x_div)
        section.add("Level tolerance", self.y_div)
        self.create = action_button(
            "Create from trace",
            "Build a mask around the present waveform",
            self.create_from_trace,
            emphasis="primary",
        )
        section.add_wide(self.create)
        files = QHBoxLayout()
        files.setSpacing(4)
        self.load_button = action_button("Load\N{HORIZONTAL ELLIPSIS}", "Open a mask file", self.load)
        self.save_button = action_button("Save\N{HORIZONTAL ELLIPSIS}", "Save the mask as a file", self.save)
        self.clear_button = action_button("Remove", "Delete the mask and end the test", self.clear)
        for button in (self.load_button, self.save_button, self.clear_button):
            files.addWidget(button, 1)
        box = QWidget()
        box.setLayout(files)
        files.setContentsMargins(0, 0, 0, 0)
        section.add_wide(box)

        actions = self.section("When a waveform fails")
        for path, name, hint in (
            ("mask.stop_on_fail", "Stop", "Stop the scope and keep the failed waveform on the screen"),
            ("mask.beep_on_fail", "Beep", "Play the warning sound of the system, twice a second at most"),
            (
                "mask.save_on_fail",
                "Save waveform",
                f"Save failed waveforms as session files, {FailureSaver.LIMIT} per run at most",
            ),
        ):
            check = QCheckBox()
            check.setToolTip(hint)
            state.bind(check, path)
            actions.add(name, check)
        self.folder_button = action_button("Open folder", "Show the saved waveforms", self._open_folder)
        actions.add_wide(self.folder_button)

        section = self.section("Standard shapes")
        self.template = ComboBox([(key, t.label) for key, t in TEMPLATES.items()])
        self.template.setToolTip("Ideal waveform with tolerances; time 0 is the trigger")
        self.template.picked.connect(self._use_template)
        section.add("Shape", self.template)
        self.template_form = ParameterForm()
        section.add_wide(self.template_form)
        section.add_wide(
            action_button("Use this shape", "Replace the mask by this shape", self.create_from_template)
        )

    def _build_main(self) -> None:
        self.enable = QPushButton()
        self.enable.setCheckable(True)
        self.enable.setToolTip("Compare every triggered waveform with the mask")
        self.state.bind(self.enable, "mask.enabled")
        self.reset_button = action_button("Reset counters", "Start counting at zero", self.reset)
        self.edit = QPushButton("Edit limits")
        self.edit.setCheckable(True)
        self.edit.setToolTip("Move, add and remove the points of the limit lines")
        self.edit.toggled.connect(lambda _on: self._show_mask(self.editor.selected))
        self.name = dim_label(wrap=True)
        tools = FlowLayout()
        for widget in (self.enable, self.reset_button, self.edit):
            tools.addWidget(widget)
        self.verdict = Verdict("Result of the mask test")
        self.facts = Facts(_FACTS, sample="-000.00 mV")
        status = QWidget()
        column = QVBoxLayout(status)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        column.addWidget(self.verdict)
        column.addWidget(self.facts)
        column.addStretch(1)
        self.plot = MaskPlot()
        self.plot.handles.dragged.connect(self._dragged)
        self.plot.handles.picked.connect(lambda k: self.editor.show_mask(self._mask, k))
        self.editor = PointEditor()
        self.editor.edited.connect(self._edited)
        self.main_layout.addLayout(tools)
        self.main_layout.addWidget(self.name)
        self.main_layout.addWidget(AdaptiveSplitter((VerticalScroll(status), 1), (self.plot, 2)), 1)
        self.main_layout.addWidget(self.editor)

    # -- mask --------------------------------------------------------------------------

    @property
    def _mask(self) -> Mask | None:
        return self.state.instrument.mask

    def create_from_trace(self) -> None:
        """Build a mask around the newest waveform and start testing."""
        try:
            self.state.instrument.mask_from_current()
        except ValueError as error:
            self.state.error.emit(
                FileError(str(error), "Show the signal on the screen first, then try again.")
            )
            return
        self._mask_created()

    def create_from_template(self) -> None:
        template = TEMPLATES[self.template.currentData()]
        try:
            mask = template.build(**self.template_form.values())
        except (ValueError, ZeroDivisionError) as error:
            self.state.error.emit(FileError(f"This shape is not possible: {error}.", "Change its values."))
            return
        trace = self._trace()
        self.state.instrument.set_mask(replace(mask, unit=trace.unit) if trace is not None else mask)
        self._mask_created()

    def _mask_created(self) -> None:
        self.saver.reset()
        self.state.set("mask.enabled", True)
        self._show_mask(0)

    def _use_template(self, key: str) -> None:
        self.template_form.build(template_options(TEMPLATES[key]))

    def clear(self) -> None:
        self.state.set("mask.enabled", False)
        self.state.instrument.set_mask(None)
        self.edit.setChecked(False)
        self._show_mask(0)

    def load(self) -> None:
        path = ask_open_path(self.state, self, "Load mask", FILE_FILTER)
        if path is None:
            return
        try:
            mask = Mask.from_json(path.read_text(encoding="utf-8-sig"))
        except OSError as error:
            self.state.error.emit(paths.read_error(path, error))
        except ValueError as error:
            self.state.error.emit(FileError(f"{path.name}: {error}", "Choose a file that was saved here."))
        else:
            self.state.instrument.set_mask(mask)
            self._mask_created()

    def save(self) -> None:
        mask = self._mask
        if mask is None:
            return
        name = f"{paths.safe_filename(mask.name, 'mask')}.json"
        path = ask_save_path(self.state, self, "Save mask", name, FILE_FILTER)
        if path is None:
            return
        try:
            paths.write_text(path, replace(mask, name=path.stem).to_json())
        except FileError as error:
            self.state.error.emit(error)
        else:
            self.state.message.emit(f"Mask saved to {path}", 5000)

    # -- editing -----------------------------------------------------------------------

    def _dragged(self, point: int, is_upper: bool, t: float, y: float, finished: bool) -> None:
        mask = moved(self._shown_mask, point, t, y if is_upper else None, None if is_upper else y)
        if finished:
            self._edited(mask, point)
        else:
            self._draw(mask, point)

    def _edited(self, mask: Mask | None, selected: int) -> None:
        if mask is not None:
            self.state.instrument.set_mask(mask)
            self._show_mask(selected)
        else:
            self.plot.show_handles(self._editing, selected)

    @property
    def _editing(self) -> bool:
        return self.edit.isChecked() and self.editor.editable

    def _draw(self, mask: Mask | None, selected: int) -> None:
        self._shown_mask = mask
        self.plot.show_mask(mask)
        self.editor.show_mask(mask, min(selected, max(0, len(mask.t) - 1)) if mask is not None else 0)
        self.plot.show_handles(self._editing, selected)

    def _show_mask(self, selected: int) -> None:
        mask = self._mask
        self._draw(mask, selected)
        self.editor.setVisible(self.edit.isChecked() and mask is not None)
        for widget in (self.enable, self.edit, self.save_button, self.clear_button, self.reset_button):
            widget.setEnabled(mask is not None)
        self._show_running()
        self._show_name()

    # -- settings ----------------------------------------------------------------------

    def _sync(self, *_: object) -> None:
        if self._mask is not self._shown_mask:
            self._show_mask(0)
        self._show_running()
        self._show_name()
        self._update_plot()

    def _show_running(self) -> None:
        """Without a mask nothing is tested, even if the setting is on."""
        running = self.state.settings.mask.enabled and self._mask is not None
        self.enable.setChecked(running)
        self.enable.setText("Test is running" if running else "Start test")
        if not running:
            self.verdict.show_state("off")

    def _show_name(self) -> None:
        mask, trace = self._mask, self._trace()
        text, role = "No mask yet. Create one from the trace, load a file or use a standard shape.", "dim"
        if mask is not None:
            text = f"{mask.name}, {len(mask.t)} points" + (
                f", {len(mask.polygons)} areas" if mask.polygons else ""
            )
            if trace is not None and trace.unit != mask.unit:
                text, role = f"The mask is in {mask.unit}, but {trace.name} measures {trace.unit}.", "warn"
            elif trace is None and self.state.latest is not None:
                source = self.state.settings.mask.source
                text = missing_trace(self.state, source) or f"{source} delivers no trace."
                role = "warn"
            elif self.state.latest is not None and (note := self.state.latest.notes.get("mask")):
                text, role = f"{text}. {note}", "warn"
        set_role(self.name, role)
        self.name.setText(text)

    # -- results -----------------------------------------------------------------------

    def _trace(self) -> Trace | None:
        latest = self.state.latest
        return latest.frame.traces.get(self.state.settings.mask.source) if latest is not None else None

    def activated(self) -> None:
        self._sync()
        self._show_counters()

    def show_result(self, result: AnalysisResult) -> None:
        self.verdict.show_state(self._verdict_of(result))
        self._show_name()
        self._update_plot()

    def _verdict_of(self, result: AnalysisResult) -> str:
        if not self.state.settings.mask.enabled or self._mask is None:
            return "off"
        if result.mask is None or not result.mask.valid:
            return "none"
        return "pass" if result.mask.passed else "fail"

    def _show_waveform(self) -> None:
        latest = self.state.latest
        if latest is None or not self.seen:
            return
        if self._mask is not self._shown_mask and not self.plot.handles.dragging:
            self._show_mask(0)
        self.plot.show_trace(self._trace(), latest.mask)
        outcome = latest.mask
        known = outcome is not None and outcome.valid
        unit = self._mask.unit if self._mask is not None else ""
        self.facts.show_values(
            {
                "margin": format_si(outcome.margin if known else math.nan, unit, 3),
                "at": format_si(outcome.margin_time if known else math.nan, "s", 3),
                "coverage": f"{100 * outcome.coverage:.0f} %" if known else "---",
            }
        )

    def _show_counters(self) -> None:
        self.facts.show_values(counter_values(self.state.instrument.mask_counters, self.saver))
        self.facts.mark("failed", "error" if self.state.instrument.mask_counters.failed else "")
        self.folder_button.setEnabled(self.saver.saved > 0 or self.saver.folder().is_dir())

    def _counted(self, _counters: MaskCounters) -> None:
        if self.seen:
            self._update_counters()  # there may be thousands per second

    def reset(self) -> None:
        """Count from zero; a new set of files may be saved."""
        self.saver.reset()
        self.state.instrument.reset_mask_counters()

    def _waveform_failed(self, frame: Frame) -> None:
        s = self.state.settings.mask
        now = time.monotonic()
        if s.beep_on_fail and now - self._last_beep >= 0.5:
            self._last_beep = now
            QApplication.beep()
        if s.save_on_fail:
            self.saver.save(frame, self._mask)
            self._update_counters()

    def _open_folder(self) -> None:
        open_path(self.saver.folder())


def counter_values(counters: MaskCounters, saver: FailureSaver) -> Mapping[str, str]:
    rate = 100 * counters.passed / counters.total if counters.total else math.nan
    # 99.996 % must not be rounded to a perfect result.
    if counters.failed:
        rate = min(rate, 99.99)
    return {
        "tested": f"{counters.total:,}",
        "passed": f"{counters.passed:,}",
        "failed": f"{counters.failed:,}",
        "rate": f"{rate:.2f} %" if math.isfinite(rate) else "---",
        "saved": f"{saver.saved} of {saver.LIMIT}" if saver.saved else "0",
    }
