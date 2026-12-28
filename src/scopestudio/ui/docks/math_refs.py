# SPDX-License-Identifier: GPL-3.0-or-later
"""Four math channels and four reference traces."""

from __future__ import annotations

import re
import time
from functools import partial
from pathlib import Path

import numpy as np
from PySide6.QtCore import QModelIndex, QPoint, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QCompleter,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QSplitter,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from scopestudio.core import types as T
from scopestudio.core.units import format_compact, parse_si, step_125
from scopestudio.dsp.math_channels import (
    CONSTANTS,
    FUNCTIONS,
    PRESETS,
    MathPreset,
    validate,
)
from scopestudio.instrument import AnalysisResult
from scopestudio.io import exporters, importers
from scopestudio.ui import theme
from scopestudio.ui.docks.base import Panel
from scopestudio.ui.docks.common import (
    VerticalScroll,
    available_traces,
    follow,
    screen_window,
    trace_icon,
    trace_label,
)
from scopestudio.ui.files import (
    ask_open_path,
    ask_save_path,
    save_in_background,
)
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ColorButton,
    SiSpinBox,
    dim_label,
    menu_button,
    restyle,
    set_role,
    tool_button,
)

STEPS = tuple(float(f"{m}e{e}") for e in range(-12, 13) for m in (1, 2, 5))
SYNTAX_HELP = (
    "Combine CH1, CH2, MATH1 to MATH4 and REF1 to REF4 with + - * / ** ( ), comparisons and functions.\n"
    "Numbers take prefixes: 10k, 3u. Example: lowpass(CH1 - CH2, 10k)\n"
    "Enter applies the expression and switches the channel on, Esc restores the old one."
)


def scale_to_fit(trace: T.Trace, window: tuple[float, float] | None = None) -> tuple[float, float]:
    """(units per division, position) that show the visible part of a trace over at most six divisions."""
    part = trace.slice(*window) if window is not None else trace
    values = part.y if len(part.y) else trace.y
    values = values[np.isfinite(values)]
    if not len(values):
        return 1.0, 0.0
    low, high = float(values.min()), float(values.max())
    span = high - low
    if span <= 1e-9 * max(abs(low), abs(high)):  # a constant: show it above or below the middle
        span = 3 * abs(high)
        return (next_125(span / 6), 0.0) if span > 0 else (1.0, 0.0)
    scale = next_125(span / 6)
    return scale, round(-(low + high) / 2 / scale, 1)


def next_125(value: float) -> float:
    """Smallest 1-2-5 step that is not below ``value``."""
    step = step_125(value, 0)
    return step if step >= value * (1 - 1e-9) else step_125(step, 1)


# --------------------------------------------------------------------------------------
# Expression editor
# --------------------------------------------------------------------------------------


class ExpressionEdit(QLineEdit):
    """Line editor with completion, live validation and a mark below the faulty position."""

    committed = Signal(str, bool)  # valid expression; True if confirmed with Enter
    problem = Signal(str)  # message for the user, "" if the text is valid

    WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9]*$")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._stored = ""
        self._column = 0
        self.setToolTip(SYNTAX_HELP)
        self.setPlaceholderText("Expression, e.g. CH1 - CH2")
        self.setFont(theme.mono_font())
        self.setMinimumWidth(self.fontMetrics().horizontalAdvance("0" * 22))
        self._completer = QCompleter(completion_model(self), self)
        self._completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._completer.setCompletionRole(Qt.ItemDataRole.UserRole)
        self._completer.setWidget(self)
        self._completer.activated[QModelIndex].connect(self._complete)
        popup = self._completer.popup()
        popup.setMinimumWidth(popup.fontMetrics().averageCharWidth() * 90)
        self.textEdited.connect(lambda _: self._offer_completion())
        self.textChanged.connect(lambda _: self._validate())
        self.returnPressed.connect(partial(self._commit, True))
        self.editingFinished.connect(partial(self._commit, False))
        follow(theme.notifier.changed, self, lambda: self.setFont(theme.mono_font()))

    def set_expression(self, text: str) -> None:
        """Show the stored expression, unless the user is typing."""
        self._stored = text
        if not (self.hasFocus() and self.isModified()):
            self.setText(text)

    def sizeHint(self) -> QSize:
        size = super().sizeHint()
        size.setWidth(self.fontMetrics().horizontalAdvance("0" * 26))
        return size

    # -- validation --------------------------------------------------------------------

    def _validate(self) -> None:
        text = self.text()
        message = validate(text) if text.strip() else "Type an expression, for example CH1 - CH2."
        found = re.search(r"\(column (\d+)\)", message or "")
        self._column = int(found.group(1)) if found else 0
        if self.property("invalid") != bool(message):
            self.setProperty("invalid", bool(message))
            restyle(self)
        self.update()
        self.problem.emit(message or "")

    def _commit(self, confirmed: bool) -> None:
        if self.property("invalid") or self._completer.popup().isVisible():
            return
        if confirmed or self.text() != self._stored:
            self._stored = self.text()
            self.setModified(False)
            self.committed.emit(self._stored, confirmed)

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if not self._column:
            return
        # The text may be scrolled; the cursor tells by how much.
        advance = self.fontMetrics().horizontalAdvance
        text = self.text()
        x = (
            self.cursorRect().center().x()
            - advance(text[: self.cursorPosition()])
            + advance(text[: self._column - 1])
        )
        width = max(6, advance(text[self._column - 1 : self._column]))
        y = self.height() - 4
        points = [QPoint(x + i, y - (2 if (i // 2) % 2 else 0)) for i in range(0, width + 1, 2)]
        with QPainter(self) as painter:
            painter.setPen(QPen(QColor(theme.current().error), 2))
            painter.drawPolyline(points)

    # -- completion --------------------------------------------------------------------

    def _prefix(self) -> str:
        found = self.WORD.search(self.text()[: self.cursorPosition()])
        return found.group() if found else ""

    def _offer_completion(self) -> None:
        prefix, popup = self._prefix(), self._completer.popup()
        self._completer.setCompletionPrefix(prefix)
        exact = self._completer.completionCount() == 1 and self._completer.currentCompletion() == prefix
        if not prefix or exact or not self._completer.completionCount():
            popup.hide()
            return
        area = self.cursorRect()
        area.setWidth(popup.minimumWidth())
        self._completer.complete(area)

    def _complete(self, index: QModelIndex) -> None:
        word = index.data(Qt.ItemDataRole.UserRole)
        self._completer.popup().hide()
        self.replace_word(word)

    def replace_word(self, word: str) -> None:
        """Put ``word`` in place of the name before the cursor; functions get their parenthesis."""
        end = self.cursorPosition()
        start = end - len(self._prefix())
        text = self.text()
        if word in FUNCTIONS and not text[end:].startswith("("):
            word += "("
        self.setText(text[:start] + word + text[end:])
        self.setModified(True)
        self.setCursorPosition(start + len(word))

    def insert_word(self, word: str) -> None:
        """Insert at the cursor without looking at what stands before it."""
        self.insert(word + "(" if word in FUNCTIONS else word)
        self.setModified(True)
        self.setFocus()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        popup = self._completer.popup()
        if popup.isVisible() and event.key() in (Qt.Key.Key_Enter, Qt.Key.Key_Return, Qt.Key.Key_Tab):
            index = popup.currentIndex()
            self._complete(index if index.isValid() else popup.model().index(0, 0))
        elif event.key() == Qt.Key.Key_Space and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._completer.setCompletionPrefix(self._prefix())
            self._offer_completion()
        elif event.key() == Qt.Key.Key_Escape and not popup.isVisible():
            self.setText(self._stored)
            self.setModified(False)
        else:
            super().keyPressEvent(event)


def completion_model(parent: QWidget) -> QStandardItemModel:
    """Traces, constants and functions with their explanation; the bare name is in UserRole."""
    model = QStandardItemModel(parent)
    names = [(key, key, "Trace") for key in ("CH1", "CH2", *(f"MATH{i}" for i in range(1, 5)), *(f"REF{i}" for i in range(1, 5)))]  # fmt: skip
    names += [(name, name, text) for name, text in CONSTANTS.items()]
    names += [(name, f.signature, f.help) for name, f in FUNCTIONS.items()]
    for name, title, text in names:
        item = QStandardItem(f"{title}    {text}")
        item.setData(name, Qt.ItemDataRole.UserRole)
        item.setToolTip(text)
        item.setEditable(False)
        model.appendRow(item)
    return model


class FunctionBrowser(QWidget):
    """List of all functions with explanation; a double-click inserts one."""

    chosen = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search functions")
        self.search.setClearButtonEnabled(True)
        self.search.setToolTip("Words from the name or the description")
        self.search.setAccessibleName("Search functions")
        self.search.textChanged.connect(self._filter)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setAccessibleName("Functions")
        self.tree.setToolTip("Double-click to insert the function at the cursor")
        self.tree.setMinimumHeight(60)
        self.tree.currentItemChanged.connect(lambda item, _: self._describe(item))
        self.tree.itemDoubleClicked.connect(lambda item, _: self._insert(item))
        groups: dict[str, QTreeWidgetItem] = {}
        for name, function in FUNCTIONS.items():
            if function.group not in groups:
                groups[function.group] = QTreeWidgetItem(self.tree, [function.group])
            item = QTreeWidgetItem(groups[function.group], [function.signature])
            item.setData(0, Qt.ItemDataRole.UserRole, name)
            item.setToolTip(0, function.help)
        self.help = dim_label(SYNTAX_HELP, wrap=True)
        self.help.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.insert_button = tool_button(
            "Insert", "Insert the selected function at the cursor", self._insert_current
        )
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self.search, 1)
        row.addWidget(self.insert_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addLayout(row)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self.help)

    def _filter(self, text: str) -> None:
        words = text.lower().split()
        for index in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(index)
            for row in range(group.childCount()):
                item = group.child(row)
                name = item.data(0, Qt.ItemDataRole.UserRole)
                haystack = f"{name} {FUNCTIONS[name].help} {group.text(0)}".lower()
                item.setHidden(not all(word in haystack for word in words))
            group.setHidden(all(group.child(row).isHidden() for row in range(group.childCount())))
            group.setExpanded(bool(words))

    def _describe(self, item: QTreeWidgetItem | None) -> None:
        name = item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None
        self.help.setText(f"{FUNCTIONS[name].signature}\n{FUNCTIONS[name].help}" if name else SYNTAX_HELP)

    def _insert(self, item: QTreeWidgetItem | None) -> None:
        name = item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None
        if name:
            self.chosen.emit(name)

    def _insert_current(self) -> None:
        self._insert(self.tree.currentItem())


# --------------------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------------------


class TraceColor(ColorButton):
    """Colour of a trace; the context menu returns to the colour of the theme."""

    def __init__(self, state: AppState, key: str, path: str) -> None:
        super().__init__()
        self._state, self._key, self._path = state, key, path
        self.setToolTip(f"Colour of {key}. Right-click for the colour of the theme.")
        self.setAccessibleName(f"Colour of {key}")
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
        self.addAction("Use the colour of the theme", partial(state.set, path, ""))
        self.picked.connect(partial(state.set, path))
        state.watch(path, self._show)
        follow(theme.notifier.changed, self, self._show)

    def _show(self) -> None:
        self.set_color(theme.trace_color(self._state.settings, self._key).name())


def error_label() -> QLabel:
    label = QLabel()
    set_role(label, "error")
    label.setWordWrap(True)
    label.hide()
    return label


def switch(state: AppState, key: str, path: str, tooltip: str) -> QCheckBox:
    """Check box with the name of a trace and its colour."""
    box = QCheckBox(key)
    box.setToolTip(tooltip)

    def recolour(*_: object) -> None:
        box.setIcon(trace_icon(state, key))

    state.watch(path.rpartition(".")[0], recolour)
    follow(theme.notifier.changed, box, recolour)
    state.bind(box, path)
    return box


class MathRow:
    """Controls of one math channel, placed in a row of the grid."""

    HEADERS = ("Channel", "Expression", "", "Name", "Unit", "Scale", "", "Position", "Colour")

    def __init__(self, state: AppState, index: int) -> None:
        self.state, self.index = state, index
        self.key = f"MATH{index + 1}"
        path = f"math.{index}"
        self._path = path
        self._fit_wanted = False
        self._typing_problem = ""
        self.message = error_label()
        self.enabled = switch(state, self.key, f"{path}.enabled", f"Switch {self.key} on or off")
        self.expression = ExpressionEdit()
        self.expression.setAccessibleName(f"Expression of {self.key}")
        self.expression.committed.connect(self._committed)
        self.expression.problem.connect(self._invalid)
        state.watch(
            f"{path}.expression", lambda: self.expression.set_expression(state.get(f"{path}.expression"))
        )
        self.presets = menu_button("Preset", "Common calculations", self._preset_menu())
        self.presets.setAccessibleName(f"Preset for {self.key}")
        self.name = self._text("label", "Name", f"Name of {self.key} on the screen", "0" * 7)
        self.unit = self._text(
            "unit", "auto", "Unit of the result. Leave it empty to work it out from the expression.", "0" * 7
        )
        self.scale = SiSpinBox("/div", 1e-12, 1e12, sequence=STEPS)
        self.scale.setToolTip("Units per vertical division")
        self.scale.setAccessibleName(f"Scale of {self.key}")
        state.bind(self.scale, f"{path}.units_per_div")
        self.fit = tool_button(
            "Auto", "Choose scale and position so that the trace fills the screen", self.auto_scale
        )
        self.position = SiSpinBox("div", -100.0, 100.0, step=0.1)
        self.position.setToolTip("Vertical position of the zero line, -100 to 100 divisions")
        self.position.setAccessibleName(f"Position of {self.key}")
        state.bind(self.position, f"{path}.position_div")
        self.color = TraceColor(state, self.key, f"{path}.color")

    def _text(self, name: str, placeholder: str, tooltip: str, sample: str) -> QLineEdit:
        field = QLineEdit()
        field.setPlaceholderText(placeholder)
        field.setToolTip(tooltip)
        field.setAccessibleName(f"{name.capitalize()} of {self.key}")
        field.setMinimumWidth(field.fontMetrics().horizontalAdvance(sample))
        field.setMaximumWidth(2 * field.minimumWidth())
        self.state.bind(field, f"{self._path}.{name}")
        return field

    def widgets(self) -> tuple[QWidget, ...]:
        return (
            self.enabled, self.expression, self.presets, self.name, self.unit,
            self.scale, self.fit, self.position, self.color,
        )  # fmt: skip

    def _preset_menu(self) -> QMenu:
        menu = QMenu()
        menu.setToolTipsVisible(True)
        groups: dict[str, QMenu] = {}
        for preset in PRESETS:
            if preset.group not in groups:
                groups[preset.group] = menu.addMenu(preset.group)
                groups[preset.group].setToolTipsVisible(True)
            action = groups[preset.group].addAction(preset.label, partial(self.apply_preset, preset))
            action.setToolTip(preset.expression)
        return menu

    def apply_preset(self, preset: MathPreset) -> None:
        self._fit_wanted = True
        self.state.set_many(
            {
                f"{self._path}.expression": preset.expression,
                f"{self._path}.unit": preset.unit,
                f"{self._path}.enabled": True,
            }
        )

    def _committed(self, text: str, confirmed: bool) -> None:
        changes: dict[str, object] = {f"{self._path}.expression": text}
        if confirmed and not self.enabled.isChecked():
            changes[f"{self._path}.enabled"] = True
            self._fit_wanted = True
        self.state.set_many(changes)

    def _invalid(self, message: str) -> None:
        self._typing_problem = message
        self._show_message(message)

    def _show_message(self, text: str) -> None:
        self.message.setText(f"{self.key}: {text}" if text else "")
        self.message.setVisible(bool(text))

    def auto_scale(self) -> None:
        latest = self.state.latest
        trace = latest.frame.traces.get(self.key) if latest is not None else None
        if trace is None:
            self.state.message.emit(f"{self.key} shows nothing yet. Switch it on first.", 4000)
            return
        window = None if latest.frame.roll else screen_window(self.state.settings)
        scale, position = scale_to_fit(trace, window)
        self.state.set_many({f"{self._path}.units_per_div": scale, f"{self._path}.position_div": position})

    def show_result(self, result: AnalysisResult) -> None:
        trace = result.frame.traces.get(self.key)
        if trace is not None:
            self.scale.setUnit(f"{trace.unit}/div" if trace.unit else "/div")
            self.unit.setPlaceholderText(f"auto: {trace.unit or 'none'}")
        if (
            self._fit_wanted
            and trace is not None
            and result.settings.math[self.index] == self.state.settings.math[self.index]
        ):
            self._fit_wanted = False
            self.auto_scale()
        if not self._typing_problem:
            self._show_message(result.errors.get(self.key, ""))


class ReferenceRow:
    """Controls of one reference trace, placed in a row of the grid."""

    HEADERS = ("Reference", "Name", "", "", "", "Scale", "Position", "Time offset", "")

    def __init__(self, state: AppState, index: int, parent: QWidget) -> None:
        self.state, self.index, self.parent = state, index, parent
        self.key = f"REF{index + 1}"
        path = f"references.{index}"
        self._path = path
        self.visible = switch(state, self.key, f"{path}.visible", f"Show or hide {self.key}")
        self.name = QLineEdit()
        self.name.setPlaceholderText("empty")
        self.name.setToolTip(f"Name of {self.key} on the screen")
        self.name.setAccessibleName(f"Name of {self.key}")
        self.name.setMinimumWidth(self.name.fontMetrics().horizontalAdvance("0" * 14))
        state.bind(self.name, f"{path}.label")
        sources = QMenu(parent)
        sources.aboutToShow.connect(partial(self._fill_sources, sources))
        self.store_button = menu_button("Store", f"Keep a copy of a trace in {self.key}", sources)
        self.load_button = tool_button("Load…", f"Load a waveform file into {self.key}", self.load)
        self.save_button = tool_button("Save…", f"Save {self.key} to a file", self.save)
        self.scale = SiSpinBox("/div", 0.0, 1e12, sequence=STEPS, special={0.0: "Automatic"})
        self.scale.setToolTip("Units per vertical division; 0 or “Automatic” fits the trace")
        self.scale.setAccessibleName(f"Scale of {self.key}")
        state.bind(self.scale, f"{path}.units_per_div")
        self.position = SiSpinBox("div", -100.0, 100.0, step=0.1)
        self.position.setToolTip("Vertical position of the zero line, -100 to 100 divisions")
        self.position.setAccessibleName(f"Position of {self.key}")
        state.bind(self.position, f"{path}.position_div")
        self.offset = SiSpinBox("s")
        self.offset.setToolTip("Moves the trace to the right (positive) or left")
        self.offset.setAccessibleName(f"Time offset of {self.key}")
        state.bind(self.offset, f"{path}.time_offset_s")
        self.clear_button = tool_button("Clear", f"Remove the waveform from {self.key}", self.clear)
        self.message = error_label()
        self.refresh()

    def widgets(self) -> tuple[QWidget, ...]:
        return (
            self.visible, self.name, self.store_button, self.load_button, self.save_button,
            self.scale, self.position, self.offset, self.clear_button,
        )  # fmt: skip

    def trace(self) -> T.Trace | None:
        return self.state.instrument.references.get(self.key)

    def refresh(self) -> None:
        trace = self.trace()
        for widget in (
            self.save_button,
            self.scale,
            self.position,
            self.offset,
            self.clear_button,
            self.visible,
        ):
            widget.setEnabled(trace is not None)
        if trace is None:
            self.name.setToolTip(f"{self.key} is empty. Store a trace or load a file.")
            return
        self.scale.setUnit(f"{trace.unit}/div")
        length = f"{len(trace.y):,} samples".replace(",", " ")
        self.name.setToolTip(f"Name of {self.key}\n{length} at {format_compact(trace.sample_rate, 'S/s')}")

    # -- actions -----------------------------------------------------------------------

    def _fill_sources(self, menu: QMenu) -> None:
        menu.clear()
        latest = self.state.latest
        present = latest.frame.traces if latest is not None else {}
        for key in available_traces(self.state):
            if key in present and key != self.key:
                menu.addAction(
                    trace_icon(self.state, key), trace_label(self.state, key), partial(self.store, key)
                )
        if menu.isEmpty():
            menu.addAction("No trace to store yet. Press Run.").setEnabled(False)

    def store(self, source: str) -> None:
        """Copy a trace; it appears exactly on top of its original."""
        latest = self.state.latest
        trace = latest.frame.traces.get(source) if latest is not None else None
        if trace is None:
            self.state.message.emit(f"{source} has no data to store.", 4000)
            return
        s = self.state.settings
        scale = self.state.instrument.units_per_div(source)
        if source in T.CHANNELS:
            position = s.channel(source).position_div
        else:
            group = s.math if source.startswith("MATH") else s.references
            position = group[int(source[-1]) - 1].position_div
        self._keep(trace, f"{source} {time.strftime('%H:%M:%S')}", scale, position)

    def _keep(self, trace: T.Trace, label: str, scale: float, position: float) -> None:
        self.state.set_many(
            {
                f"{self._path}.units_per_div": scale,
                f"{self._path}.position_div": position,
                f"{self._path}.time_offset_s": 0.0,
                f"{self._path}.visible": True,
                f"{self._path}.label": label,
            }
        )
        self.state.instrument.store_reference(self.key, trace)

    def clear(self) -> None:
        self.state.instrument.clear_reference(self.key)
        self.state.set(f"{self._path}.label", "")

    def load(self) -> None:
        path = ask_open_path(self.state, self.parent, f"Load into {self.key}", importers.file_filters())
        if path is not None:
            self.load_from(path)

    def load_from(self, path: Path, options: importers.ImportOptions | None = None) -> None:
        self.state.run_in_background(
            partial(importers.import_file, path, options),
            partial(self._loaded, path),
            partial(self._load_failed, path),
        )

    def _load_failed(self, path: Path, error: Exception) -> None:
        if not isinstance(error, importers.MissingSampleRate):
            self.state.error.emit(error)
            return
        text, ok = QInputDialog.getText(
            self.parent, "Sample rate", f"{path.name} has no time axis. Sample rate, for example 1 MS/s:"
        )
        if not ok:
            return
        try:
            rate = parse_si(text, "S/s")
        except ValueError:
            self.state.message.emit(f"“{text}” is not a sample rate. Type a number such as 48k.", 6000)
            return
        self.load_from(path, importers.ImportOptions(sample_rate=rate))

    def _loaded(self, path: Path, imported: importers.Imported) -> None:
        traces = imported.frame.traces
        if not traces:
            self.state.message.emit(f"{path.name} holds no waveform.", 6000)
            return
        key = next(iter(traces))
        if len(traces) > 1:
            names = [f"{k}  {t.label}".strip() for k, t in traces.items()]
            chosen, ok = QInputDialog.getItem(
                self.parent, "Choose a trace", f"Trace for {self.key}:", names, 0, False
            )
            if not ok:
                return
            key = list(traces)[names.index(chosen)]
        scale, position = scale_to_fit(traces[key])
        self._keep(traces[key], path.stem, scale, position)
        if imported.notices:
            self.state.message.emit(" ".join(imported.notices), 8000)

    def save(self) -> None:
        trace = self.trace()
        if trace is None:
            return
        formats = ("s6022", "csv", "npz", "wav", "mat")
        filters = ";;".join(exporters.EXPORTERS[f].file_filter for f in formats)
        name = f"{self.state.settings.references[self.index].label or self.key}.s6022".replace(":", "-")
        path = ask_save_path(self.state, self.parent, f"Save {self.key}", name, filters)
        if path is not None:
            self.save_to(path)

    def save_to(self, path: Path) -> None:
        trace = self.trace()
        assert trace is not None
        frame = T.Frame(seq=0, traces={self.key: trace}, sample_rate=trace.sample_rate)
        save_in_background(self.state, lambda: exporters.export(path, frame).path)


# --------------------------------------------------------------------------------------
# Panel
# --------------------------------------------------------------------------------------


def grid_page(headers: tuple[str, ...], rows: list, stretch: int) -> QWidget:
    """The controls of all rows in aligned columns, each row with its message below."""
    page = QWidget()
    grid = QGridLayout(page)
    grid.setContentsMargins(8, 8, 8, 8)
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(6)
    for column, text in enumerate(headers):
        if text:
            grid.addWidget(dim_label(text), 0, column)
    for number, row in enumerate(rows):
        for column, widget in enumerate(row.widgets()):
            grid.addWidget(widget, 2 * number + 1, column)
        grid.addWidget(row.message, 2 * number + 2, 1, 1, len(headers) - 1)
    grid.setColumnStretch(stretch, 1)
    grid.setRowStretch(2 * len(rows) + 1, 1)
    return page


class MathRefPanel(Panel):
    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self.math = [MathRow(state, i) for i in range(4)]
        self.references = [ReferenceRow(state, i, self) for i in range(4)]
        self._active = self.math[0].expression
        for row in self.math:
            row.expression.selectionChanged.connect(partial(self._activate, row.expression))
            row.expression.cursorPositionChanged.connect(partial(self._activate, row.expression))
        self.functions = FunctionBrowser()
        self.functions.chosen.connect(lambda name: self._active.insert_word(name))
        self.splitter = QSplitter()
        self.splitter.addWidget(VerticalScroll(grid_page(MathRow.HEADERS, self.math, 1), widest=400))
        self.splitter.addWidget(self.functions)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setCollapsible(0, False)
        self.splitter.setSizes([700, 260])
        self.functions_button = tool_button(
            "Functions", "Show all functions with explanations", checkable=True
        )
        self.functions_button.toggled.connect(self._show_functions)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.addTab(self.splitter, "Math")
        self.tabs.addTab(
            VerticalScroll(grid_page(ReferenceRow.HEADERS, self.references, 1), widest=400), "References"
        )
        self.tabs.setTabToolTip(0, "Traces calculated from other traces")
        self.tabs.setTabToolTip(1, "Stored traces for comparison")
        self.tabs.setCornerWidget(self.functions_button)
        self.tabs.currentChanged.connect(lambda index: self.functions_button.setVisible(index == 0))
        self.functions_button.setChecked(state.preference("math/functions", False))
        self._show_functions(self.functions_button.isChecked())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tabs)
        state.references_changed.connect(self._reference_changed)

    def _activate(self, expression: ExpressionEdit, *_: object) -> None:
        if expression.hasFocus():
            self._active = expression

    def _show_functions(self, show: bool) -> None:
        self.functions.setVisible(show)
        self.state.preferences.setValue("math/functions", show)

    def _reference_changed(self, key: str) -> None:
        self.references[int(key[3:]) - 1].refresh()

    def show_result(self, result: AnalysisResult) -> None:
        for row in self.math:
            row.show_result(result)
