# SPDX-License-Identifier: GPL-3.0-or-later
"""The control dock: everything that has a knob or a button on a bench scope.

Each section shows what is needed all the time and keeps the rest behind "More".  The trigger section shows
only the fields that the chosen trigger type uses; for serial triggers it is built from the description of
the protocol decoder.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from typing import Any

import numpy as np
from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QKeyEvent, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from scopestudio.acquisition.planner import DEFAULT_CAPABILITIES, available_rates
from scopestudio.core.types import (
    CHANNELS,
    PROBE_FACTORS,
    SECONDS_PER_DIV,
    V_DIVS,
    VOLTS_PER_DIV,
    AcqMode,
    Coupling,
    FilterKind,
    Interpolation,
    Slope,
    TimeCondition,
    TriggerCoupling,
    TriggerMode,
    TriggerType,
)
from scopestudio.core.units import format_compact, format_si
from scopestudio.decoders import REGISTRY, assign_sources, decoder_list
from scopestudio.dsp.filters import DESIGNS
from scopestudio.dsp.persistence import PALETTES
from scopestudio.trigger.engine import level_50_percent
from scopestudio.ui import icons, theme
from scopestudio.ui.cursors import standard_times
from scopestudio.ui.docks.common import (
    OptionEditor,
    TraceCombo,
    option_editor,
)
from scopestudio.ui.info_strip import MODE_NAMES
from scopestudio.ui.scope_items import shown_keys
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ColorButton,
    ComboBox,
    CountField,
    KnobField,
    Section,
    Segmented,
    SiSpinBox,
    action_button,
    dim_label,
    restyle,
    set_role,
)

_KNOB_SIZE = 36
_RECORD_LENGTHS = (1_000, 10_000, 100_000, 1_000_000, 4_000_000, 16_000_000)
_RANGES = ((0, "Automatic"), (1, "±5 V"), (2, "±2.5 V"), (5, "±1 V"), (10, "±0.5 V"))


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------


class PercentSlider(QSlider):
    """Slider for a setting between 0 and 1."""

    def __init__(self, state: AppState, path: str, minimum: int = 0) -> None:
        super().__init__(Qt.Orientation.Horizontal)
        self.setRange(minimum, 100)
        self.setPageStep(10)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.valueChanged.connect(lambda value: state.set(path, value / 100))
        state.watch(path, lambda: self._show(state.get(path)))

    def _show(self, value: float) -> None:
        self.blockSignals(True)
        self.setValue(round(value * 100))
        self.blockSignals(False)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class HexField(QLineEdit):
    """Whole number in decimal, 0x or 0b notation; empty means "any"."""

    picked = Signal(int)

    def __init__(self, empty: int, placeholder: str) -> None:
        super().__init__()
        self._empty = empty
        self._value = empty
        self.setPlaceholderText(placeholder)
        self.setMaxLength(24)
        self.editingFinished.connect(self._commit)
        self.textEdited.connect(lambda text: self._mark(self._parse(text) is not None))

    def _parse(self, text: str) -> int | None:
        text = text.strip()
        if not text:
            return self._empty
        try:
            value = int(text, 0)
        except ValueError:
            return None
        return value if value >= 0 else None

    def _mark(self, valid: bool) -> None:
        self.setProperty("invalid", not valid)
        restyle(self)

    def _commit(self) -> None:
        value = self._parse(self.text())
        changed = value is not None and value != self._value
        self.set_value(self._value if value is None else value)
        if changed:
            self.picked.emit(self._value)

    def set_value(self, value: int) -> None:
        self._value = value
        self.setText("" if value == self._empty else f"0x{value:X}")
        self._mark(True)


class Cell(QWidget):
    """A control with its name above it; saves the width of a label column.

    ``obvious`` controls explain themselves, like "DC | AC | GND": they lose the caption if height is scarce.
    """

    def __init__(self, caption: str, control: QWidget, *, obvious: bool = False) -> None:
        super().__init__()
        self.control = control
        self.obvious = obvious
        self.caption = dim_label(caption)
        self.caption.setBuddy(control)
        if not control.accessibleName():
            control.setAccessibleName(caption)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.caption)
        layout.addWidget(control)
        layout.addStretch(1)

    def set_caption(self, caption: str) -> None:
        self.caption.setText(caption)
        self.control.setAccessibleName(caption)

    def set_dense(self, dense: bool) -> None:
        self.caption.setHidden(dense and self.obvious)


class Row(QWidget):
    """Cells side by side with equal widths; invisible when all of them are."""

    def __init__(self, *cells: QWidget) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        for cell in cells:
            layout.addWidget(cell, 1)


class ControlSection(Section):
    """Section whose header works with the keyboard and that can hide seldom used rows."""

    def __init__(self, key: str, title: str, color: str = "", *, checkable: bool = False) -> None:
        super().__init__(title, color, checkable=checkable)
        self.key = key
        self.header.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.header.setAccessibleName(f"{title} controls")
        self.header.setToolTip("Click to fold or unfold")
        self.header.layout().setContentsMargins(8, 2, 6, 2)
        self.header.setMinimumHeight(self.header.fontMetrics().height() + 12)
        self.form.setContentsMargins(10, 6, 8, 6)
        self._advanced: list[QWidget] = []
        self._hidden: set[QWidget] = set()  # rows that do not apply at the moment
        self.more: QToolButton | None = None
        if self.switch is not None:
            self.switch.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.switch.setStyleSheet("padding: 1px 8px;")

    def _restyle(self, t: theme.Theme) -> None:
        super()._restyle(t)
        self.header.setStyleSheet(
            self.header.styleSheet() + f"#sectionHeader:focus {{ background: {t.hover}; }}"
        )
        if getattr(self, "more", None) is not None:
            self.more.setStyleSheet(
                f"QToolButton {{ background: transparent; border-color: transparent; padding: 1px 4px;"
                f" color: {t.dim}; }} QToolButton:hover, QToolButton:checked {{ color: {t.text}; }}"
                f" QToolButton:focus {{ border-color: {t.accent}; }}"
            )

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.header and event.type() == QEvent.Type.KeyPress:
            key = QKeyEvent(event).key() if not isinstance(event, QKeyEvent) else event.key()
            if key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.set_collapsed(not self.is_collapsed())
                return True
        return super().eventFilter(watched, event)

    def add_more(self) -> None:
        """Everything added from now on is hidden until the user presses "More" in the title bar."""
        self.more = QToolButton()
        self.more.setCheckable(True)
        self.more.setText("More")
        self.more.setToolTip("Show the seldom used settings of this section")
        self.more.setAccessibleName(f"More {self.title.text()} settings")
        self.more.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.more.toggled.connect(self._show_advanced)
        row = self.header.layout()
        row.insertWidget(row.count() - (1 if self.switch is not None else 0), self.more)
        self._restyle(theme.current())

    def add(self, label: str, widget: QWidget) -> QWidget:
        super().add(label, widget)
        return self._added(widget)

    def add_wide(self, widget: QWidget) -> QWidget:
        super().add_wide(widget)
        return self._added(widget)

    def _added(self, widget: QWidget) -> QWidget:
        if self.more is not None:
            self._advanced.append(widget)
            self._update_row(widget)
        return widget

    def _show_advanced(self, shown: bool) -> None:
        self.more.setText("Less" if shown else "More")
        self.set_collapsed(False)
        for widget in self._advanced:
            self._update_row(widget)

    def set_relevant(self, widget: QWidget, relevant: bool) -> None:
        """Hide a row that has no meaning with the present settings."""
        if relevant:
            self._hidden.discard(widget)
        else:
            self._hidden.add(widget)
        self._update_row(widget)

    def _update_row(self, widget: QWidget) -> None:
        folded = widget in self._advanced and not self.more.isChecked()
        self.set_row_visible(widget, widget not in self._hidden and not folded)


def _text_width(widget: QWidget, sample: str) -> int:
    return widget.fontMetrics().horizontalAdvance(sample)


def _knob(field: SiSpinBox, tooltip: str, *, default: float | None = None, color: str = "",
          fine: Callable[[float, int], float] | None = None) -> KnobField:  # fmt: skip
    """A knob that is small enough for two of them beside each other."""
    knob = KnobField(
        field, f"{tooltip}\nTurn with the wheel or drag, Shift for fine steps, double click for the default",
        color, default, fine,
    )  # fmt: skip
    knob.knob.setFixedSize(_KNOB_SIZE, _KNOB_SIZE)
    knob.knob.setAccessibleName(tooltip.split("\n")[0])
    knob.layout().setSpacing(5)
    field.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    field.setMinimumWidth(_text_width(field, "-000.0 mV") + 16)
    return knob


def _fine_ratio(value: float, steps: int) -> float:
    """One percent steps for scales that otherwise move in a 1-2-5 sequence."""
    new = float(f"{value * 1.02**steps:.3g}")
    return new if new != value else value * 1.02**steps


def _combo(items: Iterable[tuple[Any, str]], tooltip: str) -> ComboBox:
    combo = ComboBox(tuple(items))
    combo.setToolTip(tooltip)
    return _narrow(combo)


def _narrow(combo: ComboBox) -> ComboBox:
    """Long entries are cut in the closed box, but not in the list."""
    combo.setSizeAdjustPolicy(ComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(7)
    combo.view().setMinimumWidth(combo.view().sizeHintForColumn(0) + 24)
    return combo


def _check(text: str, tooltip: str) -> QCheckBox:
    box = QCheckBox(text)
    box.setToolTip(tooltip)
    return box


def _link(
    state: AppState,
    widget: KnobField | SiSpinBox,
    prefixes: Sequence[str],
    read: Callable[[], float],
    write: Callable[[float], dict[str, Any]],
) -> None:
    """Bind a number that is shown in other units than it is stored."""
    widget.valueChanged.connect(lambda value: state.set_many(write(value)))
    for prefix in prefixes:
        state.watch(prefix, lambda: widget.setValue(read()), now=prefix == prefixes[0])


# --------------------------------------------------------------------------------------
# Horizontal
# --------------------------------------------------------------------------------------


class HorizontalSection(ControlSection):
    #: Settings that decide which sample rates are possible.
    _RATE_DEPENDS_ON = (
        "timebase", "trigger", "device", "ch1.enabled", "ch2.enabled", "math", "decoders", "measurements",
        "spectrum",
    )  # fmt: skip

    def __init__(self, state: AppState) -> None:
        super().__init__("horizontal", "Horizontal")
        self.state = state
        self._add_scale()
        self.add_more()
        self._add_sampling()
        self._add_details()
        for prefix in self._RATE_DEPENDS_ON:
            state.watch(prefix, self._update_choices, now=False)
        self._update_choices()
        state.device_changed.connect(self._update_choices)

    def _add_scale(self) -> None:
        state = self.state
        scale = SiSpinBox("s", SECONDS_PER_DIV[0], SECONDS_PER_DIV[-1], sequence=SECONDS_PER_DIV)
        self.scale = _knob(scale, "Time per division, 5 ns to 1000 s  (← →)", default=1e-3, fine=_fine_ratio)
        state.bind(self.scale, "timebase.seconds_per_div")
        position = SiSpinBox("%", 0, 100, step=5)
        self.position = _knob(
            position, "Trigger point on the screen: 0 % = left edge, 100 % = right edge", default=50,
            fine=position.fine,
        )  # fmt: skip
        _link(
            state, self.position, ["trigger.position"],
            lambda: round(state.settings.trigger.position * 100, 3),
            lambda value: {"trigger.position": value / 100},
        )  # fmt: skip
        self.add_wide(Row(Cell("Time/div", self.scale), Cell("Trigger point", self.position)))

    def turn(self, steps: int, fine: bool) -> None:
        """Change the time per division like the knob does."""
        self.scale.knob.stepped.emit(steps, fine)

    def _add_sampling(self) -> None:
        self.rate = _combo([(0.0, "Automatic")], "Sample rate per channel. Automatic takes the fastest one "
                           "that fits the screen and streams without gaps")  # fmt: skip
        self.state.bind(self.rate, "timebase.sample_rate")
        lengths = [(0, "Automatic"), *((n, format_compact(n, "S")) for n in _RECORD_LENGTHS)]
        self.record = _combo(lengths, "Samples per channel in one record. Automatic fits the screen")
        self.state.bind(self.record, "timebase.record_length")
        self.add_wide(Row(Cell("Sample rate", self.rate), Cell("Record", self.record)))

    def _add_details(self) -> None:
        state = self.state
        delay = SiSpinBox("s", -1000, 1000)
        delay.setToolTip("Time between the trigger event and t = 0. Negative looks further back")
        self.add("Delay", state.bind(delay, "trigger.delay_s"))
        roll = Segmented([("auto", "Auto"), ("on", "On"), ("off", "Off")])
        roll.setToolTip("Roll mode: the trace moves from right to left. Auto uses it from 200 ms/div")
        self.add("Roll mode", state.bind(roll, "timebase.roll"))
        zoom = _check("Zoom window", "Show a magnified part of the record  (Z)")
        self.add("Zoom", state.bind(zoom, "timebase.zoom_enabled"))
        self.zoom_scale = SiSpinBox("s", 1e-12, 1000, sequence=(1e-12, 2e-12, 5e-12, *_steps(1e-11, 1000)))
        self.zoom_scale.setToolTip("Time per division of the zoom window")
        self.add("Zoom time/div", state.bind(self.zoom_scale, "timebase.zoom_seconds_per_div"))
        self.zoom_center = SiSpinBox("s")
        self.zoom_center.setToolTip("Centre of the zoom window, measured from the trigger point")
        self.add("Zoom centre", state.bind(self.zoom_center, "timebase.zoom_center"))

    def _update_choices(self, *_: object) -> None:
        s = self.state.settings
        device = self.state.instrument.device
        rates = available_rates(s, device.capabilities if device is not None else DEFAULT_CAPABILITIES)
        chosen = s.timebase.sample_rate
        items = [(0.0, "Automatic"), *((r, format_compact(r, "S/s")) for r in reversed(rates))]
        if chosen and chosen not in rates:
            items.append((chosen, format_compact(chosen, "S/s")))
        _replace_items(self.rate, items, chosen)
        record = s.timebase.record_length
        if record and self.record.findData(record) < 0:
            self.record.addItem(format_compact(record, "S"), record)
            self.record.set_data(record)
        self.summary.setText(f"{format_compact(s.timebase.seconds_per_div, 's')}/div")
        for widget in (self.zoom_scale, self.zoom_center):
            self.set_relevant(widget, s.timebase.zoom_enabled)


def _steps(first: float, last: float) -> tuple[float, ...]:
    """1-2-5 sequence between two limits."""
    exponents = range(math.floor(math.log10(first)), math.ceil(math.log10(last)) + 1)
    values = (float(f"{m}e{e}") for e in exponents for m in (1, 2, 5))
    return tuple(v for v in values if first * 0.999 <= v <= last * 1.001)


def _replace_items(combo: ComboBox, items: list[tuple[Any, str]], current: Any) -> None:
    """Change the entries only if they differ, so that an open list stays usable."""
    if [(combo.itemData(i), combo.itemText(i)) for i in range(combo.count())] != items:
        combo.set_items(items)
    combo.set_data(current)


# --------------------------------------------------------------------------------------
# Channels
# --------------------------------------------------------------------------------------


class ChannelSection(ControlSection):
    def __init__(self, state: AppState, key: str) -> None:
        super().__init__(key.lower(), key, theme.trace_color(state.settings, key).name(), checkable=True)
        self.state = state
        self.channel = key
        self.path = key.lower()
        self.switch.setToolTip(f"Switch {key} on or off  ({key[-1]})")
        self.toggled.connect(lambda on: state.set(f"{self.path}.enabled", on))
        self._add_scale()
        self._add_input()
        self.add_more()
        self._add_labels()
        self._add_transducer()
        self._add_filter()
        self._add_correction()
        state.watch(self.path, self._refresh)
        state.watch("device.has_ac_mod", self._name_coupling, now=False)
        state.device_changed.connect(self._name_coupling)
        self._name_coupling()

    @property
    def _settings(self) -> Any:
        return self.state.settings.channel(self.channel)

    def _factor(self) -> float:
        """Channel units per volt at the knob."""
        channel = self._settings
        return channel.probe * abs(channel.unit_per_volt) or 1.0

    def _add_scale(self) -> None:
        scale = SiSpinBox("V", VOLTS_PER_DIV[0], VOLTS_PER_DIV[-1], sequence=VOLTS_PER_DIV)
        self.scale = _knob(
            scale, f"{self.channel} units per division at the probe tip  (↑ ↓)", default=1.0,
            fine=_fine_ratio,
        )  # fmt: skip
        # A double click means 1 V/div at the scope, whatever the probe is.
        self.scale.knob.reset.disconnect()
        self.scale.knob.reset.connect(lambda: self.state.set(f"{self.path}.volts_per_div", 1.0))
        _link(
            self.state, self.scale, [self.path],
            lambda: self._settings.volts_per_div * self._factor(),
            lambda value: {f"{self.path}.volts_per_div": self._snap(value / self._factor())},
        )  # fmt: skip
        position = SiSpinBox("div", -50, 50, step=0.1)
        self.position = _knob(
            position, f"{self.channel} vertical position of the zero line, in divisions", default=0.0,
            fine=position.fine,
        )  # fmt: skip
        self.state.bind(self.position, f"{self.path}.position_div")
        self.add_wide(Row(Cell("Volts/div", self.scale), Cell("Position", self.position)))

    def turn(self, steps: int, fine: bool) -> None:
        """Change the volts per division like the knob does."""
        self.scale.knob.stepped.emit(steps, fine)

    @staticmethod
    def _snap(volts_per_div: float) -> float:
        """Undo the rounding of probe factors, so that 1-2-5 steps stay exact."""
        for step in VOLTS_PER_DIV:
            if math.isclose(step, volts_per_div, rel_tol=1e-6):
                return step
        return volts_per_div

    def _add_input(self) -> None:
        self.coupling = Segmented([(c, c.value) for c in Coupling])
        self.coupling.button(Coupling.DC).setToolTip("Show the signal as it is")
        self.coupling.button(Coupling.GND).setToolTip("Show the zero line instead of the signal")
        self.state.bind(self.coupling, f"{self.path}.coupling")
        self.probe = _combo(
            [(f, f"×{f:g}") for f in PROBE_FACTORS],
            "Attenuation of the probe; set it like the switch on the probe.\n"
            "Other factors can be entered under More",
        )
        self.probe.picked.connect(self._set_probe)
        self.add_wide(
            Row(Cell("Coupling", self.coupling, obvious=True), Cell("Probe", self.probe, obvious=True))
        )

    def _set_probe(self, factor: float) -> None:
        """Change the probe factor and take the trigger levels along (they are in channel units)."""
        old = self._settings.probe
        if not old or factor == old:
            return
        ratio, t = factor / old, self.state.settings.trigger
        changes: dict[str, Any] = {f"{self.path}.probe": factor}
        if t.source == self.channel:
            changes |= {"trigger.level": t.level * ratio, "trigger.level2": t.level2 * ratio}
        name = f"level_{self.path}"
        changes[f"trigger.{name}"] = getattr(t, name) * ratio
        self.state.set_many(changes)

    def _add_labels(self) -> None:
        self.label = QLineEdit()
        self.label.setMaxLength(24)
        self.label.setPlaceholderText("Name of the signal")
        self.label.setToolTip("Text next to the trace")
        self.add("Label", self.state.bind(self.label, f"{self.path}.label"))
        self.color = ColorButton()
        self.color.setAccessibleName(f"{self.channel} trace colour")
        self.state.bind(self.color, f"{self.path}.color")
        default = action_button(
            "Default", "Use the colour of the theme", lambda: self.state.set(f"{self.path}.color", "")
        )
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.color)
        row.addWidget(default)
        row.addStretch(1)
        self.add("Colour", box)
        theme.notifier.changed.connect(self._recolor)
        self.invert = _check("Upside down", "Multiply the signal by -1")
        self.add("Invert", self.state.bind(self.invert, f"{self.path}.invert"))

    def _add_transducer(self) -> None:
        self.factor = SiSpinBox("", 1e-6, 1e6, digits=6)
        self.factor.setToolTip("Exact attenuation of the probe, 10 for a ×10 probe")
        self.factor.valueChanged.connect(self._set_probe)
        self.add("Probe factor", self.factor)
        self.unit = QLineEdit()
        self.unit.setMaxLength(8)
        self.unit.setToolTip("Unit of the reading, e.g. V, A or °C")
        self.unit.editingFinished.connect(
            lambda: self.state.set(f"{self.path}.unit", self.unit.text().strip() or "V")
        )
        self.add("Unit", self.unit)
        self.per_volt = SiSpinBox("V/V", -1e9, 1e9, digits=6)
        self.per_volt.setToolTip("Scale of a transducer after the probe, e.g. 10 A/V for a 100 mV/A clamp")
        self.per_volt.valueChanged.connect(self._set_per_volt)
        self.add("Scale", self.per_volt)
        self.unit_offset = SiSpinBox("V", -1e9, 1e9, digits=6)
        self.unit_offset.setToolTip("Reading of the transducer at 0 V")
        self.add("Offset", self.state.bind(self.unit_offset, f"{self.path}.unit_offset"))

    def _set_per_volt(self, value: float) -> None:
        # A scale of zero would make every reading zero and the inverse infinite.
        self.state.set(f"{self.path}.unit_per_volt", value or self._settings.unit_per_volt)

    def _add_filter(self) -> None:
        path = f"{self.path}.filter"
        kinds = (
            (FilterKind.NONE, "Off"),
            (FilterKind.LOWPASS, "Bandwidth limit (low pass)"),
            (FilterKind.HIGHPASS, "High pass"),
            (FilterKind.BANDPASS, "Band pass"),
            (FilterKind.BANDSTOP, "Notch (band stop)"),
        )
        self.filter = _combo(kinds, "Filter in software, applied to the trace and everything made from it")
        self.add("Filter", self.state.bind(self.filter, f"{path}.kind"))
        self.low = SiSpinBox("Hz", 0.001, 50e6, sequence=_steps(0.001, 50e6))
        self.low.setToolTip("Lower corner frequency (-3 dB)")
        self.add("Lower corner", self.state.bind(self.low, f"{path}.low_hz"))
        self.high = SiSpinBox("Hz", 0.001, 50e6, sequence=_steps(0.001, 50e6))
        self.high.setToolTip("Upper corner frequency (-3 dB)")
        self.add("Upper corner", self.state.bind(self.high, f"{path}.high_hz"))
        self.order = CountField(1, 12)
        self.order.setToolTip("Order of the filter, 1 to 12: higher is steeper")
        self.add("Order", self.state.bind(self.order, f"{path}.order"))
        self.design = _combo(DESIGNS.items(), "Butterworth is flat, Bessel keeps the shape of pulses")
        self.add("Design", self.state.bind(self.design, f"{path}.design"))
        self.zero_phase = _check("No delay", "Filter forwards and backwards: edges stay where they are")
        self.add("Phase", self.state.bind(self.zero_phase, f"{path}.zero_phase"))

    def _add_correction(self) -> None:
        self.range = _combo(_RANGES, "Input range of the converter. Automatic follows volts/div")
        self.add("Input range", self.state.bind(self.range, f"{self.path}.hw_range"))
        deskew = SiSpinBox("s", -1e-3, 1e-3)
        deskew.setToolTip("Draw the channel later by this time, to make up for cable delays")
        self.add("Deskew", self.state.bind(deskew, f"{self.path}.deskew_s"))
        self.zero = SiSpinBox("V", -10, 10)
        self.zero.setToolTip("Added to the reading, in volts at the input of the scope")
        self.state.bind(self.zero, f"{self.path}.user_offset_v")
        null = action_button("Null", "Make the present mean value zero", self._null)
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        row.addWidget(self.zero, 1)
        row.addWidget(null)
        self.add("Zero", box)

    def _null(self) -> None:
        latest = self.state.latest
        trace = latest.frame.traces.get(self.channel) if latest is not None else None
        finite = trace.y[np.isfinite(trace.y)] if trace is not None else np.empty(0)
        mean = float(finite.mean()) if len(finite) else math.nan
        channel = self._settings
        if not math.isfinite(mean) or not channel.scale:
            self.state.message.emit(f"{self.channel} has no waveform to take the mean of.", 5000)
            return
        volts = (mean - channel.unit_offset) / channel.scale
        self.state.set(f"{self.path}.user_offset_v", channel.user_offset_v - volts)

    # -- refresh -----------------------------------------------------------------------

    def _name_coupling(self, *_: object) -> None:
        device = self.state.instrument.device
        relay = self.state.settings.device.has_ac_mod or (
            device is not None and device.capabilities.ac_coupling
        )
        button = self.coupling.button(Coupling.AC)
        button.setText("AC" if relay else "AC sw")
        button.setToolTip(
            "Block the DC part with the relay of the modified scope"
            if relay
            else "Remove the DC part by software. The input still has to take the whole voltage (±5 V)"
        )

    def _refresh(self) -> None:
        channel = self._settings
        factor, unit = self._factor(), channel.unit
        field = self.scale.field
        field.setUnit(unit)
        field.setRange(VOLTS_PER_DIV[0] * factor, VOLTS_PER_DIV[-1] * factor)
        field.setSequence([v * factor for v in VOLTS_PER_DIV])
        self.scale.setValue(channel.volts_per_div * factor)
        items = [(f, f"×{f:g}") for f in PROBE_FACTORS]
        if channel.probe not in PROBE_FACTORS:
            items.append((channel.probe, f"×{channel.probe:g}"))
        _replace_items(self.probe, items, channel.probe)
        self.factor.setValue(channel.probe)
        if not self.unit.hasFocus():
            self.unit.setText(unit)
        self.per_volt.setUnit(f"{unit}/V")
        self.per_volt.setValue(channel.unit_per_volt)
        self.unit_offset.setUnit(unit)
        kind = channel.filter.kind
        self.set_relevant(self.low, kind not in (FilterKind.NONE, FilterKind.LOWPASS))
        self.set_relevant(self.high, kind not in (FilterKind.NONE, FilterKind.HIGHPASS))
        for widget in (self.order, self.design, self.zero_phase):
            self.set_relevant(widget, kind is not FilterKind.NONE)
        self.set_on(channel.enabled)
        self.summary.setText(channel.label)
        self._recolor()

    def _recolor(self, *_: object) -> None:
        color = theme.trace_color(self.state.settings, self.channel).name()
        if color != self._color:
            self.set_color(color)
        self.scale.knob.set_color(color)
        self.position.knob.set_color(color)
        self.color.set_color(color)


# --------------------------------------------------------------------------------------
# Trigger
# --------------------------------------------------------------------------------------

_TRIGGER_TYPES = (
    (TriggerType.EDGE, "Edge"),
    (TriggerType.PULSE, "Pulse width"),
    (TriggerType.RUNT, "Runt"),
    (TriggerType.WINDOW, "Window"),
    (TriggerType.SLOPE, "Slope time"),
    (TriggerType.TIMEOUT, "Timeout"),
    (TriggerType.INTERVAL, "Interval"),
    (TriggerType.NTH_EDGE, "Nth edge"),
    (TriggerType.PATTERN, "Pattern"),
    (TriggerType.SERIAL, "Serial bus"),
    (TriggerType.VIDEO, "Video"),
)
_TRIGGER_HELP = {
    TriggerType.EDGE: "The signal crosses the level.",
    TriggerType.PULSE: "A pulse of a certain width ends.",
    TriggerType.RUNT: "A pulse crosses the first level but does not reach the second one.",
    TriggerType.WINDOW: "The signal enters or leaves the band between two levels.",
    TriggerType.SLOPE: "An edge takes a certain time between two levels.",
    TriggerType.TIMEOUT: "No edge follows for a certain time.",
    TriggerType.INTERVAL: "The time between two like edges meets the condition.",
    TriggerType.NTH_EDGE: "The Nth edge after a pause.",
    TriggerType.PATTERN: "Both channels have a certain state at the same time.",
    TriggerType.SERIAL: "A protocol decoder finds a certain element.",
    TriggerType.VIDEO: "A line or field of a composite video signal begins.",
}
#: Fields that mean something for a trigger type, besides mode and type.
_TRIGGER_FIELDS: dict[TriggerType, set[str]] = {
    TriggerType.EDGE: {"source", "slope", "level", "coupling"},
    TriggerType.PULSE: {"source", "slope", "level", "coupling", "time"},
    TriggerType.RUNT: {"source", "slope", "level", "level2", "coupling", "time"},
    TriggerType.WINDOW: {"source", "level", "level2", "coupling", "window"},
    TriggerType.SLOPE: {"source", "slope", "level", "level2", "coupling", "time"},
    TriggerType.TIMEOUT: {"source", "slope", "level", "coupling", "pause"},
    TriggerType.INTERVAL: {"source", "slope", "level", "coupling", "time"},
    TriggerType.NTH_EDGE: {"source", "slope", "level", "coupling", "pause", "nth"},
    TriggerType.PATTERN: {"pattern"},
    TriggerType.SERIAL: {"serial"},
    TriggerType.VIDEO: {"source", "video"},
}
#: Meaning of the three slope buttons: rising, falling, either.
_SLOPE_WORDS = {
    TriggerType.EDGE: ("Slope", "Rising edge", "Falling edge", "Either edge"),
    TriggerType.PULSE: ("Polarity", "Positive pulse", "Negative pulse", "Either polarity"),
    TriggerType.RUNT: ("Polarity", "Positive runt", "Negative runt", "Either polarity"),
    TriggerType.SLOPE: ("Edge", "Rise time", "Fall time", "Either edge"),
    TriggerType.TIMEOUT: ("Stays", "Stays high", "Stays low", "Stays high or low"),
    TriggerType.INTERVAL: ("Edges", "Between rising edges", "Between falling edges", "Either kind"),
    TriggerType.NTH_EDGE: ("Count", "Rising edges", "Falling edges", "Both edges"),
}
_CONDITIONS = (
    (TimeCondition.LESS, "shorter than"),
    (TimeCondition.GREATER, "longer than"),
    (TimeCondition.EQUAL, "equal to (±5 %)"),
    (TimeCondition.INSIDE, "between"),
    (TimeCondition.OUTSIDE, "outside of"),
)
_PATTERNS = (("X", "any"), ("H", "high"), ("L", "low"), ("R", "rising"), ("F", "falling"))
_VIDEO_LINES = ((0, "Any line"), (-1, "Odd field"), (-2, "Even field"), (1, "Line number"))


class TriggerSection(ControlSection):
    force = Signal()
    set_half = Signal()  # level to 50 %

    def __init__(self, state: AppState) -> None:
        super().__init__("trigger", "Trigger", theme.current().trigger)
        self.state = state
        self.rows: dict[str, list[QWidget]] = {}
        self._add_basics()
        self._add_levels()
        self._add_pattern()
        self._add_times()
        self._add_video()
        self.serial = SerialTriggerForm(state)
        self._field("serial", self.serial)
        self._add_buttons()
        self.add_more()
        self._add_details()
        state.watch("trigger", self._refresh)
        for prefix in ("ch1", "ch2", "math"):
            state.watch(prefix, self._refresh, now=False)
        theme.notifier.changed.connect(self._recolor)

    def _recolor(self, t: theme.Theme) -> None:
        self.set_color(t.trigger)
        for knob in self.findChildren(KnobField):
            knob.knob.set_color(t.trigger)

    def _field(self, name: str, row: QWidget, label: str = "") -> None:
        """Add a row that belongs to the field ``name`` of :data:`_TRIGGER_FIELDS`."""
        if label:
            self.add(label, row)
        else:
            self.add_wide(row)
        self.rows.setdefault(name, []).append(row)

    # -- fields ------------------------------------------------------------------------

    def _add_basics(self) -> None:
        state = self.state
        mode = Segmented(
            [
                (TriggerMode.AUTO, "Auto"),
                (TriggerMode.NORMAL, "Normal"),
                (TriggerMode.SINGLE, "Single"),
                (TriggerMode.FREE, "Free"),
            ]
        )
        for key, text in (
            (TriggerMode.AUTO, "Show the signal even if no trigger event comes"),
            (TriggerMode.NORMAL, "Show only records with a trigger event"),
            (TriggerMode.SINGLE, "Stop after the first trigger event"),
            (TriggerMode.FREE, "Ignore the trigger"),
        ):
            mode.button(key).setToolTip(text)
        mode.setAccessibleName("Trigger mode")
        self.mode = mode
        self.add_wide(state.bind(mode, "trigger.mode"))

        self.type = _combo(_TRIGGER_TYPES, "What starts a record")
        state.bind(self.type, "trigger.type")
        self.source = _narrow(TraceCombo(state, "Trace that is searched for the event", references=False))
        self.source.picked.connect(self._set_source)
        self.source_cell = Cell("Source", self.source, obvious=True)
        self.add_wide(Row(Cell("Type", self.type, obvious=True), self.source_cell))

        self.slope = Segmented([(s, "") for s in Slope])
        for value, icon in zip(Slope, ("rising", "falling", "either"), strict=True):
            self.slope.button(value).setIcon(icons.icon(icon))
            self.slope.button(value).setIconSize(QSize(17, 17))
        state.bind(self.slope, "trigger.slope")
        self.slope_cell = Cell("Slope", self.slope, obvious=True)
        self.coupling = _combo(
            [(c, c.value) for c in TriggerCoupling],
            "Filter in front of the trigger: LF and HF reject have their corner at 50 kHz,\n"
            "noise reject doubles the hysteresis. The trace itself is not changed",
        )
        state.bind(self.coupling, "trigger.coupling")
        self.coupling_cell = Cell("Coupling", self.coupling, obvious=True)
        self.slope_row = Row(self.slope_cell, self.coupling_cell)
        self.add_wide(self.slope_row)

    def _add_levels(self) -> None:
        self.level, self.level_field = self._level_knob("Trigger level", "trigger.level")
        self.level2, self.level2_field = self._level_knob("Second trigger level", "trigger.level2")
        self.level_cell = Cell("Level", self.level)
        self.level2_cell = Cell("Second level", self.level2)
        self.level_row = Row(self.level_cell, self.level2_cell)
        self._field("level", self.level_row)
        window = Segmented([(True, "entered"), (False, "left")])
        window.setToolTip("Fire when the signal enters or leaves the band between the two levels")
        self._field("window", self.state.bind(window, "trigger.window_enter"), "Band is")

    def _level_knob(self, tooltip: str, path: str) -> tuple[KnobField, SiSpinBox]:
        field = SiSpinBox("V", -1e6, 1e6, step=0.05)
        knob = _knob(field, f"{tooltip} in units of the source", default=0.0, fine=field.fine)
        knob.knob.set_color(theme.current().trigger)
        self.state.bind(knob, path)
        return knob, field

    def _add_times(self) -> None:
        state = self.state
        nth = CountField(1, 1_000_000)
        nth.setToolTip("Which edge after the pause fires")
        self._field("nth", state.bind(nth, "trigger.nth"), "Edge number")
        self.condition = _combo(_CONDITIONS, "Condition for the measured time")
        self._field("time", state.bind(self.condition, "trigger.condition"), "Time is")
        self.time_min = SiSpinBox("s", 0, 1000, special={0.0: "Any time"})
        self.time_min.setToolTip("Limit of the time condition, 0 accepts any time with “longer than”")  # fmt: skip
        self._field("time", state.bind(self.time_min, "trigger.time_min"), "Limit")
        self.time_max = SiSpinBox("s", 0, 1000)
        self.time_max.setToolTip("Upper limit of the time condition")
        self._field("range", state.bind(self.time_max, "trigger.time_max"), "Upper limit")
        self.pause = SiSpinBox("s", 1e-9, 1000)
        self.pause.setToolTip("Time without any edge")
        self._field("pause", state.bind(self.pause, "trigger.time_min"), "Pause longer than")

    def _add_pattern(self) -> None:
        state = self.state
        cells, levels = [], []
        for key in CHANNELS:
            path = f"trigger.pattern_{key.lower()}"
            combo = _combo(_PATTERNS, f"State that {key} must have")
            cells.append(Cell(f"{key} is", state.bind(combo, path)))
            knob, field = self._level_knob(f"Logic level of {key}", f"trigger.level_{key.lower()}")
            field.setProperty("channel", key)
            levels.append(Cell(f"{key} level", knob))
        self.pattern_levels = levels
        self._field("pattern", Row(*cells))
        self._field("pattern", Row(*levels))
        self.pattern_when = Segmented([(True, "begins"), (False, "ends")])
        self.pattern_when.setToolTip("A time condition is possible when the pattern ends")
        self._field("pattern", state.bind(self.pattern_when, "trigger.pattern_entry"), "Pattern")

    def _add_video(self) -> None:
        state = self.state
        standard = Segmented([("PAL", "PAL"), ("NTSC", "NTSC")])
        standard.setToolTip("PAL: 625 lines, 50 fields/s. NTSC: 525 lines, 60 fields/s")
        state.bind(standard, "trigger.video_standard")
        self.video = _combo(_VIDEO_LINES, "Where in the picture the record starts")
        self.video.picked.connect(lambda line: state.set("trigger.video_line", line))
        self._field("video", Row(Cell("Standard", standard), Cell("Start at", self.video)))
        self.video_line = CountField(1, 625)
        self.video_line.setToolTip("Number of the line, 1 to 625 (PAL) or 525 (NTSC)")
        self.video_line.valueChanged.connect(lambda line: state.set("trigger.video_line", line))
        self._field("video_line", self.video_line, "Line")

    def _add_buttons(self) -> None:
        half = action_button(
            "Level 50 %", "Set the level to the middle of the signal  (Ctrl+T)", self.set_half.emit
        )
        force = action_button("Force", "Take a record now without a trigger event  (T)", self.force.emit)
        self.half = half
        self.add_wide(Row(half, force))

    def _add_details(self) -> None:
        state = self.state
        hysteresis = SiSpinBox("div", 0, 4, step=0.1)
        hysteresis.setToolTip("Noise up to this size does not fire the trigger, 0 to 4 divisions")
        self.add("Hysteresis", state.bind(hysteresis, "trigger.hysteresis_div"))
        holdoff = SiSpinBox("s", 0, 1000, special={0.0: "Off"})
        holdoff.setToolTip("Ignore further events for this time, e.g. to stay on the start of a burst")
        self.add("Hold-off", state.bind(holdoff, "trigger.holdoff_s"))
        timeout = SiSpinBox("s", 0.001, 60)
        timeout.setToolTip("Auto mode runs free after this time without an event, 1 ms to 60 s")
        self.add("Auto after", state.bind(timeout, "trigger.auto_timeout_s"))

    # -- behaviour ---------------------------------------------------------------------

    def _set_source(self, source: str) -> None:
        self.state.set("trigger.source", source)

    def _refresh(self) -> None:
        s = self.state.settings
        t = s.trigger
        shown = set(_TRIGGER_FIELDS[t.type])
        if t.type is TriggerType.PATTERN and not t.pattern_entry:
            shown.add("time")
        if "time" in shown and t.condition in (TimeCondition.INSIDE, TimeCondition.OUTSIDE):
            shown.add("range")
        if t.type is TriggerType.VIDEO and t.video_line > 0:
            shown.add("video_line")
        for name, rows in self.rows.items():
            for row in rows:
                self.set_relevant(row, name in shown)
        self.source_cell.setVisible("source" in shown)
        self.slope_cell.setVisible("slope" in shown)
        self.coupling_cell.setVisible("coupling" in shown)
        self.set_relevant(self.slope_row, bool(shown & {"slope", "coupling"}))
        self.level2_cell.setVisible("level2" in shown)
        self.half.setEnabled(bool(shown & {"level", "pattern"}))
        self.half.setText("Levels 25/75 %" if "level2" in shown else "Level 50 %")
        self.type.setToolTip(_TRIGGER_HELP[t.type])
        self.summary.setText(dict(_TRIGGER_TYPES)[t.type])
        self._name_slopes(t.type)
        self.source.set_data(t.source)
        self._update_levels()
        self.time_max.setValue(t.time_max)
        ranged = "range" in shown
        self.form.labelForField(self.time_min).setText("Lower limit" if ranged else "Limit")
        line = 1 if t.video_line > 0 else t.video_line
        self.video.set_data(line)
        self.video_line.blockSignals(True)
        self.video_line.setMaximum(625 if t.video_standard == "PAL" else 525)
        self.video_line.setValue(max(t.video_line, 1))
        self.video_line.blockSignals(False)

    def _name_slopes(self, kind: TriggerType) -> None:
        words = _SLOPE_WORDS.get(kind)
        if words is None:
            return
        self.slope_cell.set_caption(words[0])
        for value, word in zip(Slope, words[1:], strict=True):
            button = self.slope.button(value)
            button.setToolTip(word)
            button.setAccessibleName(word)

    def _update_levels(self) -> None:
        """Units and step width of the level fields follow the source."""
        s = self.state.settings
        unit, step = self._scale_of(s.trigger.source)
        for field in (self.level_field, self.level2_field):
            field.setUnit(unit)
            field.setStep(step)
        for key, cell in zip(CHANNELS, self.pattern_levels, strict=True):
            unit, step = self._scale_of(key)
            cell.control.field.setUnit(unit)
            cell.control.field.setStep(step)

    def _scale_of(self, key: str) -> tuple[str, float]:
        """Unit and a twentieth of a division of a trace."""
        s = self.state.settings
        if key in CHANNELS:
            channel = s.channel(key)
            return channel.unit, channel.units_per_div / 20
        latest = self.state.latest
        trace = latest.frame.traces.get(key) if latest is not None else None
        index = int(key[-1]) - 1 if key[-1:].isdigit() else 0
        unit = trace.unit if trace is not None else s.math[index].unit
        return unit, (s.math[index].units_per_div or 1.0) / 20


class SerialTriggerForm(QWidget):
    """Protocol, wiring, event and options of the serial trigger, built from the decoder's description."""

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self._shown: str | None = None
        self.editors: dict[str, OptionEditor] = {}
        self.lines: dict[str, ComboBox] = {}
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self.protocol = _combo(
            [(cls.id, cls.name) for cls in decoder_list()], "Protocol of the bus that is connected"
        )
        self.protocol.picked.connect(self._choose_protocol)
        self._layout.addWidget(Cell("Protocol", self.protocol))
        self._body = QWidget()
        self._layout.addWidget(self._body)
        state.watch("trigger.serial", self._refresh)
        state.watch("trigger.source", self._refresh, now=False)

    def _choose_protocol(self, protocol: str) -> None:
        events = REGISTRY[protocol].trigger_events
        event = "data" if "data" in events else next(iter(events), "error")
        self.state.set_many(
            {
                "trigger.serial.protocol": protocol,
                "trigger.serial.options": {},
                "trigger.serial.sources": {},
                "trigger.serial.thresholds": {},
                "trigger.serial.event": event,
                "trigger.serial.value": -1,
                "trigger.serial.mask": 0xFFFFFFFF,
            }
        )

    # -- building ----------------------------------------------------------------------

    def _rebuild(self, protocol: str) -> None:
        self._shown = protocol
        self.editors.clear()
        self.lines.clear()
        old, self._body = self._body, QWidget()
        self._layout.replaceWidget(old, self._body)
        old.hide()
        old.deleteLater()
        cls = REGISTRY.get(protocol)
        if cls is None:
            return
        layout = _form(self._body)
        self.event = _combo(cls.trigger_events.items(), "Element of the protocol that fires")
        self.event.picked.connect(lambda event: self.state.set("trigger.serial.event", event))
        layout.addRow(_caption("Fire at", self.event), self.event)
        self.value = HexField(-1, "Any")
        self.value.setToolTip("Value to wait for: decimal, 0x hexadecimal or 0b binary. Empty = any")
        self.value.picked.connect(lambda value: self.state.set("trigger.serial.value", value))
        layout.addRow(_caption("Value", self.value), self.value)
        self.mask = HexField(0xFFFFFFFF, "All bits")
        self.mask.setToolTip("Only bits that are 1 here are compared, e.g. 0xF0. Empty = all bits")
        self.mask.picked.connect(lambda mask: self.state.set("trigger.serial.mask", mask))
        layout.addRow(_caption("Mask", self.mask), self.mask)
        for line in cls.lines:
            choices = [("", "Not connected")] if line.optional or len(cls.lines) == 1 else []
            combo = _combo(
                [*choices, *((c, c) for c in CHANNELS)], f"Channel that is connected to {line.label}"
            )
            combo.picked.connect(lambda channel, key=line.key: self._wire(key, channel))
            self.lines[line.key] = combo
            layout.addRow(_caption(line.label, combo), combo)
        self._add_thresholds(layout)
        for option in cls.options:
            if option.key == "bits":  # only concerns the drawing of the decoder
                continue
            editor = option_editor(option, partial(self._option_changed, option.key))
            if isinstance(editor.widget, ComboBox):
                _narrow(editor.widget)
            self.editors[option.key] = editor
            layout.addRow(_caption(option.label, editor.widget), editor.widget)

    def _add_thresholds(self, layout: QFormLayout) -> None:
        self.automatic = _check("Automatic", "Find the logic levels from the signals")
        self.automatic.clicked.connect(self._set_automatic)
        layout.addRow(_caption("Logic level", self.automatic), self.automatic)
        self.thresholds: dict[str, SiSpinBox] = {}
        for channel in CHANNELS:
            field = SiSpinBox("V", -1e6, 1e6, step=0.1)
            field.setToolTip(f"Voltage between low and high on {channel}")
            field.valueChanged.connect(lambda value, channel=channel: self._set_threshold(channel, value))
            self.thresholds[channel] = field
            layout.addRow(_caption(f"{channel} level", field), field)

    # -- changes by the user -----------------------------------------------------------

    def _option_changed(self, key: str) -> None:
        options = dict(self.state.settings.trigger.serial.options)
        options[key] = self.editors[key].read()
        self.state.set("trigger.serial.options", options)

    def _set_automatic(self, automatic: bool) -> None:
        levels: dict[str, float] = {}
        if not automatic:
            latest = self.state.latest
            for channel in set(self._wiring().values()) - {""}:
                trace = latest.frame.traces.get(channel) if latest is not None else None
                middle = float(level_50_percent(trace.y)) if trace is not None else math.nan
                levels[channel] = float(f"{middle:.3g}") if math.isfinite(middle) else 1.5
        self.state.set("trigger.serial.thresholds", levels)

    def _set_threshold(self, channel: str, value: float) -> None:
        levels = dict(self.state.settings.trigger.serial.thresholds)
        levels[channel] = value
        self.state.set("trigger.serial.thresholds", levels)

    def _wiring(self) -> dict[str, str]:
        """Line -> channel as the trigger uses it, also if it was assigned automatically."""
        t = self.state.settings.trigger
        if any(t.serial.sources.values()):
            return dict(t.serial.sources)
        first = t.source if t.source in CHANNELS else "CH1"
        return assign_sources(t.serial.protocol, [first, *(c for c in CHANNELS if c != first)])

    def _wire(self, line: str, channel: str) -> None:
        wiring = self._wiring()
        previous = wiring.get(line, "")
        for other, used in wiring.items():
            if channel and used == channel and other != line:
                wiring[other] = previous  # swap instead of using a channel twice
        wiring[line] = channel
        self.state.set("trigger.serial.sources", {k: v for k, v in wiring.items() if v})

    # -- display -----------------------------------------------------------------------

    def _refresh(self) -> None:
        serial = self.state.settings.trigger.serial
        self.protocol.set_data(serial.protocol)
        if serial.protocol != self._shown:
            self._rebuild(serial.protocol)
        cls = REGISTRY.get(serial.protocol)
        if cls is None:
            return
        self.event.set_data(serial.event)
        self.value.set_value(serial.value)
        self.mask.set_value(serial.mask)
        wiring = self._wiring()
        for key, combo in self.lines.items():
            combo.set_data(wiring.get(key, ""))
        self.automatic.setChecked(not serial.thresholds)
        for channel, field in self.thresholds.items():
            level = serial.thresholds.get(channel)
            field.setUnit(self.state.settings.channel(channel).unit)
            field.setValue(level if level is not None else 0.0)
            self._body.layout().setRowVisible(field, level is not None)
        for option in cls.options:
            editor = self.editors.get(option.key)
            if editor is not None:
                editor.write(serial.options.get(option.key, option.default))


def _form(widget: QWidget) -> QFormLayout:
    """Form layout with the spacing of the sections."""
    form = QFormLayout(widget)
    form.setContentsMargins(0, 0, 0, 0)
    form.setHorizontalSpacing(10)
    form.setVerticalSpacing(6)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    return form


def _caption(text: str, buddy: QWidget) -> QLabel:
    label = QLabel(text)
    label.setBuddy(buddy)
    if not buddy.accessibleName():
        buddy.setAccessibleName(text)
    return label


# --------------------------------------------------------------------------------------
# Acquisition, display, cursors
# --------------------------------------------------------------------------------------


class AcquisitionSection(ControlSection):
    _MODE_HELP = {
        AcqMode.SAMPLE: "Every sample as it was measured",
        AcqMode.PEAK: "Smallest and largest value of every screen column: no glitch gets lost",
        AcqMode.HIRES: "Mean of neighbouring samples: less noise, more bits, less bandwidth",
        AcqMode.AVERAGE: "Mean of several triggered records: less noise at full bandwidth",
        AcqMode.ENVELOPE: "Smallest and largest value of all records",
        AcqMode.ETS: "Many records of a repetitive signal make one with a higher sample rate",
    }

    def __init__(self, state: AppState) -> None:
        super().__init__("acquisition", "Acquisition")
        self.state = state
        self.mode = _combo(MODE_NAMES.items(), "How samples become a trace")
        for index in range(self.mode.count()):
            self.mode.setItemData(
                index, self._MODE_HELP[self.mode.itemData(index)], Qt.ItemDataRole.ToolTipRole
            )
        self.add("Mode", state.bind(self.mode, "acquisition.mode"))
        self.average = CountField(2, 65536, "records")
        self.average.setToolTip("Records in the mean, 2 to 65536. Noise falls with the square root")
        self.add("Average", state.bind(self.average, "acquisition.average_count"))
        self.envelope = CountField(0, 65536, "records", "No limit")
        self.envelope.setToolTip("Records in the envelope, 0 = all since the start")
        self.add("Envelope", state.bind(self.envelope, "acquisition.envelope_count"))
        self.bits = SiSpinBox("bit", 0, 8, step=0.5, special={0.0: "Automatic"})
        self.bits.setToolTip("Extra resolution, 0 to 8 bits. Half a bit costs half the bandwidth")
        self.add("Extra bits", state.bind(self.bits, "acquisition.hires_bits"))
        segments = CountField(1, 10_000, special="Off")
        segments.setToolTip("Segmented memory: take this many triggered records and stop. Off = 1")
        self.add("Segments", state.bind(segments, "acquisition.segments"))
        history = CountField(1, 10_000, "records")
        history.setToolTip("Past waveforms that the history keeps, 1 to 10000 (limited by the memory)")
        self.add("History", state.bind(history, "acquisition.history_depth"))
        self._add_stream()
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        set_role(self.notes, "warn")
        self.notes.setAccessibleName("Notes about the acquisition")
        self.add_wide(self.notes)
        for prefix in ("timebase", "trigger", "device", "ch1", "ch2"):
            state.watch(prefix, self._refresh, now=False)
        state.watch("acquisition", self._refresh)
        state.device_changed.connect(self._refresh)

    def _add_stream(self) -> None:
        stream = _combo(
            (("auto", "Automatic"), ("continuous", "Continuous"), ("burst", "Bursts")),
            "Continuous: no gaps, up to 24 MS/s with one channel. Bursts: 30 MS/s (15 with two "
            "channels), but blind between the blocks",
        )
        self.add("Streaming", self.state.bind(stream, "device.stream_mode"))
        experimental = _check(
            "Allow 48 MS/s", "Experimental: about 2000 samples at a time, only CH1, accuracy not known"
        )
        self.add("Fastest rate", self.state.bind(experimental, "device.allow_experimental_rates"))

    def _refresh(self, *_: object) -> None:
        s = self.state.settings
        mode = s.acquisition.mode
        self.set_relevant(self.average, mode in (AcqMode.AVERAGE, AcqMode.ETS))
        self.set_relevant(self.envelope, mode is AcqMode.ENVELOPE)
        self.set_relevant(self.bits, mode is AcqMode.HIRES)
        self.mode.setToolTip(self._MODE_HELP[mode])
        self.summary.setText(MODE_NAMES[mode])
        notes = self.state.instrument.engine.plan.notes
        self.notes.setText("\n".join(notes))
        self.set_relevant(self.notes, bool(notes))


class DisplaySection(ControlSection):
    def __init__(self, state: AppState) -> None:
        super().__init__("display", "Display")
        self.state = state
        lines = _combo(
            (
                (Interpolation.SINC, "Smooth (sin x/x)"),
                (Interpolation.LINEAR, "Straight lines"),
                (Interpolation.STEP, "Steps"),
                (Interpolation.DOTS, "Dots only"),
            ),
            "How samples are connected when there are fewer than pixels",
        )
        self.add("Trace", state.bind(lines, "display.interpolation"))
        dots = _check("Mark samples", "Draw a dot at every sample when they are far enough apart")
        self.add("Dots", state.bind(dots, "display.dots"))
        persistence = _combo(
            (("off", "Off"), ("phosphor", "Fading"), ("infinite", "Infinite")),
            "Keep old traces on the screen  (F9)",
        )
        self.add("Persistence", state.bind(persistence, "display.persistence"))
        self.decay = SiSpinBox("s", 0.05, 100, sequence=_steps(0.05, 100))
        self.decay.setToolTip("Time after which an old trace has faded, 50 ms to 100 s")
        self.add("Fade time", state.bind(self.decay, "display.persistence_seconds"))
        self.palette_choice = _combo(
            [(p, p.capitalize()) for p in PALETTES], "Colours for how often a point was hit"
        )
        self.add("Colours", state.bind(self.palette_choice, "display.color_grade"))
        intensity = PercentSlider(state, "display.intensity", 10)
        intensity.setToolTip("Brightness of the traces")
        self.add("Intensity", intensity)
        width = SiSpinBox("px", 0.5, 6, step=0.5)
        width.setToolTip("Thickness of the traces, 0.5 to 6 pixels")
        self.add("Line width", state.bind(width, "display.line_width"))
        grid = _combo(
            (("full", "Full"), ("half", "Half (5 mm marks)"), ("cross", "Cross hair"), ("none", "None")),
            "Lines behind the traces",
        )
        self.add("Grid", state.bind(grid, "display.grid"))
        grid_intensity = PercentSlider(state, "display.grid_intensity")
        grid_intensity.setToolTip("Brightness of the grid")
        self.add("Grid intensity", grid_intensity)
        themes = _combo([(t.name, t.label) for t in theme.THEMES.values()], "Colours of the program")
        self.add("Theme", state.bind(themes, "display.theme"))
        marker = _check("Trigger marks", "Show level and position of the trigger on the screen")
        self.add("Show", state.bind(marker, "display.show_trigger_marker"))
        measurements = _check("Measurements", "Show the measured values on the screen")
        self.add("", state.bind(measurements, "display.show_measurements"))
        smooth = _check("Smooth edges", "Anti-aliasing. Switch it off on slow computers and remote desktops")
        self.add("", state.bind(smooth, "display.antialias"))
        state.watch("display", self._refresh)

    def _refresh(self) -> None:
        d = self.state.settings.display
        self.set_relevant(self.decay, d.persistence == "phosphor")
        self.set_relevant(self.palette_choice, d.persistence == "infinite")


class CursorSection(ControlSection):
    _MODES = (
        ("off", "Off"),
        ("time", "Time (vertical lines)"),
        ("voltage", "Level (horizontal lines)"),
        ("both", "Time and level"),
        ("track", "Track the trace"),
    )

    def __init__(self, state: AppState) -> None:
        super().__init__("cursors", "Cursors")
        self.state = state
        self.mode = _combo(self._MODES, "Kind of cursors  (C)")
        self.add("Mode", state.bind(self.mode, "cursors.mode"))
        self.source = _narrow(TraceCombo(state, "Trace that the levels belong to"))
        self.add("Trace", state.bind(self.source, "cursors.source"))
        self.fields: dict[str, SiSpinBox] = {}
        for name, label in (("t1", "Time A"), ("t2", "Time B"), ("y1", "Level A"), ("y2", "Level B")):
            field = SiSpinBox("s" if name[0] == "t" else "V", digits=6)
            field.setToolTip("Position of the cursor. Drag its line on the screen or type a value")
            self.fields[name] = field
            self.add(label, state.bind(field, f"cursors.{name}"))
        self.reset = action_button(
            "Bring into view", "Put the cursors at a quarter and three quarters", self.recall
        )
        self.add_wide(self.reset)
        self.readout = QLabel()
        self.readout.setFont(theme.mono_font())
        self.readout.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.readout.setAccessibleName("Cursor differences")
        self.add_wide(self.readout)
        for prefix in ("cursors", "ch1", "ch2", "math", "references"):
            state.watch(prefix, self._refresh, now=prefix == "cursors")

    def _units(self, key: str) -> tuple[str, float, float]:
        """Unit, units per division and position of a trace."""
        s = self.state.settings
        latest = self.state.latest
        trace = latest.frame.traces.get(key) if latest is not None else None
        if key in CHANNELS:
            channel = s.channel(key)
            return channel.unit, channel.units_per_div, channel.position_div
        index = int(key[-1]) - 1 if key[-1:].isdigit() else 0
        own = s.math[index] if key.startswith("MATH") else s.references[index]
        return (
            (trace.unit if trace is not None else ""),
            self.state.instrument.units_per_div(key),
            own.position_div,
        )

    def recall(self) -> None:
        """Place the cursors where they can be seen; levels need a trace that is on the screen."""
        s = self.state.settings
        source, shown = s.cursors.source, shown_keys(s, self.state.instrument.references)
        if shown and source not in shown:
            source = shown[0]
        _, scale, position = self._units(source)
        self.state.set_many(
            standard_times(s)
            | {
                "cursors.source": source,
                "cursors.y1": scale * (V_DIVS / 4 - position),
                "cursors.y2": scale * (-V_DIVS / 4 - position),
            }
        )

    def _refresh(self) -> None:
        s = self.state.settings
        c = s.cursors
        unit = self._units(c.source)[0]
        times = c.mode in ("time", "both", "track")
        levels = c.mode in ("voltage", "both")
        for name, field in self.fields.items():
            if name[0] == "y":
                field.setUnit(unit)
            self.set_relevant(field, times if name[0] == "t" else levels)
        self.set_relevant(self.source, levels or c.mode == "track")
        self.set_relevant(self.reset, c.mode != "off")
        lines = []
        dt, dy = c.t2 - c.t1, c.y2 - c.y1
        if times:
            lines += [f"Δt    {format_si(dt, 's')}", f"1/Δt  {format_si(1 / dt if dt else None, 'Hz')}"]
        if levels:
            lines.append(f"Δy    {format_si(dy, unit)}")
        if times and levels and dt:
            lines.append(f"Δy/Δt {format_si(dy / dt, f'{unit}/s')}")
        self.readout.setText("\n".join(lines))
        self.set_relevant(self.readout, bool(lines))
        self.summary.setText("" if c.mode == "off" else dict(self._MODES)[c.mode].split(" (")[0])


# --------------------------------------------------------------------------------------
# The panel
# --------------------------------------------------------------------------------------


class ControlPanel(QScrollArea):
    """All sections below each other.  Folded sections are remembered between sessions."""

    channel_used = Signal(str)  # the user changed something of this channel
    force_requested = Signal()
    half_requested = Signal()
    width_needed = Signal(int)  # the smallest useful width has changed

    _FOLDED_AT_FIRST = ("acquisition", "display", "cursors")
    _PREFERENCE = "controls/folded"

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self._dense = False
        self.horizontal = HorizontalSection(state)
        self.channels = {key: ChannelSection(state, key) for key in CHANNELS}
        self.trigger = TriggerSection(state)
        self.acquisition = AcquisitionSection(state)
        self.display = DisplaySection(state)
        self.cursors = CursorSection(state)
        self.sections: dict[str, ControlSection] = {
            section.key: section
            for section in (
                self.horizontal, *self.channels.values(), self.trigger, self.acquisition, self.display,
                self.cursors,
            )
        }  # fmt: skip
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        for section in self.sections.values():
            layout.addWidget(section)
        layout.addStretch(1)
        self.setWidget(content)
        content.installEventFilter(self)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAccessibleName("Controls")
        self.trigger.force.connect(self.force_requested)
        self.trigger.set_half.connect(self.half_requested)
        self._restore_folding()
        for key, section in self.channels.items():
            section.toggled.connect(lambda _on, key=key: self.channel_used.emit(key))
        for section in self.sections.values():
            section.collapsed.connect(lambda _: self._save_folding())
            if section.more is not None:
                section.more.toggled.connect(lambda _: self._save_folding())

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        # A longer text or a larger font needs a wider dock, because there is no horizontal scrolling.
        if event.type() == QEvent.Type.LayoutRequest and watched is self.widget():
            needed = self.minimumSizeHint().width()
            if needed != self.minimumWidth():
                self.setMinimumWidth(needed)
                self.width_needed.emit(needed)
        return super().eventFilter(watched, event)

    def minimumSizeHint(self) -> QSize:
        bar = self.verticalScrollBar().sizeHint().width()
        return QSize(self.widget().minimumSizeHint().width() + bar, 200)

    def sizeHint(self) -> QSize:
        return QSize(max(self.minimumSizeHint().width(), 312), 640)

    def resizeEvent(self, event: QEvent) -> None:
        super().resizeEvent(event)
        # Both channels and the trigger should be in reach without scrolling, also at 1280 x 720.
        dense = self.height() < 45 * self.fontMetrics().lineSpacing()
        if dense != self._dense:
            self._dense = dense
            for cell in self.findChildren(Cell):
                cell.set_dense(dense)

    def reveal(self, key: str) -> None:
        """Unfold a section and scroll to it."""
        section = self.sections[key]
        section.set_collapsed(False)
        # The new height is known only after the layout has run.
        QTimer.singleShot(0, self, lambda: self._scroll_to(section))

    def _scroll_to(self, section: ControlSection) -> None:
        bar = self.verticalScrollBar()
        top, bottom = section.y(), section.y() + section.height()
        if bottom > bar.value() + self.viewport().height():
            bar.setValue(
                min(top, bottom - self.viewport().height())
                if bottom - top <= self.viewport().height()
                else top
            )
        elif top < bar.value():
            bar.setValue(top)
        section.header.setFocus(Qt.FocusReason.OtherFocusReason)

    def _restore_folding(self) -> None:
        folded, more = set(self._FOLDED_AT_FIRST), set()
        try:
            stored = json.loads(self.state.preference(self._PREFERENCE, ""))
            folded, more = {str(k) for k in stored["folded"]}, {str(k) for k in stored["more"]}
        except (ValueError, TypeError, KeyError):
            pass  # first start or damaged: use the defaults
        for key, section in self.sections.items():
            section.set_collapsed(key in folded)
            if section.more is not None:
                section.more.setChecked(key in more)

    def _save_folding(self) -> None:
        folded = [key for key, section in self.sections.items() if section.is_collapsed()]
        more = [k for k, s in self.sections.items() if s.more is not None and s.more.isChecked()]
        self.state.preferences.setValue(self._PREFERENCE, json.dumps({"folded": folded, "more": more}))
