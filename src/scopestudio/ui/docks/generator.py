# SPDX-License-Identifier: GPL-3.0-or-later
"""Virtual signal generator of the demo device."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QLabel,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QStyleOptionComboBox,
    QVBoxLayout,
    QWidget,
)

from scopestudio.core.types import CHANNELS
from scopestudio.decoders.base import Option
from scopestudio.device.demo import SCENARIOS, SignalInfo
from scopestudio.device.siggen import PAIRS, SIGNALS, PairDef, SignalDef, SignalParam
from scopestudio.instrument import AnalysisResult
from scopestudio.ui import theme
from scopestudio.ui.docks.base import Panel
from scopestudio.ui.docks.common import (
    AdaptiveSplitter,
    EmptyPage,
    FlowLayout,
    ParameterForm,
    VerticalScroll,
)
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    Section,
    Segmented,
    action_button,
    dim_label,
    set_role,
)


def option_of(parameter: SignalParam) -> Option:
    """Generator parameters and decoder options are described alike; the form knows the latter."""
    return Option(
        parameter.key,
        parameter.label,
        parameter.default,
        choices=parameter.choices,
        minimum=parameter.min,
        maximum=parameter.max,
        unit=parameter.unit,
        help=parameter.help,
    )


class GroupedBox(ComboBox):
    """Combo box with headings between groups of items."""

    def __init__(self, items: Iterable[tuple[str, str, str, str]]) -> None:
        """``items`` are (data, text, group, tooltip) with equal groups next to each other."""
        super().__init__()
        model = QStandardItemModel(self)
        group = None
        for data, text, name, tooltip in items:
            if name != group:
                group = name
                heading = QStandardItem(name)
                heading.setEnabled(False)
                font = heading.font()
                font.setBold(True)
                heading.setFont(font)
                model.appendRow(heading)
            entry = QStandardItem(f"  {text}")
            entry.setData(data, Qt.ItemDataRole.UserRole)
            entry.setToolTip(tooltip)
            model.appendRow(entry)
        self.setModel(model)
        self.setMaxVisibleItems(24)
        self.setMinimumContentsLength(18)
        self.setSizeAdjustPolicy(ComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)

    def initStyleOption(self, option: QStyleOptionComboBox) -> None:
        super().initStyleOption(option)
        option.currentText = option.currentText.strip()  # the indent belongs to the list


def _grouped(definitions: Mapping[str, SignalDef | PairDef]) -> list[tuple[str, str, str, str]]:
    groups = list(dict.fromkeys(d.group for d in definitions.values()))
    ordered = sorted(definitions.values(), key=lambda d: groups.index(d.group))
    return [(d.key, d.label, d.group, d.description) for d in ordered]


class SignalCard(Section):
    """Choice of one signal with the form of its parameters."""

    edited = Signal(str, object)  # signal key, parameters

    def __init__(
        self, title: str, definitions: Mapping[str, SignalDef | PairDef], color_key: str = ""
    ) -> None:
        super().__init__(title)
        self._definitions = definitions
        self._color_key = color_key
        self._key = ""
        self.signal = GroupedBox(_grouped(definitions))
        self.signal.setToolTip("Signal that the virtual generator delivers")
        self.signal.picked.connect(self._picked)
        self.add("Signal", self.signal)
        self.description = dim_label(wrap=True)
        self.add_wide(self.description)
        self.form_widget = ParameterForm()
        self.form_widget.changed.connect(lambda _key, _value: self._emit())
        self.add_wide(self.form_widget)
        self.problem = QLabel()
        self.problem.setWordWrap(True)
        set_role(self.problem, "error")
        self.problem.hide()
        self.add_wide(self.problem)
        theme.notifier.changed.connect(self._recolor)
        self._recolor(theme.current())

    def _recolor(self, t: theme.Theme) -> None:
        if self._color_key:
            self.set_color(theme.trace_color(None, self._color_key, t).name())

    def _picked(self, key: str) -> None:
        self.show_signal(key, self._definitions[key].defaults)
        self._emit()

    def _emit(self) -> None:
        self.edited.emit(self._key, self.form_widget.values())

    def show_signal(self, key: str, params: Mapping[str, Any]) -> None:
        """Show what the generator does, without changing it."""
        definition = self._definitions[key]
        if key != self._key:
            self._key = key
            self.form_widget.build([option_of(p) for p in definition.params])
            self.signal.set_data(key)
        text = definition.description
        if isinstance(definition, PairDef):
            text += f" CH1: {definition.lines[0]}, CH2: {definition.lines[1]}."
        self.description.setText(text)
        self.form_widget.set_values(params)
        self.show_problem("")

    def show_foreign(self, pair: PairDef) -> None:
        """The channel still carries one line of a signal that belongs to both channels."""
        self._key = ""
        self.form_widget.build([])
        self.signal.setCurrentIndex(-1)
        self.description.setText(f"One line of “{pair.label}”. Choose a signal to replace it.")
        self.show_problem("")

    def show_problem(self, text: str) -> None:
        self.problem.setText(text)
        self.problem.setVisible(bool(text))


class GeneratorPanel(Panel):
    """Choose what the demo device measures."""

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self._shown: tuple[SignalInfo, SignalInfo] | None = None
        self._build()
        state.device_changed.connect(self.refresh)
        self.refresh()

    # -- building ----------------------------------------------------------------------

    def _build(self) -> None:
        self.mode = Segmented([("single", "Two separate signals"), ("pair", "One two-line signal")])
        self.mode.setToolTip("Two-line signals such as I²C or voltage and current use both channels")
        self.mode.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.mode.picked.connect(self._pick_mode)
        self.scenario = GroupedBox((s.name, s.name, s.group, s.description) for s in SCENARIOS.values())
        self.scenario.setToolTip("Ready-made example: signals together with matching scope settings")
        self.scenario.setAccessibleName("Example")
        self.load = action_button(
            "Load example",
            "Replace the signals and the settings of the scope by this example",
            self.load_scenario,
        )
        tools = FlowLayout()
        for widget in (self.mode, self.scenario, self.load):
            tools.addWidget(widget)

        self.cards = {channel: SignalCard(channel, SIGNALS, channel) for channel in CHANNELS}
        for channel, card in self.cards.items():
            card.edited.connect(lambda key, params, c=channel: self._set_signal(c, key, params))
        self.pair_card = SignalCard("CH1 and CH2", PAIRS)
        self.pair_card.edited.connect(self._set_pair)
        self.modes = QStackedWidget()
        self.modes.addWidget(AdaptiveSplitter(*((_scrolled_card(card), 1) for card in self.cards.values())))
        self.modes.addWidget(_scrolled_card(self.pair_card))

        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(8, 8, 8, 8)
        column.setSpacing(8)
        column.addLayout(tools)
        column.addWidget(self.modes, 1)
        self.explanation = EmptyPage("", "")
        self.pages = QStackedWidget()
        self.pages.addWidget(page)
        self.pages.addWidget(self.explanation)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.pages)

    # -- device ------------------------------------------------------------------------

    @property
    def _device(self) -> Any:
        """The demo device, or None while something else is connected."""
        device = self.state.instrument.device
        return device if device is not None and device.info.is_demo else None

    def refresh(self, *_: object) -> None:
        """Show the signals that are connected now."""
        device = self._device
        self.pages.setCurrentIndex(0 if device is not None else 1)
        if device is None:
            self._shown = None
            info = self.state.instrument.device_info
            title = "These signals exist in demo mode only" if info else "No device connected"
            text = (
                f"The scope now measures the real inputs of the {info.model}. "
                if info
                else "The generator belongs to the demo device. "
            )
            self.explanation.set_texts(
                title, text + "Choose the demo device in the device menu to try signals."
            )
            return
        self._shown = tuple(device.signal(channel) for channel in CHANNELS)
        first = self._shown[0]
        self.mode.set_data("pair" if first.pair else "single")
        self.modes.setCurrentIndex(1 if first.pair else 0)
        if first.pair:
            self.pair_card.show_signal(first.key, first.params)
        else:
            for card, info in zip(self.cards.values(), self._shown, strict=True):
                if info.pair:  # only the other channel was replaced, e.g. by the probe assistant
                    card.show_foreign(PAIRS[info.key])
                else:
                    card.show_signal(info.key, info.params)

    def activated(self) -> None:
        self.refresh()

    def show_result(self, result: AnalysisResult) -> None:
        # Examples and frequency-response sweeps change the signals too.
        device = self._device
        if device is not None and self._shown is not None:
            present = tuple(device.signal(channel) for channel in CHANNELS)
            if any(a is not b for a, b in zip(present, self._shown, strict=True)):
                self.refresh()

    # -- changes -----------------------------------------------------------------------

    def _pick_mode(self, mode: str) -> None:
        if mode == "pair":
            self._set_pair("i2c", {})
        else:
            for channel in CHANNELS:
                self._set_signal(channel, "sine", {})
        # The forms are rebuilt, so not from inside one of their own signals.
        QTimer.singleShot(0, self, self.refresh)

    def _set_signal(self, channel: str, key: str, params: Mapping[str, Any]) -> None:
        device = self._device
        if device is None:
            return
        try:
            device.set_signal(channel, key, **params)
        except ValueError as error:
            self.cards[channel].show_problem(str(error))
            return
        self.cards[channel].show_problem("")
        self._shown = tuple(device.signal(c) for c in CHANNELS)

    def _set_pair(self, key: str, params: Mapping[str, Any]) -> None:
        device = self._device
        if device is None:
            return
        try:
            device.set_pair(key, **params)
        except ValueError as error:
            self.pair_card.show_problem(str(error))
            return
        self.pair_card.show_problem("")
        self._shown = tuple(device.signal(c) for c in CHANNELS)

    def load_scenario(self) -> None:
        """Connect the signals of the chosen example and set the scope up for them."""
        name = self.scenario.currentData()
        if name:
            self.state.instrument.load_scenario(name)
            self.refresh()


def _scrolled_card(card: SignalCard) -> QScrollArea:
    # Fields as wide as a 4K screen would be hard to read.
    card.setMaximumWidth(90 * card.fontMetrics().averageCharWidth())
    area = VerticalScroll(card)
    area.setAlignment(Qt.AlignmentFlag.AlignLeft)
    return area
