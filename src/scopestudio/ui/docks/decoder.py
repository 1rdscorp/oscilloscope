# SPDX-License-Identifier: GPL-3.0-or-later
"""Protocol decoders: set-up, state and the table of decoded events."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from scopestudio.core.types import (
    CHANNELS,
    H_DIVS,
    SECONDS_PER_DIV,
    DecoderSettings,
    ScopeSettings,
    Trace,
    TriggerMode,
    TriggerType,
)
from scopestudio.core.units import format_si
from scopestudio.decoders import (
    REGISTRY,
    Annotation,
    Decoder,
    assign_sources,
    auto_threshold,
    check_decoder,
    decoder_list,
    estimate_baud,
    to_logic,
)
from scopestudio.decoders.logic import format_sequence, format_value
from scopestudio.instrument import AnalysisResult
from scopestudio.io import paths
from scopestudio.ui import theme
from scopestudio.ui.docks.common import (
    NUMBER_ALIGNMENT,
    DenseTable,
    EmptyPage,
    FlowLayout,
    LatestJob,
    ParameterForm,
    SidebarPanel,
    Throttle,
    TraceCombo,
)
from scopestudio.ui.files import (
    ask_save_path,
    save_in_background,
)
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    Lamp,
    NumberField,
    Segmented,
    action_button,
    compact,
    menu_button,
    set_role,
)

# --------------------------------------------------------------------------------------
# Decoded events
# --------------------------------------------------------------------------------------

FORMATS = (("hex", "Hex"), ("dec", "Dec"), ("ascii", "ASCII"))
_NO_BUS_LOAD = {"pwm", "quadrature", "parallel2"}
#: More events than this are searched on a worker thread.
_SYNC_LIMIT = 1000


#: Flags that are normally set; the table mentions them when they are not.
_FALSE_TEXTS = {
    "crc_ok": "CRC wrong", "checksum_ok": "checksum wrong", "ack": "not acknowledged",
    "valid": "not valid", "complete": "incomplete",
}  # fmt: skip


def kind_label(decoder: type[Decoder] | None, kind: str) -> str:
    """ "Packet (value = first byte)" is the label of a trigger event; the table shows "Packet"."""
    label = decoder.trigger_events.get(kind, "") if decoder else ""
    if label:
        return label.split(" (")[0]
    return kind.upper() if len(kind) <= 3 else kind.replace("_", " ").capitalize()


def value_text(value: int | None, fmt: str) -> str:
    if value is None:
        return ""
    if fmt == "dec" or value < 0:
        return str(value)
    if fmt == "ascii" and value < 127:
        return format_value(value, 8, "ascii")[0]
    return format_value(value, max(8, value.bit_length()), "hex")[0]


def detail_text(detail: Mapping[str, Any], fmt: str, limit: int = 16, *, single_line: bool = False) -> str:
    """``{"id": 291, "data": [17, 34]}`` as "id 0x123, data 11 22"."""
    parts = []
    for key, value in detail.items():
        if key == "line" and single_line:
            continue
        name = key.replace("_", " ")
        if isinstance(value, bool):
            # Only what is out of the ordinary is worth the space.
            remark = _FALSE_TEXTS.get(key, "") if not value else "" if key in _FALSE_TEXTS else name
            if remark:
                parts.append(remark)
            continue
        if key in ("baud", "bitrate", "data_bitrate"):
            text = compact(float(f"{value:.5g}"), "bit/s")
        elif key in ("duration", "period", "width", "tick", "unit"):
            text = format_si(value, "s")
        elif isinstance(value, float):
            text = f"{value:.5g}"
        elif isinstance(value, (list, tuple)) and all(isinstance(v, int) for v in value):
            if not value:
                continue
            text = format_sequence(value, 8, fmt if min(value) >= 0 else "dec", limit)
        elif isinstance(value, int) and key in ("id", "pid", "address", "command", "start_code"):
            text = value_text(value, "dec" if fmt == "dec" else "hex")
        else:
            text = str(value)
        parts.append(f"{name} {text}")
    return ", ".join(parts)


@dataclass(frozen=True)
class EventFilter:
    """``kind``: "content" hides single bits, "frame" shows whole frames only, "all" everything, else a kind."""

    kind: str = "content"
    text: str = ""
    errors_only: bool = False

    def accepts(self, event: Annotation, labels: Mapping[str, str]) -> bool:
        if self.errors_only and not event.error:
            return False
        if self.kind == "content":
            if event.row.startswith("bits") and not event.error:
                return False
        elif self.kind == "frame":
            if not event.row.startswith("frame"):
                return False
        elif self.kind != "all" and event.kind != self.kind:
            return False
        if not self.text:
            return True
        value = f"{event.value:#x} {event.value}" if event.value is not None else ""
        label = labels.get(event.kind, event.kind)
        return self.text in f"{event.text} {event.short} {label} {value}".lower()


@dataclass(frozen=True)
class Digest:
    """What the table shows and the status line says about one list of events."""

    events: Sequence[Annotation]
    rows: list[int]  # indices of the events that pass the filter
    count: int = 0  # without single bits
    errors: int = 0
    rate: str = ""  # measured baud rate, bit rate, tick or clock
    busy_s: float = 0.0  # time covered by data

    @classmethod
    def of(cls, events: Sequence[Annotation], accept: EventFilter, labels: Mapping[str, str]) -> Digest:
        rows, count, errors, busy, rate = [], 0, 0, 0.0, ""
        for index, event in enumerate(events):
            count += not event.row.startswith("bits")
            errors += event.error
            if event.row == "data":
                busy += event.t_stop - event.t_start
            if not rate and event.detail:
                rate = _rate_of(event.detail)
            if accept.accepts(event, labels):
                rows.append(index)
        return cls(events, rows, count, errors, rate, busy)


def _rate_of(detail: Mapping[str, Any]) -> str:
    for key, unit in (("baud", "Bd"), ("bitrate", "bit/s"), ("bit_clock", "Hz")):
        if detail.get(key):
            text = compact(float(f"{detail[key]:.4g}"), unit)
            fast = detail.get("data_bitrate")
            return f"{text} / {compact(float(f'{fast:.4g}'), unit)}" if fast and fast != detail[key] else text
    if detail.get("tick"):
        return f"tick {format_si(detail['tick'], 's')}"
    return ""


class EventModel(QAbstractTableModel):
    """Table model over a list of annotations; texts are made only for the rows on the screen."""

    TITLES = ("Time", "Kind", "Text", "Value", "Detail")

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._events: Sequence[Annotation] = ()
        self._rows: list[int] = []
        self._labels: Mapping[str, str] = {}
        self._format = "hex"
        self._step, self._single_line = 0.0, False
        self._mono = theme.mono_font()

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.TITLES)

    def event_at(self, row: int) -> Annotation | None:
        return self._events[self._rows[row]] if 0 <= row < len(self._rows) else None

    @property
    def shown_events(self) -> list[Annotation]:
        return [self._events[i] for i in self._rows]

    def show(
        self,
        events: Sequence[Annotation],
        rows: list[int],
        labels: Mapping[str, str],
        *,
        step: float = 0.0,
        single_line: bool = False,
    ) -> None:
        """New content.  With an unchanged number of rows, scroll position and selection stay.

        Times are rounded to ``step``: digits below the sample interval mean nothing.
        """
        self._mono = theme.mono_font()
        self._step, self._single_line = step, single_line
        same = len(rows) == len(self._rows)
        if not same:
            self.beginResetModel()
        self._events, self._rows, self._labels = events, rows, labels
        if not same:
            self.endResetModel()
        elif rows:
            self.refresh()

    def set_format(self, fmt: str) -> None:
        self._format = fmt
        self.refresh()

    def refresh(self) -> None:
        if self._rows:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self._rows) - 1, len(self.TITLES) - 1))

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self.TITLES[section]
        if role == Qt.ItemDataRole.TextAlignmentRole and section == 0:
            return int(NUMBER_ALIGNMENT)
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.ToolTipRole:
            return ("Start of the event relative to the trigger", None, None, "Data as a number", None)[
                section
            ]
        return None

    def data(
        self, index: QModelIndex | QPersistentModelIndex, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        event = self.event_at(index.row())
        if event is None:
            return None
        column = index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            return self._text(event, column)
        if role == Qt.ItemDataRole.ForegroundRole and event.error:
            return QBrush(QColor(theme.current().error))
        if role == Qt.ItemDataRole.FontRole and column in (0, 3):
            return self._mono
        if role == Qt.ItemDataRole.TextAlignmentRole and column == 0:
            return int(NUMBER_ALIGNMENT)
        if role == Qt.ItemDataRole.ToolTipRole:
            length = format_si(event.t_stop - event.t_start, "s")
            lines = (event.text, detail_text(event.detail, self._format, 256), f"Duration {length}")
            return "\n".join(line for line in lines if line)
        return None

    def _text(self, event: Annotation, column: int) -> str:
        if column == 0:
            t = round(event.t_start / self._step) * self._step if self._step else event.t_start
            return format_si(t, "s", 7)
        if column == 1:
            label = self._labels.get(event.kind) or kind_label(None, event.kind)
            # The colour alone must not carry the message.
            return f"{label} (error)" if event.error and "error" not in label.lower() else label
        if column == 2:
            return event.text
        if column == 3:
            return "" if event.kind in ("ack", "nack") else value_text(event.value, self._format)
        return detail_text(event.detail, self._format, single_line=self._single_line)


def jump_changes(settings: ScopeSettings, event: Annotation, *, stopped: bool) -> dict[str, Any]:
    """Settings that bring ``event`` into view: the zoom window, or the trigger position while running."""
    timebase = settings.timebase
    centre = 0.5 * (event.t_start + event.t_stop)
    duration = max(event.t_stop - event.t_start, 0.0)
    if stopped or timebase.zoom_enabled:
        scale = timebase.zoom_seconds_per_div
        fits = 0.2 * scale <= duration <= 0.8 * H_DIVS * scale
        if not (timebase.zoom_enabled and fits):
            limit = timebase.seconds_per_div
            scale = min((s for s in SECONDS_PER_DIV if s >= duration / 3 and s <= limit), default=limit)
        return {
            "timebase.zoom_enabled": True,
            "timebase.zoom_center": centre,
            "timebase.zoom_seconds_per_div": scale,
        }
    screen = timebase.seconds_per_div * H_DIVS
    if 0.05 <= settings.trigger.position + centre / screen <= 0.95:
        return {}
    return {"trigger.position": min(1.0, max(0.0, 0.5 - centre / screen))}


def trigger_changes(decoder: DecoderSettings, event: Annotation) -> dict[str, Any]:
    """Settings of a serial trigger that fires on events like this one; {} if the protocol has none."""
    cls = REGISTRY.get(decoder.protocol)
    if cls is None:
        return {}
    if event.kind in cls.trigger_events:
        kind, value = event.kind, event.value
    elif event.error:
        kind, value = "error", None
    else:
        return {}
    sources = {k: v for k, v in decoder.sources.items() if v} or assign_sources(decoder.protocol, CHANNELS)
    first = next((sources[line.key] for line in cls.lines if sources.get(line.key)), "CH1")
    known = value is not None and value >= 0
    return {
        "trigger.type": TriggerType.SERIAL,
        "trigger.mode": TriggerMode.NORMAL,
        "trigger.source": first,
        "trigger.serial.protocol": decoder.protocol,
        "trigger.serial.options": dict(decoder.options),
        "trigger.serial.event": kind,
        "trigger.serial.value": value if known else -1,
        "trigger.serial.mask": max(0xFFFFFFFF, (1 << value.bit_length()) - 1) if known else 0xFFFFFFFF,
        "trigger.serial.sources": sources,
        "trigger.serial.thresholds": dict(decoder.thresholds),
    }


def _same_bus(a: DecoderSettings, b: DecoderSettings) -> bool:
    """Two decoders of one protocol on different channels must not be taken for each other."""
    return (a.protocol, a.sources) == (b.protocol, b.sources)


# --------------------------------------------------------------------------------------
# Wiring
# --------------------------------------------------------------------------------------


class ThresholdField(QWidget):
    """Logic level of one channel: measured, with the result shown, or set by hand."""

    changed = Signal(object)  # float, or None for automatic

    def __init__(self, channel: str) -> None:
        super().__init__()
        self._detected = math.nan
        self.auto = QToolButton()
        self.auto.setText("Auto")
        self.auto.setCheckable(True)
        self.auto.setToolTip("Measure the logic level from the signal")
        self.auto.setAccessibleName(f"{channel} automatic threshold")
        self.auto.clicked.connect(self._toggled)
        self.field = NumberField("V", special={math.inf: "No signal"})
        self.field.setAccessibleName(f"{channel} threshold")
        self.field.valueChanged.connect(lambda level: self.changed.emit(level))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.field, 1)
        layout.addWidget(self.auto)
        self.setFocusProxy(self.field)

    def _toggled(self, automatic: bool) -> None:
        self.changed.emit(None if automatic else (self._detected if math.isfinite(self._detected) else 1.0))

    def show_state(self, level: float | None, detected: float, unit: str) -> None:
        if math.isfinite(detected):
            detected = float(f"{detected:.3g}")  # more digits would only flicker
        self._detected = detected
        automatic = level is None
        self.auto.setChecked(automatic)
        self.field.setUnit(unit)
        self.field.setReadOnly(automatic)
        self.field.setValue(level if level is not None else detected if math.isfinite(detected) else math.inf)
        measured = (
            format_si(detected, unit, 3) if math.isfinite(detected) else "none, the signal does not switch"
        )
        self.field.setToolTip(
            f"Logic level that separates 0 and 1.\nMeasured level: {measured}"
            + ("\nSwitch Auto off to set it by hand." if automatic else "")
        )


def _measure_line(
    traces: Mapping[str, Trace], channels: Sequence[str], thresholds: Mapping[str, float], inverted: bool
) -> tuple[dict[str, float], float]:
    """Logic level of every channel, and the bit rate of the first one (nan if there is none)."""
    levels = {
        c: auto_threshold(traces[c].y, traces[c].lsb, released_high=not inverted)[0]
        for c in channels
        if c in traces
    }
    baud = math.nan
    if channels and channels[0] in traces:
        signal = to_logic(traces[channels[0]], thresholds.get(channels[0]), released_high=not inverted)
        baud = estimate_baud(signal) if len(signal.edges) > 4 else math.nan
    return levels, baud


# --------------------------------------------------------------------------------------
# Panel
# --------------------------------------------------------------------------------------


class DecoderPanel(SidebarPanel):
    """Set up protocol decoders and browse what they found."""

    event_selected = Signal(object)  # Annotation the user jumped to

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self._index = 0
        self._protocol = ""  # what the form was built for
        self._threshold_fields: dict[str, ThresholdField] = {}
        self._line_boxes: dict[str, ComboBox] = {}
        self._levels: dict[str, float] = {}
        self._estimated_baud = math.nan
        self._digest = Digest((), [])
        self._labels: dict[str, str] = {}
        self._filter = EventFilter()
        self._result: AnalysisResult | None = None
        self._build_sidebar()
        self._build_main()
        self._refresh = Throttle(self, 200, self._show_latest)
        self._digester = LatestJob(state, self)
        self._line_meter = LatestJob(state, self, rest_ms=700)
        state.watch("decoders", self._sync)

    # -- building ----------------------------------------------------------------------

    def _build_sidebar(self) -> None:
        self.list = QTreeWidget()
        self.list.setColumnCount(2)
        self.list.setHeaderHidden(True)
        self.list.setRootIsDecorated(False)
        self.list.setAccessibleName("Decoders")
        self.list.setToolTip("Tick a decoder to switch it on")
        self.list.header().setStretchLastSection(False)
        self.list.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.list.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.list.currentItemChanged.connect(self._item_selected)
        self.list.itemChanged.connect(self._item_toggled)
        self.add_button = self._add_menu_button("Add")
        self.copy_button = action_button("Duplicate", "Add a copy of the selected decoder", self.duplicate)
        self.remove_button = action_button("Remove", "Delete the selected decoder", self.remove)
        buttons = QHBoxLayout()
        buttons.setSpacing(4)
        for button in (self.add_button, self.copy_button, self.remove_button):
            buttons.addWidget(button, 1)
        box = QWidget()
        column = QVBoxLayout(box)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)
        column.addWidget(self.list)
        column.addLayout(buttons)
        self.add_to_sidebar(box)

        self.setup = self.section("Protocol")
        self.protocol = ComboBox([(d.id, d.name) for d in decoder_list()])
        self.protocol.picked.connect(self._set_protocol)
        self.protocol.setMinimumContentsLength(14)
        self.setup.add("Protocol", self.protocol)
        self.label = QLineEdit()
        self.label.setToolTip("Your own name for this bus, shown in the list and on the trace")
        self.label.editingFinished.connect(lambda: self._set("label", self.label.text()))
        self.setup.add("Name", self.label)

        self.wiring = self.section("Wiring and logic levels")
        self.options = self.section("Options")
        self.option_form = ParameterForm()
        self.option_form.changed.connect(self._set_option)
        self.options.add_wide(self.option_form)
        self.fix_rate = action_button(
            "Use measured rate",
            "Set the bit rate to the measured value instead of automatic",
            self._keep_rate,
        )
        self.options.add_wide(self.fix_rate)

    def _add_menu_button(self, text: str) -> QToolButton:
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        for decoder in decoder_list():
            action = menu.addAction(decoder.name)
            action.setToolTip(decoder.description)
            action.triggered.connect(lambda _=False, protocol=decoder.id: self.add(protocol))
        button = menu_button(text, "Add a decoder", menu)
        button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        return button

    def _build_main(self) -> None:
        self.lamp = Lamp("Green: decoding, yellow: no data or errors, red: cannot run, grey: off")
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search text or value")
        self.search.setClearButtonEnabled(True)
        self.search.setToolTip("Show only events that contain this text, for example 0x48 or NACK")
        self.search.setAccessibleName("Search events")
        self.search.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.search.textChanged.connect(self._filter_changed)
        self.kind = ComboBox()
        self.kind.setToolTip("Which events the table lists")
        self.kind.setAccessibleName("Kind of event")
        self.kind.picked.connect(self._filter_changed)
        self.errors_only = QCheckBox("Errors only")
        self.errors_only.setToolTip("Hide everything that was received correctly")
        self.errors_only.toggled.connect(self._filter_changed)
        self.format = Segmented(FORMATS)
        self.format.setToolTip("How the value and detail columns show data")
        self.format.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.format.set_data("hex")
        self.format.picked.connect(self._set_format)
        self.trigger_button = action_button("Trigger on this", "", self.trigger_on_selected)
        self.export_button = action_button(
            "Export\N{HORIZONTAL ELLIPSIS}", "Save the events of the table as a CSV file", self.export
        )
        tools = FlowLayout()
        for widget in (self.search, self.kind, self.errors_only, self.format):
            tools.addWidget(widget)
        line = QHBoxLayout()
        line.setSpacing(8)
        line.addWidget(self.lamp)
        line.addWidget(self.status, 1)
        line.addWidget(self.trigger_button)
        line.addWidget(self.export_button)

        self.model = EventModel(self)
        self.table = DenseTable(self.model, "Decoded events")
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.set_column_texts(
            ("-000.0000 ms  ", "Repeated START", "Write 0x48: 00 17 80 AA", "0x00000000 ", "")
        )
        self.table.clicked.connect(lambda index: self.jump_to(index.row()))
        self.table.activated.connect(lambda index: self.jump_to(index.row()))
        self.table.selectionModel().currentRowChanged.connect(self._row_changed)
        self.empty = EmptyPage("", "")
        self.table_stack = QStackedWidget()
        self.table_stack.addWidget(self.table)
        self.table_stack.addWidget(self.empty)

        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        column.addLayout(line)
        column.addLayout(tools)
        column.addWidget(self.table_stack, 1)
        self.start_page = EmptyPage(
            "No decoder yet",
            "Add one to read UART, I²C, SPI, CAN and other buses directly from the waveform.",
            self._add_menu_button("Add decoder"),
        )
        self.pages = QStackedWidget()
        self.pages.addWidget(page)
        self.pages.addWidget(self.start_page)
        self.main_layout.addWidget(self.pages)

    # -- settings ----------------------------------------------------------------------

    @property
    def current(self) -> DecoderSettings | None:
        """The selected decoder, None if there is none.

        Scripts, remote commands and undo change the list on other threads, so it may be gone the next time.
        Methods ask once and go on with the answer.
        """
        decoders = self.state.settings.decoders
        return decoders[self._index] if 0 <= self._index < len(decoders) else None

    def _set(self, name: str, value: Any) -> None:
        if self.current is not None:
            self.state.set(f"decoders.{self._index}.{name}", value)

    def _set_option(self, key: str, value: Any) -> None:
        if (decoder := self.current) is not None:
            self._set("options", {**decoder.options, key: value})

    def _set_protocol(self, protocol: str) -> None:
        prefix = f"decoders.{self._index}"
        # Rebuilding the form deletes widgets, so it must not happen inside the combo box's own signal.
        changes = {
            f"{prefix}.protocol": protocol,
            f"{prefix}.options": {},
            f"{prefix}.sources": assign_sources(protocol, self._input_channels()),
        }
        QTimer.singleShot(0, self, lambda: self.state.set_many(changes))

    def _input_channels(self) -> list[str]:
        enabled = self.state.settings.enabled_channels
        return [*enabled, *(c for c in CHANNELS if c not in enabled)]

    def add(self, protocol: str) -> None:
        """Append a decoder with default options and wiring, and select it."""
        new = DecoderSettings(protocol=protocol, sources=assign_sources(protocol, self._input_channels()))
        self._replace([*self.state.settings.copy().decoders, new], select=len(self.state.settings.decoders))

    def duplicate(self) -> None:
        settings = self.state.settings
        decoders, copies = settings.copy().decoders, settings.copy().decoders
        if self._index < len(decoders):
            decoders.insert(self._index + 1, copies[self._index])
            self._replace(decoders, select=self._index + 1)

    def remove(self) -> None:
        decoders = self.state.settings.copy().decoders
        if self._index < len(decoders):
            del decoders[self._index]
            self._replace(decoders, select=min(self._index, max(0, len(decoders) - 1)))

    def _replace(self, decoders: list[DecoderSettings], select: int) -> None:
        self._index = select
        self.state.set("decoders", decoders)
        self.list.setCurrentItem(self.list.topLevelItem(select))

    # -- list --------------------------------------------------------------------------

    def _sync(self) -> None:
        """The settings changed: show them."""
        decoders = self.state.settings.decoders
        self._index = min(self._index, max(0, len(decoders) - 1))
        self._fill_list(decoders)
        for button in (self.copy_button, self.remove_button):
            button.setEnabled(bool(decoders))
        for part in (self.setup, self.wiring, self.options):
            part.setVisible(bool(decoders))
        self._scroll.setVisible(bool(decoders))
        first = bool(decoders) and self.pages.currentIndex() == 1
        self.pages.setCurrentIndex(0 if decoders else 1)
        if first and self.search.hasFocus():
            # Qt moves the focus there when the start page disappears.  Space must go on to mean "run".
            self.table.setFocus()
        self._show_decoder()

    def _fill_list(self, decoders: Sequence[DecoderSettings]) -> None:
        self.list.blockSignals(True)
        while self.list.topLevelItemCount() > len(decoders):
            self.list.takeTopLevelItem(self.list.topLevelItemCount() - 1)
        while self.list.topLevelItemCount() < len(decoders):
            self.list.addTopLevelItem(QTreeWidgetItem())
        for row, decoder in enumerate(decoders):
            item = self.list.topLevelItem(row)
            cls = REGISTRY.get(decoder.protocol)
            item.setText(0, decoder.label or (cls.name if cls else decoder.protocol))
            item.setSizeHint(0, QSize(0, self.fontMetrics().height() + 8))
            item.setCheckState(0, Qt.CheckState.Checked if decoder.enabled else Qt.CheckState.Unchecked)
        self.list.setCurrentItem(self.list.topLevelItem(self._index))
        self.list.blockSignals(False)
        rows = min(4, max(1, len(decoders)))
        self.list.setFixedHeight(rows * (self.fontMetrics().height() + 8) + 6)

    def _item_selected(self, item: QTreeWidgetItem | None, _previous: QTreeWidgetItem | None) -> None:
        if item is not None and self.list.indexOfTopLevelItem(item) != self._index:
            self._index = self.list.indexOfTopLevelItem(item)
            self._show_decoder()

    def _item_toggled(self, item: QTreeWidgetItem, column: int) -> None:
        row, decoders = self.list.indexOfTopLevelItem(item), self.state.settings.decoders
        on = item.checkState(0) == Qt.CheckState.Checked
        if column == 0 and row < len(decoders) and decoders[row].enabled != on:
            self.state.set(f"decoders.{row}.enabled", on)

    # -- form --------------------------------------------------------------------------

    def _show_decoder(self) -> None:
        decoder = self.current
        cls = REGISTRY.get(decoder.protocol) if decoder else None
        # What is still being prepared belongs to another decoder, or to other settings of this one.
        self._digester.cancel()
        self._line_meter.cancel()
        if decoder is None or cls is None:
            self._protocol = ""
            self._clear_table()
            if decoder is not None:
                self._set_status("error", check_decoder(decoder, CHANNELS))
            return
        if decoder.protocol != self._protocol:
            self._protocol = decoder.protocol
            self._estimated_baud = math.nan
            self._labels = {}
            self._build_lines(cls)
            self.option_form.build(cls.options)
            self.options.setVisible(bool(cls.options))
            self._fill_kinds(cls)
        self.protocol.set_data(decoder.protocol)
        self.protocol.setToolTip(cls.description or cls.name)
        if not self.label.hasFocus():
            self.label.setText(decoder.label)
        self.label.setPlaceholderText(cls.name)
        self.option_form.set_values({o.key: o.default for o in cls.options} | decoder.options)
        self._show_wiring(decoder)
        self._refresh.flush()

    def _build_lines(self, cls: type[Decoder]) -> None:
        form = self.wiring.form
        while form.rowCount():
            form.removeRow(0)
        self._line_boxes = {}
        self._threshold_fields = {}
        for line in cls.lines:
            box = TraceCombo(
                self.state,
                f"Channel that carries {line.label}" + (" (optional)" if line.optional else ""),
                none="Not connected" if line.optional else "Choose a channel",
            )
            box.picked.connect(partial(self._wire, line.key))
            # "CAN (RX, CAN_H, ...)": the explanation is in the tooltip.
            self.wiring.add(line.label.split(" (")[0], box)
            self._line_boxes[line.key] = box

    def _wired(self, decoder: DecoderSettings) -> dict[str, str]:
        """Channel of every line, also when the assignment is left to the decoder."""
        used = {k: v for k, v in decoder.sources.items() if v}
        return used or assign_sources(decoder.protocol, self.state.settings.enabled_channels or CHANNELS)

    def _wire(self, line: str, channel: str) -> None:
        if (decoder := self.current) is not None:
            self._set("sources", {**self._wired(decoder), line: channel})

    def _show_wiring(self, decoder: DecoderSettings) -> None:
        wired = self._wired(decoder)
        for key, box in self._line_boxes.items():
            box.set_data(wired.get(key, ""))
        self._fill_thresholds(decoder)

    def _fill_thresholds(self, decoder: DecoderSettings) -> None:
        channels = [name for name in dict.fromkeys(self._wired(decoder).values()) if name]
        for name in [n for n in self._threshold_fields if n not in channels]:
            self.wiring.form.removeRow(self._threshold_fields.pop(name))
        for name in channels:
            if name not in self._threshold_fields:
                field = ThresholdField(name)
                field.changed.connect(partial(self._set_threshold, name))
                self.wiring.add(f"{name} threshold", field)
                self._threshold_fields[name] = field
            trace = self._result.frame.traces.get(name) if self._result else None
            unit = trace.unit if trace is not None else "V"
            level = decoder.thresholds.get(name)
            self._threshold_fields[name].show_state(level, self._levels.get(name, math.nan), unit)

    def _set_threshold(self, channel: str, level: float | None) -> None:
        if (decoder := self.current) is not None:
            others = {k: v for k, v in decoder.thresholds.items() if k != channel}
            self._set("thresholds", others if level is None else {**others, channel: level})

    def _fill_kinds(self, cls: type[Decoder]) -> None:
        self._labels = {kind: kind_label(cls, kind) for kind in cls.trigger_events}
        items = [("content", "All but single bits"), ("frame", "Frames only"), ("all", "Everything")]
        self.kind.set_items([*items, *self._labels.items()])
        self.kind.set_data("content")
        self._filter_changed()

    # -- results -----------------------------------------------------------------------

    def show_result(self, result: AnalysisResult) -> None:
        self._result = result
        if self.state.instrument.running:
            self._refresh()
        else:
            self._refresh.flush()

    def _show_latest(self) -> None:
        result, decoder = self._result, self.current
        if result is None or decoder is None:
            return
        self._show_counts(result)
        events: Sequence[Annotation] = ()
        analysed = result.settings.decoders
        # Right after a change of the list, the newest result still belongs to the old one.
        if self._index < len(analysed) and _same_bus(analysed[self._index], decoder):
            events = result.annotations[self._index] if self._index < len(result.annotations) else ()
        self._digest_events(events)
        channels = list(dict.fromkeys(self._wired(decoder).values()))
        self._line_meter.submit(
            partial(
                _measure_line,
                dict(result.frame.traces),
                channels,
                dict(decoder.thresholds),
                bool(decoder.options.get("inverted", False)),
            ),
            self._show_levels,
        )

    def _digest_events(self, events: Sequence[Annotation]) -> None:
        if len(events) <= _SYNC_LIMIT:
            self._digester.cancel()  # it may still be busy with an older, longer list
            self._show_digest(Digest.of(events, self._filter, self._labels))
        else:
            self._digester.submit(partial(Digest.of, events, self._filter, self._labels), self._show_digest)

    def _show_counts(self, result: AnalysisResult) -> None:
        """Second column of the list: what every decoder is doing."""
        decoders = self.state.settings.decoders
        self.list.blockSignals(True)
        for row, decoder in enumerate(decoders[: self.list.topLevelItemCount()]):
            events = result.annotations[row] if row < len(result.annotations) else ()
            if not decoder.enabled:
                text = "off"
            elif f"decoder{row}" in result.errors or check_decoder(decoder, result.frame.traces):
                text = "not running"
            else:
                text = f"{len(events)} events" if events else "no data"
            self.list.topLevelItem(row).setText(1, text)
        self.list.blockSignals(False)

    def _show_digest(self, digest: Digest) -> None:
        decoder = self.current
        if decoder is None:  # removed in the meantime
            self._clear_table()
            return
        self._digest = digest
        source = self._source_trace(decoder)
        self.model.show(
            digest.events,
            digest.rows,
            self._labels,
            step=0.1 * source.dt if source else 0.0,
            single_line=len(self._wired(decoder)) < 2,
        )
        self._show_status()
        self._selection_changed()

    def _clear_table(self) -> None:
        self._digest = Digest((), [])
        self.model.show((), [], {})
        self._selection_changed()

    def _show_levels(self, measured: tuple[dict[str, float], float]) -> None:
        self._levels, self._estimated_baud = measured
        if (decoder := self.current) is not None:
            self._fill_thresholds(decoder)
            self._show_status()

    def _source_trace(self, decoder: DecoderSettings) -> Trace | None:
        """Trace on the decoder's first line."""
        if self._result is None:
            return None
        return self._result.frame.traces.get(next(iter(self._wired(decoder).values()), ""))

    def _measured_rate(self) -> str:
        if self._digest.rate:
            return self._digest.rate
        if self._rate_option() and math.isfinite(self._estimated_baud):
            return compact(float(f"{self._estimated_baud:.4g}"), "Bd")
        return ""

    def _rate_option(self) -> str:
        keys = {o.key for o in REGISTRY[self._protocol].options} if self._protocol else set()
        return next((key for key in ("baud", "bitrate") if key in keys), "")

    def _keep_rate(self) -> None:
        """Turn the measured rate into a fixed one, e.g. before a noisy part of the signal."""
        option = self._rate_option()
        details = (event.detail.get(option) for event in self._digest.events if event.detail)
        rate = next((float(r) for r in details if r), self._estimated_baud)
        if option and math.isfinite(rate):
            self._set_option(option, float(f"{rate:.4g}"))

    def _show_status(self) -> None:
        decoder, result = self.current, self._result
        if decoder is None or result is None:
            self._set_status("dim", "Waiting for the first waveform. Press Run.")
            return
        rate = self._measured_rate()
        automatic = self._rate_option() and not decoder.options.get(self._rate_option())
        self.fix_rate.setVisible(bool(self._rate_option()))
        self.fix_rate.setEnabled(bool(rate and automatic))
        problem = result.errors.get(f"decoder{self._index}") or check_decoder(decoder, result.frame.traces)
        digest = self._digest
        if not decoder.enabled:
            self._set_status("dim", "Switched off. Tick the decoder in the list to start it.")
            self._show_empty("Switched off", "Tick the decoder in the list to start it.")
        elif problem:
            self._set_status("error", problem)
            self._show_empty("The decoder cannot run", problem)
        elif not digest.events:
            self._set_status(
                "warn", f"Nothing decoded. Measured rate: {rate}" if rate else "Nothing decoded."
            )
            self._show_empty(
                "No events in this record",
                "Check wiring and threshold, choose a slower timebase, or trigger on the signal.",
            )
        else:
            self._set_status("warn" if digest.errors else "ok", self._summary(decoder, digest, rate))
            if digest.rows:
                self.table_stack.setCurrentIndex(0)
            else:
                self._show_empty(
                    "No event passes the filter", "Clear the search text or choose another kind."
                )

    def _summary(self, decoder: DecoderSettings, digest: Digest, rate: str) -> str:
        parts = [f"{digest.count:,} events", f"{digest.errors:,} errors" if digest.errors else "no errors"]
        if rate:
            parts.append(rate)
        trace = self._source_trace(decoder)
        if trace is not None and trace.duration > 0 and decoder.protocol not in _NO_BUS_LOAD:
            parts.append(f"line busy {min(100.0, 100 * digest.busy_s / trace.duration):.0f} %")
        if len(digest.rows) != digest.count:
            parts.append(f"{len(digest.rows):,} listed")
        return "  \N{MIDDLE DOT}  ".join(parts)

    def _set_status(self, role: str, text: str) -> None:
        t = theme.current()
        self.lamp.set_color({"ok": t.ok, "warn": t.warn, "error": t.error}.get(role, t.dim))
        set_role(self.status, role if role in ("error", "dim") else "")
        self.status.setText(text)

    def _show_empty(self, title: str, text: str) -> None:
        self.empty.set_texts(title, text)
        self.table_stack.setCurrentIndex(1)

    # -- table -------------------------------------------------------------------------

    def _filter_changed(self, *_: object) -> None:
        kind = str(self.kind.currentData() or "content")
        self._filter = EventFilter(kind, self.search.text().strip().lower(), self.errors_only.isChecked())
        self._digest_events(self._digest.events)

    def _set_format(self, fmt: str) -> None:
        self.model.set_format(fmt)

    def selected_event(self) -> Annotation | None:
        index = self.table.currentIndex()
        return self.model.event_at(index.row()) if index.isValid() else None

    def _row_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        self._selection_changed()
        # Arrow keys walk through the events of a stopped record.
        if current.isValid() and self.table.hasFocus() and not self.state.instrument.running:
            self.jump_to(current.row())

    def _selection_changed(self) -> None:
        event, decoder = self.selected_event(), self.current
        usable = event is not None and decoder is not None and bool(trigger_changes(decoder, event))
        self.trigger_button.setEnabled(usable)
        if event is None:
            text = "Select an event in the table first"
        elif not usable:
            text = f'The scope cannot trigger on "{self._labels.get(event.kind, event.kind)}"'
        else:
            text = "Set the serial trigger to this event, in normal mode"
        self.trigger_button.setToolTip(text)
        self.export_button.setEnabled(bool(self._digest.rows))

    def jump_to(self, row: int) -> None:
        """Bring the event of a table row into view."""
        event = self.model.event_at(row)
        if event is None:
            return
        changes = jump_changes(self.state.settings, event, stopped=not self.state.instrument.running)
        if changes:
            self.state.set_many(changes)
        self.event_selected.emit(event)

    def trigger_on_selected(self) -> None:
        """Fill the serial trigger from the selected event."""
        event, decoder = self.selected_event(), self.current
        changes = trigger_changes(decoder, event) if event is not None and decoder is not None else {}
        if not changes:
            return
        self.state.set_many(changes)
        kind = changes["trigger.serial.event"]
        value = value_text(event.value, "hex") if changes["trigger.serial.value"] >= 0 else ""
        name = kind_label(REGISTRY[decoder.protocol], kind).lower()
        self.state.message.emit(
            f"Trigger: {REGISTRY[decoder.protocol].name}, {name} {value}".rstrip() + ", normal mode", 5000
        )

    def export(self) -> None:
        """Save what the table shows."""
        events, decoder = self.model.shown_events, self.current
        if decoder is None or not events:
            return
        name = decoder.label or REGISTRY[decoder.protocol].name
        target = ask_save_path(
            self.state, self, "Export events", f"{paths.safe_filename(name)} events.csv", "CSV text (*.csv)"
        )
        if target is None:
            return
        from scopestudio.io.exporters import export_annotations

        save_in_background(self.state, partial(export_annotations, target, {name: events}))
