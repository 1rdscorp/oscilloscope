# SPDX-License-Identifier: GPL-3.0-or-later
"""Instrument-style controls and labels shared by the shell, the panels and the dialogs."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QIcon,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QValidator,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QButtonGroup,
    QColorDialog,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from scopestudio.core.units import format_si, parse_si, step_125
from scopestudio.ui import theme

#: Units that people write with a prefix.  Others stay as they are: "0.5 %" and "0.3 div", not "300 mdiv".
_PREFIXED_UNITS = frozenset("V A s Hz S Bd W VA var Ohm Ω J Wh F H K Pa bar N m g T bit/s".split())


def trimmed(text: str) -> str:
    """ "1.500 kHz" without the zeros that say nothing: "1.5 kHz"."""
    number, space, rest = text.partition(" ")
    if "." in number:
        number = number.rstrip("0").rstrip(".")
    return f"{number}{space}{rest}"


def compact(value: float, unit: str = "", digits: int = 7) -> str:
    """Shortest text for a number in an input field, with at most ``digits`` digits: "1.5 kHz", "0.5 %"."""
    if not math.isfinite(value):
        return "---"
    if unit in _PREFIXED_UNITS or unit.partition("/")[0] in _PREFIXED_UNITS or unit.startswith("/"):
        return trimmed(format_si(value, unit, digits))
    return f"{value + 0.0:.{digits}g} {unit}".rstrip()


# --------------------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------------------


def set_role(widget: QWidget, role: str) -> None:
    """Colour of a label by its meaning: "", "dim", "ok", "warn", "error" or "heading"."""
    if (widget.property("role") or "") != role:
        widget.setProperty("role", role)
        restyle(widget)


def restyle(widget: QWidget) -> None:
    """Apply the style sheet again after a property that it looks at has changed."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def dim_label(text: str = "", *, wrap: bool = False) -> QLabel:
    """Label for a remark or a caption."""
    label = QLabel(text)
    label.setProperty("role", "dim")
    label.setWordWrap(wrap)
    return label


class LineLabel(QLabel):
    """Label that asks for one line and wraps only when it does not get that much."""

    def __init__(self) -> None:
        super().__init__()
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def sizeHint(self) -> QSize:
        size = self.fontMetrics().size(0, self.text())
        return QSize(size.width() + 4, size.height() + 2)

    def minimumSizeHint(self) -> QSize:
        return QSize(80, self.fontMetrics().height())


class ElidedLabel(QLabel):
    """One line of text that is shortened with "…" where the space ends."""

    def __init__(self, mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight) -> None:
        """``mode`` ElideMiddle suits paths, whose end matters most."""
        super().__init__()
        self._mode = mode
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(60)

    def paintEvent(self, event: QPaintEvent) -> None:
        area = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), self._mode, area.width())
        with QPainter(self) as painter:
            painter.setPen(self.palette().color(self.foregroundRole()))
            painter.drawText(area, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)


# --------------------------------------------------------------------------------------
# Buttons
# --------------------------------------------------------------------------------------


def set_emphasis(button: QPushButton, kind: str) -> None:
    """Look of a button: "primary" for the main action, "danger" to end or delete something, "" for others."""
    if (button.property("emphasis") or "") != kind:
        button.setProperty("emphasis", kind)
        button.setProperty("primary", kind == "primary")
        button.setProperty("danger", kind == "danger")
        restyle(button)


def action_button(
    text: str, tooltip: str, slot: Callable[[], Any] | None = None, *, emphasis: str = "",
    icon: QIcon | None = None,
) -> QPushButton:  # fmt: skip
    button = QPushButton(text)
    button.setToolTip(tooltip)
    button.setAccessibleDescription(tooltip)
    button.setAutoDefault(False)
    set_emphasis(button, emphasis)
    if slot is not None:
        button.clicked.connect(lambda: slot())
    if icon is not None:
        button.setIcon(icon)
        button.setIconSize(QSize(15, 15))
    return button


def tool_button(
    text: str, tooltip: str, clicked: Callable[[], Any] | None = None, *, checkable: bool = False
) -> QToolButton:
    """Compact button for tool rows."""
    button = QToolButton()
    button.setText(text)
    button.setToolTip(tooltip)
    button.setAccessibleName(text if any(c.isalnum() for c in text) else tooltip)
    button.setCheckable(checkable)
    button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    if clicked is not None:
        button.clicked.connect(lambda: clicked())
    return button


def menu_button(text: str, tooltip: str, menu: QMenu) -> QToolButton:
    """Button that opens ``menu``.  The arrow is part of the text; the style's own one would overlap it."""
    button = tool_button(f"{text} ▾", tooltip)
    button.setAccessibleName(text)
    button.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0; }")
    button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    menu.setParent(button, menu.windowFlags())  # else nothing keeps it alive
    button.setMenu(menu)
    return button


# --------------------------------------------------------------------------------------
# Knobs and fields
# --------------------------------------------------------------------------------------


class Knob(QWidget):
    """Endless rotary encoder.

    Turn it with the wheel, by dragging up/down or with the arrow keys.  It reports steps, not a
    value, because most scope settings move in 1-2-5 sequences.  Shift gives fine steps, a
    double-click asks for the default value.
    """

    stepped = Signal(int, bool)  # steps, fine
    reset = Signal()

    PIXELS_PER_STEP = 9

    def __init__(
        self, tooltip: str = "", color: str = "", size: int = 46, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._angle = -60.0
        self._drag_y: float | None = None
        self._wheel_rest = 0
        self._color = color
        self._size = size
        self.setToolTip(tooltip)
        self.setAccessibleName(tooltip)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def set_color(self, color: str) -> None:
        self._color = color
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(self._size, self._size)

    def _step(self, steps: int, fine: bool) -> None:
        if steps:
            self._angle = (self._angle + steps * (4 if fine else 24)) % 360
            self.update()
            self.stepped.emit(steps, fine)

    def wheelEvent(self, event: QWheelEvent) -> None:
        self._wheel_rest += event.angleDelta().y() or event.angleDelta().x()
        steps = int(self._wheel_rest / 120)
        self._wheel_rest -= steps * 120
        self._step(steps, bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_y = event.position().y()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_y is None:
            return
        steps = int((self._drag_y - event.position().y()) / self.PIXELS_PER_STEP)
        if steps:
            self._drag_y -= steps * self.PIXELS_PER_STEP
            self._step(steps, bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_y = None

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self._drag_y = None
        self.reset.emit()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        up = (Qt.Key.Key_Up, Qt.Key.Key_Right, Qt.Key.Key_Plus)
        down = (Qt.Key.Key_Down, Qt.Key.Key_Left, Qt.Key.Key_Minus)
        if event.key() in up:
            self._step(1, fine)
        elif event.key() in down:
            self._step(-1, fine)
        elif event.key() == Qt.Key.Key_Home:
            self.reset.emit()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event: QEvent) -> None:
        with QPainter(self) as painter:
            self._paint(painter)

    def _paint(self, painter: QPainter) -> None:
        t = theme.current()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        side = min(self.width(), self.height())
        center = QPointF(self.width() / 2, self.height() / 2)
        radius = side / 2 - 3
        enabled = self.isEnabled()
        accent = QColor(self._color or t.accent)
        if not enabled:
            accent = QColor(t.border)
        painter.setPen(QPen(accent, 2.5 if self.hasFocus() else 1.6))
        painter.setBrush(QColor(t.raised if not self.underMouse() else t.hover))
        painter.drawEllipse(center, radius, radius)
        painter.setPen(QPen(QColor(t.border), 1))
        for i in range(20):
            a = math.radians(i * 18)
            direction = QPointF(math.sin(a), -math.cos(a))
            painter.drawLine(center + direction * (radius - 4), center + direction * (radius - 1.5))
        a = math.radians(self._angle)
        direction = QPointF(math.sin(a), -math.cos(a))
        painter.setPen(QPen(accent, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(center + direction * (radius * 0.35), center + direction * (radius - 6))

    def enterEvent(self, event: QEvent) -> None:
        self.update()

    def leaveEvent(self, event: QEvent) -> None:
        self.update()


class SiSpinBox(QAbstractSpinBox):
    """Number field that understands SI prefixes ("2.5m", "10 kHz") and steps in 1-2-5 or linearly.

    It shows at most ``digits`` digits but keeps the exact value.  ``valueChanged`` is emitted only for
    changes made by the user; :meth:`setValue` is silent.
    """

    valueChanged = Signal(float)

    def __init__(
        self,
        unit: str = "",
        minimum: float = -math.inf,
        maximum: float = math.inf,
        *,
        step: float = 0.0,
        sequence: Sequence[float] | None = None,
        special: dict[float, str] | None = None,
        digits: int = 4,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._unit, self._min, self._max = unit, minimum, maximum
        self._linear_step = step
        self._sequence = tuple(sequence) if sequence else None
        self._special = special or {}
        self._digits = digits
        self._value = 0.0
        # QLineEdit.isModified() is no use here: Qt clears it on Enter before it reports editingFinished.
        self._edited = False
        self.lineEdit().textEdited.connect(self._text_edited)
        self.setKeyboardTracking(False)
        self.setCorrectionMode(QAbstractSpinBox.CorrectionMode.CorrectToPreviousValue)
        self.editingFinished.connect(self._commit)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._show()

    def sizeHint(self) -> QSize:
        metrics = self.fontMetrics()
        return QSize(metrics.horizontalAdvance("-000.00 mV/div") + 28, super().sizeHint().height())

    minimumSizeHint = sizeHint

    def value(self) -> float:
        return self._value

    def setValue(self, value: float) -> None:
        self._value = float(value)
        if not (self.lineEdit().hasFocus() and self._edited):
            self._show()

    def setUnit(self, unit: str) -> None:
        self._unit = unit
        self._show()

    def setRange(self, minimum: float, maximum: float) -> None:
        self._min, self._max = minimum, maximum

    def setSequence(self, sequence: Sequence[float] | None) -> None:
        self._sequence = tuple(sequence) if sequence else None

    def setStep(self, step: float) -> None:
        self._linear_step = step

    def fine(self, value: float, steps: int) -> float:
        """``value`` moved by fifths of the linear step, for turning a knob with Shift held down."""
        unit = self._linear_step / 5
        return round(value / unit + steps) * unit if unit else value

    def revert(self) -> None:
        """Forget what the user has typed but not confirmed."""
        self._show()

    def _text_edited(self) -> None:
        self._edited = True

    def _format(self, value: float) -> str:
        for key, text in self._special.items():
            if math.isclose(value, key, rel_tol=1e-9, abs_tol=1e-15):
                return text
        return compact(value, self._unit, self._digits)

    def _show(self) -> None:
        self.lineEdit().setText(self._format(self._value))
        self._edited = False
        self._mark(True)

    def _mark(self, valid: bool) -> None:
        if self.property("invalid") != (not valid):
            self.setProperty("invalid", not valid)
            restyle(self)

    def _parse(self, text: str) -> float:
        for key, special in self._special.items():
            if text.strip().lower() == special.lower():
                return key
        return parse_si(text, self._unit)

    def _commit(self) -> None:
        if not self._edited:
            return
        try:
            value = self._parse(self.lineEdit().text())
        except ValueError:
            self._show()
            return
        self._user_value(value)

    def _user_value(self, value: float) -> None:
        value = min(self._max, max(self._min, value))
        changed = value != self._value
        self._value = value
        self._show()
        if changed:
            self.valueChanged.emit(value)

    def validate(self, text: str, position: int) -> tuple[QValidator.State, str, int]:
        try:
            self._parse(text)
            self._mark(True)
            return QValidator.State.Acceptable, text, position
        except ValueError:
            self._mark(not self._edited)
            return QValidator.State.Intermediate, text, position

    def stepEnabled(self) -> QAbstractSpinBox.StepEnabledFlag:
        flags = QAbstractSpinBox.StepEnabledFlag
        return flags.StepUpEnabled | flags.StepDownEnabled

    def stepBy(self, steps: int) -> None:
        value = self._value
        if self._sequence:
            new = step_125(value, steps, self._sequence) if value > 0 else self._sequence[0]
        elif self._linear_step:
            new = round(value / self._linear_step + steps) * self._linear_step
        elif value == 0:
            new = 0.001 * (1 if steps > 0 else -1) if self._min < 0 or steps > 0 else 0.0
        else:
            # One unit of the second significant digit.
            unit = 10 ** (math.floor(math.log10(abs(value))) - 1)
            new = round(value / unit + steps) * unit
        self._user_value(new)

    def wheelEvent(self, event: QWheelEvent) -> None:
        # Scrolling a panel must not change values by accident.
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class NumberField(SiSpinBox):
    """Number field for values that are typed rather than turned: it shows up to seven digits."""

    def __init__(self, unit: str = "", *limits: float, digits: int = 7, **options: Any) -> None:
        super().__init__(unit, *limits, digits=digits, **options)


class CountField(QSpinBox):
    """Whole number that ignores the wheel unless it has the focus, like the other fields."""

    def __init__(self, minimum: int, maximum: int, unit: str = "", special: str = "") -> None:
        """``special`` replaces the lowest number, e.g. "Automatic"."""
        super().__init__()
        self.setRange(minimum, maximum)
        self.setSuffix(f" {unit}" if unit else "")
        self.setSpecialValueText(special)
        self.setKeyboardTracking(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class ComboBox(QComboBox):
    """Combo box with typed data that ignores the wheel unless it has the focus."""

    picked = Signal(object)  # data of the item the user chose

    def __init__(self, items: Sequence[tuple[Any, str]] = (), parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.set_items(items)
        self.activated.connect(lambda index: self.picked.emit(self.itemData(index)))

    def set_items(self, items: Sequence[tuple[Any, str]]) -> None:
        current = self.currentData()
        self.blockSignals(True)
        self.clear()
        for data, text in items:
            self.addItem(text, data)
        self.blockSignals(False)
        self.set_data(current)

    def set_data(self, data: Any) -> None:
        """Select the item with this data without emitting ``picked``."""
        for index in range(self.count()):
            if self.itemData(index) == data:
                self.setCurrentIndex(index)
                return

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class Segmented(QWidget):
    """A row of mutually exclusive buttons for two to five choices."""

    picked = Signal(object)

    def __init__(self, items: Sequence[tuple[Any, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self._group = QButtonGroup(self)
        self._data = [data for data, _ in items]
        for index, (_, text) in enumerate(items):
            button = QToolButton()
            button.setText(text)
            button.setCheckable(True)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._group.addButton(button, index)
            layout.addWidget(button)
        self._group.idClicked.connect(lambda index: self.picked.emit(self._data[index]))

    def button(self, data: Any) -> QToolButton:
        return self._group.button(self._data.index(data))

    def set_data(self, data: Any) -> None:
        if data in self._data:
            self._group.button(self._data.index(data)).setChecked(True)


class ColorButton(QToolButton):
    picked = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._color = "#808080"
        self.setToolTip("Choose a colour")
        self.clicked.connect(self._choose)

    def set_color(self, color: str) -> None:
        self._color = color
        # The arrow of a context menu would look like part of the colour.
        self.setStyleSheet(
            f"QToolButton {{ background: {color}; min-width: 26px; }}"
            " QToolButton::menu-indicator { image: none; }"
        )

    def _choose(self) -> None:
        color = QColorDialog.getColor(QColor(self._color), self, "Trace colour")
        if color.isValid():
            self.set_color(color.name())
            self.picked.emit(color.name())


class Section(QWidget):
    """Collapsible panel with a coloured title bar and an optional on/off switch."""

    toggled = Signal(bool)  # the on/off switch
    collapsed = Signal(bool)

    def __init__(
        self, title: str, color: str = "", *, checkable: bool = False, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._color = color
        self.header = QWidget()
        self.header.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.header.installEventFilter(self)
        row = QHBoxLayout(self.header)
        row.setContentsMargins(8, 5, 6, 5)
        self._arrow = QLabel("▾")
        self.title = QLabel(title)
        self.summary = QLabel()
        self.summary.setProperty("role", "dim")
        row.addWidget(self._arrow)
        row.addWidget(self.title)
        row.addWidget(self.summary, 1, Qt.AlignmentFlag.AlignRight)
        self.switch: QToolButton | None = None
        if checkable:
            self.switch = QToolButton()
            self.switch.setCheckable(True)
            self.switch.setText("Off")
            self.switch.setAccessibleName(f"{title} on/off")
            self.switch.setMinimumWidth(38)
            self.switch.toggled.connect(lambda on: self.switch.setText("On" if on else "Off"))
            self.switch.clicked.connect(self.toggled)
            row.addWidget(self.switch)
        self.body = QWidget()
        self.form = QFormLayout(self.body)
        self.form.setContentsMargins(10, 6, 10, 10)
        self.form.setHorizontalSpacing(10)
        self.form.setVerticalSpacing(6)
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 6)
        layout.setSpacing(0)
        layout.addWidget(self.header)
        layout.addWidget(self.body)
        layout.addStretch(1)
        theme.notifier.changed.connect(self._restyle)
        self._restyle(theme.current())

    def _restyle(self, t: theme.Theme) -> None:
        color = self._color or t.accent
        self.header.setObjectName("sectionHeader")
        self.header.setStyleSheet(
            f"#sectionHeader {{ background: {t.raised}; border-left: 4px solid {color}; }}"
        )
        self.title.setStyleSheet(f"color: {self._color or t.text}; font-weight: 600;")

    def set_color(self, color: str) -> None:
        self._color = color
        self._restyle(theme.current())

    def add(self, label: str, widget: QWidget) -> QWidget:
        """Add a labelled row and return the widget."""
        caption = QLabel(label)
        caption.setBuddy(widget)
        caption.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.form.addRow(caption, widget)
        if label and not widget.accessibleName():
            widget.setAccessibleName(label)
        return widget

    def add_wide(self, widget: QWidget) -> QWidget:
        self.form.addRow(widget)
        return widget

    def set_row_visible(self, widget: QWidget, visible: bool) -> None:
        self.form.setRowVisible(widget, visible)

    def set_on(self, on: bool) -> None:
        if self.switch is not None:
            self.switch.setChecked(on)

    def is_collapsed(self) -> bool:
        return self.body.isHidden()

    def set_collapsed(self, collapsed: bool) -> None:
        self.body.setHidden(collapsed)
        self._arrow.setText("▸" if collapsed else "▾")
        self.collapsed.emit(collapsed)

    def eventFilter(self, watched: Any, event: QEvent) -> bool:
        if watched is self.header and event.type() == QEvent.Type.MouseButtonRelease:
            self.set_collapsed(not self.is_collapsed())
            return True
        return super().eventFilter(watched, event)


class KnobField(QWidget):
    """Knob plus number field for one setting; the usual control for V/div, s/div, level, ..."""

    valueChanged = Signal(float)

    def __init__(
        self, field: SiSpinBox, tooltip: str, color: str = "", default: float | None = None,
        fine: Callable[[float, int], float] | None = None, parent: QWidget | None = None,
    ) -> None:  # fmt: skip
        super().__init__(parent)
        self.field = field
        self._fine = fine
        self.knob = Knob(tooltip, color)
        field.setToolTip(tooltip)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.knob)
        layout.addWidget(field, 1)
        self.knob.stepped.connect(self._turned)
        if default is not None:
            self.knob.reset.connect(lambda: field._user_value(default))
        field.valueChanged.connect(self.valueChanged)

    def _turned(self, steps: int, fine: bool) -> None:
        if fine and self._fine is not None:
            self.field._user_value(self._fine(self.field.value(), steps))
        else:
            self.field.stepBy(steps)

    def value(self) -> float:
        return self.field.value()

    def setValue(self, value: float) -> None:
        self.field.setValue(value)


class Lamp(QWidget):
    """Small status light."""

    def __init__(self, tooltip: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._color = QColor("#666666")
        self.setToolTip(tooltip)
        self.setFixedSize(14, 14)

    def set_color(self, color: str) -> None:
        self._color = QColor(color)
        self.update()

    def paintEvent(self, event: QEvent) -> None:
        glow = QColor(self._color)
        glow.setAlpha(70)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(glow)
            painter.drawEllipse(QRectF(0, 0, 14, 14))
            painter.setBrush(self._color)
            painter.drawEllipse(QRectF(3, 3, 8, 8))
