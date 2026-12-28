# SPDX-License-Identifier: GPL-3.0-or-later
"""First start: what must never be connected, how to begin, and the first measurement."""

from __future__ import annotations

import sys
from collections.abc import Callable

from PySide6.QtCore import QPointF, QRectF, QSettings, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QIcon,
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from scopestudio import APP_NAME
from scopestudio.device.transport import UsbBackend
from scopestudio.ui import theme
from scopestudio.ui.connector import Phase
from scopestudio.ui.dialogs.device import DeviceDialog, connector_of
from scopestudio.ui.dialogs.help import Dialog, Notice, label, scrolled
from scopestudio.ui.dialogs.preferences import WELCOME_KEY
from scopestudio.ui.state import AppState

_SAFETY = (
    (
        "Never connect the scope to mains voltage",
        "The metal of the BNC sockets and the ground clip are connected to the PC and through it to mains earth. "
        "A clip on a live part makes a short circuit through your PC. It can kill you and destroys the equipment.",
    ),
    (
        "Clip the ground only to parts that are really at ground",
        "In a device with its own earth connection, the clip shorts whatever it touches to earth. Both ground "
        "clips are connected to each other.",
    ),
    (
        "Measure up to ±5 V, or ±50 V with a ×10 probe",
        "More is cut off and shown as clipped. Above ±35 V at the socket the input is damaged.",
    ),
)
_FIRST_STEPS = (
    ("Connect the probe", "Tip to the test terminal of the scope, ground clip to the terminal next to it."),
    ("Set ×10 twice", "Slide the switch on the probe to ×10 and choose ×10 for CH1 in the program."),
    ("Press Auto set", "Ctrl+A finds the signal: a square wave of 1 kHz from 0 to 2 V."),
    (
        "Adjust the probe",
        "The probe assistant in the Tools menu shows how to turn the trimmer until edges are square.",
    ),
    (
        "Turn the knobs",
        "Mouse wheel over a knob, Shift for fine steps. Space stops and starts, F1 opens the manual.",
    ),
)


class _WarningSign(QWidget):
    """Triangle with a flash: the usual sign for dangerous voltage."""

    def __init__(self) -> None:
        super().__init__()
        self.setAccessibleName("Warning: dangerous voltage")
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        side = self.fontMetrics().height() * 3
        return QSize(side, side)

    def paintEvent(self, event: QPaintEvent) -> None:
        with QPainter(self) as painter:
            self._paint(painter)

    def _paint(self, painter: QPainter) -> None:
        color = QColor(theme.current().warn)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(self.width() / 48, self.height() / 48)
        painter.setPen(
            QPen(color, 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        )
        painter.drawPolygon(QPolygonF([QPointF(24, 5), QPointF(45, 42), QPointF(3, 42)]))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        flash = ((26, 14), (17, 28), (23.5, 28), (20.5, 38.5), (31, 24), (24.5, 24))
        painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in flash]))


class ChoiceButton(QPushButton):
    """A large button with a title and an explanation."""

    def __init__(self, title: str, text: str, action: Callable[[], None]) -> None:
        super().__init__()
        self._title, self._text = title, text
        self.setAccessibleName(title)
        self.setAccessibleDescription(text)
        self.setToolTip(text)
        self.setAutoDefault(False)
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(lambda: action())

    def _fonts(self) -> tuple[QFont, QFont]:
        title = QFont(self.font())
        title.setBold(True)
        title.setPointSizeF(title.pointSizeF() * 1.15)
        return title, self.font()

    def _height(self, width: int) -> int:
        line = self.fontMetrics().height()
        flags = Qt.TextFlag.TextWordWrap
        text = self.fontMetrics().boundingRect(0, 0, max(60, width - 24), 1000, flags, self._text).height()
        return round(line * 1.3) + text + 26

    def sizeHint(self) -> QSize:
        width = self.fontMetrics().averageCharWidth() * 28
        return QSize(width, self._height(width))

    def heightForWidth(self, width: int) -> int:
        return self._height(width)

    def minimumSizeHint(self) -> QSize:
        # Narrow enough for three of them in a small window with large text, but the title stays in one line.
        width = QFontMetrics(self._fonts()[0]).horizontalAdvance(self._title) + 28
        return QSize(width, self._height(max(width, self.width())))

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        with QPainter(self) as painter:
            self._paint(painter)

    def _paint(self, painter: QPainter) -> None:
        t = theme.current()
        area = QRectF(self.rect()).adjusted(12, 11, -12, -8)
        title, text = self._fonts()
        painter.setFont(title)
        painter.setPen(QColor(t.accent if self.isEnabled() else t.dim))
        painter.drawText(area, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, self._title)
        painter.setFont(text)
        painter.setPen(QColor(t.text if self.isEnabled() else t.dim))
        area.setTop(area.top() + round(self.fontMetrics().height() * 1.3) + 4)
        painter.drawText(area, Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft, self._text)


class WelcomeDialog(Dialog):
    """Shown at the first start; later from the Help menu as the safety notice.

    ``choice`` is "scope", "demo", "driver" or "" when the window was closed.  The dialog has the device connected and
    closes when that is done; the caller only has to show it::

        if WelcomeDialog.wanted(state.preferences):
            WelcomeDialog(state, window).show()
    """

    help_anchor = "safety"
    chosen = Signal(str)

    def __init__(
        self,
        state: AppState,
        parent: QWidget | None = None,
        *,
        backend: UsbBackend | None = None,
        platform: str = sys.platform,
    ) -> None:
        super().__init__(state, f"Welcome to {APP_NAME}", (780, 640), parent)
        self.setModal(True)
        self.choice = ""
        self._backend, self._platform = backend, platform
        self.connector = connector_of(self, backend, platform)
        self.notice = Notice()
        content = QWidget()
        column = QVBoxLayout(content)
        column.setContentsMargins(0, 0, 8, 0)
        column.setSpacing(16)
        column.addLayout(self._make_header())
        column.addWidget(self._make_safety())
        column.addWidget(label("How do you want to begin?", "heading"))
        column.addLayout(self._make_choices())
        column.addWidget(label("Your first measurement", "heading"))
        column.addLayout(self._make_first_steps())
        column.addStretch(1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setAccessibleName("Looking for the scope")
        self.progress.hide()
        self.body.addWidget(scrolled(content), 1)
        self.body.addWidget(self.progress)
        self.body.addWidget(self.notice)
        self.again = QCheckBox("Show this window at every start")
        self.again.setToolTip("You find it in the Help menu too")
        self.body.addWidget(self.again)
        self.device_button = self.add_button(
            "Details…", QDialogButtonBox.ButtonRole.ActionRole, "Show all devices and what is wrong"
        )
        self.device_button.clicked.connect(lambda: self._open_devices("devices"))
        self.device_button.hide()
        self.add_close_button()
        self.connector.changed.connect(self._follow_connector)

    @staticmethod
    def wanted(preferences: QSettings) -> bool:
        """Whether the window has to be shown at this start."""
        return preferences.value(WELCOME_KEY, True, bool)

    # -- construction ------------------------------------------------------------------

    @staticmethod
    def _make_header() -> QHBoxLayout:
        icon = QLabel()
        icon.setPixmap(QIcon(str(theme.RESOURCES / "icon.svg")).pixmap(QSize(48, 48)))
        texts = QVBoxLayout()
        texts.setSpacing(2)
        texts.addWidget(label(f"Welcome to {APP_NAME}", "heading"))
        texts.addWidget(label("Please read these three points before you connect anything.", "dim"))
        row = QHBoxLayout()
        row.setSpacing(16)
        row.addWidget(icon)
        row.addLayout(texts, 1)
        return row

    @staticmethod
    def _make_safety() -> QWidget:
        box = SafetyBox()
        grid = QGridLayout(box)
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)
        grid.addWidget(_WarningSign(), 0, 0, len(_SAFETY), 1, Qt.AlignmentFlag.AlignTop)
        for row, (title, text) in enumerate(_SAFETY):
            grid.addWidget(label(f"<b>{title}</b><br>{text}"), row, 1)
        grid.setColumnStretch(1, 1)
        return box

    def _make_choices(self) -> QHBoxLayout:
        self.scope_button = ChoiceButton(
            "Connect the scope", "It is plugged into a USB port.", lambda: self.choose("scope")
        )
        self.demo_button = ChoiceButton(
            "Demo mode", "Try everything with simulated signals.", lambda: self.choose("demo")
        )
        buttons = [self.scope_button, self.demo_button]
        self.driver_button = ChoiceButton(
            "Set up the driver", "Once per PC, if the scope is not found.", lambda: self.choose("driver")
        )
        buttons.append(self.driver_button)
        self.choices = buttons
        row = QHBoxLayout()
        row.setSpacing(12)
        for button in buttons:
            row.addWidget(button, 1)
        return row

    @staticmethod
    def _make_first_steps() -> QGridLayout:
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        for row, (title, text) in enumerate(_FIRST_STEPS):
            grid.addWidget(label(f"{row + 1}.", "dim", wrap=False), row, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(label(f"<b>{title}</b>", wrap=False), row, 1, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(label(text), row, 2)
        grid.setColumnStretch(2, 1)
        return grid

    # -- choices -----------------------------------------------------------------------

    def choose(self, choice: str) -> None:
        self.choice = choice
        self.chosen.emit(choice)
        self.notice.clear()
        self.device_button.hide()
        if choice == "driver":
            self._set_busy(False)
            self._open_devices("driver")
        elif choice == "demo":
            # The signal that the first steps talk about.
            self.connector.connect_demo("Probe compensation")
            self._follow_connector()
        else:
            if not self._ready():
                self.connector.search()
            self._follow_connector()

    def _ready(self) -> bool:
        """The device that was chosen is in use."""
        info = self.state.instrument.device_info
        return not self.connector.busy and info is not None and info.is_demo == (self.choice == "demo")

    def _follow_connector(self) -> None:
        """Show how far the wish of the user is, and close when it is fulfilled.

        The main window may have been connecting the scope already before the button was pressed.
        """
        connector = self.connector
        if self.choice not in ("scope", "demo") or not self.isVisible():
            return
        if self._ready():
            self._set_busy(False)
            self.accept()
        elif connector.busy or connector.phase is Phase.SEARCHING:
            self._set_busy(True)
            self.device_button.hide()
            self.notice.show_message("info", connector.title, connector.hint)
        elif connector.phase is not Phase.IDLE:
            self._set_busy(False)
            kind = "error" if connector.phase is Phase.FAILED else "warn"
            self.notice.show_message(kind, connector.title, connector.hint)
            self.device_button.show()

    def _set_busy(self, busy: bool) -> None:
        self.progress.setVisible(busy)
        # Who does not want to wait for the scope can take the demo mode instead.
        self.scope_button.setEnabled(not busy)
        self.driver_button.setEnabled(not busy)
        self.demo_button.setEnabled(not busy or self.choice != "demo")

    def _open_devices(self, page: str) -> None:
        dialog = DeviceDialog(self.state, self, page=page, backend=self._backend, platform=self._platform)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()

    def done(self, result: int) -> None:
        self.state.preferences.setValue(WELCOME_KEY, self.again.isChecked())
        super().done(result)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        # Enter starts the focused choice, as in every other row of buttons.
        focused = self.focusWidget()
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and isinstance(focused, ChoiceButton):
            focused.click()
            return
        super().keyPressEvent(event)


class SafetyBox(QWidget):
    """Frame in the warning colour around the safety notes."""

    def paintEvent(self, event: QPaintEvent) -> None:
        with QPainter(self) as painter:
            self._paint(painter)

    def _paint(self, painter: QPainter) -> None:
        t = theme.current()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(t.warn), 1.5))
        painter.setBrush(QColor(t.panel))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 6, 6)
