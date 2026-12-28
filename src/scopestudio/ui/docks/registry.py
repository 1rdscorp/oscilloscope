# SPDX-License-Identifier: GPL-3.0-or-later
"""All dockable panels and how they get into the window.

Panels are named by module and class and imported when they are shown for the first time.  That keeps the
start quick, and a panel that is missing or fails to build is replaced by an explanation instead of taking
the program down.
"""

from __future__ import annotations

import importlib
import logging
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from scopestudio.ui import icons
from scopestudio.ui.docks.base import Panel
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import action_button, set_role

log = logging.getLogger(__name__)

_DOCKS = "scopestudio.ui.docks"
#: After one of these events, a panel may have come into view or gone out of it.  Qt moves a dock out of the window
#: when another tab is chosen.
_PLACING = frozenset({QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Hide})


@dataclass(frozen=True)
class DockSpec:
    key: str  # stable id, also the object name in saved layouts
    title: str  # tab and title bar
    menu: str  # longer name for the menu
    target: str  # "package.module:Class"
    icon: str
    tooltip: str
    group: str  # menu that lists it: measure | analyse | tools
    shortcut: str = ""
    toolbar: str = ""  # button text if it has a place in the toolbar


SPECS: tuple[DockSpec, ...] = (
    DockSpec(
        "measurements", "Measurements", "Measurements", f"{_DOCKS}.measurements:MeasurementsPanel", "measure",
        "Automatic measurements with statistics, trend and limits", "measure", "F5", "Measure",
    ),
    DockSpec(
        "spectrum", "Spectrum", "Spectrum (FFT)", f"{_DOCKS}.spectrum:SpectrumPanel", "spectrum",
        "Spectrum with peaks, harmonics, THD and noise figures", "analyse", "F2", "FFT",
    ),
    DockSpec(
        "decoder", "Decoder", "Protocol decoder", f"{_DOCKS}.decoder:DecoderPanel", "decode",
        "Decode serial buses such as UART, I²C, SPI and CAN", "analyse", "F6", "Decode",
    ),
    DockSpec(
        "math_refs", "Math and references", "Math and reference traces", f"{_DOCKS}.math_refs:MathRefPanel", "math",
        "Four calculated traces and four stored reference traces", "analyse", "", "Math",
    ),
    DockSpec(
        "history", "History", "Waveform history", f"{_DOCKS}.history:HistoryPanel", "history",
        "Browse, replay and search the waveforms of the last minutes", "measure", "F8", "History",
    ),
    DockSpec(
        "meter", "Counter and DVM", "Counter, voltmeter and totaliser", f"{_DOCKS}.meter:MeterPanel", "meter",
        "Large digits: frequency counter, voltmeter and event counter", "measure",
    ),
    DockSpec(
        "xy", "XY", "XY plot", f"{_DOCKS}.xy:XyPanel", "xy",
        "One channel against the other, with phase readout", "analyse", "F7", "XY",
    ),
    DockSpec(
        "spectrogram", "Spectrogram", "Spectrogram", f"{_DOCKS}.spectrogram:SpectrogramPanel", "spectrogram",
        "How the spectrum changes with time", "analyse",
    ),
    DockSpec(
        "mask", "Mask test", "Mask test", f"{_DOCKS}.mask:MaskPanel", "mask",
        "Compare every waveform with limits and count failures", "analyse", "F4",
    ),
    DockSpec(
        "power", "Power", "Power analysis", f"{_DOCKS}.power:PowerPanel", "power",
        "Real, apparent and reactive power, harmonics, switching loss", "analyse",
    ),
    DockSpec(
        "jitter", "Jitter and eye", "Jitter and eye diagram", f"{_DOCKS}.jitter:JitterPanel", "jitter",
        "Period, cycle-to-cycle and time interval error, eye diagram", "analyse",
    ),
    DockSpec(
        "bode", "Bode", "Frequency response (Bode)", f"{_DOCKS}.bode:BodePanel", "bode",
        "Gain and phase against frequency with the sound card as source", "tools",
    ),
    DockSpec(
        "recorder", "Recorder", "Recorder and data logger", f"{_DOCKS}.recorder:RecorderPanel", "recorder",
        "Stream samples to disk or log measurements for hours", "tools", "F3",
    ),
    DockSpec(
        "generator", "Demo signals", "Demo signal generator", f"{_DOCKS}.generator:GeneratorPanel", "generator",
        "Choose the signals of the demo device", "tools",
    ),
    DockSpec(
        "script", "Script", "Script console", f"{_DOCKS}.script:ScriptPanel", "script",
        "Automate the scope with Python", "tools",
    ),
)  # fmt: skip


def load_object(target: str) -> Any:
    """Import ``"package.module:Name"``.  Raises whatever the import raises."""
    module, _, name = target.partition(":")
    return getattr(importlib.import_module(module), name)


class Placeholder(QWidget):
    """Shown instead of a panel that could not be created."""

    retry = Signal()

    def __init__(self, title: str, error: BaseException, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.details = "".join(traceback.format_exception(error))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)
        heading = QLabel(f"{title} cannot be shown")
        set_role(heading, "heading")
        missing = isinstance(error, ImportError)
        reason = "Part of the program is missing" if missing else "The panel stopped while it was being built"
        text = QLabel(
            f"{reason}: {str(error) or type(error).__name__}\n"
            + (
                "Reinstall the program. "
                if missing
                else "Try again, or reset the settings in the Acquire menu. "
            )
            + "Everything else keeps working. The details are in the log file."
        )
        text.setWordWrap(True)
        text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        buttons = QHBoxLayout()
        again = action_button("Try again", "Build this panel once more", self.retry.emit)
        copy = action_button(
            "Copy details",
            "Copy the technical description of the problem for a bug report",
            lambda: QGuiApplication.clipboard().setText(self.details),
        )
        buttons.addWidget(again)
        buttons.addWidget(copy)
        buttons.addStretch(1)
        layout.addWidget(heading)
        layout.addWidget(text)
        layout.addLayout(buttons)
        layout.addStretch(1)


class DockTitle(QWidget):
    """Compact title bar: name, one line of explanation, float and close buttons."""

    def __init__(self, dock: QDockWidget, title: str, hint: str = "") -> None:
        super().__init__(dock)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 2, 4, 2)
        row.setSpacing(6)
        name = QLabel(title)
        name.setStyleSheet("font-weight: 600;")
        self._hint = QLabel(hint)
        set_role(self._hint, "dim")
        # The explanation is the first thing to give way when the dock is narrow.
        self._hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(name)
        row.addWidget(self._hint, 1)
        self.float_button = self._button("float", f"Detach {title} from the window, or put it back")
        self.float_button.clicked.connect(lambda: dock.setFloating(not dock.isFloating()))
        self.close_button = self._button("close", f"Close {title}. The menu or toolbar brings it back")
        self.close_button.clicked.connect(dock.close)
        row.addWidget(self.float_button)
        row.addWidget(self.close_button)

    def _button(self, icon: str, tooltip: str) -> QToolButton:
        button = QToolButton()
        button.setAutoRaise(True)
        button.setIcon(icons.icon(icon, "dim"))
        button.setIconSize(QSize(13, 13))
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip.split(".")[0])
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        button.setStyleSheet("QToolButton { padding: 2px 4px; border-color: transparent; background: none; }")
        return button

    def minimumSizeHint(self) -> QSize:
        return QSize(80, super().minimumSizeHint().height())


class PanelDock(QDockWidget):
    """Dock that builds its panel when it becomes visible for the first time.

    ``guard`` sees the events of the dock first; a floating dock is a window of its own and would otherwise
    miss the rules that decide between shortcuts and typing.
    """

    panel_created = Signal(object)

    def __init__(
        self,
        spec: DockSpec,
        state: AppState,
        parent: QWidget | None = None,
        guard: Callable[[QEvent], bool] | None = None,
    ) -> None:
        super().__init__(spec.title, parent)
        self.spec = spec
        self.panel: QWidget | None = None
        self._state = state
        self._guard = guard
        self.setObjectName(spec.key)
        self.setTitleBarWidget(DockTitle(self, spec.title, spec.tooltip))
        self.setWidget(QWidget())
        self.visibilityChanged.connect(self._visibility_changed)

    def event(self, event: QEvent) -> bool:
        if self._guard is not None and self._guard(event):
            return True
        handled = super().event(event)
        if event.type() in _PLACING and isinstance(self.panel, Panel):
            self.panel.check_view()
        return handled

    def _visibility_changed(self, visible: bool) -> None:
        if visible and self.panel is None:
            self.build()

    def build(self) -> QWidget:
        """Create the panel, or the explanation why there is none, and return it."""
        if self.panel is not None:
            return self.panel
        old = self.widget()
        try:
            panel = load_object(self.spec.target)(self._state)
        except Exception as error:
            log.exception("panel %r cannot be created", self.spec.key)
            placeholder = Placeholder(self.spec.menu, error)
            placeholder.retry.connect(self._retry)
            self.setWidget(placeholder)
        else:
            self.panel = panel
            self.setWidget(panel)
            self.panel_created.emit(panel)
        if old is not None:
            old.deleteLater()
        return self.widget()

    def _retry(self) -> None:
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.build()
        finally:
            QApplication.restoreOverrideCursor()
