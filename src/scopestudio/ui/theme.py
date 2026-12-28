# SPDX-License-Identifier: GPL-3.0-or-later
"""Colours, fonts and the application style sheet."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from scopestudio.core.types import ScopeSettings

RESOURCES = Path(__file__).with_name("resources")


@dataclass(frozen=True)
class Theme:
    name: str
    label: str
    dark: bool
    window: str  # application background
    panel: str  # docks, group boxes
    raised: str  # buttons, fields
    hover: str
    border: str
    text: str
    dim: str  # secondary text
    accent: str  # selection, focus, primary buttons
    accent_text: str
    ok: str
    warn: str
    error: str
    screen: str  # oscilloscope screen
    grid: str
    axis: str
    screen_text: str
    trigger: str
    cursor: str
    traces: dict[str, str] = field(default_factory=dict)


_DARK_TRACES = {
    "CH1": "#FFD21F", "CH2": "#35C5F0",
    "MATH1": "#E879F9", "MATH2": "#FB923C", "MATH3": "#4ADE80", "MATH4": "#F472B6",
    "REF1": "#CBD5E1", "REF2": "#A3B18A", "REF3": "#B8A1D9", "REF4": "#D4A373",
}  # fmt: skip
_LIGHT_TRACES = {
    "CH1": "#B7791F", "CH2": "#0369A1",
    "MATH1": "#A21CAF", "MATH2": "#C2410C", "MATH3": "#15803D", "MATH4": "#BE185D",
    "REF1": "#475569", "REF2": "#4D5D3A", "REF3": "#5B4A82", "REF4": "#7C5A33",
}  # fmt: skip

THEMES: dict[str, Theme] = {
    "dark": Theme(
        name="dark", label="Dark", dark=True,
        window="#12161C", panel="#1A2029", raised="#252D39", hover="#303A49", border="#333E4E",
        text="#E6EBF2", dim="#93A1B5", accent="#3B9EFF", accent_text="#06121F",
        ok="#34D399", warn="#FBBF24", error="#F87171",
        screen="#070B10", grid="#2A3645", axis="#4A5B70", screen_text="#B8C4D4",
        trigger="#FF8A3D", cursor="#F1F5F9", traces=_DARK_TRACES,
    ),
    "light": Theme(
        name="light", label="Light", dark=False,
        window="#EEF1F5", panel="#FFFFFF", raised="#F3F5F8", hover="#E3E8EF", border="#C9D1DC",
        text="#17202C", dim="#5B6879", accent="#0B6BCB", accent_text="#FFFFFF",
        ok="#0F8A5F", warn="#A16207", error="#C62828",
        screen="#FCFDFE", grid="#D5DCE5", axis="#9AA7B8", screen_text="#3A4656",
        trigger="#D9480F", cursor="#1F2937", traces=_LIGHT_TRACES,
    ),
    "contrast": Theme(
        name="contrast", label="High contrast", dark=True,
        window="#000000", panel="#000000", raised="#141414", hover="#333333", border="#FFFFFF",
        text="#FFFFFF", dim="#D6D6D6", accent="#FFFF00", accent_text="#000000",
        ok="#00FF90", warn="#FFD000", error="#FF6B6B",
        screen="#000000", grid="#555555", axis="#BBBBBB", screen_text="#FFFFFF",
        trigger="#FF9900", cursor="#FFFFFF",
        traces={**_DARK_TRACES, "CH1": "#FFFF00", "CH2": "#00E5FF", "MATH1": "#FF66FF"},
    ),
    "print": Theme(
        name="print", label="Print (white)", dark=False,
        window="#FFFFFF", panel="#FFFFFF", raised="#F2F2F2", hover="#E6E6E6", border="#8C8C8C",
        text="#000000", dim="#444444", accent="#1F5FA8", accent_text="#FFFFFF",
        ok="#00692F", warn="#8A5A00", error="#B00000",
        screen="#FFFFFF", grid="#C4C4C4", axis="#6E6E6E", screen_text="#000000",
        trigger="#C2410C", cursor="#000000",
        traces={**_LIGHT_TRACES, "CH1": "#9A5B00", "CH2": "#004E8C"},
    ),
}  # fmt: skip


class ThemeNotifier(QObject):
    changed = Signal(object)  # Theme


notifier = ThemeNotifier()
_current = THEMES["dark"]


def current() -> Theme:
    return _current


def trace_color(settings: ScopeSettings | None, key: str, theme: Theme | None = None) -> QColor:
    """Colour of a trace: the user's choice, else the theme's."""
    theme = theme or _current
    custom = ""
    if settings is not None:
        if key in ("CH1", "CH2"):
            custom = settings.channel(key).color
        elif key.startswith("MATH") and key[4:].isdigit():
            index = int(key[4:]) - 1
            custom = settings.math[index].color if index < len(settings.math) else ""
    color = QColor(custom) if custom else QColor(theme.traces.get(key, theme.text))
    return color if color.isValid() else QColor(theme.text)


def ink_on(color: QColor | str) -> QColor:
    """Black or white, whichever is easier to read on ``color`` (relative luminance as in WCAG)."""

    def linear(value: float) -> float:
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    color = QColor(color)
    luminance = (
        0.2126 * linear(color.redF()) + 0.7152 * linear(color.greenF()) + 0.0722 * linear(color.blueF())
    )
    return QColor("#000000" if luminance > 0.179 else "#FFFFFF")


def mono_font(point_size: float = 0.0, bold: bool = False) -> QFont:
    """Fixed-pitch font for numbers, so that readouts do not jitter."""
    font = QFont(["Cascadia Mono", "Consolas", "DejaVu Sans Mono", "Liberation Mono"])
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPointSizeF(point_size or QApplication.font().pointSizeF())
    font.setBold(bold)
    return font


def apply(app: QApplication, name: str) -> Theme:
    """Switch the whole application to a theme."""
    global _current
    theme = THEMES.get(name, THEMES["dark"])
    _current = theme
    if app.style().name().lower() != "fusion":
        app.setStyle("Fusion")
    if "Segoe UI" in QFontDatabase.families():
        app.setFont(QFont("Segoe UI", 9))
    palette = QPalette()
    roles = QPalette.ColorRole
    for role, color in (
        (roles.Window, theme.window), (roles.Base, theme.raised), (roles.AlternateBase, theme.panel),
        (roles.Button, theme.raised), (roles.Text, theme.text), (roles.WindowText, theme.text),
        (roles.ButtonText, theme.text), (roles.Highlight, theme.accent), (roles.HighlightedText, theme.accent_text),
        (roles.ToolTipBase, theme.panel), (roles.ToolTipText, theme.text), (roles.Link, theme.accent),
        (roles.PlaceholderText, theme.dim), (roles.Mid, theme.border), (roles.Dark, theme.border),
    ):  # fmt: skip
        palette.setColor(role, QColor(color))
    for role in (roles.Text, roles.WindowText, roles.ButtonText):
        color = QColor(theme.dim)
        color.setAlpha(140)
        palette.setColor(QPalette.ColorGroup.Disabled, role, color)
    app.setPalette(palette)
    app.setStyleSheet(stylesheet(theme))
    notifier.changed.emit(theme)
    return theme


def stylesheet(t: Theme) -> str:
    images = RESOURCES.as_posix()
    heading = QApplication.font().pointSizeF() * 1.4
    check = "check-dark" if t.accent_text != "#FFFFFF" else "check-light"
    return f"""
    QMainWindow, QDialog {{ background: {t.window}; }}
    QMainWindow::separator {{ background: {t.window}; width: 5px; height: 5px; }}
    QMainWindow::separator:hover {{ background: {t.accent}; }}
    QToolTip {{ background: {t.panel}; color: {t.text}; border: 1px solid {t.border}; padding: 4px; }}

    QMenuBar {{ background: {t.window}; }}
    QMenuBar::item {{ padding: 5px 10px; border-radius: 4px; }}
    QMenuBar::item:selected {{ background: {t.hover}; }}
    QMenu {{ background: {t.panel}; border: 1px solid {t.border}; padding: 4px; }}
    QMenu::item {{ padding: 5px 26px 5px 22px; border-radius: 4px; }}
    QMenu::item:selected {{ background: {t.accent}; color: {t.accent_text}; }}
    QMenu::item:disabled {{ color: {t.dim}; }}
    QMenu::separator {{ height: 1px; background: {t.border}; margin: 4px 8px; }}

    QToolBar {{ background: {t.panel}; border: none; border-bottom: 1px solid {t.border}; padding: 4px 6px; spacing: 4px; }}
    QToolBar::separator {{ background: {t.border}; width: 1px; margin: 4px 5px; }}
    QStatusBar {{ background: {t.panel}; border-top: 1px solid {t.border}; color: {t.dim}; }}
    QStatusBar::item {{ border: none; }}

    QDockWidget {{ titlebar-close-icon: none; color: {t.text}; }}
    QDockWidget::title {{ background: {t.panel}; padding: 6px 8px; border-bottom: 1px solid {t.border}; }}
    QTabBar::tab {{ background: {t.window}; color: {t.dim}; padding: 6px 12px; border: 1px solid transparent; }}
    QTabBar::tab:selected {{ background: {t.panel}; color: {t.text}; border-bottom: 2px solid {t.accent}; }}
    QTabBar::tab:hover:!selected {{ color: {t.text}; background: {t.hover}; }}
    QTabWidget::pane {{ border: 1px solid {t.border}; background: {t.panel}; }}

    QPushButton, QToolButton {{
        background: {t.raised}; border: 1px solid {t.border}; border-radius: 5px; padding: 4px 10px; color: {t.text};
    }}
    QToolButton {{ padding: 4px 7px; }}
    QPushButton:hover, QToolButton:hover {{ background: {t.hover}; }}
    QPushButton:pressed, QToolButton:pressed {{ background: {t.border}; }}
    QPushButton:checked, QToolButton:checked {{ background: {t.accent}; color: {t.accent_text}; border-color: {t.accent}; }}
    QPushButton:focus, QToolButton:focus {{ border: 1px solid {t.accent}; }}
    QPushButton:disabled, QToolButton:disabled {{ color: {t.dim}; background: {t.panel}; }}
    QPushButton[primary="true"] {{ background: {t.accent}; color: {t.accent_text}; border-color: {t.accent}; font-weight: 600; }}
    QPushButton[primary="true"]:disabled {{ background: {t.panel}; color: {t.dim}; border-color: {t.border}; }}
    QPushButton[danger="true"] {{ color: {t.error}; border-color: {t.error}; }}

    QLineEdit, QPlainTextEdit, QTextEdit, QTextBrowser, QAbstractSpinBox, QComboBox {{
        background: {t.raised}; border: 1px solid {t.border}; border-radius: 5px; padding: 3px 6px;
        selection-background-color: {t.accent}; selection-color: {t.accent_text};
    }}
    QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QAbstractSpinBox:focus, QComboBox:focus {{ border: 1px solid {t.accent}; }}
    QLineEdit[invalid="true"], QAbstractSpinBox[invalid="true"] {{ border: 1px solid {t.error}; }}
    QComboBox::drop-down {{ border: none; width: 18px; }}
    QComboBox::down-arrow {{ image: url("{images}/chevron-down.svg"); width: 11px; height: 10px; }}
    QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ background: transparent; border: none; width: 16px; }}
    QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {t.hover}; }}
    QAbstractSpinBox::up-arrow {{ image: url("{images}/chevron-up.svg"); width: 9px; height: 8px; }}
    QAbstractSpinBox::down-arrow {{ image: url("{images}/chevron-down.svg"); width: 9px; height: 8px; }}
    QCheckBox::indicator, QGroupBox::indicator {{ width: 15px; height: 15px; border: 1px solid {t.dim}; border-radius: 4px; background: {t.raised}; }}
    QCheckBox::indicator:hover, QGroupBox::indicator:hover {{ border-color: {t.accent}; }}
    QCheckBox::indicator:checked, QGroupBox::indicator:checked {{ background: {t.accent}; border-color: {t.accent}; image: url("{images}/{check}.svg"); }}
    QCheckBox::indicator:disabled {{ border-color: {t.border}; }}
    QRadioButton::indicator {{ width: 14px; height: 14px; border: 1px solid {t.dim}; border-radius: 8px; background: {t.raised}; }}
    QRadioButton::indicator:checked {{ background: {t.accent}; border: 4px solid {t.raised}; outline: none; }}
    QComboBox QAbstractItemView {{ background: {t.panel}; border: 1px solid {t.border}; selection-background-color: {t.accent};
        selection-color: {t.accent_text}; outline: none; }}

    QGroupBox {{ border: 1px solid {t.border}; border-radius: 6px; margin-top: 9px; padding: 8px 6px 6px 6px; }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {t.dim}; }}

    QTableView, QTreeView, QListView {{
        background: {t.panel}; alternate-background-color: {t.window}; border: 1px solid {t.border}; gridline-color: {t.border};
        selection-background-color: {t.accent}; selection-color: {t.accent_text};
    }}
    QListView::item {{ padding: 4px 8px; }}
    QTableView::item {{ padding: 0 3px; }}
    QHeaderView::section {{ background: {t.raised}; color: {t.dim}; border: none; border-right: 1px solid {t.border};
        border-bottom: 1px solid {t.border}; padding: 4px 6px; }}

    QScrollArea {{ background: transparent; border: none; }}
    QAbstractScrollArea::corner {{ background: transparent; border: none; }}
    QScrollBar:vertical {{ background: transparent; width: 11px; margin: 0; }}
    QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 0; }}
    QScrollBar::handle {{ background: {t.border}; border-radius: 4px; min-height: 26px; min-width: 26px; margin: 2px; }}
    QScrollBar::handle:hover {{ background: {t.dim}; }}
    QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; border: none; width: 0; height: 0; }}

    QSlider::groove:horizontal {{ height: 4px; background: {t.border}; border-radius: 2px; }}
    QSlider::handle:horizontal {{ background: {t.accent}; width: 14px; margin: -5px 0; border-radius: 7px; }}
    QProgressBar {{ background: {t.raised}; border: 1px solid {t.border}; border-radius: 5px; text-align: center; }}
    QProgressBar::chunk {{ background: {t.accent}; border-radius: 4px; }}

    QLabel[role="dim"] {{ color: {t.dim}; }}
    QLabel[role="heading"] {{ font-size: {heading:.1f}pt; font-weight: 600; }}
    QLabel[role="error"] {{ color: {t.error}; }}
    QLabel[role="ok"] {{ color: {t.ok}; }}
    QLabel[role="warn"] {{ color: {t.warn}; }}
    """
