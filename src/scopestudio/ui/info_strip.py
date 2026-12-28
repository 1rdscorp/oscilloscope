# SPDX-License-Identifier: GPL-3.0-or-later
"""The line above the waveform: channels, timebase, sampling and trigger at a glance."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QHBoxLayout, QSizePolicy, QWidget

from scopestudio.core.types import (
    CHANNELS,
    AcqMode,
    Coupling,
    FilterKind,
    Frame,
    RunState,
    ScopeSettings,
    TriggerMode,
    TriggerSettings,
    TriggerType,
)
from scopestudio.core.units import format_compact, format_si
from scopestudio.instrument import AnalysisResult
from scopestudio.trigger.engine import describe
from scopestudio.ui import theme
from scopestudio.ui.borrow import keeper_of
from scopestudio.ui.state import AppState

#: Run state -> (word for the display, colour field of the theme, explanation)
RUN_STATES: dict[RunState, tuple[str, str, str]] = {
    RunState.DISCONNECTED: ("No scope", "dim", "No oscilloscope is connected"),
    RunState.STOPPED: ("Stopped", "error", "The display holds the last record. Space starts again"),
    RunState.ARMED: ("Waiting", "warn", "Running, but there was no trigger event yet"),
    RunState.TRIGGERED: ("Trig'd", "ok", "Running, every record starts at a trigger event"),
    RunState.AUTO: ("Auto", "warn", "Running without trigger events: the signal does not cross the level"),
    RunState.ROLL: ("Roll", "accent", "Running in roll mode, new samples appear at the right"),
    RunState.ERROR: ("Error", "error", "The acquisition ended because of an error"),
}
MODE_NAMES: dict[AcqMode, str] = {
    AcqMode.SAMPLE: "Sample",
    AcqMode.PEAK: "Peak detect",
    AcqMode.HIRES: "High resolution",
    AcqMode.AVERAGE: "Average",
    AcqMode.ENVELOPE: "Envelope",
    AcqMode.ETS: "Equivalent time",
}
_ARROWS = {"rising": "↑", "falling": "↓", "either": "↕"}


@dataclass(frozen=True)
class BadgeText:
    """What a badge shows.  ``detail`` is left out when the strip is too narrow."""

    tag: str = ""
    main: str = ""
    detail: str = ""
    alert: str = ""


class Badge(QAbstractButton):
    """A flat button with a coloured tag, a value and small print."""

    PADDING = 8
    GAP = 6

    def __init__(self, color_key: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._content = BadgeText()
        self._color = ""  # "" = the accent of the theme
        self.color_key = color_key
        self._compact = False
        self._active = False
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    @property
    def content(self) -> BadgeText:
        return self._content

    def set_content(self, content: BadgeText, color: str = "") -> None:
        if (content, color) == (self._content, self._color):
            return
        resized = content != self._content
        self._content, self._color = content, color
        spoken = " ".join(part for part in (content.tag, content.main, content.detail, content.alert) if part)
        self.setText(spoken)
        self.setAccessibleName(spoken)
        if resized:
            self.updateGeometry()
        self.update()

    def set_active(self, active: bool) -> None:
        """Mark the channel that the arrow keys act on."""
        if active != self._active:
            self._active = active
            self.update()

    @property
    def active(self) -> bool:
        return self._active

    def set_compact(self, compact: bool) -> None:
        if compact != self._compact:
            self._compact = compact
            self.updateGeometry()
            self.update()

    def _fonts(self) -> tuple[QFont, QFont, QFont]:
        tag = QFont(self.font())
        tag.setBold(True)
        small = QFont(self.font())
        small.setPointSizeF(self.font().pointSizeF() * 0.92)
        return tag, theme.mono_font(self.font().pointSizeF(), bold=True), small

    def _parts(self, compact: bool) -> list[tuple[str, str, QFont]]:
        tag, value, small = self._fonts()
        parts = [("tag", self._content.tag, tag), ("main", self._content.main, value)]
        if not compact:
            parts.append(("detail", self._content.detail, small))
        parts.append(("alert", self._content.alert, tag))
        return [part for part in parts if part[1]]

    def width_for(self, compact: bool) -> int:
        """Width the badge needs with or without its small print."""
        widths = [
            QFontMetricsF(font).horizontalAdvance(text) + (10 if kind in ("tag", "alert") else 0)
            for kind, text, font in self._parts(compact)
        ]
        return round(sum(widths) + self.GAP * max(len(widths) - 1, 0) + 2 * self.PADDING)

    def sizeHint(self) -> QSize:
        return QSize(self.width_for(self._compact), QFontMetricsF(self._fonts()[1]).height().__ceil__() + 12)

    def minimumSizeHint(self) -> QSize:
        return QSize(40, self.sizeHint().height())

    def paintEvent(self, event: QEvent) -> None:
        with QPainter(self) as painter:
            self._paint(painter)

    def _paint(self, painter: QPainter) -> None:
        t = theme.current()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(self._color or t.accent)
        frame = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(color if self._active else QColor(t.border), 1.6 if self._active else 1.0))
        painter.setBrush(QColor(t.hover if self.underMouse() else t.raised if self._active else t.panel))
        painter.drawRoundedRect(frame, 5, 5)
        if self.hasFocus():
            painter.setPen(QPen(QColor(t.accent), 1, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(frame.adjusted(2.5, 2.5, -2.5, -2.5), 3, 3)
        x = float(self.PADDING)
        for kind, text, font in self._parts(self._compact):
            x += self._paint_part(painter, x, kind, text, font, color, t) + self.GAP

    def _paint_part(
        self, painter: QPainter, x: float, kind: str, text: str, font: QFont, color: QColor, t: theme.Theme
    ) -> float:
        metrics = QFontMetricsF(font)
        width = metrics.horizontalAdvance(text)
        painter.setFont(font)
        if kind in ("tag", "alert"):
            fill = QColor(t.error) if kind == "alert" else color
            box = QRectF(x, self.height() / 2 - metrics.height() / 2 - 1, width + 10, metrics.height() + 2)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(fill)
            painter.drawRoundedRect(box, 3, 3)
            painter.setPen(theme.ink_on(fill))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
            return box.width()
        painter.setPen(QColor(t.text if kind == "main" else t.dim))
        painter.drawText(QPointF(x, self.height() / 2 + (metrics.ascent() - metrics.descent()) / 2), text)
        return width

    def enterEvent(self, event: QEvent) -> None:
        self.update()

    def leaveEvent(self, event: QEvent) -> None:
        self.update()


# --------------------------------------------------------------------------------------
# Texts
# --------------------------------------------------------------------------------------


def _probe_text(settings: ScopeSettings, key: str) -> str:
    probe = settings.channel(key).probe
    return "" if probe == 1.0 else f"×{probe:g}"


def _filter_text(settings: ScopeSettings, key: str) -> str:
    f = settings.channel(key).filter
    match f.kind:
        case FilterKind.LOWPASS:
            return f"BW {format_compact(f.high_hz, 'Hz')}"
        case FilterKind.HIGHPASS:
            return f"HP {format_compact(f.low_hz, 'Hz')}"
        case FilterKind.BANDPASS:
            return "Band pass"
        case FilterKind.BANDSTOP:
            return "Notch"
    return ""


def channel_text(
    settings: ScopeSettings, key: str, *, clipped: str = "", hardware_ac: bool = False
) -> BadgeText:
    """Badge of a channel.  ``clipped`` is "", "+", "-" or "+-"."""
    channel = settings.channel(key)
    if not channel.enabled:
        return BadgeText(key, "Off")
    coupling = channel.coupling.value
    if channel.coupling is Coupling.AC and not hardware_ac:
        coupling = "AC sw"
    details = [coupling, _probe_text(settings, key), _filter_text(settings, key)]
    details.append("inv" if channel.invert else "")
    details.append(channel.label[:16])
    return BadgeText(
        key,
        f"{format_compact(channel.units_per_div, channel.unit)}/div",
        "  ".join(part for part in details if part),
        f"CLIP {clipped}" if clipped else "",
    )


def trigger_text(settings: ScopeSettings) -> str:
    """Short form of the trigger, with an arrow for the direction of an edge."""
    t: TriggerSettings = settings.trigger
    unit = settings.channel(t.source).unit if t.source in CHANNELS else "V"
    if t.type is TriggerType.EDGE and t.mode is not TriggerMode.FREE:
        return f"Edge {t.source} {_ARROWS[t.slope.value]} {format_si(t.level, unit, 3)}"
    return describe(t, unit)


def record_on_screen(state: AppState) -> Frame | None:
    """The record that stays on the screen while the scope is stopped; None if new ones are coming."""
    if state.latest is None or state.instrument.running or not state.latest.frame.traces:
        return None
    return state.latest.frame


def record_size(frame: Frame) -> tuple[float, int]:
    """Samples per second and samples per channel of a record."""
    traces = [frame.traces[key] for key in CHANNELS if key in frame.traces] or list(frame.traces.values())
    return traces[0].sample_rate, max(len(trace.y) for trace in traces)


def samples_text(count: float) -> str:
    """Number of samples: "100 kS"."""
    return format_compact(float(f"{count:.3g}"), "S")


class InfoStrip(QWidget):
    """Row of badges.  A click selects a channel or asks for the controls behind a badge."""

    channel_clicked = Signal(str)
    section_clicked = Signal(str)  # "horizontal" | "acquisition" | "trigger"

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self._keeper = keeper_of(state)
        self._clipped = dict.fromkeys(CHANNELS, "")
        self._bits = 0.0
        self._averages = 0
        self._size = (0.0, 0)  # of the record that is on the screen
        self.channels = {key: Badge(key) for key in CHANNELS}
        self.time = Badge()
        self.sampling = Badge()
        self.trigger = Badge()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(6)
        for badge in (*self.channels.values(), self.time, self.sampling, self.trigger):
            layout.addWidget(badge)
        layout.addStretch(1)
        for key, badge in self.channels.items():
            badge.clicked.connect(lambda _=False, key=key: self.channel_clicked.emit(key))
        for section, badge in (
            ("horizontal", self.time),
            ("acquisition", self.sampling),
            ("trigger", self.trigger),
        ):
            badge.clicked.connect(lambda _=False, section=section: self.section_clicked.emit(section))
        for prefix in ("ch2", "timebase", "trigger", "acquisition", "device", "math"):
            state.watch(prefix, self.refresh, now=False)
        state.watch("ch1", self.refresh)
        state.result.connect(self._result_arrived)
        state.run_state.connect(self.refresh)
        state.device_changed.connect(self.refresh)
        theme.notifier.changed.connect(self.refresh)

    def set_active_channel(self, key: str) -> None:
        for name, badge in self.channels.items():
            badge.set_active(name == key)

    def summary(self) -> str:
        """Everything as one line of text, for the clipboard and for screen readers."""
        badges = (*self.channels.values(), self.time, self.sampling, self.trigger)
        return "  |  ".join(badge.text() for badge in badges)

    # -- content -----------------------------------------------------------------------

    def _result_arrived(self, result: AnalysisResult) -> None:
        clipped = dict.fromkeys(CHANNELS, "")
        bits = 0.0
        for key in CHANNELS:
            trace = result.frame.traces.get(key)
            if trace is not None and result.settings.channel(key).enabled:
                clipped[key] = ("+" if trace.clipped_high else "") + ("−" if trace.clipped_low else "")
                bits = max(bits, trace.enob_gain)
        record = record_on_screen(self._state)
        size = record_size(record) if record is not None else (0.0, 0)
        shown = clipped, bits, result.frame.averages, size
        if shown != (self._clipped, self._bits, self._averages, self._size):
            self._clipped, self._bits, self._averages, self._size = shown
            self.refresh()

    def refresh(self, *_: object) -> None:
        s = self._state.settings
        for key, badge in self.channels.items():
            self._show_channel(s, key, badge)
        plan = self._state.instrument.engine.plan
        delay = s.trigger.delay_s
        self.time.set_content(
            BadgeText(
                "H",
                f"{format_compact(s.timebase.seconds_per_div, 's')}/div",
                f"delay {format_compact(delay, 's')}" if delay else "",
            )
        )
        self.time.setToolTip(
            "Time per division. ← and → change it.\n"
            f"Trigger point at {100 * s.trigger.position:.0f} % of the screen. Click for the horizontal controls."
        )
        self._show_sampling(s, plan)
        word, role, explanation = RUN_STATES[self._state.state]
        color = getattr(theme.current(), role)
        self.trigger.set_content(BadgeText("T", trigger_text(s), word), color)
        self.trigger.setToolTip(f"{explanation}.\nClick for the trigger controls.")
        self._fit()

    def _show_channel(self, s: ScopeSettings, key: str, badge: Badge) -> None:
        device = self._state.instrument.device
        hardware_ac = bool(s.device.has_ac_mod or (device is not None and device.capabilities.ac_coupling))
        clipped = self._clipped[key] if s.channel(key).enabled else ""
        t = theme.current()
        color = theme.trace_color(s, key).name() if s.channel(key).enabled else t.dim
        badge.set_content(channel_text(s, key, clipped=clipped, hardware_ac=hardware_ac), color)
        number = key[-1]
        lines = [f"{key}: click to select it for the ↑ and ↓ keys, press {number} to switch it on or off."]
        if clipped:
            limit = s.channel(key)
            lines.append(
                "The signal exceeds the input range, its peaks are cut off. "
                + (
                    "Choose more volts per division."
                    if limit.volts_per_div < 1.0
                    else "Use a ×10 probe: the scope measures ±5 V at most."
                )
            )
        if s.channel(key).coupling is Coupling.AC and not hardware_ac:
            lines.append("AC sw: the DC part is removed by software and still uses up input range.")
        badge.setToolTip("\n".join(lines))

    def _show_sampling(self, s: ScopeSettings, plan: object) -> None:
        mode = plan.mode
        detail = MODE_NAMES[mode]
        if mode is AcqMode.AVERAGE:
            detail += f" {min(self._averages, s.acquisition.average_count)}/{s.acquisition.average_count}"
        if self._bits >= 0.05:
            detail += f", {8 + self._bits:.1f} bit"
        planned = f"{format_compact(plan.effective_rate, 'S/s')}  {samples_text(plan.record_samples)}"
        converter = f"converter runs at {format_compact(plan.sample_rate, 'S/s')}"
        record, about_mode = record_on_screen(self._state), f"Mode: {MODE_NAMES[mode]}. "
        if record is None:
            main, explanation = planned, f"Sample rate and record length per channel. The {converter}."
        else:
            rate, count = record_size(record)
            main = f"{format_compact(rate, 'S/s')}  {samples_text(count)}"
            origin = "is stopped"
            if self._keeper.file:
                origin, detail, about_mode = "is stopped and shows a file", "File", ""
            explanation = (
                f"Sample rate and length of the record on the screen, per channel. The scope {origin}.\n"
                f"Next run: {planned}, the {converter}."
            )
        self.sampling.set_content(BadgeText("", main, detail))
        self.sampling.setToolTip(f"{explanation}\n{about_mode}Click for the acquisition controls.")

    # -- layout ------------------------------------------------------------------------

    def resizeEvent(self, event: QEvent) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        """Drop the small print, least important first, until everything fits."""
        badges = (*self.channels.values(), self.time, self.sampling, self.trigger)
        margins, spacing = self.layout().contentsMargins(), self.layout().spacing()
        room = self.width() - margins.left() - margins.right() + spacing
        widths = {badge: badge.width_for(False) + spacing for badge in badges}
        compact = set()
        for badge in (self.sampling, self.time, self.channels["CH2"], self.channels["CH1"], self.trigger):
            if sum(widths.values()) <= room:
                break
            widths[badge] = badge.width_for(True) + spacing
            compact.add(badge)
        for badge in badges:
            badge.set_compact(badge in compact)
        # The status bar repeats the sample rate, so this badge is the one that can go.
        self.sampling.setVisible(sum(widths.values()) <= room)

    def minimumSizeHint(self) -> QSize:
        return QSize(320, super().minimumSizeHint().height())
