# SPDX-License-Identifier: GPL-3.0-or-later
"""Power analysis: power and energy, current harmonics with their limits, ripple and switching loss."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import (
    Qt,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from scopestudio.core.types import CHANNELS, PROBE_FACTORS, PowerSettings, ScopeSettings, Trace
from scopestudio.core.units import format_si
from scopestudio.dsp.interpolation import decimate_minmax, interleave_minmax
from scopestudio.dsp.math_channels import align_traces
from scopestudio.dsp.power import (
    IEC_CLASSES,
    HarmonicRow,
    PowerResult,
    RippleResult,
    SwitchingResult,
    analyze_power,
    analyze_ripple,
    efficiency,
    switching_loss,
)
from scopestudio.instrument import AnalysisResult
from scopestudio.ui import theme
from scopestudio.ui.docks.common import (
    AdaptiveSplitter,
    AnalysisPlot,
    DenseTable,
    Facts,
    LatestJob,
    SidebarPanel,
    TextTable,
    TraceCombo,
    Verdict,
    VerticalScroll,
    bare_tabs,
    trace_problem,
)
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    NumberField,
    action_button,
    dim_label,
    set_role,
)

# --------------------------------------------------------------------------------------
# Evaluation, on a worker thread
# --------------------------------------------------------------------------------------


@dataclass
class PowerReport:
    """Only the parts that the visible page needs are filled in."""

    view: str
    power: PowerResult | None = None
    curve: tuple[np.ndarray, np.ndarray] | None = None  # power over time, for drawing
    ripple: tuple[RippleResult, RippleResult] | None = None
    switching: SwitchingResult | None = None


_CURVE_POINTS = 1500


def power_curve(voltage: Trace, current: Trace) -> tuple[np.ndarray, np.ndarray]:
    """Instantaneous power, reduced to what a plot can show."""
    grid = align_traces({"v": voltage, "i": current})
    p = grid.y["v"] * grid.y["i"]
    index, low, high = decimate_minmax(p, _CURVE_POINTS)
    return interleave_minmax(grid.t0 + index * grid.dt, low, high)


def evaluate(view: str, voltage: Trace, current: Trace, s: PowerSettings) -> PowerReport:
    report = PowerReport(view)
    if view == "ripple":
        report.ripple = analyze_ripple(voltage), analyze_ripple(current)
    elif view == "switching":
        report.switching = switching_loss(voltage, current, r_on=max(0.0, s.on_resistance_ohm))
    else:
        iec_class = s.iec_class if s.iec_class in IEC_CLASSES else ""
        report.power = analyze_power(
            voltage,
            current,
            frequency=s.frequency_hz or None,
            iec_class=iec_class,
            rated_power=s.rated_power_w,
        )
        report.curve = power_curve(voltage, current)
    return report


# --------------------------------------------------------------------------------------
# Harmonics
# --------------------------------------------------------------------------------------


class HarmonicsPlot(AnalysisPlot):
    """Bars of the current harmonics on a logarithmic scale, with a line at each limit."""

    def __init__(self) -> None:
        self._bars = None
        super().__init__(
            "",
            "A",
            "RMS current by harmonic order",
            "Bars: measured current, short lines: limits, x: above the limit",
        )
        self.item.setLogMode(y=True)
        self._rows: Sequence[HarmonicRow] = ()
        self._bars = pg.BarGraphItem(x=[], height=[], width=0.7)
        self.item.addItem(self._bars)
        self._limits = pg.PlotCurveItem(connect="pairs")
        self._failed = pg.ScatterPlotItem(symbol="x", size=11)
        self.item.addItem(self._limits)
        self.item.addItem(self._failed)
        self.item.vb.setMouseEnabled(x=True, y=False)
        self.set_hover(self._describe)
        self.restyle(theme.current())

    def restyle(self, t: theme.Theme) -> None:
        super().restyle(t)
        if self._bars is not None:
            self._limits.setPen(pg.mkPen(t.warn, width=2))
            self._failed.setPen(pg.mkPen(t.error, width=2.5))
            self.show_rows(self._rows)

    def show_rows(self, rows: Sequence[HarmonicRow]) -> None:
        self._rows = rows
        t = theme.current()
        used = [row for row in rows if row.current > 0]
        self.set_message("" if used else "No periodic current found")
        if not used:
            self._bars.setOpts(x=[], y0=[], height=[])
            self._limits.setData([], [])
            self._failed.setData([], [])
            return
        largest = max(row.current for row in used)
        # Five decades: weaker harmonics drown in the noise of an 8-bit converter anyway.
        floor = math.floor(math.log10(largest)) - 4.0
        x = np.array([row.order for row in used])
        top = np.maximum(np.log10([row.current for row in used]), floor)
        color = theme.trace_color(None, "CH2", t)
        brushes = [
            pg.mkBrush(t.error if not row.passed else t.dim if row.negligible else color) for row in used
        ]
        self._bars.setOpts(x=x, y0=np.full(len(x), floor), height=top - floor, brushes=brushes, pen=None)
        limited = [row for row in rows if row.limit > 0]
        at = np.array([[row.order - 0.42, row.order + 0.42] for row in limited]).ravel()
        level = np.repeat(np.log10([row.limit for row in limited]) if limited else np.empty(0), 2)
        self._limits.setData(at, np.maximum(level, floor))
        failed = [(row.order, max(math.log10(row.current), floor) + 0.15) for row in used if not row.passed]
        self._failed.setData([f[0] for f in failed], [f[1] for f in failed])
        highest = max(top.max(), level.max(initial=floor))
        self.item.setYRange(floor, highest + 0.8, padding=0)

    def _describe(self, x: float) -> str:
        row = next((r for r in self._rows if r.order == round(x)), None)
        if row is None:
            return ""
        limit = f", limit {format_si(row.limit, 'A', 3)}" if row.limit > 0 else ""
        return f"{row.order}. {format_si(row.current, 'A', 3)} ({row.current_percent:.1f} %){limit}"


def harmonic_cells(row: HarmonicRow) -> list[str]:
    limited = not math.isnan(row.limit)
    if row.order == 1:
        verdict = "Fundamental"
    elif not limited:
        verdict = "No limit"
    elif row.negligible:
        verdict = "Too small to judge"
    else:
        verdict = "Pass" if row.passed else "FAIL"
    return [
        str(row.order),
        format_si(row.frequency, "Hz", 4),
        format_si(row.current, "A", 4),
        f"{row.current_percent:.2f} %",
        f"{row.current_phase:.0f}°" if math.isfinite(row.current_phase) else "---",
        format_si(row.limit, "A", 3) if limited else "",
        verdict,
        f"{row.voltage_percent:.2f} %",
    ]


# --------------------------------------------------------------------------------------
# Panel
# --------------------------------------------------------------------------------------

SAFETY_TEXT = (
    "Never connect the scope directly to mains. Its ground is connected to the PC and to protective earth: "
    "use an isolated differential probe and a current clamp."
)
_POWER_FACTS = (
    (
        "active",
        "Active P",
        "Active power: mean of voltage times current. Negative: power flows back, or a probe is reversed",
    ),
    ("apparent", "Apparent S", "Apparent power: RMS voltage times RMS current"),
    (
        "reactive",
        "Reactive Q1",
        "Reactive power of the fundamental. Positive: the current lags (inductive load)",
    ),
    ("nonactive", "Non-active N", "Non-active power: sqrt(S² \N{MINUS SIGN} P²), includes distortion"),
    ("power_factor", "Power factor", "P / S"),
    ("displacement", "Cos phi", "Displacement factor: cosine of the phase of the fundamental"),
    ("phase", "Phase", "Positive: the current lags the voltage"),
    ("frequency", "Frequency", "Of the voltage, or of the current of a DC supply"),
    ("v_rms", "Voltage RMS", "Over whole periods"),
    ("i_rms", "Current RMS", "Over whole periods"),
    ("v_peak", "Voltage peak", "Largest magnitude in the record"),
    ("i_peak", "Current peak", "Largest magnitude in the record"),
    ("i_crest", "Crest factor I", "Peak / RMS of the current; 1.41 for a sine"),
    ("v_thd", "THD voltage", "Harmonics 2 to 40 relative to the fundamental"),
    ("i_thd", "THD current", "Harmonics 2 to 40 relative to the fundamental"),
    ("impedance", "Impedance", "Magnitude at the fundamental"),
    ("energy", "Energy", "Of this record"),
    ("p_peak", "Peak power", "Largest instantaneous power"),
)
_RIPPLE_FACTS = (
    ("dc", "Mean value", "DC part; needs DC coupling"),
    ("ripple", "Ripple", "Peak-peak up to the 20th harmonic of the ripple frequency, without spikes"),
    ("percent", "Ripple / mean", "Ripple relative to the DC part"),
    ("pp", "Peak-peak", "With switching spikes and noise"),
    ("rms", "AC RMS", "RMS value without the DC part"),
    ("frequency", "Ripple frequency", "Strongest line in the spectrum"),
)
_SWITCHING_FACTS = (
    ("frequency", "Switching frequency", "From the voltage edges"),
    ("v_off", "Blocking voltage", "Voltage while switched off"),
    ("i_on", "On-state current", "Median while conducting"),
    ("e_on", "Turn-on energy", "Mean energy per turn-on"),
    ("t_on", "Turn-on time", "From 10 % current to 10 % voltage"),
    ("p_on", "Turn-on peak", "Highest instantaneous power while turning on"),
    ("e_off", "Turn-off energy", "Mean energy per turn-off"),
    ("t_off", "Turn-off time", "From 10 % voltage to 10 % current"),
    ("p_off", "Turn-off peak", "Highest instantaneous power while turning off"),
    ("p_sw", "Switching loss", "Energies times frequency"),
    ("p_con", "Conduction loss", "From R on, if given; else from the measured on-state voltage"),
    ("p_total", "Total loss", "Switching, conduction and off-state loss"),
)


class PowerPanel(SidebarPanel):
    """Power, harmonics, ripple and switching loss from a voltage and a current trace."""

    VIEWS = ("power", "harmonics", "ripple", "switching")

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self._input_power = math.nan
        self._missing = ""  # channel that has to be switched on
        self._report: PowerReport | None = None
        self._job = LatestJob(state, self, rest_ms=100)
        self._build_sidebar()
        self._build_main()
        for prefix in ("ch1", "ch2", "power"):
            state.watch(prefix, self._sync, now=False)
        self._sync()

    # -- building ----------------------------------------------------------------------

    def _build_sidebar(self) -> None:
        state = self.state
        safety = QLabel(f"\N{WARNING SIGN} {SAFETY_TEXT}")
        safety.setWordWrap(True)
        set_role(safety, "warn")
        self.add_to_sidebar(safety)

        signals = self.section("Signals")
        self.voltage, self.current = (
            signals.add(
                name.capitalize(),
                state.bind(TraceCombo(state, f"Trace that carries the {name}"), f"power.{name}"),
            )
            for name in ("voltage", "current")
        )
        self.v_probe = ComboBox([(f, f"\N{MULTIPLICATION SIGN}{f:g}") for f in PROBE_FACTORS])
        self.v_probe.setToolTip(
            "Attenuation of the voltage probe, for example 200 for a 1:200 differential probe"
        )
        self.v_probe.picked.connect(self._set_voltage_probe)
        self.i_probe = NumberField("V/A", 1e-6, 1e3, sequence=(0.001, 0.01, 0.1, 1.0, 10.0))
        self.i_probe.setToolTip(
            "Output of the current clamp, or the value of the shunt in ohms (1 mV/A to 1000 V/A).\n"
            "Changing it also sets the unit of the channel to A."
        )
        self.i_probe.valueChanged.connect(self._set_current_probe)
        signals.add("Voltage probe", self.v_probe)
        signals.add("Current probe", self.i_probe)
        self.probe_hint = QLabel()
        self.probe_hint.setWordWrap(True)
        set_role(self.probe_hint, "warn")
        signals.add_wide(self.probe_hint)

        mains = self.section("Harmonics")
        self.iec_class = ComboBox([*IEC_CLASSES.items(), ("", "No limits")])
        self.iec_class.setMinimumContentsLength(16)
        self.iec_class.setSizeAdjustPolicy(ComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.iec_class.setToolTip(
            "Limits of IEC 61000-3-2 for the harmonic currents. An indication, not a test"
        )
        state.bind(self.iec_class, "power.iec_class")
        mains.add("Class", self.iec_class)
        self.rated = NumberField("W", 0.0, 1e5, special={0.0: "Measured"})
        self.rated.setToolTip(
            "Rated power for limits that depend on it (0 to 100 kW); 0 = use the measured power"
        )
        state.bind(self.rated, "power.rated_power_w")
        mains.add("Rated power", self.rated)
        self.frequency = NumberField("Hz", 0.0, 1e6, special={0.0: "Automatic"})
        self.frequency.setToolTip(
            "Fundamental frequency (0 to 1 MHz). Set it for the output of a PWM inverter"
        )
        state.bind(self.frequency, "power.frequency_hz")
        mains.add("Frequency", self.frequency)

        switching = self.section("Switching loss")
        self.r_on = NumberField("Ω", 0.0, 1e3, special={0.0: "From voltage"})
        self.r_on.setToolTip(
            "On-resistance of the transistor (0 to 1 kΩ). An 8-bit scope cannot resolve the small on-state\n"
            "voltage next to the blocking voltage, so the conduction loss is calculated from it"
        )
        state.bind(self.r_on, "power.on_resistance_ohm")
        switching.add("R on", self.r_on)

        balance = self.section("Efficiency")
        self.hold = action_button(
            "Hold as input power",
            "Remember the present active power as input. Then measure the output to see the efficiency",
            self._hold_input,
        )
        balance.add_wide(self.hold)
        self.balance = QLabel()
        self.balance.setWordWrap(True)
        self.balance.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        balance.add_wide(self.balance)

    def _build_main(self) -> None:
        self.power_facts = Facts(_POWER_FACTS)
        self.power_plot = AnalysisPlot("s", "W", "Power over time", "Voltage times current over time")
        self._power_curve = self.power_plot.dense_curve("MATH1")
        self._mean_line = pg.InfiniteLine(angle=0)
        self.power_plot.item.addItem(self._mean_line, ignoreBounds=True)

        self.harmonics_plot = HarmonicsPlot()
        self.verdict = Verdict("Harmonics", 1.3)
        self.verdict_text = dim_label(wrap=True)
        self.harmonics = TextTable(
            ("Order", "Frequency", "Current", "Of fund.", "Phase", "Limit", "Result", "Voltage"),
            words=("Result",),
        )
        table = DenseTable(self.harmonics, "Harmonics")
        table.set_column_texts(
            ("00", "0.000 kHz", "000.0 mA", "000.00 %", "-000°", "00.0 mA", "Too small to judge", "000.00 %")
        )

        self.ripple_facts = tuple(Facts(_RIPPLE_FACTS) for _ in range(2))
        self.switching_facts = Facts(_SWITCHING_FACTS)

        self.tabs = bare_tabs()
        self.tabs.addTab(
            _page(AdaptiveSplitter((VerticalScroll(self.power_facts), 3), (self.power_plot, 2))), "Power"
        )
        self.tabs.addTab(self._harmonics_page(table), "Harmonics")
        self.tabs.addTab(VerticalScroll(self._ripple_page()), "Ripple")
        self.tabs.addTab(VerticalScroll(_page(self.switching_facts, stretch=True)), "Switching loss")
        self.tabs.currentChanged.connect(lambda _index: self._evaluate())
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.switch_on = action_button(
            "Switch on", "Show this channel, so that it can be measured", self._enable_channel
        )
        self.switch_on.hide()
        line = QHBoxLayout()
        line.setSpacing(8)
        line.addWidget(self.notes, 1)
        line.addWidget(self.switch_on)
        self.main_layout.addWidget(self.tabs, 1)
        self.main_layout.addLayout(line)
        theme.notifier.changed.connect(self._restyle)
        self._restyle(theme.current())

    def _harmonics_page(self, table: QWidget) -> QWidget:
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)
        line = QHBoxLayout()
        line.setSpacing(8)
        line.addWidget(self.verdict)
        line.addWidget(self.verdict_text, 1)
        column.addLayout(line)
        column.addWidget(self.harmonics_plot, 1)
        return _page(AdaptiveSplitter((left, 1), (table, 1)))

    def _ripple_page(self) -> QWidget:
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 8, 0, 0)
        column.setSpacing(4)
        for name, facts in zip(("Voltage", "Current"), self.ripple_facts, strict=True):
            title = QLabel(name)
            font = title.font()
            font.setBold(True)
            title.setFont(font)
            column.addWidget(title)
            column.addWidget(facts)
            column.addSpacing(8)
        column.addStretch(1)
        return page

    def _restyle(self, t: theme.Theme) -> None:
        self._mean_line.setPen(pg.mkPen(t.cursor, style=Qt.PenStyle.DashLine))

    # -- settings ----------------------------------------------------------------------

    def _sync(self, *_: object) -> None:
        s = self.state.settings
        self._sync_probes(s)
        self._evaluate()

    def _sync_probes(self, s: ScopeSettings) -> None:
        is_input = s.power.voltage in CHANNELS
        self.v_probe.setEnabled(is_input)
        if is_input:
            probe = s.channel(s.power.voltage).probe
            if self.v_probe.findData(probe) < 0:
                self.v_probe.addItem(f"\N{MULTIPLICATION SIGN}{probe:g}", probe)
            self.v_probe.set_data(probe)
        is_input = s.power.current in CHANNELS
        self.i_probe.setEnabled(is_input)
        hint = ""
        if is_input:
            channel = s.channel(s.power.current)
            if channel.unit_per_volt * channel.probe:
                self.i_probe.setValue(1 / abs(channel.unit_per_volt * channel.probe))
            if channel.unit != "A":
                hint = f"{s.power.current} still measures {channel.unit or 'no unit'}. Enter what your current probe delivers."
        if s.power.current == s.power.voltage:
            hint = "Voltage and current come from the same trace."
        self.probe_hint.setText(hint)
        self.probe_hint.setVisible(bool(hint))

    def _set_voltage_probe(self, factor: float) -> None:
        channel = self.state.settings.power.voltage.lower()
        self.state.set_many(
            {f"{channel}.probe": factor, f"{channel}.unit": "V", f"{channel}.unit_per_volt": 1.0}
        )

    def _set_current_probe(self, volts_per_ampere: float) -> None:
        channel = self.state.settings.power.current.lower()
        self.state.set_many(
            {
                f"{channel}.unit": "A",
                f"{channel}.probe": 1.0,
                f"{channel}.unit_per_volt": 1 / volts_per_ampere,
            }
        )

    # -- results -----------------------------------------------------------------------

    @property
    def view(self) -> str:
        return self.VIEWS[self.tabs.currentIndex()]

    def show_result(self, result: AnalysisResult) -> None:
        self._evaluate()

    def _evaluate(self) -> None:
        result = self.state.latest
        if result is None or not self.seen:
            return
        s = self.state.settings
        for source in (s.power.voltage, s.power.current):
            trace = result.frame.traces.get(source)
            if problem := trace_problem(self.state, source, trace):
                self._job.cancel()
                self._show_problem(problem)
                self._missing = source
                self.switch_on.setText(f"Switch {source} on")
                self.switch_on.setVisible(source in CHANNELS and not s.channel(source).enabled)
                return
        self.switch_on.hide()
        voltage, current = (result.frame.traces[k] for k in (s.power.voltage, s.power.current))
        self._job.submit(
            partial(evaluate, self.view, voltage, current, replace(s.power)), self._show_report, self._failed
        )

    def _enable_channel(self) -> None:
        self.state.set(f"{self._missing.lower()}.enabled", True)

    def _show_problem(self, text: str) -> None:
        self._report = None
        self.notes.setText(text)
        set_role(self.notes, "error")
        self.notes.show()
        self.verdict.show_state("none")
        self.verdict_text.clear()
        for facts in (self.power_facts, self.switching_facts, *self.ripple_facts):
            facts.clear()
        self.power_plot.empty()
        self.power_plot.set_caption("Power over time")
        self._mean_line.hide()
        self._show_balance(None)
        self.harmonics_plot.show_rows(())
        self.harmonics.show(())

    def _failed(self, error: Exception) -> None:
        self._show_problem(f"The power cannot be calculated: {error}")

    def _show_report(self, report: PowerReport) -> None:
        self._report = report
        notes: Sequence[str] = ()
        if report.power is not None:
            notes = self._show_power(report.power, report.curve)
        elif report.ripple is not None:
            for facts, ripple in zip(self.ripple_facts, report.ripple, strict=True):
                _show_ripple(facts, ripple)
        elif report.switching is not None:
            _show_switching(self.switching_facts, report.switching)
            notes = report.switching.notes
        set_role(self.notes, "")
        self.notes.setText("  ".join(notes))
        self.notes.setVisible(bool(notes))

    def _show_power(self, p: PowerResult, curve: tuple[np.ndarray, np.ndarray]) -> list[str]:
        self.power_facts.show_values(
            {
                "active": format_si(p.active, "W"),
                "apparent": format_si(p.apparent, "VA"),
                "reactive": format_si(p.reactive, "var"),
                "nonactive": format_si(p.nonactive, "VA"),
                "power_factor": _plain(p.power_factor, 3),
                "displacement": _plain(p.displacement_factor, 3),
                "phase": f"{_plain(p.phase, 1)}°",
                "frequency": format_si(p.frequency, "Hz", 5),
                "v_rms": format_si(p.v_rms, "V"),
                "i_rms": format_si(p.i_rms, "A"),
                "v_peak": format_si(p.v_peak, "V"),
                "i_peak": format_si(p.i_peak, "A"),
                "i_crest": _plain(p.i_crest, 2),
                "v_thd": f"{_plain(p.v_thd, 2)} %",
                "i_thd": f"{_plain(p.i_thd, 2)} %",
                "impedance": format_si(p.impedance, "Ω"),
                "energy": format_si(p.energy, "J"),
                "p_peak": format_si(p.p_peak, "W"),
            }
        )
        self._power_curve.setData(*curve)
        self._mean_line.setPos(p.active if math.isfinite(p.active) else 0.0)
        self._mean_line.show()
        self.power_plot.set_caption(f"p(t), mean {format_si(p.active, 'W', 3)}")
        self.harmonics_plot.show_rows(p.harmonics)
        self.harmonics.show(
            [harmonic_cells(row) for row in p.harmonics],
            ["" if row.passed else "error" for row in p.harmonics],
        )
        self._show_verdict(p)
        self._show_balance(p)
        # The limits interest only those who look at the harmonics.
        return (
            p.notes
            if self.view == "harmonics"
            else [n for n in p.notes if "limit" not in n and "Class" not in n]
        )

    def _show_verdict(self, p: PowerResult) -> None:
        passed = p.harmonics_passed
        self.verdict.show_state("none" if passed is None else "pass" if passed else "fail")
        failed = [str(row.order) for row in p.harmonics if not row.passed]
        if passed is None:
            text = "No limit applies." if p.harmonics else "No complete period found."
        elif passed:
            text = f"All harmonic currents are below the limits of class {p.iec_class}."
        else:
            text = f"Above the limit of class {p.iec_class}: order {', '.join(failed[:8])}"
            text += "\N{HORIZONTAL ELLIPSIS}" if len(failed) > 8 else ""
        self.verdict_text.setText(text)

    def _hold_input(self) -> None:
        power = self._report.power if self._report else None
        if power is not None and math.isfinite(power.active):
            self._input_power = power.active
            self._show_balance(power)

    def _show_balance(self, p: PowerResult | None) -> None:
        if not math.isfinite(self._input_power):
            self.balance.setText("No input power stored.")
            return
        if p is None:
            self.balance.setText(f"Input {format_si(abs(self._input_power), 'W')}")
            return
        percent, loss = efficiency(self._input_power, p)
        self.balance.setText(
            f"Input {format_si(abs(self._input_power), 'W')}, now {format_si(abs(p.active), 'W')}: "
            f"efficiency {_plain(percent, 1)} %, loss {format_si(loss, 'W')}"
        )


def _plain(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}" if math.isfinite(value) else "---"


def _show_ripple(facts: Facts, r: RippleResult) -> None:
    facts.show_values(
        {
            "dc": format_si(r.dc, r.unit),
            "ripple": format_si(r.ripple, r.unit),
            "percent": f"{_plain(r.percent, 2)} %",
            "pp": format_si(r.peak_to_peak, r.unit),
            "rms": format_si(r.rms, r.unit),
            "frequency": format_si(r.frequency, "Hz"),
        }
    )


def _show_switching(facts: Facts, r: SwitchingResult) -> None:
    facts.show_values(
        {
            "frequency": format_si(r.frequency, "Hz"),
            "v_off": format_si(r.v_off, "V"),
            "i_on": format_si(r.i_on, "A"),
            "e_on": format_si(r.turn_on.mean_energy, "J"),
            "t_on": format_si(r.turn_on.mean_duration, "s"),
            "p_on": format_si(float(np.max(r.turn_on.peak_power, initial=-math.inf)), "W"),
            "e_off": format_si(r.turn_off.mean_energy, "J"),
            "t_off": format_si(r.turn_off.mean_duration, "s"),
            "p_off": format_si(float(np.max(r.turn_off.peak_power, initial=-math.inf)), "W"),
            "p_sw": format_si(r.switching_loss, "W"),
            "p_con": format_si(r.conduction_loss, "W"),
            "p_total": format_si(r.total_loss, "W"),
        }
    )


def _page(content: QWidget, *, stretch: bool = False) -> QWidget:
    """Tab page with a gap below the tabs."""
    page = QWidget()
    column = QVBoxLayout(page)
    column.setContentsMargins(0, 8, 0, 0)
    column.addWidget(content, 0 if stretch else 1)
    if stretch:
        column.addStretch(1)
    return page
