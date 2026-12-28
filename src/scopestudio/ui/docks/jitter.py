# SPDX-License-Identifier: GPL-3.0-or-later
"""Jitter statistics and eye diagram of a clock or data signal."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import QCheckBox, QLabel, QStackedWidget, QVBoxLayout, QWidget

from scopestudio.core.types import JitterSettings, Trace
from scopestudio.core.units import format_si
from scopestudio.dsp.interpolation import decimate_minmax, interleave_minmax
from scopestudio.dsp.jitter import (
    DualDirac,
    EyeResult,
    JitterResult,
    cycle_to_cycle,
    dual_dirac,
    eye_diagram,
    find_edges,
    half_period,
    jitter_spectrum,
    period_jitter,
    tie,
)
from scopestudio.dsp.mask import eye_mask
from scopestudio.dsp.persistence import PALETTES
from scopestudio.instrument import AnalysisResult
from scopestudio.ui import theme
from scopestudio.ui.docks.common import (
    AdaptiveSplitter,
    AnalysisPlot,
    Facts,
    LatestJob,
    SidebarPanel,
    TraceCombo,
    VerticalScroll,
    is_low,
    trace_problem,
)
from scopestudio.ui.state import AppState
from scopestudio.ui.widgets import (
    ComboBox,
    NumberField,
    set_role,
)

KINDS = (
    ("tie", "Time interval error (TIE)"),
    ("period", "Period jitter"),
    ("cycle", "Cycle-to-cycle jitter"),
    ("half", "Half-period jitter"),
    ("eye", "Eye diagram"),
)
#: Edge intervals that scatter more than this belong to data, not to a clock.
_CLOCK_SPREAD = 0.2
_CURVE_POINTS = 1500
_BINS = 80


# --------------------------------------------------------------------------------------
# Evaluation, on a worker thread
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EyeMaskSize:
    """Hexagon in the middle of the eye, as fractions of the unit interval and of the amplitude."""

    width: float
    height: float


@dataclass
class JitterReport:
    result: JitterResult | None = None
    dirac: DualDirac | None = None
    spectrum: tuple[np.ndarray, np.ndarray] = (np.empty(0), np.empty(0))
    trend: tuple[np.ndarray, np.ndarray] = (np.empty(0), np.empty(0))
    histogram: tuple[np.ndarray, np.ndarray] = (np.empty(0), np.empty(0))
    eye: EyeResult | None = None
    polygon: np.ndarray | None = None  # of the eye mask, in (UI, units)
    hits: int = 0
    note: str = ""
    doubtful: bool = False  # the note is a warning


def analyse(trace: Trace, s: JitterSettings, pll_hz: float, mask: EyeMaskSize | None) -> JitterReport:
    """Everything the panel shows for one trace."""
    interval = s.unit_interval_s if s.unit_interval_s > 0 else None
    if s.kind == "eye":
        return _eye_report(trace, interval, mask)
    position, rising = find_edges(trace.y)
    times = trace.t0 + position * trace.dt
    ups = times[rising]
    if len(ups) < 3:
        text = "Too few edges. Choose a slower timebase so that many periods are recorded."
        return JitterReport(note=text, doubtful=True)
    periods = np.diff(ups)
    is_data = bool(periods.std() > _CLOCK_SPREAD * periods.mean())
    if s.kind == "period":
        result, note = period_jitter(ups), "Every period between rising edges."
    elif s.kind == "cycle":
        result, note = cycle_to_cycle(ups), "Difference between neighbouring periods."
    elif s.kind == "half":
        result, note = half_period(times), "Time from every edge to the next one."
    elif is_data:
        result = tie(times, interval, pll_hz=pll_hz)
        note = "Data signal: all edges against the recovered bit clock."
    else:
        result, note = tie(ups, interval, pll_hz=pll_hz), "Clock signal: rising edges against an ideal clock."
    report = _jitter_report(result, note)
    if is_data and s.kind != "tie":
        report.note = "This is not a clock: its periods differ widely. Use TIE or the eye diagram for data."
        report.doubtful = True
    return report


def _jitter_report(result: JitterResult, note: str) -> JitterReport:
    report = JitterReport(result=result, note=note)
    if result.count:
        report.dirac = dual_dirac(result.values)
        report.trend = _reduced(result.times, result.values)
        report.histogram = result.histogram(_BINS)
    if result.count >= 16 and result.period > 0:
        spectrum = jitter_spectrum(result)
        report.spectrum = _reduced(spectrum.freq[1:], spectrum.rms[1:])
    return report


def _reduced(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(y) <= 2 * _CURVE_POINTS:
        return x, y
    index, low, high = decimate_minmax(y, _CURVE_POINTS)
    return interleave_minmax(x[index], low, high)


def _eye_report(trace: Trace, interval: float | None, mask: EyeMaskSize | None) -> JitterReport:
    eye = eye_diagram(trace, interval, width=480, height=240)
    note = eye.message or "Samples folded onto the recovered bit clock."
    report = JitterReport(eye=eye, note=note, doubtful=bool(eye.message))
    if mask is not None and math.isfinite(eye.amplitude) and eye.amplitude > 0:
        report.polygon = eye_mask(mask.width, mask.height, eye.level_one, eye.level_zero).polygons[0]
        report.hits = eye.mask_hits(report.polygon)
    return report


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------


class HistogramPlot(AnalysisPlot):
    """Distribution of the values as bars."""

    def __init__(self) -> None:
        self._bars = None
        super().__init__("s", "", "Histogram", "How often each value occurs in this record")
        self._bars = pg.BarGraphItem(x=[], height=[], width=1.0)
        self.item.addItem(self._bars)
        self._counts, self._edges = np.empty(0), np.empty(0)
        self._key = "CH1"
        self.set_hover(self._describe)
        self.restyle(theme.current())

    def restyle(self, t: theme.Theme) -> None:
        super().restyle(t)
        if self._bars is not None:
            self._bars.setOpts(brush=pg.mkBrush(theme.trace_color(None, self._key, t)), pen=None)

    def show_counts(self, counts: np.ndarray, edges: np.ndarray, key: str) -> None:
        self._counts, self._edges = counts, edges
        if key != self._key:
            self._key = key
            self.restyle(theme.current())
        if not len(counts):
            self._bars.setOpts(x=[], height=[], width=1.0)
            return
        width = edges[1] - edges[0]
        self._bars.setOpts(x=edges[:-1] + width / 2, height=counts, width=width)

    def _describe(self, x: float) -> str:
        k = int(np.searchsorted(self._edges, x, side="right")) - 1
        if not 0 <= k < len(self._counts):
            return ""
        return f"{format_si(self._edges[k], 's', 3)}: {self._counts[k]:.0f}"


class EyePlot(AnalysisPlot):
    """Density of the folded signal over two unit intervals; 0 s is the middle of the eye."""

    def __init__(self) -> None:
        self._image = None
        super().__init__("s", "V", "Eye diagram", "Brighter: the signal passes here more often")
        self._image = pg.ImageItem(axisOrder="row-major")
        self._image.setZValue(-10)
        self.item.addItem(self._image)
        self.item.vb.setDefaultPadding(0.0)
        self._mask = pg.PlotCurveItem()
        self.item.addItem(self._mask)
        self._levels = [pg.InfiniteLine(angle=0) for _ in range(2)]
        for line in self._levels:
            self.item.addItem(line, ignoreBounds=True)
        self.restyle(theme.current())

    def restyle(self, t: theme.Theme) -> None:
        super().restyle(t)
        if self._image is not None:
            self._mask.setPen(pg.mkPen(t.warn, width=2))
            for line in self._levels:
                line.setPen(pg.mkPen(t.cursor, style=Qt.PenStyle.DashLine))

    def show_eye(self, eye: EyeResult | None, polygon: np.ndarray | None, palette: str) -> None:
        if eye is None or not eye.ui > 0:
            self._image.clear()
            self._mask.setData([], [])
            for line in self._levels:
                line.hide()
            return
        self.set_y_unit(eye.unit)
        self._image.setImage(density_image(eye.density, palette)[::-1], autoLevels=False)
        self._image.setRect(QRectF(-eye.ui, eye.y_min, 2 * eye.ui, eye.y_max - eye.y_min))
        for line, level in zip(self._levels, (eye.level_one, eye.level_zero), strict=True):
            line.setVisible(math.isfinite(level))
            if math.isfinite(level):
                line.setPos(level)
        if polygon is None:
            self._mask.setData([], [])
        else:
            closed = np.vstack([polygon, polygon[:1]])
            self._mask.setData((closed[:, 0] - 1) * eye.ui, closed[:, 1])


def density_image(density: np.ndarray, palette: str) -> np.ndarray:
    """RGBA image of hit counts on a logarithmic scale, transparent where nothing was hit."""
    table = PALETTES.get(palette, PALETTES["heat"])
    level = np.log1p(density)
    peak = float(level.max(initial=0.0))
    index = (level * (255 / peak if peak > 0 else 0.0)).astype(np.uint8)
    image = table[index]
    image[density <= 0, 3] = 0
    return image


# --------------------------------------------------------------------------------------
# Panel
# --------------------------------------------------------------------------------------

_JITTER_FACTS = (
    ("rms", "RMS", "Standard deviation, the usual meaning of RMS jitter"),
    ("pk_pk", "Peak-peak", "Largest minus smallest value; grows with the length of the record"),
    ("mean", "Mean", "Mean value; 0 for TIE"),
    ("count", "Values", "Number of values in this record"),
    ("period", "Period", "Mean period, or the unit interval of a data signal"),
    ("frequency", "Rate", "Clock frequency or bit rate"),
    ("minimum", "Minimum", "Smallest value"),
    ("maximum", "Maximum", "Largest value"),
    ("rj", "Random RJ", "Random part (sigma), dual-Dirac model; needs 1000 values"),
    ("dj", "Determin. DJ", "Deterministic part (peak-peak), dual-Dirac model; needs 1000 values"),
    ("tj", "Total TJ", "Extrapolated peak-peak jitter at a bit error ratio of 1e-12; needs 1000 values"),
    ("dt", "Sampling", "Sample interval. Edges are interpolated between samples"),
)
_EYE_FACTS = (
    ("rate", "Bit rate", "From the recovered bit clock"),
    ("ui", "Unit interval", "Duration of one bit"),
    ("height", "Eye height", "Between the 3 sigma limits of both levels"),
    ("width", "Eye width", "Unit interval minus 6 sigma of the crossing"),
    ("q", "Q factor", "Amplitude over the noise of both levels"),
    ("ber", "Bit error ratio", "Estimated from the Q factor; an extrapolation"),
    ("amplitude", "Amplitude", "Level one minus level zero"),
    ("one", "Level one", "Mean of the upper level in the middle of the eye"),
    ("zero", "Level zero", "Mean of the lower level in the middle of the eye"),
    ("crossing", "Crossing", "Height of the crossing point relative to the amplitude; ideal 50 %"),
    ("jitter_rms", "Jitter RMS", "All crossings against the recovered clock"),
    ("jitter_pp", "Jitter pk-pk", "All crossings against the recovered clock"),
    ("rise", "Rise time", "20 % to 80 %, median"),
    ("fall", "Fall time", "80 % to 20 %, median"),
    ("dcd", "Duty distortion", "Time between the mean rising and falling crossing"),
    ("opening", "Inner opening", "Between the innermost samples in the middle of the eye"),
    ("bits", "Bits", "Unit intervals in this record"),
    ("hits", "Mask hits", "Samples inside the mask; 0 = passed"),
)


class JitterPanel(SidebarPanel):
    """Jitter statistics with trend, histogram and spectrum, or an eye diagram."""

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(state, parent)
        self._report: JitterReport | None = None
        self._job = LatestJob(state, self, rest_ms=100)
        self._build_sidebar()
        self._build_main()
        for prefix in ("jitter", "ch1", "ch2"):
            state.watch(prefix, self._sync, now=False)
        self._sync()

    # -- building ----------------------------------------------------------------------

    def _build_sidebar(self) -> None:
        section = self.section("Measurement")
        self.source = TraceCombo(self.state, "Trace to analyse")
        section.add("Source", self.state.bind(self.source, "jitter.source"))
        self.kind = ComboBox(KINDS)
        self.kind.setToolTip("What to measure. TIE and the eye diagram also work for data signals")
        self.state.bind(self.kind, "jitter.kind")
        section.add("Analysis", self.kind)
        self.rate = NumberField("Hz", 0.0, 24e6, special={0.0: "Automatic"})
        self.rate.setToolTip("Nominal clock or bit rate (0 to 24 MHz); 0 = recover it from the edges")
        self.rate.valueChanged.connect(
            lambda rate: self.state.set("jitter.unit_interval_s", 1 / rate if rate > 0 else 0.0)
        )
        section.add("Bit or clock rate", self.rate)
        self.loop = NumberField("Hz", 0.0, 1e6, special={0.0: "Off"})
        self.loop.setToolTip(
            "Let the ideal clock follow slow drift like a receiver with this loop bandwidth (0 to 1 MHz).\n"
            "Only the faster jitter remains. Off = clock of constant frequency"
        )
        self.loop.setValue(self.state.preference("jitter/loop_hz", 0.0))
        self.loop.valueChanged.connect(self._remember("jitter/loop_hz"))
        section.add("Track drift", self.loop)

        self.mask_section = self.section("Eye mask")
        self.mask_on = QCheckBox()
        self.mask_on.setToolTip("Draw a hexagon in the middle of the eye and count the samples inside")
        self.mask_on.setChecked(self.state.preference("jitter/eye_mask", False))
        self.mask_on.clicked.connect(self._remember("jitter/eye_mask"))
        self.mask_section.add("Check mask", self.mask_on)
        self.mask_width, self.mask_height = (NumberField("%", 5.0, 100.0, step=5.0) for _ in range(2))
        for field, key, name, what in (
            (self.mask_width, "jitter/eye_mask_width", "Width", "the unit interval"),
            (self.mask_height, "jitter/eye_mask_height", "Height", "the amplitude"),
        ):
            field.setValue(self.state.preference(key, 50.0))
            field.setToolTip(f"{name} of the mask, 5 to 100 % of {what}")
            field.valueChanged.connect(self._remember(key))
            self.mask_section.add(name, field)

    def _remember(self, key: str) -> Callable[[object], None]:
        """Slot that stores a choice which is not part of the instrument settings."""

        def store(value: object) -> None:
            self.state.preferences.setValue(key, value)
            self.evaluate()

        return store

    def _build_main(self) -> None:
        self.facts = Facts(_JITTER_FACTS, sample="-000.00 MHz")
        self.trend = AnalysisPlot("s", "s", "Trend", "Every value over the time at which it was measured")
        self.histogram = HistogramPlot()
        self.spectrum = AnalysisPlot(
            "Hz", "s", "Jitter spectrum", "RMS jitter per line; a periodic disturbance shows as a peak"
        )
        self._trend_curves = {key: self.trend.dense_curve(key) for key in ("CH1", "CH2", "MATH1", "REF1")}
        self._spectrum_curve = self.spectrum.dense_curve("MATH1")
        jitter_page = QWidget()
        column = QVBoxLayout(jitter_page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        column.addWidget(self.facts)
        column.addWidget(AdaptiveSplitter((self.trend, 1), (self.histogram, 1), (self.spectrum, 1)), 1)

        self.eye = EyePlot()
        self.eye_facts = Facts(_EYE_FACTS, sample="-000.0 kbit/s")
        eye_page = AdaptiveSplitter((self.eye, 1), (VerticalScroll(self.eye_facts), 1))

        self.pages = QStackedWidget()
        self.pages.addWidget(jitter_page)
        self.pages.addWidget(eye_page)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.main_layout.addWidget(self.pages, 1)
        self.main_layout.addWidget(self.note)

    # -- settings ----------------------------------------------------------------------

    def _sync(self, *_: object) -> None:
        s = self.state.settings
        self.rate.setValue(1 / s.jitter.unit_interval_s if s.jitter.unit_interval_s > 0 else 0.0)
        is_eye = s.jitter.kind == "eye"
        self.pages.setCurrentIndex(1 if is_eye else 0)
        self.mask_section.setVisible(is_eye)
        self.loop.setEnabled(s.jitter.kind == "tie")
        self.evaluate()

    # -- results -----------------------------------------------------------------------

    def show_result(self, result: AnalysisResult) -> None:
        self.evaluate()

    def evaluate(self) -> None:
        """Analyse the newest trace with the present settings."""
        result = self.state.latest
        if result is None or not self.isVisible():
            return
        s = self.state.settings
        trace = result.frame.traces.get(s.jitter.source)
        if problem := trace_problem(self.state, s.jitter.source, trace):
            self._show_report(JitterReport(note=problem))
            self._show_note(problem, "error")
            return
        mask = None
        if self.mask_on.isChecked():
            mask = EyeMaskSize(self.mask_width.value() / 100, self.mask_height.value() / 100)
        settings = JitterSettings(s.jitter.source, s.jitter.kind, s.jitter.unit_interval_s)
        self._sampling = trace.dt
        self._job.submit(
            partial(analyse, trace, settings, self.loop.value(), mask), self._show_report, self._failed
        )

    def _failed(self, error: Exception) -> None:
        self._show_report(JitterReport())
        self._show_note(f"The analysis failed: {error}", "error")

    def _show_report(self, report: JitterReport) -> None:
        self._report = report
        self._show_note(report.note, "warn" if report.doubtful else "dim")
        if report.eye is not None:
            self.eye.show_eye(report.eye, report.polygon, self.state.settings.display.color_grade)
            self.eye.set_message(report.eye.message if not report.eye.ui > 0 else "")
            self.eye_facts.show_values(eye_values(report))
            self.eye_facts.mark("hits", "error" if report.hits else "")
        elif self.pages.currentIndex() == 1:
            self.eye.show_eye(None, None, "")
            self.eye_facts.clear()
        else:
            self._show_jitter(report)

    def _show_note(self, text: str, role: str) -> None:
        set_role(self.note, role)
        self.note.setText(text)
        # In a low dock the plots need the line more than a mere remark does.
        self.note.setHidden(role == "dim" and is_low(self))

    def _show_jitter(self, report: JitterReport) -> None:
        key = self.state.settings.jitter.source
        key = key if key in self._trend_curves else f"{key[:-1]}1"
        for name, curve in self._trend_curves.items():
            curve.setData(*(report.trend if name == key else (np.empty(0), np.empty(0))))
        self.histogram.show_counts(*report.histogram, key)
        for plot, values in ((self.trend, report.trend[0]), (self.histogram, report.histogram[0])):
            plot.set_message("" if len(values) else "No values")
        self._spectrum_curve.setData(*report.spectrum)
        self.spectrum.set_message("" if len(report.spectrum[0]) else "Needs 16 values")
        if report.result is None or not report.result.count:
            self.facts.clear()
        else:
            self.facts.show_values(jitter_values(report.result, report.dirac, self._sampling))


def jitter_values(r: JitterResult, dirac: DualDirac | None, sampling: float) -> dict[str, str]:
    def seconds(value: float) -> str:
        return format_si(value, "s")

    return {
        "rms": seconds(r.rms),
        "pk_pk": seconds(r.pk_pk),
        "mean": seconds(r.mean if abs(r.mean) > 1e-6 * r.pk_pk else 0.0),
        "count": f"{r.count:,}",
        "period": seconds(r.period),
        "frequency": format_si(r.frequency, "Hz", 5),
        "minimum": seconds(r.minimum),
        "maximum": seconds(r.maximum),
        "rj": seconds(dirac.rj_rms if dirac else math.nan),
        "dj": seconds(dirac.dj_pp if dirac else math.nan),
        "tj": seconds(dirac.tj_pp if dirac else math.nan),
        "dt": seconds(sampling),
    }


def eye_values(report: JitterReport) -> dict[str, str]:
    e = report.eye
    has_mask = report.polygon is not None
    return {
        "rate": format_si(e.bit_rate, "bit/s"),
        "ui": format_si(e.ui, "s"),
        "height": format_si(e.height, e.unit),
        "width": format_si(e.width, "s"),
        "q": "no noise" if math.isinf(e.q_factor) else _number(e.q_factor, "{:.1f}"),
        "ber": "< 1e-15" if e.ber < 1e-15 else _number(e.ber, "{:.1e}"),
        "amplitude": format_si(e.amplitude, e.unit),
        "one": format_si(e.level_one, e.unit),
        "zero": format_si(e.level_zero, e.unit),
        "crossing": _number(e.crossing_percent, "{:.1f} %"),
        "jitter_rms": format_si(e.jitter_rms, "s"),
        "jitter_pp": format_si(e.jitter_pp, "s"),
        "rise": format_si(e.rise_time, "s"),
        "fall": format_si(e.fall_time, "s"),
        "dcd": format_si(e.duty_cycle_distortion, "s"),
        "opening": format_si(e.opening, e.unit),
        "bits": f"{e.bits:,}",
        "hits": f"{report.hits:,}" if has_mask else "no mask",
    }


def _number(value: float, pattern: str) -> str:
    return pattern.format(value) if math.isfinite(value) else "---"
