# SPDX-License-Identifier: GPL-3.0-or-later
"""PDF reports: waveform, measurements, settings, spectrum, decoded data and notes.

All graphics are vectors.  Text is set in an embedded TrueType font, so that signs like µ, Ω
and ± and Greek or Cyrillic notes look the same everywhere: on Windows Segoe UI or Arial,
elsewhere DejaVu Sans, and as a last resort Bitstream Vera, which is part of ReportLab.
Characters that the main font lacks are taken from other installed fonts.
"""

from __future__ import annotations

import itertools
import logging
import math
import os
import time
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

import numpy as np
from reportlab.lib.colors import Color, HexColor, white
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFError, TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    CondPageBreak,
    Flowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .. import APP_NAME, __version__
from ..core.types import (
    CHANNELS,
    H_DIVS,
    V_DIVS,
    Frame,
    Interpolation,
    ScopeSettings,
    SpectrumSettings,
    Trace,
)
from ..core.units import format_compact, format_si, si_exponent, si_prefix
from ..decoders.base import Annotation
from ..dsp.interpolation import decimate_window, sinc_resample
from .exporters import MeasurementRow, annotations_between, describe_frame, describe_settings
from .paths import FileError, atomic_path

if TYPE_CHECKING:
    from ..dsp.spectrum import SpectralQuality, Spectrum

log = logging.getLogger(__name__)

PAPERS = {"A4": A4, "Letter": letter}

#: Trace colours that keep enough contrast on white paper; the same as in the print theme.
COLORS = {
    "CH1": "#9A5B00", "CH2": "#004E8C", "MATH1": "#A21CAF", "MATH2": "#C2410C", "MATH3": "#15803D",
    "MATH4": "#BE185D", "REF1": "#475569", "REF2": "#4D5D3A", "REF3": "#5B4A82", "REF4": "#7C5A33",
}  # fmt: skip
_INK = HexColor("#17202C")
_DIM = HexColor("#5B6879")
_RULE = HexColor("#C9D1DC")
_GRID = HexColor("#D9DEE6")
_AXIS = HexColor("#9AA7B8")
_SHADE = HexColor("#F1F4F8")
_ACCENT = HexColor("#0B4F8A")
_ERROR = HexColor("#B00000")
_TRIGGER = HexColor("#C2410C")
_LINE = 0.8  # points
_MARGIN = 16 * mm
_PADDING = 6.0  # points between margin and content, fixed in SimpleDocTemplate
_MINUS = "\N{MINUS SIGN}"
_TICK_LENGTH = 9  # characters that fit between two lines of the graticule


@dataclass
class ReportData:
    """Content of a report.  Everything but the frame may be left out."""

    frame: Frame
    title: str = "Oscilloscope measurement"
    author: str = ""
    device: str = ""
    facts: Sequence[tuple[str, str]] = ()  # further lines of the title block, e.g. the test object
    notes: str = ""
    settings: ScopeSettings | None = None  # default: those stored in the frame
    traces: Sequence[str] | None = None  # default: all
    time_range: tuple[float, float] | None = None  # default: what the screen showed
    measurements: Sequence[MeasurementRow] = ()
    spectra: Mapping[str, Spectrum] = field(default_factory=dict)
    quality: Mapping[str, SpectralQuality] = field(default_factory=dict)
    annotations: Mapping[str, Sequence[Annotation]] = field(default_factory=dict)  # decoder name -> data
    max_annotations: int = 500  # rows of the table of decoded data
    paper: str = "A4"  # A4 | Letter


def create_report(path: str | os.PathLike[str], data: ReportData) -> Path:
    """Write ``data`` as PDF and return the path, with ``.pdf`` added if it had no suffix.

    Raises FileError if there is nothing to show or the file cannot be written.
    """
    path = Path(path)
    path = path if path.suffix else path.with_suffix(".pdf")
    keys = (
        list(data.frame.traces) if data.traces is None else [k for k in data.traces if k in data.frame.traces]
    )
    traces = {k: data.frame.traces[k] for k in keys if len(data.frame.traces[k].y)}
    if not traces:
        raise FileError("There is no waveform for the report.")
    if data.paper not in PAPERS:
        raise FileError(f"Unknown paper size {data.paper!r}.")
    settings = data.settings or data.frame.settings
    with atomic_path(path) as temporary:
        document = SimpleDocTemplate(
            str(temporary),
            pagesize=PAPERS[data.paper],
            leftMargin=_MARGIN - _PADDING,
            rightMargin=_MARGIN - _PADDING,
            topMargin=14 * mm,
            bottomMargin=16 * mm,
            title=data.title,
            author=data.author,
            subject="Oscilloscope measurement",
            creator=f"{APP_NAME} {__version__}",
        )
        story = _Story(document.width - 2 * _PADDING).build(data, traces, settings)
        document.build(story, canvasmaker=_NumberedCanvas)
    return path


# --------------------------------------------------------------------------------------
# Fonts
# --------------------------------------------------------------------------------------


def _font_files() -> tuple[list[tuple[str, str]], list[str]]:
    """Candidates for (regular, bold) in order of preference, and fonts for missing characters."""
    if os.name == "nt":
        folder = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "Fonts")
        pairs = [
            ("segoeui.ttf", "segoeuib.ttf"),
            ("arial.ttf", "arialbd.ttf"),
            ("tahoma.ttf", "tahomabd.ttf"),
        ]
        extra = ["arial.ttf", "seguisym.ttf", "msyh.ttc", "msgothic.ttc", "malgun.ttf", "simsun.ttc"]
        families = [(os.path.join(folder, a), os.path.join(folder, b)) for a, b in pairs]
        others = [os.path.join(folder, name) for name in extra]
    else:
        folders = (
            "/usr/share/fonts/truetype/dejavu",
            "/usr/share/fonts/TTF",
            "/usr/share/fonts/dejavu-sans-fonts",
        )
        families = [(f"{folder}/DejaVuSans.ttf", f"{folder}/DejaVuSans-Bold.ttf") for folder in folders]
        others = ["/usr/share/fonts/truetype/freefont/FreeSans.ttf"]
    return [*families, ("Vera.ttf", "VeraBd.ttf")], others  # ReportLab finds its own fonts by name


#: Replacements for characters that no available font has.
_SUBSTITUTES = {
    "\N{GREEK SMALL LETTER MU}": "\N{MICRO SIGN}", "\N{OHM SIGN}": "\N{GREEK CAPITAL LETTER OMEGA}",
    "\N{GREEK CAPITAL LETTER OMEGA}": "Ohm", "\N{GREEK CAPITAL LETTER DELTA}": "\N{INCREMENT}",
    "\N{INCREMENT}": "d", "\N{GREEK SMALL LETTER SIGMA}": "sigma", "\N{GREEK SMALL LETTER PHI}": "phi",
    "\N{SQUARE ROOT}": "sqrt", "\N{RIGHTWARDS ARROW}": "->", "\N{LEFTWARDS ARROW}": "<-",
    "\N{MINUS SIGN}": "-", "\N{LESS-THAN OR EQUAL TO}": "<=", "\N{GREATER-THAN OR EQUAL TO}": ">=",
    "\N{INFINITY}": "inf", "\N{ALMOST EQUAL TO}": "~",
}  # fmt: skip


class Fonts:
    """The fonts of a report: a regular and a bold face, and fallbacks for single characters."""

    def __init__(self, families: Sequence[tuple[str, str]], others: Sequence[str]) -> None:
        self.regular = self.bold = ""
        self._glyphs: dict[str, Any] = {}  # font name -> characters it has
        self._others = list(others)
        for index, (regular, bold) in enumerate(families):
            name = f"Report{index}"
            if self._load(name, regular):
                self.regular = name
                self.bold = f"{name}-Bold" if self._load(f"{name}-Bold", bold) else name
                break
        if not self.regular:
            log.warning("no TrueType font was found, special characters will be spelled out")
            self.regular, self.bold = "Helvetica", "Helvetica-Bold"
            latin = {ord(bytes([i]).decode("cp1252", "ignore") or " ") for i in range(32, 256)}
            self._glyphs = dict.fromkeys((self.regular, self.bold), latin)

    def _load(self, name: str, file: str) -> bool:
        try:
            font = TTFont(name, file)
            pdfmetrics.registerFont(font)
        except (TTFError, OSError, ValueError, KeyError, IndexError) as error:
            log.debug("font %s cannot be used: %s", file, error)
            return False
        self._glyphs[name] = font.face.charToGlyph
        return True

    def _font_for(self, char: str, main: str) -> str | None:
        """Name of a font that has ``char``; loads further fonts only when they are needed."""
        code = ord(char)
        if code in self._glyphs[main]:
            return main
        for name, glyphs in self._glyphs.items():
            if name.startswith("Extra") and code in glyphs:
                return name
        while self._others:
            name = f"Extra{len(self._glyphs)}"
            if self._load(name, self._others.pop(0)) and code in self._glyphs[name]:
                return name
        return None

    def runs(self, text: str, bold: bool = False) -> Iterator[tuple[str, str]]:
        """``(font name, text)`` for stretches of characters that share a font."""
        main = self.bold if bold else self.regular
        font, start, clean = main, 0, []
        pieces: list[tuple[str, str]] = []
        for char in self._printable(text):
            wanted = self._font_for(char, main)
            if wanted is None:
                char, wanted = self._spell(char, main), main
            pieces.append((wanted, char))
        for font_name, char in pieces:
            if font_name != font and clean[start:]:
                yield font, "".join(clean[start:])
                start = len(clean)
            font = font_name
            clean.append(char)
        if clean[start:]:
            yield font, "".join(clean[start:])

    @staticmethod
    def _printable(text: str) -> str:
        return "".join(c if unicodedata.category(c) not in ("Cc", "Cs", "Cn", "Co") else " " for c in text)

    def _spell(self, char: str, main: str) -> str:
        """Next best text for a character that no font has."""
        for _ in range(3):
            char = _SUBSTITUTES.get(char, "")
            if char and all(ord(c) in self._glyphs[main] for c in char):
                return char
            if len(char) != 1:
                break
        return "?"

    def markup(self, text: str, bold: bool = False) -> str:
        """``text`` escaped for a ReportLab paragraph."""
        main = self.bold if bold else self.regular
        return "".join(
            escape(part) if font == main else f'<font name="{font}">{escape(part)}</font>'
            for font, part in self.runs(text, bold)
        )

    def width(self, text: str, size: float, bold: bool = False) -> float:
        return sum(pdfmetrics.stringWidth(part, font, size) for font, part in self.runs(text, bold))

    def draw(
        self,
        canvas: Canvas,
        x: float,
        y: float,
        text: str,
        size: float,
        *,
        bold: bool = False,
        align: float = 0.0,
    ) -> None:
        """Text on the canvas; ``align`` 0 = left, 0.5 = centred, 1 = right of ``x``."""
        x -= align * self.width(text, size, bold)
        for font, part in self.runs(text, bold):
            canvas.setFont(font, size)
            canvas.drawString(x, y, part)
            x += pdfmetrics.stringWidth(part, font, size)


@lru_cache(maxsize=1)
def fonts() -> Fonts:
    return Fonts(*_font_files())


# --------------------------------------------------------------------------------------
# Page frame
# --------------------------------------------------------------------------------------


class _NumberedCanvas(Canvas):
    """Adds "page x of y", which is known only after the last page."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pages: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._pages.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        for number, state in enumerate(self._pages, 1):
            self.__dict__.update(state)
            self._footer(number, len(self._pages))
            super().showPage()
        super().save()

    def _footer(self, number: int, total: int) -> None:
        width, _ = self._pagesize
        self.saveState()
        self.setStrokeColor(_RULE)
        self.setLineWidth(0.5)
        self.line(_MARGIN, 12 * mm, width - _MARGIN, 12 * mm)
        self.setFillColor(_DIM)
        fonts().draw(self, _MARGIN, 8 * mm, f"{APP_NAME} {__version__}", 7.5)
        fonts().draw(self, width - _MARGIN, 8 * mm, f"Page {number} of {total}", 7.5, align=1)
        self.restoreState()


class _Story:
    """Builds the sequence of page elements."""

    def __init__(self, width: float) -> None:
        self.width = width
        f = fonts()
        base = {"fontName": f.regular, "textColor": _INK}
        self.title_style = ParagraphStyle("title", **{**base, "fontName": f.bold}, fontSize=18, leading=22)
        self.heading = ParagraphStyle(
            "heading",
            fontName=f.bold,
            textColor=_ACCENT,
            fontSize=11,
            leading=14,
            spaceBefore=10,
            spaceAfter=4,
        )
        self.body = ParagraphStyle("body", **base, fontSize=9, leading=12.5)
        self.cell = ParagraphStyle("cell", **base, fontSize=8, leading=10)
        self.number = ParagraphStyle("number", parent=self.cell, alignment=TA_RIGHT)
        self.name = ParagraphStyle("name", parent=self.cell, textColor=_DIM)
        self.head = ParagraphStyle("head", parent=self.cell, fontName=f.bold)
        self.head_number = ParagraphStyle("head_number", parent=self.head, alignment=TA_RIGHT)

    def build(
        self, data: ReportData, traces: dict[str, Trace], settings: ScopeSettings | None
    ) -> list[Flowable]:
        story: list[Flowable] = self._title_block(data, traces)
        # The table belongs to the picture: a stopped record may hold thousands of messages before the screen.
        window = _time_window(traces, settings, data.time_range)
        decoded = {
            name: [a for a in annotations_between(group, *window) if a.row != "bits"]
            for name, group in data.annotations.items()
        }
        annotations = [a for group in decoded.values() for a in group]
        story.append(
            _WaveformPlot(
                self.width,
                traces,
                settings,
                window,
                data.frame.triggered,
                annotations,
            )
        )
        if data.measurements:
            story += self._section("Measurements", self._measurements(data.measurements))
        if data.notes.strip():
            paragraphs = [
                Paragraph(fonts().markup(p) or "&nbsp;", self.body) for p in data.notes.splitlines()
            ]
            story += self._section("Notes", *paragraphs)
        spectra = {k: s for k, s in data.spectra.items() if len(s.freq) > 2}
        if spectra:
            content: list[Flowable] = [
                _SpectrumPlot(self.width, spectra, (settings or ScopeSettings()).spectrum)
            ]
            if data.quality:
                content += [Spacer(0, 6), self._quality(data.quality, spectra)]
            story += self._section("Spectrum", *content)
        if settings is not None:
            story += self._section("Settings", self._pairs(describe_settings(settings)))
        if annotations:
            story += self._decoded(decoded, data.max_annotations)
        return story

    def _section(self, title: str, first: Flowable, *more: Flowable) -> list[Flowable]:
        head = Paragraph(title, self.heading)
        if isinstance(first, Table):  # may be longer than a page
            return [CondPageBreak(35 * mm), head, first, *more]
        return [KeepTogether([head, first]), *more]

    def _title_block(self, data: ReportData, traces: dict[str, Trace]) -> list[Flowable]:
        f = fonts()
        facts = [("Created", _date(time.time()))]
        if data.author:
            facts.append(("Author", data.author))
        facts += data.facts
        shown = describe_frame(replace(data.frame, traces=traces), data.device)
        facts += [(name, _date(data.frame.wall_time) if name == "Acquired" else text) for name, text in shown]
        half = math.ceil(len(facts) / 2)
        left, right = facts[:half], [*facts[half:], *[("", "")] * (2 * half - len(facts))]
        rows = [
            [
                Paragraph(f.markup(text), style)
                for text, style in zip((*a, *b), (self.name, self.cell) * 2, strict=True)
            ]
            for a, b in zip(left, right, strict=True)
        ]
        table = Table(rows, colWidths=[w * self.width for w in (0.14, 0.36, 0.16, 0.34)])
        table.setStyle(
            TableStyle(
                [
                    ("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 1),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 1), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )  # fmt: skip
        return [
            Paragraph(f.markup(data.title, bold=True), self.title_style),
            Spacer(0, 3),
            _Rule(self.width),
            Spacer(0, 5),
            table,
            Spacer(0, 8),
        ]

    def _pairs(self, rows: Sequence[tuple[str, str]]) -> Table:
        f = fonts()
        cells = [[Paragraph(f.markup(a), self.name), Paragraph(f.markup(b), self.cell)] for a, b in rows]
        table = Table(cells, colWidths=[0.24 * self.width, 0.76 * self.width])
        table.setStyle(
            TableStyle(
                [
                    ("LINEBELOW", (0, 0), (-1, -1), 0.4, _RULE), ("LEFTPADDING", (0, 0), (-1, -1), 2),
                    ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )  # fmt: skip
        return table

    def _grid(self, header: Sequence[str], rows: Sequence[Sequence[str]], widths: Sequence[float], numbers: set[int]) -> Table:  # fmt: skip
        """Table with a shaded header that repeats on every page; ``numbers`` are right-aligned columns."""
        f = fonts()
        head = [
            Paragraph(f.markup(h, bold=True), self.head_number if i in numbers else self.head)
            for i, h in enumerate(header)
        ]
        cells = [
            [Paragraph(f.markup(c), self.number if i in numbers else self.cell) for i, c in enumerate(row)]
            for row in rows
        ]
        total = sum(widths)
        table = Table([head, *cells], colWidths=[w / total * self.width for w in widths], repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), _SHADE), ("LINEBELOW", (0, 0), (-1, 0), 0.8, _AXIS),
                    ("LINEBELOW", (0, 1), (-1, -1), 0.4, _RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )  # fmt: skip
        return table

    def _measurements(self, rows: Sequence[MeasurementRow]) -> Table:
        statistics = any(r.count > 1 for r in rows)
        header = ["Measurement", "Source", "Value"]
        cells = [[r.label, r.source, _value(r.value, r.unit)] for r in rows]
        if not statistics:
            return self._grid(header, cells, [3, 2, 2], {2})
        for row, r in zip(cells, rows, strict=True):
            some = r.count > 0
            row += [_value(v, r.unit) if some else "" for v in (r.mean, r.minimum, r.maximum, r.std)]
            row.append(str(r.count) if some else "")
        header += ["Mean", "Minimum", "Maximum", "Std. dev.", "Count"]
        return self._grid(header, cells, [2.6, 1.7, 1.7, 1.7, 1.7, 1.7, 1.7, 1.0], {2, 3, 4, 5, 6, 7})

    def _quality(self, quality: Mapping[str, SpectralQuality], spectra: Mapping[str, Spectrum]) -> Table:
        header = ["Trace", "Fundamental", "RMS", "THD", "THD+N", "SNR", "SINAD", "SFDR", "ENOB"]
        rows = [
            [
                key, _value(q.fundamental_hz, "Hz", 6), _value(q.fundamental_rms, spectra[key].unit if key in spectra else ""), _value(q.thd_db, "dB"),
                _value(q.thd_n_db, "dB"), _value(q.snr_db, "dB"), _value(q.sinad_db, "dB"),
                _value(q.sfdr_db, "dB"), _value(q.enob, "bit", 3),
            ]
            for key, q in quality.items()
        ]  # fmt: skip
        return self._grid(header, rows, [1.2, 2, 1.6, 1.5, 1.5, 1.5, 1.5, 1.5, 1.4], set(range(1, 9)))

    def _decoded(self, decoded: Mapping[str, Sequence[Annotation]], limit: int) -> list[Flowable]:
        named = sum(map(bool, decoded.values())) > 1
        total = sum(map(len, decoded.values()))
        rows = []
        for name, group in decoded.items():
            for a in group[: max(0, limit - len(rows))]:
                row = [
                    _value(a.t_start, "s", 7),
                    _value(a.t_stop - a.t_start, "s"),
                    a.kind.replace("_", " "),
                    a.text,
                ]
                row.append("error" if a.error else f"{a.value:#x}" if a.value is not None else "")
                rows.append([name, *row] if named else row)
        header = ["Start", "Duration", "Type", "Content", "Value"]
        widths, numbers = [2, 1.6, 1.8, 5, 1.6], {0, 1, 4}
        if named:
            header, widths, numbers = ["Decoder", *header], [1.8, *widths], {1, 2, 5}
        story = self._section("Decoded data", self._grid(header, rows, widths, numbers))
        if total > len(rows):
            note = (
                f"{total - len(rows):,} further items of this time range are not listed; "
                "export the decoded data as CSV for all of them."
            )
            story += [Spacer(0, 4), Paragraph(note, self.name)]
        return story


class _Rule(Flowable):
    def __init__(self, width: float) -> None:
        super().__init__()
        self.width, self.height = width, 1.6

    def draw(self) -> None:
        self.canv.setFillColor(_ACCENT)
        self.canv.rect(0, 0, self.width, self.height, stroke=0, fill=1)


def _date(unix: float) -> str:
    try:
        return datetime.fromtimestamp(unix).astimezone().strftime("%Y-%m-%d %H:%M:%S (UTC%z)")
    except (OverflowError, OSError, ValueError):
        return "unknown"


def _value(value: float, unit: str, digits: int = 4) -> str:
    if value is None or not math.isfinite(value):
        return "\N{EN DASH}"
    return format_si(value, unit, digits) if unit else f"{value:.{digits}g}"


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------


def _nice_step(span: float, steps: int, mantissas: Sequence[float] = (1, 2, 5)) -> float:
    """Smallest step of the 1-2-5 or another series that covers ``span`` in ``steps`` steps."""
    raw = span / steps
    if not raw > 0 or not math.isfinite(raw):
        return 1.0
    power = 10.0 ** math.floor(math.log10(raw))
    return next(m * power for m in (*mantissas, 10) if m * power >= raw * (1 - 1e-9))


def _axis_scale(largest: float, unit: str = "") -> tuple[float, str]:
    """Common factor and SI prefix for the numbers of an axis: ``0.004 -> (1000, "m")``."""
    exponent = si_exponent(largest, 4) if largest > 0 else 0
    if unit == "s":  # nobody reads kiloseconds
        exponent = min(exponent, 0)
    return 10.0**-exponent, si_prefix(exponent)


def _tick_labels(values: Sequence[float]) -> list[str]:
    """Evenly spaced numbers, all with the decimals that show them to 1 % of their distance."""
    step = min((abs(b - a) for a, b in itertools.pairwise(values)), default=0.0)
    decimals = 0
    if step > 0:
        least = max(0, math.ceil(-math.log10(step) - 0.01))
        decimals = next(
            (d for d in (least, least + 1) if all(abs(round(v, d) - v) <= 0.01 * step for v in values)),
            least + 2,
        )
    # Adding zero turns -0.0 into 0.0.
    return [f"{round(v, decimals) + 0.0:.{decimals}f}".replace("-", _MINUS) for v in values]


def _time_axis(start: float, stop: float) -> tuple[list[str], str]:
    """Labels of the vertical lines of the graticule, and the caption of the axis."""
    step = (stop - start) / H_DIVS
    ticks = [start + i * step for i in range(H_DIVS + 1)]
    factor, prefix = _axis_scale(max(abs(start), abs(stop)), "s")
    labels = _tick_labels([t * factor for t in ticks])
    offset = ""
    if max(map(len, labels)) > _TICK_LENGTH:
        # A short window far from zero: count from its beginning.
        text = _tick_labels(ticks)[0].rstrip("0").rstrip(".")
        offset = f" {_MINUS} {text[1:]} s" if text.startswith(_MINUS) else f" + {text} s"
        factor, prefix = _axis_scale(stop - start, "s")
        labels = _tick_labels([i * step * factor for i in range(H_DIVS + 1)])
    per_div, step_prefix = _axis_scale(step, "s")
    return labels, f"Time ({prefix}s){offset}, {step * per_div:.4g} {step_prefix}s/div"


class _Plot(Flowable):
    """A framed plot area with room for labels; subclasses draw the content."""

    left, right, bottom, top = 34.0, 34.0, 26.0, 16.0  # points around the plot area

    def __init__(self, width: float, height: float) -> None:
        super().__init__()
        self.width, self.height = width, height

    @property
    def area(self) -> tuple[float, float, float, float]:
        """x, y, width and height of the plot area in points."""
        return (
            self.left,
            self.bottom,
            self.width - self.left - self.right,
            self.height - self.bottom - self.top,
        )

    def _frame_and_grid(self, xs: Sequence[float], ys: Sequence[float]) -> None:
        x, y, w, h = self.area
        c = self.canv
        c.setFillColor(white)
        c.setStrokeColor(_GRID)
        c.setLineWidth(0.4)
        c.lines([(px, y, px, y + h) for px in xs] + [(x, py, x + w, py) for py in ys])

    def _border(self) -> None:
        self.canv.setStrokeColor(_AXIS)
        self.canv.setLineWidth(0.8)
        self.canv.rect(*self.area, stroke=1, fill=0)

    def _clip(self) -> None:
        path = self.canv.beginPath()
        path.rect(*self.area)
        self.canv.clipPath(path, stroke=0, fill=0)

    def _polyline(self, xs: np.ndarray, ys: np.ndarray, color: Color, width: float = _LINE) -> None:
        """Line through finite points; nan interrupts it.  Points are in page units."""
        c = self.canv
        c.setStrokeColor(color)
        c.setLineWidth(width)
        c.setLineJoin(1)
        c.setLineCap(1)
        good = np.isfinite(xs) & np.isfinite(ys)
        borders = np.flatnonzero(np.diff(good.astype(np.int8), prepend=0, append=0))
        for start, stop in zip(borders[::2].tolist(), borders[1::2].tolist(), strict=True):
            path = c.beginPath()
            path.moveTo(float(xs[start]), float(ys[start]))
            for px, py in zip(xs[start:stop].tolist(), ys[start:stop].tolist(), strict=True):
                path.lineTo(px, py)
            c.drawPath(path, stroke=1, fill=0)


def _color(key: str, settings: ScopeSettings | None = None) -> Color:
    """The user's colour if it is dark enough for paper, else the default of the trace."""
    custom = settings.channel(key).color if settings is not None and key in CHANNELS else ""
    if custom:
        try:
            color = HexColor(custom)
        except ValueError:
            log.debug("ignored colour %r", custom)
        else:
            if 0.299 * color.red + 0.587 * color.green + 0.114 * color.blue < 0.6:
                return color
    return HexColor(COLORS.get(key, "#333333"))


def _vertical_scale(key: str, trace: Trace, settings: ScopeSettings | None) -> tuple[float, float]:
    """(units per division, position of zero in divisions) as on the screen, else a fitting one."""
    scale = position = 0.0
    if settings is not None:
        index = int(key[-1]) - 1 if key[-1:].isdigit() else -1
        if key in CHANNELS:
            channel = settings.channel(key)
            scale, position = channel.units_per_div, channel.position_div
        elif key.startswith("MATH") and 0 <= index < len(settings.math):
            scale, position = settings.math[index].units_per_div, settings.math[index].position_div
        elif key.startswith("REF") and 0 <= index < len(settings.references):
            scale, position = (
                settings.references[index].units_per_div,
                settings.references[index].position_div,
            )
    if scale > 0 and math.isfinite(scale):
        return scale, position
    low, high = _extent(trace)
    scale = _nice_step(high - low, V_DIVS - 2) if high > low else _nice_step(abs(high) or 1.0, 2)
    return scale, -round((low + high) / 2 / scale)


def _extent(trace: Trace) -> tuple[float, float]:
    low = trace.y if trace.y_min is None else trace.y_min
    high = trace.y if trace.y_max is None else trace.y_max
    low, high = low[np.isfinite(low)], high[np.isfinite(high)]
    return (float(low.min()), float(high.max())) if len(low) and len(high) else (0.0, 0.0)


def _time_window(
    traces: Mapping[str, Trace],
    settings: ScopeSettings | None,
    requested: tuple[float, float] | None,
) -> tuple[float, float]:
    """The requested range, else that of the screen, else the whole record."""
    if requested is not None and requested[1] > requested[0]:
        return requested
    start = min(t.t0 for t in traces.values())
    stop = max(t.t0 + max(len(t.y) - 1, 1) * t.dt for t in traces.values())
    if settings is not None:
        span = settings.timebase.seconds_per_div * H_DIVS
        begin = settings.timebase.view_offset_s - span * settings.trigger.position
        # A frame from a file may have nothing to do with the settings.
        if min(stop, begin + span) - max(start, begin) > 0.5 * span:
            return begin, begin + span
    # Round to a graticule with sensible numbers.
    series = (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8)
    step = _nice_step(stop - start, H_DIVS, series)
    while (begin := math.floor(start / step + 1e-9) * step) + H_DIVS * step < stop - 1e-9 * step:
        step = _nice_step(step * 1.01, 1, series)
    return begin, begin + H_DIVS * step


class _WaveformPlot(_Plot):
    """Graticule of 10 x 8 divisions with traces, zero markers, trigger marker and decoded data."""

    LANE = 14.0  # height of the strip for decoded data in points

    def __init__(
        self,
        width: float,
        traces: dict[str, Trace],
        settings: ScopeSettings | None,
        window: tuple[float, float],
        triggered: bool,
        annotations: Sequence[Annotation],
    ) -> None:
        super().__init__(width, 0.56 * width)
        self.traces, self.settings, self.triggered = traces, settings, triggered
        self.window = window
        self.scales = {key: _vertical_scale(key, trace, settings) for key, trace in traces.items()}
        self.annotations = annotations
        if self.annotations:
            self.height += self.LANE
            self.bottom += self.LANE

    def draw(self) -> None:
        x, y, w, h = self.area
        self._frame_and_grid(
            [x + w * i / H_DIVS for i in range(1, H_DIVS)], [y + h * i / V_DIVS for i in range(1, V_DIVS)]
        )
        self._center_ticks()
        self.canv.saveState()
        self._clip()
        for key, trace in reversed(self.traces.items()):  # the first trace on top
            self._trace(key, trace)
        self.canv.restoreState()
        self._border()
        self._labels()
        if self.annotations:
            self._lane(y - self.LANE + 1, self.LANE - 4)

    def _center_ticks(self) -> None:
        x, y, w, h = self.area
        cx, cy = x + w / 2, y + h / 2
        c = self.canv
        c.setStrokeColor(_AXIS)
        c.setLineWidth(0.4)
        ticks = [
            (x + w * i / (5 * H_DIVS), cy - 1.5, x + w * i / (5 * H_DIVS), cy + 1.5)
            for i in range(5 * H_DIVS)
        ]
        ticks += [
            (cx - 1.5, y + h * i / (5 * V_DIVS), cx + 1.5, y + h * i / (5 * V_DIVS))
            for i in range(5 * V_DIVS)
        ]
        c.lines([*ticks, (cx, y, cx, y + h), (x, cy, x + w, cy)])

    def _px(self, t: np.ndarray | float) -> Any:
        x, _, w, _ = self.area
        return x + (t - self.window[0]) / (self.window[1] - self.window[0]) * w

    def _py(self, key: str, value: np.ndarray | float) -> Any:
        _, y, _, h = self.area
        scale, position = self.scales[key]
        return y + (value / scale + position + V_DIVS / 2) * h / V_DIVS

    def _trace(self, key: str, trace: Trace) -> None:
        start, stop = self.window
        _, y, w, h = self.area
        color = _color(key, self.settings)
        columns = int(w * 2)
        limits = (y - h, y + 2 * h)  # far outside is outside; keeps the numbers in the file short

        def points(value: np.ndarray) -> np.ndarray:
            return np.clip(self._py(key, np.asarray(value, dtype=np.float64)), *limits)

        if trace.y_min is not None and trace.y_max is not None:
            t, low, _ = decimate_window(trace.y_min, trace.t0, trace.dt, start, stop, columns)
            _, _, high = decimate_window(trace.y_max, trace.t0, trace.dt, start, stop, columns)
            self._band(self._px(t), points(low), points(high), color)
        smooth = self.settings is not None and self.settings.display.interpolation is Interpolation.SINC
        inside = (stop - start) / trace.dt
        if smooth and 2 < inside < columns / 4 and len(trace.y) > 8 and np.isfinite(trace.y).all():
            end = trace.t0 + (len(trace.y) - 1) * trace.dt
            t = np.linspace(max(start, trace.t0), min(stop, end), columns)
            self._polyline(self._px(t), points(sinc_resample(trace.y, trace.t0, trace.dt, t)), color)
            return
        t, low, high = decimate_window(trace.y, trace.t0, trace.dt, start, stop, columns)
        if not len(t):
            return
        if np.array_equal(low, high, equal_nan=True):
            self._polyline(self._px(t), points(low), color)
            return
        # One vertical stroke per column, drawn alternately upwards and downwards.
        stroke = np.column_stack((low, high))
        stroke[1::2] = stroke[1::2, ::-1]
        self._polyline(np.repeat(self._px(t), 2), points(stroke.ravel()), color, 0.6)

    def _band(self, xs: np.ndarray, low: np.ndarray, high: np.ndarray, color: Color) -> None:
        """Pale area between the extremes of an envelope."""
        good = np.isfinite(low) & np.isfinite(high)
        if good.sum() < 2:
            return
        xs, low, high = xs[good], low[good], high[good]
        path = self.canv.beginPath()
        path.moveTo(float(xs[0]), float(low[0]))
        outline = zip(
            np.concatenate((xs, xs[::-1])).tolist(), np.concatenate((high, low[::-1])).tolist(), strict=True
        )
        for px, py in outline:
            path.lineTo(px, py)
        path.close()
        pale = [1 - 0.28 * (1 - part) for part in (color.red, color.green, color.blue)]
        self.canv.setFillColor(Color(*pale))
        self.canv.drawPath(path, stroke=0, fill=1)

    def _labels(self) -> None:
        x, y, w, h = self.area
        c, f = self.canv, fonts()
        start, stop = self.window
        base = _Plot.bottom - 10
        labels, caption = _time_axis(start, stop)
        c.setFillColor(_DIM)
        for i, text in enumerate(labels):
            f.draw(c, x + w * i / H_DIVS, base, text, 6.5, align=0.5)
        f.draw(c, x + w / 2, base - 11, caption, 7, align=0.5)

        for (key, trace), side in zip(self.traces.items(), (0, 1), strict=False):
            scale, position = self.scales[key]
            values = [(i - V_DIVS / 2 - position) * scale for i in range(V_DIVS + 1)]
            factor, prefix = _axis_scale(max(map(abs, values)))
            c.setFillColor(_color(key, self.settings))
            edge, align = (x - 4, 1) if side == 0 else (x + w + 4, 0)
            for i, text in enumerate(_tick_labels([value * factor for value in values])):
                f.draw(c, edge, y + h * i / V_DIVS - 2.2, text, 6.5, align=align)
            f.draw(c, edge, y + h + 6, f"{prefix}{trace.unit}", 6.5, bold=True, align=align)

        self._legend(x + 14, y + h + 5.5, w - 28)
        for key in self.traces:
            self._zero_marker(key)
        if self.triggered and start <= 0 <= stop:
            px = float(self._px(0.0))
            self._triangle(((px - 3.5, y + h + 0.5), (px + 3.5, y + h + 0.5), (px, y + h - 5)), _TRIGGER)

    def _legend(self, x: float, y: float, room: float) -> None:
        c, f = self.canv, fonts()
        size = 7.5
        entries = []
        for key, trace in self.traces.items():
            label = f"{key} {trace.label}" if trace.label else key
            entries.append((key, label, f"{format_compact(self.scales[key][0], trace.unit)}/div"))
        total = sum(f.width(a, size, True) + f.width(b, size) + 24 for _, a, b in entries)
        shrink = min(1.0, room / total)
        size *= shrink
        x += (room - total * shrink) / 2
        for key, label, scale in entries:
            c.setStrokeColor(_color(key, self.settings))
            c.setLineWidth(2)
            c.line(x, y + size * 0.33, x + size, y + size * 0.33)
            x += size + 3 * shrink
            c.setFillColor(_INK)
            f.draw(c, x, y, label, size, bold=True)
            x += f.width(label, size, True) + 3 * shrink
            f.draw(c, x, y, scale, size)
            x += f.width(scale, size) + 10 * shrink

    def _zero_marker(self, key: str) -> None:
        x, y, _, h = self.area
        py = float(self._py(key, 0.0))
        if y <= py <= y + h:
            self._triangle(
                ((x + 0.5, py - 2.5), (x + 0.5, py + 2.5), (x + 5.5, py)), _color(key, self.settings)
            )

    def _triangle(self, corners: Sequence[tuple[float, float]], color: Color) -> None:
        path = self.canv.beginPath()
        path.moveTo(*corners[0])
        for corner in corners[1:]:
            path.lineTo(*corner)
        path.close()
        self.canv.setFillColor(color)
        self.canv.drawPath(path, stroke=0, fill=1)

    def _lane(self, y: float, height: float) -> None:
        """Decoded data as boxes below the graticule; boxes narrower than a line are merged by the eye."""
        c, f = self.canv, fonts()
        x, _, w, _ = self.area
        rows = {a.row for a in self.annotations}
        row = "data" if "data" in rows else sorted(rows)[0]
        c.setLineWidth(0.5)
        filled = -1.0
        for a in self.annotations:
            if a.row != row:
                continue
            x0 = max(x, float(self._px(a.t_start)))
            x1 = min(x + w, max(float(self._px(a.t_stop)), x0 + 0.4))
            if x1 <= filled:
                continue  # thousands of items per point of paper would only make the file large
            filled = x1
            c.setStrokeColor(_ERROR if a.error else _ACCENT)
            c.setFillColor(HexColor("#FBE9E9") if a.error else HexColor("#E8F0F8"))
            c.rect(x0, y, x1 - x0, height, stroke=1, fill=1)
            c.setFillColor(_ERROR if a.error else _INK)
            for text in (a.text, a.short):
                if text and f.width(text, 6) < x1 - x0 - 2:
                    f.draw(c, (x0 + x1) / 2, y + height / 2 - 2, text, 6, align=0.5)
                    break


class _SpectrumPlot(_Plot):
    """Spectra in their display unit, over the frequency range and axis of the settings."""

    def __init__(self, width: float, spectra: Mapping[str, Spectrum], settings: SpectrumSettings) -> None:
        super().__init__(width, 0.42 * width)
        self.spectra = spectra
        self.values = {key: np.asarray(s.values(), dtype=np.float64) for key, s in spectra.items()}
        first = next(iter(spectra.values()))
        self.label = first.label
        self.decibel = first.units.startswith("dB")
        last = max(float(s.freq[-1]) for s in spectra.values())
        self.start = settings.start_hz if 0 < settings.start_hz < last else 0.0
        self.stop = settings.stop_hz if self.start < settings.stop_hz < last else last
        self.logarithmic = settings.log_frequency
        if self.logarithmic and self.start == 0:
            self.start = max(first.df, self.stop / 1e6)

    def _position(self, freq: np.ndarray | float) -> Any:
        """0..1 from the left to the right end of the axis."""
        if self.logarithmic:
            span = math.log10(self.stop / self.start)
            return np.log10(np.maximum(freq, self.start * 1e-3) / self.start) / span
        return (freq - self.start) / (self.stop - self.start)

    def _frequency_ticks(self) -> tuple[list[float], list[float]]:
        """(lines, labelled lines)"""
        if not self.logarithmic:
            step = _nice_step(self.stop - self.start, 10)
            first, last = math.ceil(self.start / step - 1e-9), math.floor(self.stop / step + 1e-9)
            ticks = [i * step for i in range(first, last + 1)]
            return ticks, ticks
        decades = range(math.floor(math.log10(self.start)), math.ceil(math.log10(self.stop)) + 1)
        lines = [m * 10.0**d for d in decades for m in range(1, 10)]
        lines = [v for v in lines if self.start * 0.999 <= v <= self.stop * 1.001]
        whole = [v for v in lines if round(math.log10(v), 6) % 1 == 0]
        return lines, whole if len(whole) > 1 else lines

    def _level_range(self, visible: np.ndarray) -> tuple[float, float, float]:
        """Lower and upper end of the level axis and its step."""
        top, floor = float(visible.max()), float(np.percentile(visible, 5))
        if not self.decibel:
            step = _nice_step(top or 1.0, 8)
            return 0.0, 8 * step, step
        high = 10.0 * math.ceil((top + 3) / 10)
        low = min(max(10.0 * math.floor((floor - 5) / 10), high - 160), high - 20)
        return low, high, 10.0 if high - low <= 100 else 20.0

    def draw(self) -> None:
        x, y, w, h = self.area
        curves = {key: self._curve(s.freq, self.values[key], w) for key, s in self.spectra.items()}
        visible = np.concatenate([v[(p >= 0) & (p <= w) & np.isfinite(v)] for p, v in curves.values()])
        low, high, step = self._level_range(visible if len(visible) else np.zeros(1))
        rows = [high - i * step for i in range(int((high - low) / step + 1e-9) + 1)]
        ys = [y + (v - low) / (high - low) * h for v in rows]
        lines, labelled = self._frequency_ticks()
        self._frame_and_grid([x + float(self._position(v)) * w for v in lines], ys)
        self.canv.saveState()
        self._clip()
        for key, (position, level) in curves.items():
            points = y + (np.clip(level, low - (high - low), high) - low) / (high - low) * h
            self._polyline(x + position, points, _color(key), 0.7)
        self.canv.restoreState()
        self._border()

        c, f = self.canv, fonts()
        c.setFillColor(_DIM)
        factor, prefix = (1.0, "") if self.decibel else _axis_scale(high)
        for text, py in zip(_tick_labels([value * factor for value in rows]), ys, strict=True):
            f.draw(c, x - 4, py - 2.2, text, 6.5, align=1)
        f.draw(c, x - 4, y + h + 6, f"{prefix}{self.label}", 6.5, bold=True, align=0.3)
        factor, prefix = (1.0, "") if self.logarithmic else _axis_scale(self.stop)
        if self.logarithmic:
            texts = [format_compact(value) for value in labelled]
        else:
            texts = _tick_labels([value * factor for value in labelled])
        for value, text in zip(labelled, texts, strict=True):
            f.draw(c, x + float(self._position(value)) * w, y - 10, text, 6.5, align=0.5)
        f.draw(c, x + w / 2, y - 21, f"Frequency ({prefix}Hz)", 7, align=0.5)
        px = x + w
        for key in reversed(self.spectra):
            c.setFillColor(_color(key))
            f.draw(c, px, y + h + 5.5, key, 7.5, bold=True, align=1)
            px -= f.width(key, 7.5, True) + 10

    def _curve(self, freq: np.ndarray, values: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
        """Position in points and level; the largest value in every half point, so that no peak is lost."""
        freq = np.asarray(freq, dtype=np.float64)
        used = freq > 0 if self.logarithmic else freq >= 0
        position, values = self._position(freq[used]) * width, values[used]
        column = np.floor(position * 2).astype(np.int64)
        starts = np.flatnonzero(np.diff(column, prepend=column[0] - 1))
        if len(starts) == len(column):
            return position, values
        return position[starts], np.fmax.reduceat(values, starts)
