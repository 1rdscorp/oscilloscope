# SPDX-License-Identifier: GPL-3.0-or-later
"""Export of waveforms, decoded data, spectra and frequency responses to other programs.

:func:`export` writes the selected traces of a :class:`~scopestudio.core.types.Frame` in one of
the formats of :data:`EXPORTERS`.  Text formats are produced in blocks, so their memory use does
not grow with the record, and a file only appears under its name when it is complete.

=======  ==========================================================================================
csv      comment header with all settings, time column, one column per trace, envelope columns
tsv      the same as a tab-separated table that Excel opens without questions (UTF-8 with BOM)
json     one object with traces and settings
npz      NumPy arrays ``CH1``, ``CH1_t0``, ``CH1_dt`` ... and ``time``
mat      the same for MATLAB and Octave (level 5 file)
wav      16-bit or 32-bit float audio, one channel per trace
vcd      logic levels of every trace, for GTKWave and other logic viewers
sr       sigrok session, version 2, for PulseView and sigrok-cli (analog and logic)
xlsx     Excel workbook with settings, waveforms, measurements and decoded data
s6022    session of this program
=======  ==========================================================================================
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import struct
import time
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any
from xml.sax.saxutils import escape

import numpy as np

from .. import APP_NAME, __version__
from ..core.types import CHANNELS, Frame, ScopeSettings, Trace, TriggerType, to_dict
from ..core.units import format_compact, format_si
from ..decoders.base import Annotation
from .paths import FileError, atomic_path
from .session import Session, dump_json, frame_info, json_ready, local_time, save_session, trace_info

if TYPE_CHECKING:
    from ..dsp.bode import BodeResult
    from ..dsp.spectrum import Spectrum

#: Rows that are formatted at once.
BLOCK = 32_768
#: Rows of an Excel sheet.
XLSX_ROWS = 1_048_576
#: Bytes per file entry in sigrok sessions, as written by libsigrok.
SIGROK_CHUNK = 4 * 1024 * 1024
#: Audio programs commonly refuse higher sample rates than this.
COMMON_AUDIO_RATE = 384_000


class ExportCancelled(Exception):
    """The progress callback asked to stop; no file was written."""


@dataclass(frozen=True)
class MeasurementRow:
    """One measurement with statistics, for headers, tables and reports."""

    label: str
    source: str
    value: float
    unit: str = ""
    mean: float = math.nan
    minimum: float = math.nan
    maximum: float = math.nan
    std: float = math.nan
    count: int = 0


@dataclass
class ExportOptions:
    traces: Sequence[str] | None = None  # None = all
    t_start: float | None = None  # seconds relative to the trigger; None = start of the record
    t_stop: float | None = None
    header: bool = True  # settings, time and device in front of the data
    time_column: bool = True
    envelope: bool = True  # minimum and maximum of peak-detect and envelope records
    separator: str = ","  # CSV only
    decimal: str = "."
    digits: int = 0  # significant digits of samples; 0 = 7 for 32-bit and 10 for 64-bit traces
    measurements: Sequence[MeasurementRow] = ()
    annotations: Sequence[Annotation] = ()  # decoded data; only what lies in the time range is written
    notes: str = ""
    device: str = ""
    wav_format: str = "pcm16"  # pcm16 | float32
    wav_normalize: bool = True  # full scale = largest sample; otherwise 1.0 = one unit (volt)
    wav_rate: int = 0  # playback rate written to the file, 0 = the real one
    logic_thresholds: Mapping[str, float] = field(default_factory=dict)  # trace -> level, absent = auto
    sigrok_logic: bool = True  # add the logic levels as digital channels
    xlsx_overflow: str = "split"  # records beyond the row limit: "split" into sheets | "reduce"
    #: Called with 0..1; returning False cancels the export.
    progress: Callable[[float], bool | None] | None = None


@dataclass(frozen=True)
class ExportResult:
    path: Path
    notices: tuple[str, ...] = ()  # what the user should know about the file


ExportFunction = Callable[[Path, Frame, ExportOptions], list[str]]


@dataclass(frozen=True)
class Exporter:
    key: str
    label: str
    suffix: str
    function: ExportFunction
    #: Works in blocks, so that ``Trace.y`` may be a lazy array of any length.
    streams: bool = False

    @property
    def file_filter(self) -> str:
        """Entry for a file dialog."""
        return f"{self.label} (*{self.suffix})"


def export(
    path: str | os.PathLike[str],
    frame: Frame,
    format: str | None = None,
    options: ExportOptions | None = None,
    **changes: Any,
) -> ExportResult:
    """Write ``frame`` to ``path`` in ``format`` (default: chosen by the suffix).

    ``changes`` are fields of :class:`ExportOptions`.  Raises FileError with a message for the
    user, or ExportCancelled.  An existing file is replaced only by a complete new one.
    """
    path = Path(path)
    exporter = exporter_for(path, format)
    if not path.suffix:
        path = path.with_suffix(exporter.suffix)
    opts = replace(options or ExportOptions(), **changes)
    check_options(opts)
    opts = replace(opts, annotations=annotations_between(opts.annotations, opts.t_start, opts.t_stop))
    selected = select(frame, opts)
    with atomic_path(path) as temporary:
        notices = exporter.function(temporary, selected, opts)
    return ExportResult(path, tuple(notices))


def exporter_for(path: Path, key: str | None) -> Exporter:
    if key is not None:
        if key not in EXPORTERS:
            raise FileError(f"Unknown export format {key!r}.", "Known: " + ", ".join(EXPORTERS))
        return EXPORTERS[key]
    suffix = path.suffix.lower()
    for exporter in EXPORTERS.values():
        if suffix == exporter.suffix:
            return exporter
    if suffix == ".txt":
        return EXPORTERS["tsv"]
    raise FileError(
        f"The file type {suffix or 'without suffix'} is unknown.",
        "Use one of " + ", ".join(e.suffix for e in EXPORTERS.values()) + ".",
    )


def check_options(opts: ExportOptions) -> None:
    if opts.decimal not in (".", ","):
        raise FileError("The decimal sign must be a point or a comma.")
    if len(opts.separator) != 1 or opts.separator in "+-.\"'\r\n#" or opts.separator.isalnum():
        raise FileError(f"{opts.separator!r} cannot be used as separator.")
    if opts.separator == opts.decimal:
        raise FileError(
            "Separator and decimal sign must differ.", "With a decimal comma, separate columns by semicolons."
        )
    if not 0 <= opts.digits <= 17:
        raise FileError("The number of digits must be between 1 and 17, or 0 for automatic.")
    if opts.wav_format not in ("pcm16", "float32"):
        raise FileError(f"Unknown WAV format {opts.wav_format!r}.")
    if opts.xlsx_overflow not in ("split", "reduce"):
        raise FileError(f"Unknown way to handle long records: {opts.xlsx_overflow!r}.")


def select(frame: Frame, opts: ExportOptions) -> Frame:
    """The traces and the time range that ``opts`` ask for.  Raises FileError if nothing is left."""
    keys = list(frame.traces) if opts.traces is None else list(dict.fromkeys(opts.traces))
    missing = [k for k in keys if k not in frame.traces]
    if missing:
        raise FileError(f"There is no trace {', '.join(missing)}.")
    traces = {}
    for key in keys:
        trace = frame.traces[key]
        if opts.t_start is not None or opts.t_stop is not None:
            start = trace.t0 if opts.t_start is None else opts.t_start
            stop = trace.t0 + len(trace.y) * trace.dt if opts.t_stop is None else opts.t_stop
            trace = trace.slice(min(start, stop), max(start, stop))
        if len(trace.y):
            traces[key] = trace
    if not traces:
        raise FileError(
            "There is nothing to export.",
            "Select at least one trace, and a time range that contains samples.",
        )
    return replace(frame, traces=traces)


def annotations_between(
    annotations: Iterable[Annotation], t_start: float | None, t_stop: float | None
) -> list[Annotation]:
    """The decoded data that lie at least partly in a time range; None = no limit."""
    start = -math.inf if t_start is None else t_start
    stop = math.inf if t_stop is None else t_stop
    start, stop = min(start, stop), max(start, stop)
    return [a for a in annotations if a.t_stop > start and a.t_start < stop]


class _Progress:
    def __init__(self, opts: ExportOptions, total: int) -> None:
        self.callback, self.total, self.done = opts.progress, max(1, total), 0

    def advance(self, amount: int) -> None:
        self.done += amount
        if self.callback is not None and self.callback(min(1.0, self.done / self.total)) is False:
            raise ExportCancelled


# --------------------------------------------------------------------------------------
# Description of a frame in words
# --------------------------------------------------------------------------------------


def describe_settings(settings: ScopeSettings) -> list[tuple[str, str]]:
    """The settings that matter for reading a waveform, as (name, value) for people."""
    rows: list[tuple[str, str]] = []
    for key in CHANNELS:
        c = settings.channel(key)
        name = f"{key} ({c.label})" if c.label else key
        if not c.enabled:
            rows.append((name, "off"))
            continue
        parts = [
            f"{format_compact(c.units_per_div, c.unit)}/div",
            c.coupling.value,
            f"probe \N{MULTIPLICATION SIGN}{c.probe:g}",
            f"position {format_compact(c.position_div, 'div')}",
        ]
        if c.invert:
            parts.append("inverted")
        if c.deskew_s:
            parts.append(f"deskew {format_compact(c.deskew_s, 's')}")
        if c.filter.kind.value != "none":
            parts.append(_describe_filter(c.filter))
        rows.append((name, ", ".join(parts)))
    for index, m in enumerate(settings.math, 1):
        if m.enabled:
            scale = format_compact(m.units_per_div, m.unit)
            rows.append((f"MATH{index}", f"{m.expression}, {scale}/div"))
    tb = settings.timebase
    rows.append(("Time base", f"{format_compact(tb.seconds_per_div, 's')}/div"))
    rows.append(("Acquisition", settings.acquisition.mode.value))
    rows.append(("Trigger", _describe_trigger(settings)))
    return rows


def _describe_filter(f: Any) -> str:
    low, high = format_compact(f.low_hz, "Hz"), format_compact(f.high_hz, "Hz")
    limits = {"lowpass": high, "highpass": low}.get(f.kind.value, f"{low} to {high}")
    return f"{f.kind.value} {limits}"


def _describe_trigger(settings: ScopeSettings) -> str:
    t = settings.trigger
    unit = settings.channel(t.source).unit if t.source in CHANNELS else ""
    parts = [f"{t.type.value.replace('_', ' ')} on {t.source}", t.mode.value]
    if t.type is TriggerType.PATTERN:
        parts = [f"pattern CH1={t.pattern_ch1} CH2={t.pattern_ch2}", t.mode.value]
    elif t.type is TriggerType.SERIAL:
        parts.append(f"{t.serial.protocol} {t.serial.event}")
    elif t.type is not TriggerType.VIDEO:
        parts += [t.slope.value, f"level {format_si(t.level, unit)}"]
        if t.type in (TriggerType.RUNT, TriggerType.WINDOW, TriggerType.SLOPE):
            parts.append(f"lower level {format_si(t.level2, unit)}")
    if t.holdoff_s:
        parts.append(f"hold-off {format_compact(t.holdoff_s, 's')}")
    return ", ".join(parts)


def describe_frame(frame: Frame, device: str = "") -> list[tuple[str, str]]:
    """Facts about the acquisition as (name, value) for people."""
    first = next(iter(frame.traces.values()))
    rows = [("Acquired", local_time(frame.wall_time))]
    if device:
        rows.append(("Device", device))
    rows += [
        ("Sample rate", format_compact(first.sample_rate, "S/s")),
        ("Samples", f"{len(first.y)}"),
        ("Duration", format_si(first.duration, "s")),
        ("Triggered", "yes" if frame.triggered else "no"),
    ]
    if frame.averages > 1:
        rows.append(("Averages", str(frame.averages)))
    if frame.segments > 1:
        rows.append(("Segment", f"{frame.segment + 1} of {frame.segments}"))
    if first.enob_gain:
        rows.append(("Resolution gain", f"{first.enob_gain:.1f} bit"))
    clipped = [
        key + (" low" if trace.clipped_low else "") + (" high" if trace.clipped_high else "")
        for key, trace in frame.traces.items()
        if trace.clipped_low or trace.clipped_high
    ]
    if clipped:
        rows.append(("Clipped", ", ".join(clipped)))
    if frame.overrun:
        rows.append(("Warning", "samples were lost during this record"))
    return rows


def measurement_rows(values: Iterable[Any], frame: Frame | None = None) -> list[MeasurementRow]:
    """Rows from ``AnalysisResult.measurements``; ``frame`` supplies the units of the traces."""
    from ..dsp.measurements import REGISTRY, unit_for

    rows = []
    for item in values:
        request, stats = item.request, item.stats
        trace = frame.get(request.source) if frame is not None else None
        rows.append(
            MeasurementRow(
                label=REGISTRY[request.kind].label,
                source=request.source + (f" to {request.source2}" if request.source2 else ""),
                value=item.value,
                unit=unit_for(request.kind, trace.unit if trace is not None else "V"),
                mean=stats.mean,
                minimum=stats.min,
                maximum=stats.max,
                std=stats.std,
                count=stats.count,
            )
        )
    return rows


def _measurement_text(row: MeasurementRow) -> str:
    text = f"{row.label} {row.source} = {row.value:.7g} {row.unit}".rstrip()
    if row.count > 1:
        text += (
            f" (mean {row.mean:.7g}, min {row.minimum:.7g}, max {row.maximum:.7g},"
            f" sigma {row.std:.3g}, n {row.count})"
        )
    return text


def _header_rows(frame: Frame, opts: ExportOptions) -> list[tuple[str, str]]:
    first = next(iter(frame.traces.values()))
    rows = [
        ("Program", f"{APP_NAME} {__version__}"),
        ("Exported", local_time(time.time())),
        *describe_frame(frame, opts.device),
        ("Sample interval", f"{first.dt!r} s"),
        ("Start time", f"{first.t0!r} s"),
    ]
    rows += [(f"{key} label", t.label) for key, t in frame.traces.items() if t.label]
    rows += [("Measurement", _measurement_text(m)) for m in opts.measurements]
    rows += [
        ("Decoded", f"{a.t_start!r} s to {a.t_stop!r} s, {a.row}/{a.kind}: {a.text}")
        for a in opts.annotations
    ]
    rows += [("Notes", line) for line in opts.notes.splitlines() if line.strip()]
    if frame.settings is not None:
        rows += [(f"Set-up {name}", value) for name, value in describe_settings(frame.settings)]
        rows.append(("Settings", dump_json(to_dict(frame.settings))))
    return [(name, " ".join(value.split())) for name, value in rows]


# --------------------------------------------------------------------------------------
# Tables of numbers as text
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Column:
    title: str
    values: Any  # array, or a lazy sequence that returns arrays for slices
    template: str  # printf format

    def block(self, start: int, stop: int) -> np.ndarray:
        return np.asarray(self.values[start:stop], dtype=np.float64)


class _Ramp:
    """``start + i * step`` without the memory for it, rounded to ``decimals`` places."""

    def __init__(self, start: float, step: float, count: int, decimals: int) -> None:
        self.start, self.step, self.count, self.decimals = start, step, count, decimals

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, part: slice) -> np.ndarray:
        i0, i1, _ = part.indices(self.count)
        # Adding zero turns -0.0 into 0.0.
        return np.round(self.start + np.arange(i0, i1) * self.step, self.decimals) + 0.0


@dataclass(frozen=True)
class _Style:
    """How cells and rows are written."""

    row_start: str
    cell: str  # contains %s for the number format
    between: str
    row_end: str
    blank: str  # an empty cell
    decimal: str = "."
    empty_nan: bool = False  # write nothing instead of nan and inf


class Table:
    """Columns side by side; shorter ones end in empty cells."""

    def __init__(self, columns: Sequence[_Column]) -> None:
        self.columns = columns
        self.rows = max((len(c.values) for c in columns), default=0)

    @property
    def titles(self) -> list[str]:
        return [c.title for c in self.columns]

    def blocks(self, style: _Style, start: int = 0, stop: int | None = None) -> Iterator[tuple[int, str]]:
        """``(rows, text)`` for consecutive parts of the table."""
        stop = self.rows if stop is None else min(stop, self.rows)
        ends = sorted({len(c.values) for c in self.columns})
        while start < stop:
            # Within a block every column is either present in all rows or in none.
            end = min(start + BLOCK, stop, next(e for e in ends if e > start))
            yield end - start, self._format(style, start, end)
            start = end

    def _format(self, style: _Style, start: int, stop: int) -> str:
        present = [len(c.values) > start for c in self.columns]
        cells = [
            style.cell % c.template if here else style.blank
            for c, here in zip(self.columns, present, strict=True)
        ]
        row = style.row_start + style.between.join(cells) + style.row_end
        data = np.column_stack(
            [c.block(start, stop) for c, here in zip(self.columns, present, strict=True) if here]
        )
        text = (row * (stop - start)) % tuple(data.ravel().tolist())
        if style.empty_nan and not np.isfinite(data).all():
            for word in ("-inf", "inf", "nan"):
                text = text.replace(style.cell % word, style.blank)
        return text if style.decimal == "." else text.replace(".", style.decimal)


def _text_style(separator: str, decimal: str, line_end: str, empty_nan: bool) -> _Style:
    return _Style("", "%s", separator, line_end, "", decimal, empty_nan)


def _time_decimals(dt: float) -> int:
    """Decimal places that resolve 1/10000 of the sample interval."""
    return min(20, max(0, math.ceil(-math.log10(dt)) + 4))


def _sample_format(trace: Trace, digits: int) -> str:
    if not digits:
        digits = 7 if getattr(trace.y, "dtype", None) == np.float32 else 10
    return f"%.{digits}g"


def _same_axis(a: Trace, b: Trace) -> bool:
    return (
        len(a.y) == len(b.y)
        and abs(a.dt - b.dt) * len(a.y) <= 1e-3 * a.dt
        and abs(a.t0 - b.t0) <= 1e-3 * a.dt
    )


def _title(key: str, trace: Trace, what: str = "") -> str:
    unit = f" ({trace.unit})" if trace.unit else ""
    return f"{key}{what}{unit}"


def waveform_table(frame: Frame, opts: ExportOptions) -> Table:
    """One time column per group of traces with a common time axis, followed by the traces."""
    groups: list[list[tuple[str, Trace]]] = []
    for key, trace in frame.traces.items():
        group = next((g for g in groups if _same_axis(g[0][1], trace)), None)
        if group is None:
            groups.append([(key, trace)])
        else:
            group.append((key, trace))
    columns = []
    for number, group in enumerate(groups, 1):
        first = group[0][1]
        if opts.time_column:
            decimals = _time_decimals(first.dt)
            title = "Time (s)" if number == 1 else f"Time {number} (s)"
            ramp = _Ramp(first.t0, first.dt, len(first.y), decimals)
            columns.append(_Column(title, ramp, f"%.{decimals}f"))
        for key, trace in group:
            template = _sample_format(trace, opts.digits)
            columns.append(_Column(_title(key, trace), trace.y, template))
            if opts.envelope and trace.y_min is not None and trace.y_max is not None:
                columns.append(_Column(_title(key, trace, " min"), trace.y_min, template))
                columns.append(_Column(_title(key, trace, " max"), trace.y_max, template))
    return Table(columns)


def quote_cell(text: str, separator: str) -> str:
    """One text cell of a CSV file."""
    text = " ".join(text.split())
    # Decoded text comes from the measured device: do not let a spreadsheet run it as a formula.
    if len(text) > 1 and text[0] in "=+-@" and not re.fullmatch(r"[+-][\d.,eE+-]+\s?\S*", text):
        text = "'" + text
    if separator in text or '"' in text:
        return '"' + text.replace('"', '""') + '"'
    return text


# --------------------------------------------------------------------------------------
# CSV and TSV
# --------------------------------------------------------------------------------------


def _write_table_text(
    stream: IO[str], frame: Frame, opts: ExportOptions, *, excel: bool = False, line_end: str = "\r\n"
) -> None:
    separator = "\t" if excel else opts.separator
    table = waveform_table(frame, opts)
    if opts.header:
        for name, value in _header_rows(frame, opts):
            stream.write(
                f"{name}\t{quote_cell(value, separator)}{line_end}"
                if excel
                else f"# {name}: {value}{line_end}"
            )
        if excel:
            stream.write(line_end)
    stream.write(separator.join(quote_cell(t, separator) for t in table.titles) + line_end)
    progress = _Progress(opts, table.rows)
    for rows, text in table.blocks(_text_style(separator, opts.decimal, line_end, excel)):
        stream.write(text)
        progress.advance(rows)


def _export_csv(path: Path, frame: Frame, opts: ExportOptions) -> list[str]:
    with open(path, "w", encoding="utf-8", newline="") as stream:
        _write_table_text(stream, frame, opts)
    return []


def _export_tsv(path: Path, frame: Frame, opts: ExportOptions) -> list[str]:
    with open(path, "w", encoding="utf-8-sig", newline="") as stream:
        _write_table_text(stream, frame, opts, excel=True)
    if max(len(t.y) for t in frame.traces.values()) > XLSX_ROWS - 300:
        return [f"Excel shows only the first {XLSX_ROWS:,} rows of this file."]
    return []


def clipboard_text(frame: Frame, options: ExportOptions | None = None, **changes: Any) -> str:
    """The waveform as a tab-separated table, for pasting into a spreadsheet."""
    opts = replace(options or ExportOptions(header=False), **changes)
    check_options(opts)
    stream = io.StringIO()
    _write_table_text(stream, select(frame, opts), opts, excel=True, line_end="\n")
    return stream.getvalue()


# --------------------------------------------------------------------------------------
# JSON, NumPy, MATLAB, session
# --------------------------------------------------------------------------------------

JSON_FORMAT = "scopestudio-waveform"


def _export_json(path: Path, frame: Frame, opts: ExportOptions) -> list[str]:
    head = {
        "format": JSON_FORMAT,
        "version": 1,
        "app": f"{APP_NAME} {__version__}",
        "exported": local_time(time.time()),
        "acquired": local_time(frame.wall_time),
        "device": opts.device,
        "notes": opts.notes,
        "frame": frame_info(frame),
    }
    if opts.measurements:
        head["measurements"] = list(opts.measurements)
    if opts.annotations:
        head["annotations"] = list(opts.annotations)
    if opts.header and frame.settings is not None:
        head["settings"] = to_dict(frame.settings)
    progress = _Progress(opts, sum(len(t.y) for t in frame.traces.values()))
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(dump_json(head, indent=1)[:-2] + ',\n "traces": {')
        for number, (key, trace) in enumerate(frame.traces.items()):
            stream.write(("," if number else "") + f"\n  {json.dumps(key)}: ")
            stream.write(dump_json(trace_info(trace))[:-1])
            arrays = [("y", trace.y)]
            if opts.envelope and trace.y_min is not None and trace.y_max is not None:
                arrays += [("y_min", trace.y_min), ("y_max", trace.y_max)]
            for name, values in arrays:
                stream.write(f', "{name}": [')
                table = Table([_Column(name, values, _sample_format(trace, opts.digits))])
                style = _Style("", "%s,", "", "", "null,", empty_nan=True)
                for part, (rows, text) in enumerate(table.blocks(style)):
                    stream.write(("," if part else "") + text[:-1])
                    if name == "y":
                        progress.advance(rows)
                stream.write("]")
            stream.write("}")
        stream.write("\n }\n}\n")
    return []


def _arrays(frame: Frame, opts: ExportOptions) -> dict[str, np.ndarray]:
    """Variables of the npz and mat files, with names that are valid identifiers."""
    arrays: dict[str, np.ndarray] = {}
    first = next(iter(frame.traces.values()))
    if opts.time_column:
        arrays["time"] = first.t
    for key, trace in frame.traces.items():
        name = re.sub(r"\W", "_", key, flags=re.ASCII)
        name = name if name[:1].isalpha() else f"T{name}"
        arrays[name] = np.asarray(trace.y)
        arrays[f"{name}_t0"] = np.float64(trace.t0)
        arrays[f"{name}_dt"] = np.float64(trace.dt)
        if opts.envelope and trace.y_min is not None and trace.y_max is not None:
            arrays[f"{name}_min"] = np.asarray(trace.y_min)
            arrays[f"{name}_max"] = np.asarray(trace.y_max)
        if opts.time_column and not _same_axis(first, trace):
            arrays[f"{name}_time"] = trace.t
    return arrays


def _info_json(frame: Frame, opts: ExportOptions) -> str:
    """The description that lets the importer restore a frame from bare arrays."""
    info: dict[str, Any] = {
        "format": JSON_FORMAT,
        "app": f"{APP_NAME} {__version__}",
        "acquired": local_time(frame.wall_time),
        "device": opts.device,
        "notes": opts.notes,
        "frame": frame_info(frame),
        "traces": {key: trace_info(trace) for key, trace in frame.traces.items()},
        "measurements": list(opts.measurements),
        "annotations": list(opts.annotations),
    }
    if opts.header and frame.settings is not None:
        info["settings"] = to_dict(frame.settings)
    return json.dumps(json_ready(info))  # ASCII, so that it fits into every text type


def _export_npz(path: Path, frame: Frame, opts: ExportOptions) -> list[str]:
    arrays = _arrays(frame, opts)
    arrays["info_json"] = np.array(_info_json(frame, opts))
    with open(path, "wb") as stream:
        np.savez(stream, allow_pickle=False, **arrays)
    return []


def _export_mat(path: Path, frame: Frame, opts: ExportOptions) -> list[str]:
    from scipy.io import savemat

    if max(len(t.y) for t in frame.traces.values()) * 8 >= 2**31:
        raise FileError(
            "The record is too long for a MATLAB file.", "Export a shorter time range, or use NumPy or CSV."
        )
    first = next(iter(frame.traces.values()))
    content: dict[str, Any] = _arrays(frame, opts)
    content["dt"], content["fs"], content["t0"] = first.dt, first.sample_rate, first.t0
    content["info_json"] = _info_json(frame, opts)
    with open(path, "wb") as stream:
        savemat(stream, content, oned_as="column", long_field_names=True)
    return []


def _export_session(path: Path, frame: Frame, opts: ExportOptions) -> list[str]:
    settings = frame.settings or ScopeSettings()
    annotations = [list(opts.annotations)] if opts.annotations else []
    save_session(
        path,
        Session(
            settings=settings, frame=frame, annotations=annotations, notes=opts.notes, device=opts.device
        ),
    )
    return []


# --------------------------------------------------------------------------------------
# Traces on one common time axis
# --------------------------------------------------------------------------------------


@dataclass
class _Common:
    t0: float
    dt: float
    length: int
    keys: list[str]
    traces: list[Trace]
    offsets: list[int | None]  # first sample, or None if the trace has to be interpolated
    notices: list[str]
    missing: dict[str, int] = field(default_factory=dict)  # samples without a value, once read

    def blocks(self, index: int, size: int) -> Iterator[np.ndarray]:
        """All samples of a trace as float64 in blocks.  Missing ones repeat the value before them."""
        held = None
        missing = 0
        for start in range(0, self.length, size):
            values = self._load(index, start, min(start + size, self.length))
            good = np.isfinite(values)
            if not good.all():
                missing += int(len(good) - np.count_nonzero(good))
                if held is None:
                    held = self._first_value(index, size)
                last = np.maximum.accumulate(np.where(good, np.arange(len(good)), -1))
                values = np.where(last >= 0, values[last], held)
            held = values[-1]
            yield values
        self.missing[self.keys[index]] = missing

    def _load(self, index: int, start: int, stop: int) -> np.ndarray:
        trace, offset = self.traces[index], self.offsets[index]
        if offset is not None:
            return np.asarray(trace.y[offset + start : offset + stop], dtype=np.float64)
        position = (self.t0 + np.arange(start, stop) * self.dt - trace.t0) / trace.dt
        count = len(trace.y)
        first = min(max(math.floor(position[0]), 0), count - 1)
        last = min(max(math.ceil(position[-1]) + 1, first + 1), count)
        y = np.asarray(trace.y[first:last], dtype=np.float64)
        return np.interp(position - first, np.arange(len(y)), y)

    def _first_value(self, index: int, size: int) -> float:
        for start in range(0, self.length, size):
            values = self._load(index, start, min(start + size, self.length))
            good = np.flatnonzero(np.isfinite(values))
            if len(good):
                return float(values[good[0]])
        return 0.0

    def missing_notices(self) -> list[str]:
        """What to tell about the traces that have been read."""
        return [
            f"{key}: {count} samples are missing (gaps or undefined values); the last value was held."
            for key, count in self.missing.items()
            if count
        ]


def _common_axis(frame: Frame) -> _Common:
    """Put all traces on the axis of the fastest one, over the time that all of them cover."""
    keys, traces = list(frame.traces), list(frame.traces.values())
    base = min(traces, key=lambda t: t.dt)
    start = max(t.t0 for t in traces)
    stop = min(t.t0 + (len(t.y) - 1) * t.dt for t in traces)
    first = max(0, math.ceil((start - base.t0) / base.dt - 1e-3))
    last = min(len(base.y) - 1, math.floor((stop - base.t0) / base.dt + 1e-3))
    length = last - first + 1
    if length < 1:
        raise FileError(
            "The selected traces do not overlap in time.", "Export them one by one, or choose another format."
        )
    t0 = base.t0 + first * base.dt
    offsets: list[int | None] = []
    resampled = []
    for key, trace in zip(keys, traces, strict=True):
        position = (t0 - trace.t0) / trace.dt
        exact = abs(trace.dt - base.dt) * length <= 1e-3 * base.dt
        if exact and abs(position - round(position)) <= 0.01:
            offsets.append(max(0, min(round(position), len(trace.y) - length)))
        else:
            offsets.append(None)
            resampled.append(key)
    notices = []
    if resampled:
        notices.append(
            f"{', '.join(resampled)}: resampled to the time axis of the other traces by linear interpolation."
        )
    if any(length < len(t.y) for t in traces if t.dt == base.dt):
        notices.append("Only the time range that all traces cover was written.")
    return _Common(t0, base.dt, length, keys, traces, offsets, notices)


# --------------------------------------------------------------------------------------
# WAV
# --------------------------------------------------------------------------------------

#: Marks the comment that holds scale, unit and start time for the importer.
WAV_TAG = "scopestudio:"


def _export_wav(path: Path, frame: Frame, opts: ExportOptions) -> list[str]:
    """RIFF WAVE, PCM 16 bit or IEEE float 32 bit.

    The format stores an integer sample rate from 1 Hz to 4.29 GHz and at most 4 GB of data.
    """
    common = _common_axis(frame)
    notices = list(common.notices)
    real_rate = 1.0 / common.dt
    rate = int(opts.wav_rate) or round(real_rate)
    if not 1 <= rate <= 0xFFFFFFFF:
        raise FileError(
            f"A WAV file cannot store the sample rate {format_compact(real_rate, 'S/s')}.",
            "Set a playback rate, for example 48000.",
        )
    if opts.wav_rate and abs(rate / real_rate - 1) > 1e-9:
        factor = real_rate / rate
        how = f"{factor:.4g} times slower" if factor > 1 else f"{1 / factor:.4g} times faster"
        notices.append(f"The file plays {how} than the signal was, at {rate} Hz.")
    elif abs(rate / real_rate - 1) > 1e-9:
        notices.append(f"The sample rate was rounded to {rate} Hz.")
    if rate > COMMON_AUDIO_RATE:
        notices.append(
            f"Many audio programs do not open sample rates above {COMMON_AUDIO_RATE // 1000} kHz."
            " Set a playback rate to use them."
        )
    is_float = opts.wav_format == "float32"
    width, channels = (4 if is_float else 2), len(common.keys)
    size = common.length * channels * width
    if size > 0xFFFFFFFF - 65536:
        raise FileError("The record is too long for a WAV file (4 GB).", "Export a shorter time range.")
    scales = _wav_scales(common, opts, notices)

    info = {
        "t0": common.t0, "dt": common.dt, "acquired": frame.wall_time, "rate": rate, "samples": common.length,
        "overrun": frame.overrun,
        "channels": [
            {
                "name": key, "unit": t.unit, "label": t.label, "lsb": t.lsb, "scale": 1.0 / scale,
                "clipped_low": t.clipped_low, "clipped_high": t.clipped_high,
            }
            for key, t, scale in zip(common.keys, common.traces, scales, strict=True)
        ],
    }  # fmt: skip
    comment = (WAV_TAG + json.dumps(json_ready(info))).encode("ascii") + b"\0"
    comment += b"\0" * (len(comment) % 2)
    software = f"{APP_NAME} {__version__}".encode("ascii") + b"\0"
    software += b"\0" * (len(software) % 2)
    items = b"".join(_riff_chunk(n, d) for n, d in ((b"ISFT", software), (b"ICMT", comment)))
    code = 3 if is_float else 1
    byte_rate = min(rate * channels * width, 0xFFFFFFFF)
    layout = struct.pack("<HHIIHH", code, channels, rate, byte_rate, channels * width, 8 * width)
    chunks = _riff_chunk(b"fmt ", layout + (b"\0\0" if is_float else b""))
    if is_float:
        chunks += _riff_chunk(b"fact", struct.pack("<I", common.length))
    chunks += _riff_chunk(b"LIST", b"INFO" + items)

    progress = _Progress(opts, common.length)
    clipped = 0
    with open(path, "wb") as stream:
        stream.write(b"RIFF" + struct.pack("<I", 4 + len(chunks) + 8 + size) + b"WAVE" + chunks)
        stream.write(b"data" + struct.pack("<I", size))
        for parts in zip(*(common.blocks(i, BLOCK * 8) for i in range(channels)), strict=True):
            block = np.empty((len(parts[0]), channels), "<f4" if is_float else "<i2")
            for index, (part, scale) in enumerate(zip(parts, scales, strict=True)):
                values = part * scale
                if not is_float:
                    values = np.rint(values)
                    clipped += int(np.count_nonzero(np.abs(values) > 32767))
                    values = np.clip(values, -32767, 32767)
                block[:, index] = values
            stream.write(block.tobytes())
            progress.advance(len(block))
    notices += common.missing_notices()
    if clipped:
        notices.append(f"{clipped} samples exceed the range of the file and were clipped.")
    return notices


def _riff_chunk(name: bytes, data: bytes) -> bytes:
    return name + struct.pack("<I", len(data)) + data


def _wav_scales(common: _Common, opts: ExportOptions, notices: list[str]) -> list[float]:
    """File value per trace unit.  Traces of the same unit share a factor to keep their ratio."""
    full = 1.0 if opts.wav_format == "float32" else 32767.0
    if not opts.wav_normalize:
        return [full] * len(common.keys)
    peaks: dict[str, float] = {}
    for index, trace in enumerate(common.traces):
        for block in common.blocks(index, BLOCK * 8):
            peaks[trace.unit] = max(peaks.get(trace.unit, 0.0), float(np.abs(block).max(initial=0.0)))
    notices += [
        f"Full scale is {format_si(peak, unit, 5)}." if peak else "The signal is zero throughout."
        for unit, peak in peaks.items()
    ]
    return [full / peaks[t.unit] if peaks[t.unit] > 0 else full for t in common.traces]


# --------------------------------------------------------------------------------------
# Logic: VCD and sigrok
# --------------------------------------------------------------------------------------


def _logic(trace: Trace, key: str, opts: ExportOptions) -> Any:
    from ..decoders.logic import to_logic

    return to_logic(trace, opts.logic_thresholds.get(key))


def _identifier(text: str, default: str) -> str:
    """A signal name without white space, printable ASCII only."""
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", text).strip("_") or default


def _export_vcd(path: Path, frame: Frame, opts: ExportOptions) -> list[str]:
    """Value change dump (IEEE 1364) with one wire per trace; edges keep sub-sample accuracy."""
    start = min(t.t0 for t in frame.traces.values())
    stop = max(t.t0 + (len(t.y) - 1) * t.dt for t in frame.traces.values())
    finest = min(t.dt for t in frame.traces.values())
    exponent = min(0, max(-15, math.floor(math.log10(finest) + 1e-9) - 3))
    tick = 10.0**exponent
    unit = "s ms us ns ps fs".split()[-(exponent // 3)]
    timescale = f"{10 ** (exponent % 3)} {unit}"
    marks = [chr(33 + i) for i in range(94)]
    if len(frame.traces) > len(marks):
        raise FileError("A VCD file of this program holds at most 94 signals.")

    times, codes, first_values = [], [], []
    names: dict[str, None] = {}
    notices = []
    for index, (key, trace) in enumerate(frame.traces.items()):
        logic = _logic(trace, key, opts)
        name = _identifier(f"{key}_{trace.label}" if trace.label else key, f"signal{index + 1}")
        while name in names:
            name += "_"
        names[name] = None
        if not len(logic.edges):
            notices.append(f"{key} has no logic edges at this threshold.")
        first_values.append(int(logic.initial))
        times.append(np.rint((logic.edges - start) / tick).astype(np.int64))
        level = (np.arange(len(logic.edges)) % 2 == 0) != logic.initial
        codes.append(2 * index + level)
    ticks, code = np.concatenate(times), np.concatenate(codes)
    order = np.argsort(ticks, kind="stable")
    ticks, code = ticks[order], code[order]
    new_time = np.diff(ticks, prepend=0) != 0  # time 0 is written with the initial values
    last = max(round((stop - start) / tick), int(ticks[-1]) if len(ticks) else 0)

    changes = [f"{level}{marks[index]}\n" for index in range(len(names)) for level in (0, 1)]
    progress = _Progress(opts, len(ticks))
    with open(path, "w", encoding="ascii", errors="replace", newline="\n") as stream:
        stream.write(
            f"$date\n  {local_time(frame.wall_time)}\n$end\n$version\n  {APP_NAME} {__version__}\n$end\n"
            f"$comment\n  Time 0 of this file is {start!r} s relative to the trigger.\n$end\n"
            f"$timescale {timescale} $end\n$scope module scope $end\n"
        )
        stream.writelines(f"$var wire 1 {m} {n} $end\n" for m, n in zip(marks, names, strict=False))
        stream.write("$upscope $end\n$enddefinitions $end\n#0\n$dumpvars\n")
        stream.writelines(changes[2 * i + v] for i, v in enumerate(first_values))
        stream.write("$end\n")
        for i in range(0, len(ticks), BLOCK):
            part = slice(i, i + BLOCK)
            rows = zip(ticks[part].tolist(), new_time[part].tolist(), code[part].tolist(), strict=True)
            stream.write("".join(f"#{t}\n{changes[c]}" if new else changes[c] for t, new, c in rows))
            progress.advance(len(ticks[part]))
        if not len(ticks) or last > ticks[-1]:
            stream.write(f"#{last}\n")
    return notices


def _sigrok_rate(rate: int) -> str:
    """The way libsigrok writes sample rates: ``31500 -> "31.5 kHz"``."""
    divisor, prefix = 1, ""
    for candidate in ("", "k", "M", "G", "T"):
        prefix = candidate
        if rate / divisor < 1000 or candidate == "T":
            break
        divisor *= 1000
    whole, rest = divmod(rate, divisor)
    fraction = f".{rest:0{len(str(divisor)) - 1}d}".rstrip("0") if rest else ""
    return f"{whole}{fraction} {prefix}Hz"


def _sigrok_name(text: str) -> str:
    """Channel names are limited to 32 characters by libsigrok; ``=`` and ``,`` confuse its tools."""
    text = " ".join(re.sub(r"[\x00-\x1f\\=,;]", " ", text).split())
    return text[:32] or "?"


def _export_sigrok(path: Path, frame: Frame, opts: ExportOptions) -> list[str]:
    """sigrok session version 2, laid out like the files of libsigrok's ``srzip.c`` (GPL-3.0).

    Analog channels are little-endian float32 in trace units, logic channels one byte per
    sample with the first trace in bit 0.  Analog numbering continues after the logic
    channels, and ``total probes`` must come before ``total analog``.
    """
    common = _common_axis(frame)
    notices = list(common.notices)
    rate = round(1.0 / common.dt)
    if rate < 1:
        raise FileError("sigrok sessions need a sample rate of at least 1 Hz.")
    if abs(rate * common.dt - 1) > 1e-9:
        notices.append(f"The sample rate was rounded to {rate} Hz.")
    count = len(common.keys)
    logic = opts.sigrok_logic
    if logic and count > 8:
        raise FileError("At most eight traces can be written with logic channels.")
    first_analog = count + 1 if logic else 1

    device = []
    if logic:
        device += ["capturefile=logic-1", f"total probes={count}"]
    device += [f"samplerate={_sigrok_rate(rate)}", f"total analog={count}"]
    titles = [
        f"{key} {trace.label}" if trace.label else key
        for key, trace in zip(common.keys, common.traces, strict=True)
    ]
    if logic:
        device += [f"probe{i + 1}={_sigrok_name('D ' + title)}" for i, title in enumerate(titles)]
    device += [f"analog{first_analog + i}={_sigrok_name(title)}" for i, title in enumerate(titles)]
    if logic:
        device.append("unitsize=1")
    units = json.dumps([t.unit for t in common.traces])
    flags = {"overrun": frame.overrun, "clipped": [[t.clipped_low, t.clipped_high] for t in common.traces]}
    metadata = (
        f"[global]\nsigrok version={APP_NAME} {__version__}\nscopestudio t0={common.t0!r}\n"
        f"scopestudio units={units}\nscopestudio flags={json.dumps(json_ready(flags))}\n\n[device 1]\n"
        + "\n".join(device)
        + "\n"
    )

    progress = _Progress(opts, common.length * (count + logic))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        archive.writestr("version", "2")
        archive.writestr("metadata", metadata.encode())
        if logic:
            signals = [_logic(t, k, opts) for k, t in zip(common.keys, common.traces, strict=True)]
            for number, start in enumerate(range(0, common.length, SIGROK_CHUNK), 1):
                stop = min(start + SIGROK_CHUNK, common.length)
                t = common.t0 + np.arange(start, stop) * common.dt
                packed = np.zeros(stop - start, np.uint8)
                for bit, signal in enumerate(signals):
                    packed |= signal.level_at(t).astype(np.uint8) << bit
                archive.writestr(f"logic-1-{number}", packed.tobytes())
                progress.advance(stop - start)
        step = SIGROK_CHUNK // 4
        for index in range(count):
            for number, block in enumerate(common.blocks(index, step), 1):
                archive.writestr(f"analog-1-{first_analog + index}-{number}", block.astype("<f4").tobytes())
                progress.advance(len(block))
    return notices + common.missing_notices()


# --------------------------------------------------------------------------------------
# Excel
# --------------------------------------------------------------------------------------

_XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE = "http://schemas.openxmlformats.org/package/2006"
_NOT_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_XLSX_STYLE = _Style("<row>", "<c><v>%s</v></c>", "", "</row>\n", "<c/>", empty_nan=True)
_STYLES = (
    f'{_XML}<styleSheet xmlns="{_MAIN}">'
    '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
    '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
    '<fills count="2"><fill><patternFill patternType="none"/></fill>'
    '<fill><patternFill patternType="gray125"/></fill></fills>'
    '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
    '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
    '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
    '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/></cellXfs>'
    '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'
)


def _xlsx_cell(value: Any, bold: bool = False) -> str:
    style = ' s="1"' if bold else ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"<c{style}><v>{value!r}</v></c>" if math.isfinite(value) else "<c/>"
    text = _NOT_XML.sub("\N{REPLACEMENT CHARACTER}", str(value))[:32767]
    return f'<c{style} t="inlineStr"><is><t xml:space="preserve">{escape(text)}</t></is></c>'


class _Workbook:
    """A minimal Office Open XML spreadsheet: numbers, inline strings, a bold frozen first row."""

    def __init__(self, archive: zipfile.ZipFile) -> None:
        self.archive = archive
        self.names: list[str] = []

    def sheet(self, name: str, header: Sequence[str], rows: Iterable[str], widths: Sequence[int]) -> None:
        self.names.append(name)
        with self.archive.open(f"xl/worksheets/sheet{len(self.names)}.xml", "w") as stream:
            columns = "".join(
                f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>' for i, w in enumerate(widths, 1)
            )
            stream.write(
                (
                    f'{_XML}<worksheet xmlns="{_MAIN}"><sheetViews><sheetView workbookViewId="0">'
                    '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
                    f"</sheetView></sheetViews><cols>{columns}</cols><sheetData>"
                    f"<row>{''.join(_xlsx_cell(h, bold=True) for h in header)}</row>\n"
                ).encode()
            )
            for text in rows:
                stream.write(text.encode())
            stream.write(b"</sheetData></worksheet>")

    def finish(self) -> None:
        numbers = range(1, len(self.names) + 1)
        overrides = "".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml"'
            ' ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in numbers
        )
        self.archive.writestr(
            "[Content_Types].xml",
            f'{_XML}<Types xmlns="{_PACKAGE}/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml"'
            ' ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/styles.xml"'
            ' ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
            f"{overrides}</Types>",
        )
        self.archive.writestr(
            "_rels/.rels",
            f'{_XML}<Relationships xmlns="{_PACKAGE}/relationships">'
            f'<Relationship Id="rId1" Type="{_OFFICE}/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>",
        )
        sheets = "".join(
            f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
            for i, name in enumerate(self.names, 1)
        )
        self.archive.writestr(
            "xl/workbook.xml",
            f'{_XML}<workbook xmlns="{_MAIN}" xmlns:r="{_OFFICE}"><sheets>{sheets}</sheets></workbook>',
        )
        relations = "".join(
            f'<Relationship Id="rId{i}" Type="{_OFFICE}/worksheet" Target="worksheets/sheet{i}.xml"/>'
            for i in numbers
        )
        self.archive.writestr(
            "xl/_rels/workbook.xml.rels",
            f'{_XML}<Relationships xmlns="{_PACKAGE}/relationships">{relations}'
            f'<Relationship Id="rId{len(self.names) + 1}" Type="{_OFFICE}/styles" Target="styles.xml"/>'
            "</Relationships>",
        )
        self.archive.writestr("xl/styles.xml", _STYLES)


def _xlsx_rows(rows: Iterable[Sequence[Any]]) -> Iterator[str]:
    for row in rows:
        yield "<row>" + "".join(map(_xlsx_cell, row)) + "</row>\n"


def reduce_trace(trace: Trace, factor: int) -> Trace:
    """Mean of every ``factor`` samples with their minimum and maximum as envelope."""
    y = np.asarray(trace.y)
    if factor <= 1 or not len(y):
        return trace
    starts = np.arange(0, len(y), factor)
    counts = np.diff(starts, append=len(y))
    low = y if trace.y_min is None else trace.y_min
    high = y if trace.y_max is None else trace.y_max
    return replace(
        trace,
        y=(np.add.reduceat(y, starts, dtype=np.float64) / counts).astype(np.float32),
        y_min=np.minimum.reduceat(low, starts),
        y_max=np.maximum.reduceat(high, starts),
        dt=trace.dt * factor,
        t0=trace.t0 + 0.5 * (factor - 1) * trace.dt,
    )


def _export_xlsx(path: Path, frame: Frame, opts: ExportOptions) -> list[str]:
    notices = []
    limit = XLSX_ROWS - 1  # one row is the header
    longest = max(len(t.y) for t in frame.traces.values())
    if longest > limit and opts.xlsx_overflow == "reduce":
        factor = math.ceil(longest / limit)
        frame = replace(frame, traces={k: reduce_trace(t, factor) for k, t in frame.traces.items()})
        opts = replace(opts, envelope=True)
        notices.append(
            f"The record exceeds the {XLSX_ROWS:,} rows of a sheet: every row holds mean, minimum"
            f" and maximum of {factor} samples."
        )
    table = waveform_table(frame, opts)
    sheets = math.ceil(table.rows / limit)
    if sheets > 1:
        notices.append(f"The record was split into {sheets} sheets because a sheet holds {XLSX_ROWS:,} rows.")
    progress = _Progress(opts, table.rows)

    def waveform(start: int) -> Iterator[str]:
        for rows, text in table.blocks(_XLSX_STYLE, start, start + limit):
            yield text
            progress.advance(rows)

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        book = _Workbook(archive)
        for number in range(sheets):
            name = "Waveform" if number == 0 else f"Waveform {number + 1}"
            book.sheet(name, table.titles, waveform(number * limit), [18] + [14] * (len(table.columns) - 1))
        if opts.measurements:
            header = [
                "Measurement",
                "Source",
                "Value",
                "Unit",
                "Mean",
                "Minimum",
                "Maximum",
                "Std. dev.",
                "Count",
            ]
            rows = (
                (m.label, m.source, m.value, m.unit, m.mean, m.minimum, m.maximum, m.std, m.count)
                for m in opts.measurements
            )
            book.sheet("Measurements", header, _xlsx_rows(rows), [24, 14] + [14] * 7)
        if opts.annotations:
            if len(opts.annotations) > limit:
                notices.append(f"Only the first {limit:,} decoded items were written.")
            rows = _annotation_cells({"": opts.annotations[:limit]})
            book.sheet(
                "Decoded", _ANNOTATION_HEADER, _xlsx_rows(rows), [14, 16, 16, 14, 12, 14, 40, 12, 12, 8]
            )
        if opts.header:
            rows = _header_rows(frame, replace(opts, measurements=(), annotations=()))
            book.sheet("Information", ["Item", "Value"], _xlsx_rows(rows), [24, 90])
        book.finish()
    return notices


# --------------------------------------------------------------------------------------
# Tables that are not waveforms
# --------------------------------------------------------------------------------------

_ANNOTATION_HEADER = [
    "Decoder", "Start (s)", "End (s)", "Duration (s)", "Row", "Kind", "Text", "Value", "Value (hex)", "Error",
]  # fmt: skip


def _annotation_cells(groups: Mapping[str, Iterable[Annotation]]) -> Iterator[list[Any]]:
    for name, items in groups.items():
        for a in items:
            has_value = a.value is not None
            yield [
                name, a.t_start, a.t_stop, a.t_stop - a.t_start, a.row, a.kind, a.text,
                a.value if has_value and abs(a.value) < 2**53 else "" if not has_value else str(a.value),
                f"{a.value:#x}" if has_value else "", "error" if a.error else "",
            ]  # fmt: skip


def _write_cells(
    path: Path,
    header: Sequence[str],
    rows: Iterable[Sequence[Any]],
    separator: str,
    decimal: str,
    comments: Iterable[str] = (),
) -> Path:
    """Write a table of texts and numbers; the BOM makes Excel read it as UTF-8."""
    check_options(ExportOptions(separator=separator, decimal=decimal))

    def cell(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.12g}".replace(".", decimal) if math.isfinite(value) else ""
        return quote_cell(str(value), separator)

    with atomic_path(path) as temporary, open(temporary, "w", encoding="utf-8-sig", newline="") as stream:
        stream.writelines(f"# {' '.join(c.split())}\r\n" for c in comments)
        stream.write(separator.join(quote_cell(h, separator) for h in header) + "\r\n")
        stream.writelines(separator.join(map(cell, row)) + "\r\n" for row in rows)
    return path


def export_annotations(
    path: str | os.PathLike[str],
    annotations: Sequence[Annotation] | Mapping[str, Sequence[Annotation]],
    *,
    separator: str = ",",
    decimal: str = ".",
) -> Path:
    """Decoded data as CSV, one row per item.  A mapping gives a name to every decoder."""
    groups = annotations if isinstance(annotations, Mapping) else {"": annotations}
    return _write_cells(Path(path), _ANNOTATION_HEADER, _annotation_cells(groups), separator, decimal)


def export_measurements(
    path: str | os.PathLike[str],
    rows: Sequence[MeasurementRow],
    *,
    separator: str = ",",
    decimal: str = ".",
) -> Path:
    """Table of measurements with statistics as CSV."""
    header = ["Measurement", "Source", "Value", "Unit", "Mean", "Minimum", "Maximum", "Std. dev.", "Count"]
    cells = ([m.label, m.source, float(m.value), m.unit, float(m.mean), float(m.minimum), float(m.maximum), float(m.std), m.count] for m in rows)  # fmt: skip
    return _write_cells(Path(path), header, cells, separator, decimal)


def export_spectrum(
    path: str | os.PathLike[str],
    spectra: Mapping[str, Spectrum],
    *,
    separator: str = ",",
    decimal: str = ".",
    header: bool = True,
) -> Path:
    """Spectra in their display unit as CSV, with one frequency column per frequency grid."""
    usable = {key: s for key, s in spectra.items() if len(s.freq)}
    if not usable:
        raise FileError("There is no spectrum to export.", "Switch the spectrum on first.")
    opts = ExportOptions(separator=separator, decimal=decimal)
    check_options(opts)
    columns: list[_Column] = []
    grids: list[Spectrum] = []
    # Spectra that share a grid stand side by side behind its frequency column.
    order = sorted(usable.items(), key=lambda item: (-len(item[1].freq), item[1].df))
    for key, s in order:
        if not grids or len(grids[-1].freq) != len(s.freq) or abs(grids[-1].df - s.df) > 1e-9 * s.df:
            grids.append(s)
            title = "Frequency (Hz)" if len(grids) == 1 else f"Frequency {len(grids)} (Hz)"
            columns.append(_Column(title, s.freq, "%.10g"))
        columns.append(_Column(f"{key} ({s.label})", s.values(), "%.7g"))
    table = Table(columns)
    path = Path(path)
    with atomic_path(path) as temporary, open(temporary, "w", encoding="utf-8-sig", newline="") as stream:
        if header:
            stream.write(f"# Program: {APP_NAME} {__version__}\r\n# Exported: {local_time(time.time())}\r\n")
            for key, s in order:
                stream.write(
                    f"# {key}: window {s.window}, {s.n_data} samples, {s.sample_rate:.10g} S/s,"
                    f" bin {s.df:.10g} Hz, noise bandwidth {s.enbw_hz:.7g} Hz, averages {s.averages}\r\n"
                )
        stream.write(separator.join(quote_cell(t, separator) for t in table.titles) + "\r\n")
        stream.writelines(text for _, text in table.blocks(_text_style(separator, decimal, "\r\n", True)))
    return path


def export_bode(
    path: str | os.PathLike[str],
    result: BodeResult,
    *,
    separator: str = ",",
    decimal: str = ".",
    note: str = "",
) -> Path:
    """Frequency response as CSV: frequency, dB and degrees, then real and imaginary part.

    The comment lines use the conventions of Touchstone files, so that the numbers can be
    pasted into one: ``DB`` format in hertz.
    """
    if not result.points:
        raise FileError("There is no frequency response to export.", "Run a sweep first.")
    header = [
        "Frequency (Hz)", "Gain (dB)", "Phase (deg)", "Real", "Imaginary",
        "Input (peak)", "Output (peak)", "Input SNR (dB)", "Output SNR (dB)", "Remark",
    ]  # fmt: skip
    rows = (
        [
            float(p.frequency), p.magnitude_db, float(phase), float(p.gain.real), float(p.gain.imag),
            p.input_amplitude, p.output_amplitude, p.input_snr_db, p.output_snr_db, p.message,
        ]
        for p, phase in zip(result.points, result.phase_deg, strict=True)
    )  # fmt: skip
    comments = [f"! {APP_NAME} {__version__}, {local_time(time.time())}", "HZ DB, gain = output / input"]
    comments += [f"! {line}" for line in note.splitlines() if line.strip()]
    return _write_cells(Path(path), header, rows, separator, decimal, comments)


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------

EXPORTERS: dict[str, Exporter] = {
    e.key: e
    for e in (
        Exporter("csv", "CSV text", ".csv", _export_csv, streams=True),
        Exporter("tsv", "Tab-separated text for Excel", ".tsv", _export_tsv, streams=True),
        Exporter("xlsx", "Excel workbook", ".xlsx", _export_xlsx),
        Exporter("json", "JSON", ".json", _export_json, streams=True),
        Exporter("npz", "NumPy archive", ".npz", _export_npz),
        Exporter("mat", "MATLAB file", ".mat", _export_mat),
        Exporter("wav", "WAV audio", ".wav", _export_wav, streams=True),
        Exporter("vcd", "Value change dump (logic)", ".vcd", _export_vcd),
        Exporter("sr", "sigrok session", ".sr", _export_sigrok),
        Exporter("s6022", "Scope Studio session", ".s6022", _export_session),
    )
}
