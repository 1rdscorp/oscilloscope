# SPDX-License-Identifier: GPL-3.0-or-later
"""Import of waveforms from files of this and other programs.

:func:`load_any` recognises a file by its content, not by its name:

* sessions, recordings, CSV, TSV, JSON, NumPy, MATLAB and WAV files written by this program,
  with settings, units and envelopes restored;
* text with any separator and decimal sign, with or without header, units and time column.
  That covers OpenHantek, LTspice (*File > Export data as text*), Rigol (``Start`` /
  ``Increment`` or ``t0`` / ``tInc`` in the header), Siglent and Tektronix;
* text files of the Hantek programs (``#CLOCK=``, ``#VOLTDIV=`` ...).  No sample of the 6022BE
  program was available, so this is experimental;
* WAV (PCM 8 to 32 bit, float), sigrok sessions, ``.npy``, ``.npz`` and MATLAB level 5 files.

The first two signals become ``CH1`` and ``CH2``, further ones ``REF1`` ... ``REF4``.
"""

from __future__ import annotations

import configparser
import csv
import itertools
import json
import logging
import math
import os
import re
import struct
import warnings
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .. import APP_NAME
from ..core.types import Frame, ScopeSettings, Trace
from ..core.units import parse_si
from .exporters import JSON_FORMAT, WAV_TAG, quote_cell
from .paths import FileError, read_error
from .session import (
    DAMAGED,
    MAX_SAMPLES,
    MAX_TOTAL_BYTES,
    frame_from_info,
    load_session,
    read_npy,
    read_npy_stream,
    settings_from_json,
    trace_from_info,
    unpacked_size,
)

log = logging.getLogger(__name__)

#: Largest text file that is read, in bytes.
MAX_TEXT_FILE = 1024**3
#: Traces beyond this number are ignored.
MAX_TRACES = 16
_KEYS = ("CH1", "CH2", "REF1", "REF2", "REF3", "REF4", "MATH1", "MATH2", "MATH3", "MATH4")
_OWN_KEY = re.compile(r"^(CH|MATH|REF)([1-4])$")


class MissingSampleRate(FileError):
    """The file has no time information; ask for the sample rate and pass it as an option."""


@dataclass
class ImportOptions:
    sample_rate: float = 0.0  # used if the file does not tell; 0 = unknown
    separator: str = ""  # "" = detect; " " = any white space
    decimal: str = ""  # "" = detect


@dataclass
class Imported:
    frame: Frame
    kind: str  # what the file was recognised as, for the user
    notices: list[str] = field(default_factory=list)
    settings: ScopeSettings | None = None  # settings stored in the file


@dataclass
class _Signal:
    name: str
    y: np.ndarray
    dt: float
    t0: float = 0.0
    unit: str = "V"
    y_min: np.ndarray | None = None
    y_max: np.ndarray | None = None
    label: str = ""
    clipped_low: bool = False
    clipped_high: bool = False


def load_any(path: str | os.PathLike[str], options: ImportOptions | None = None) -> Frame:
    """The waveforms in ``path``.  Raises FileError with a message for the user."""
    return import_file(path, options).frame


def import_file(path: str | os.PathLike[str], options: ImportOptions | None = None) -> Imported:
    """Like :func:`load_any`, with notices about what was assumed or left out."""
    path = Path(path)
    options = options or ImportOptions()
    try:
        with open(path, "rb") as stream:
            head = stream.read(4096)
            size = os.fstat(stream.fileno()).st_size
        if not head:
            raise FileError(f"{path.name} is empty.")
        loader = _recognise(path, head)
        result = loader(path, options)
    except OSError as error:
        raise read_error(path, error) from error
    except MemoryError as error:
        raise FileError(f"{path.name} is too large for the memory of this computer.") from error
    except (*DAMAGED, struct.error, csv.Error) as error:
        log.debug("import of %s failed", path, exc_info=True)
        raise FileError(f"{path.name} is damaged or has an unknown layout ({error}).") from error
    if not result.frame.traces:
        raise FileError(f"{path.name} holds no waveform.")
    log.info("imported %s (%d bytes) as %s", path.name, size, result.kind)
    return result


# --------------------------------------------------------------------------------------
# Recognition
# --------------------------------------------------------------------------------------

_Loader = Callable[[Path, ImportOptions], Imported]


def _recognise(path: Path, head: bytes) -> _Loader:
    from .recorder import MAGIC as RECORDING_MAGIC

    if head.startswith(b"PK\x03\x04"):
        return _recognise_zip(path)
    if head[:4] in (b"RIFF", b"RF64", b"RIFX") and head[8:12] == b"WAVE":
        return _load_wav
    if head.startswith(b"\x93NUMPY"):
        return _load_npy
    if head.startswith(RECORDING_MAGIC):
        return _load_recording
    if head.startswith(b"MATLAB 5.0 MAT-file"):
        return _load_mat
    if head.startswith((b"\x89HDF\r\n\x1a\n", b"MATLAB 7.3 MAT-file")):
        raise FileError(
            f"{path.name} is a MATLAB 7.3 or HDF5 file, which cannot be read.",
            "In MATLAB, save it with the option '-v7'.",
        )
    if head.startswith((b"%PDF", b"\x89PNG", b"\xff\xd8\xff", b"\xd0\xcf\x11\xe0")):
        raise FileError(f"{path.name} is a document or an image, not a waveform.")
    text = head.decode("utf-16" if head[:2] in (b"\xff\xfe", b"\xfe\xff") else "latin-1", errors="replace")
    if "\0" in text:
        raise FileError(
            f"The format of {path.name} is unknown.", "Export the waveform as CSV in the other program."
        )
    text = text.lstrip("\ufeff\xef\xbb\xbf \t\r\n")
    if text.startswith("{"):
        return _load_json
    if text.startswith("$") and re.search(r"\$(timescale|date|version|scope|var)\b", text):
        raise FileError(f"{path.name} is a VCD file; it holds logic levels, no waveforms.")
    return _load_text


def _recognise_zip(path: Path) -> _Loader:
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
    if "manifest.json" in names:
        return _load_session
    if {"version", "metadata"} <= names:
        return _load_sigrok
    if "xl/workbook.xml" in names:
        raise FileError(
            f"{path.name} is an Excel workbook, which cannot be read.", "In Excel, save the sheet as CSV."
        )
    if any(name.endswith(".npy") for name in names):
        return _load_npz
    raise FileError(f"{path.name} is a ZIP archive without waveforms.")


# --------------------------------------------------------------------------------------
# Building frames
# --------------------------------------------------------------------------------------


def _frame(signals: Sequence[_Signal], path: Path, notices: list[str], **info: Any) -> Frame:
    """Frame from signals in file order, with names that the rest of the program knows."""
    if len(signals) > MAX_TRACES:
        notices.append(f"Only the first {MAX_TRACES} of {len(signals)} signals were read.")
        signals = signals[:MAX_TRACES]
    own = [s.name.upper() if _OWN_KEY.match(s.name.upper()) else "" for s in signals]
    own = [key if key and own.index(key) == i else "" for i, key in enumerate(own)]
    # Without any CH signal the first ones have to become channels, or nothing could be analysed.
    if not any(key.startswith("CH") for key in own):
        own = [""] * len(signals)
    free = [key for key in _KEYS if key not in own]
    traces: dict[str, Trace] = {}
    for number, (signal, key) in enumerate(zip(signals, own, strict=True), 1):
        key = key or (free.pop(0) if free else f"TRACE{number}")
        traces[key] = Trace(
            name=key,
            y=signal.y,
            dt=signal.dt,
            t0=signal.t0,
            unit=signal.unit,
            label=signal.label if signal.name.upper() == key else signal.name,
            y_min=signal.y_min,
            y_max=signal.y_max,
            clipped_low=signal.clipped_low,
            clipped_high=signal.clipped_high,
        )
    order = {key: i for i, key in enumerate(_KEYS)}
    traces = dict(sorted(traces.items(), key=lambda item: order.get(item[0], len(order))))
    info.setdefault("wall_time", path.stat().st_mtime)
    rate = next((t.sample_rate for t in traces.values()), 0.0)
    return Frame(seq=0, traces=traces, sample_rate=rate, **info)


def _interval(options: ImportOptions, path: Path) -> float:
    if options.sample_rate > 0 and math.isfinite(options.sample_rate):
        return 1.0 / options.sample_rate
    raise MissingSampleRate(
        f"{path.name} does not say how fast the signal was sampled.", "Enter the sample rate."
    )


def _uniform(t: np.ndarray) -> tuple[float, float, np.ndarray | None, str]:
    """Regular axis for time stamps: ``(t0, dt, None, "")``, or new times to interpolate at.

    Rounded time stamps count as regular.  Anything else, like the variable steps of a
    simulator, is resampled at the shortest common step.  Raises ValueError if the times
    do not increase.
    """
    n = len(t)
    if n == 1:
        return float(t[0]), 1.0, None, ""
    span = float(t[-1] - t[0])
    steps = np.diff(t)
    if not span > 0 or not np.isfinite(span) or float(steps.min()) < 0:
        raise ValueError("the time column does not increase")
    dt = span / (n - 1)
    if np.abs(t - (t[0] + np.arange(n) * dt)).max() <= 0.75 * dt:
        return float(t[0]), dt, None, ""
    fine = float(np.percentile(steps[steps > 0], 10))
    count = int(min(max(span / fine, n), 4_000_000, 50 * n)) + 1
    dt = span / (count - 1)
    note = f"The samples were not evenly spaced and were interpolated at {count} points."
    return float(t[0]), dt, t[0] + np.arange(count) * dt, note


def _check_size(path: Path) -> None:
    if path.stat().st_size > 8 * MAX_SAMPLES:
        raise FileError(f"{path.name} is too large.", "Split it into shorter parts.")


def _wall_time(text: Any) -> float | None:
    try:
        return datetime.fromisoformat(str(text)).timestamp()
    except (ValueError, OverflowError, OSError):
        return None


# --------------------------------------------------------------------------------------
# Files of this program
# --------------------------------------------------------------------------------------


def _load_session(path: Path, _options: ImportOptions) -> Imported:
    session = load_session(path, history=False)
    if session.frame is None:
        raise FileError(f"{path.name} holds settings but no waveform.", "Open it as a session instead.")
    traces = dict(session.frame.traces)
    for key, trace in session.references.items():
        traces.setdefault(key, trace)
    session.frame.traces = traces
    return Imported(session.frame, "session", session.warnings, session.settings)


def _load_recording(path: Path, _options: ImportOptions) -> Imported:
    from .recorder import RecordingReader

    with RecordingReader(path) as reader:
        stop = reader.t_stop
        frame = reader.frame(reader.t_start, stop, max_samples=16 * 1024 * 1024, shorten=True)
        notices = []
        end = max(t.t0 + t.duration for t in frame.traces.values())
        if end < stop - 2 * max(t.dt for t in frame.traces.values()):
            notices.append("Only the beginning was read; open the file as a recording to see all of it.")
        if frame.overrun:
            notices.append("The recording has gaps.")
        return Imported(frame, "recording", notices, frame.settings)


def _restore(info: Mapping[str, Any], arrays: Callable[[str, str], np.ndarray | None]) -> Imported:
    """Frame from the description of our own JSON, NumPy and MATLAB files."""
    traces, notices = {}, []
    entries = info.get("traces")
    for key, entry in entries.items() if isinstance(entries, dict) else ():
        y = arrays(key, "y")
        try:
            if y is None:
                raise ValueError("no samples")
            traces[key] = trace_from_info(entry, y, arrays(key, "y_min"), arrays(key, "y_max"))
        except (ValueError, TypeError, AttributeError) as error:
            notices.append(f"{key} was left out: {error}.")
    data = info.get("frame") if isinstance(info.get("frame"), dict) else {}
    settings = settings_from_json(info["settings"]) if isinstance(info.get("settings"), dict) else None
    return Imported(frame_from_info(data, traces, settings), "own", notices, settings)


def _load_json(path: Path, _options: ImportOptions) -> Imported:
    try:
        data = json.loads(_read_text(path))
    except RecursionError as error:
        raise ValueError("nested too deeply") from error
    if not isinstance(data, dict) or data.get("format") != JSON_FORMAT:
        raise FileError(
            f"{path.name} is a JSON file of another program.", f"Only JSON files of {APP_NAME} are supported."
        )
    entries = data.get("traces")
    entries = entries if isinstance(entries, dict) else {}

    def array(key: str, name: str) -> np.ndarray | None:
        values = entries[key].get(name) if isinstance(entries[key], dict) else None
        if not isinstance(values, list):
            return None
        return _compact(np.array(values, dtype=np.float64))  # null becomes nan

    result = _restore(data, array)
    result.kind = "JSON"
    return result


# --------------------------------------------------------------------------------------
# NumPy and MATLAB
# --------------------------------------------------------------------------------------


def _load_npy(path: Path, options: ImportOptions) -> Imported:
    with open(path, "rb") as stream:
        array = read_npy_stream(stream, path.stat().st_size, path.name)
    if array.ndim not in (1, 2):
        raise FileError(f"{path.name} does not hold a waveform.")
    data = np.array(array, dtype=np.float32 if array.dtype.itemsize <= 4 else np.float64)
    columns = [data] if data.ndim == 1 else list(data.T if data.shape[0] >= data.shape[1] else data)
    variables = {f"column {i + 1}": np.ascontiguousarray(c) for i, c in enumerate(columns)}
    return _from_variables(path, variables, options, "NumPy array")


def _load_npz(path: Path, options: ImportOptions) -> Imported:
    variables: dict[str, np.ndarray] = {}
    info = None
    with zipfile.ZipFile(path) as archive:
        unpacked_size(archive, path, MAX_TOTAL_BYTES)
        for name in dict.fromkeys(archive.namelist()):
            if name == "info_json.npy":
                info = _own_info(str(read_npy(archive, name, "U")))
            elif name.endswith(".npy"):
                try:
                    variables[name[:-4]] = read_npy(archive, name)
                except ValueError as error:
                    log.debug("ignored %s: %s", name, error)
    if info is not None:
        return _restore_arrays(info, variables, "NumPy archive")
    return _from_variables(path, variables, options, "NumPy archive")


def _load_mat(path: Path, options: ImportOptions) -> Imported:
    variables: dict[str, np.ndarray] = {}
    info = None
    _check_size(path)
    for name, value in _mat_variables(path.read_bytes()):
        if isinstance(value, np.ndarray):
            variables[name] = value
        elif name == "info_json":
            info = _own_info(value)
    if info is not None:
        return _restore_arrays(info, variables, "MATLAB file")
    return _from_variables(path, variables, options, "MATLAB file")


# Own reader for MATLAB level 5 files after MathWorks' "MAT-File Format": the one of SciPy (1.18)
# crashes the whole program on damaged files, and only numbers and texts are of interest here.
_MAT_NUMBERS = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 9: "f8", 12: "i8", 13: "u8"}
_MAT_TEXTS = {1: "latin-1", 2: "latin-1", 4: "utf-16", 16: "utf-8", 17: "utf-16", 18: "utf-32"}
_MAT_MATRIX, _MAT_COMPRESSED = 14, 15
_MAT_CHAR, _MAT_NUMERIC = 4, range(6, 16)
_MAT_COMPLEX = 0x800


def _mat_variables(data: bytes) -> Iterator[tuple[str, np.ndarray | str]]:
    """Real numeric arrays and one-line texts of a level 5 file; everything else is skipped."""
    order = {b"IM": "<", b"MI": ">"}.get(data[126:128])
    if order is None:
        raise ValueError("no byte order mark")
    room = 8 * MAX_SAMPLES
    for kind, body in _mat_elements(memoryview(data)[128:], order):
        if kind == _MAT_COMPRESSED:
            unpacker = zlib.decompressobj()
            unpacked = unpacker.decompress(body, room)
            if unpacker.unconsumed_tail:
                raise ValueError("the variables are too large")
            room -= len(unpacked)
            kind, body = next(_mat_elements(memoryview(unpacked), order), (0, memoryview(b"")))
        if kind == _MAT_MATRIX:
            name, value = _mat_matrix(body, order)
            if name and value is not None:
                yield name, value


def _mat_elements(data: memoryview, order: str) -> Iterator[tuple[int, memoryview]]:
    """``(type, content)`` of consecutive data elements."""
    position = 0
    while position + 8 <= len(data):
        kind, size = struct.unpack_from(order + "II", data, position)
        position += 8
        if kind >> 16:  # up to four bytes are packed into the tag
            kind, size = kind & 0xFFFF, kind >> 16
            body = data[position - 4 : position][:size]
        else:
            body = data[position : position + size]
            position += size if kind == _MAT_COMPRESSED else size + -size % 8
        if len(body) != size:
            raise ValueError("a variable is cut off")
        yield kind, body


def _mat_matrix(body: memoryview, order: str) -> tuple[str, np.ndarray | str | None]:
    parts = list(itertools.islice(_mat_elements(body, order), 4))
    if len(parts) < 4 or len(parts[0][1]) < 4 or len(parts[1][1]) % 4:
        return "", None
    (flags,) = struct.unpack_from(order + "I", parts[0][1])
    shape = np.frombuffer(parts[1][1], order + "i4").tolist()
    name = bytes(parts[2][1]).decode("latin-1")
    kind, content = parts[3]
    if flags & 0xFF == _MAT_CHAR:
        encoding = _MAT_TEXTS.get(kind, "")
        if len(shape) != 2 or shape[0] != 1 or not encoding:
            return name, None
        if encoding in ("utf-16", "utf-32"):
            encoding += "-le" if order == "<" else "-be"
        return name, bytes(content).decode(encoding, errors="replace")
    if flags & 0xFF not in _MAT_NUMERIC or flags & _MAT_COMPLEX or kind not in _MAT_NUMBERS:
        return name, None
    # MATLAB stores whole numbers in the smallest type that holds them, whatever the array class is.
    dtype = np.dtype(order + _MAT_NUMBERS[kind])
    if any(n < 0 for n in shape) or math.prod(shape) * dtype.itemsize != len(content):
        raise ValueError(f"the variable {name} is damaged")
    return name, np.frombuffer(content, dtype).astype(dtype.newbyteorder("=")).reshape(shape, order="F")


def _own_info(text: str) -> dict[str, Any] | None:
    try:
        info = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return info if isinstance(info, dict) and info.get("format") == JSON_FORMAT else None


def _restore_arrays(info: Mapping[str, Any], variables: Mapping[str, np.ndarray], kind: str) -> Imported:
    def array(key: str, name: str) -> np.ndarray | None:
        stem = re.sub(r"\W", "_", key, flags=re.ASCII)
        stem = stem if stem[:1].isalpha() else f"T{stem}"
        found = variables.get(stem + name[1:])
        return None if found is None else np.ascontiguousarray(found.reshape(-1))

    result = _restore(info, array)
    result.kind = kind
    return result


_TIME_NAMES = {"t", "time", "times", "x", "zeit", "sec", "seconds", "tvec", "timestamps"}
_START_NAMES = {"t0", "tstart", "starttime", "xorigin", "xzero"}
_STEP_NAMES = {
    "dt", "ts", "tinterval", "sampleinterval", "samplinginterval", "sampletime", "increment", "xincrement", "tinc",
}  # fmt: skip
_RATE_NAMES = {
    "fs",
    "rate",
    "samplerate",
    "samplingrate",
    "samplefreq",
    "samplingfrequency",
    "samplefrequency",
}


def _from_variables(
    path: Path, variables: Mapping[str, np.ndarray], options: ImportOptions, kind: str
) -> Imported:
    """Guess the roles of named arrays: the longest ones are signals, one of them may be the time."""
    vectors, scalars = {}, {}
    for name, value in variables.items():
        plain = re.sub(r"[\W_]", "", name).lower()
        if value.size == 1:
            scalars[plain] = float(value.reshape(-1)[0])
        elif value.ndim == 2 and min(value.shape) > 1:
            table = value if value.shape[0] >= value.shape[1] else value.T
            vectors.update({f"{name} {i + 1}": table[:, i] for i in range(min(table.shape[1], MAX_TRACES))})
        elif value.ndim <= 2 or max(value.shape) == value.size:
            vectors[name] = value.reshape(-1)
    if not vectors:
        raise FileError(f"{path.name} holds no waveform.")
    length = max(len(v) for v in vectors.values())
    vectors = {name: v for name, v in vectors.items() if len(v) == length}
    clock = next((n for n in vectors if re.sub(r"[\W_]", "", n).lower() in _TIME_NAMES), None)
    if clock is not None and not _increases(vectors[clock]):
        clock = None
    if clock is None and len(vectors) > 1:
        first = next(iter(vectors))
        clock = first if _looks_like_time(np.asarray(vectors[first], dtype=np.float64)) else None

    notices: list[str] = []
    grid = None
    if clock is not None and len(vectors) > 1:
        t = np.asarray(vectors.pop(clock), dtype=np.float64)
        t0, dt, grid, note = _uniform(t)
        notices += [note] if note else []
    else:
        t0 = next((scalars[n] for n in _START_NAMES if n in scalars), 0.0)
        step = next((scalars[n] for n in _STEP_NAMES if scalars.get(n, 0) > 0), 0.0)
        rate = next((scalars[n] for n in _RATE_NAMES if scalars.get(n, 0) > 0), 0.0)
        dt = step or (1.0 / rate if rate else _interval(options, path))
    signals = []
    for name, values in vectors.items():
        values = np.ascontiguousarray(values)
        if grid is not None:
            values = np.interp(grid, t, values)
        signals.append(_Signal(name, _compact(values), dt, t0))
    return Imported(_frame(signals, path, notices), kind, notices)


def _increases(x: np.ndarray) -> bool:
    x = np.asarray(x, dtype=np.float64)
    return len(x) > 1 and bool(np.isfinite(x).all() and (np.diff(x) >= 0).all() and x[-1] > x[0])


def _looks_like_time(x: np.ndarray) -> bool:
    if len(x) < 3 or not np.isfinite(x).all():
        return False
    steps = np.diff(x)
    middle = float(np.median(steps))
    return middle > 0 and float(np.abs(steps - middle).max()) < 0.01 * middle


def _compact(values: np.ndarray) -> np.ndarray:
    """float32 is exact enough for every 8- to 16-bit source and halves the memory."""
    with np.errstate(over="ignore"):  # beyond 3e38 is infinite for every practical purpose
        return np.asarray(values).astype(np.float32, copy=False)


# --------------------------------------------------------------------------------------
# WAV
# --------------------------------------------------------------------------------------

_WAV_CODES = {2: "ADPCM", 6: "A-law", 7: "\N{GREEK SMALL LETTER MU}-law", 17: "ADPCM", 49: "GSM", 85: "MP3"}


def _load_wav(path: Path, _options: ImportOptions) -> Imported:
    layout, data, comment = _wav_chunks(path)
    code, channels, rate, _, _, bits = struct.unpack("<HHIIHH", layout[:16])
    if code == 0xFFFE and len(layout) >= 26:
        (code,) = struct.unpack("<H", layout[24:26])
    if code not in (1, 3):
        name = _WAV_CODES.get(code, f"code {code}")
        raise FileError(
            f"{path.name} uses the compressed audio format {name}.",
            "Convert it to PCM, for example with Audacity.",
        )
    if not channels or not rate:
        raise ValueError("no channels or no sample rate")
    samples = _wav_samples(data, code, bits, channels)
    if not len(samples):
        raise FileError(f"{path.name} holds no samples.")

    own = _wav_info(comment)
    # Audio editors keep the comment even if they cut or resample the sound; then it is wrong.
    if own is not None and (len(own["channels"]), own["rate"], own["samples"]) == (
        channels,
        rate,
        len(samples),
    ):
        dt = own["dt"]
        signals = []
        for index, entry in enumerate(own["channels"]):
            # Values are stored as a fraction of full scale 32767 (16 bit) or as they are.
            values = samples[:, index] * np.float32(entry["scale"] * (32768.0 if code == 1 else 1.0))
            signal = _Signal(entry["name"], values, dt, own["t0"], entry["unit"])
            signal.label = str(entry.get("label", ""))
            signal.clipped_low = entry.get("clipped_low") is True
            signal.clipped_high = entry.get("clipped_high") is True
            signals.append(signal)
        frame = _frame(signals, path, notices := [], wall_time=own["acquired"], overrun=own["overrun"])
        return Imported(frame, "WAV audio", notices)
    names = {1: ["Mono"], 2: ["Left", "Right"]}.get(channels, [f"Channel {i + 1}" for i in range(channels)])
    signals = [_Signal(names[i], np.ascontiguousarray(samples[:, i]), 1.0 / rate) for i in range(channels)]
    notices = ["Audio files have no voltage scale: full scale was read as 1 V."]
    return Imported(_frame(signals, path, notices), "WAV audio", notices)


def _wav_chunks(path: Path) -> tuple[bytes, np.ndarray, bytes]:
    """``(format, data, comment)``.  Broken sizes, as left by crashed recorders, are tolerated."""
    _check_size(path)
    raw = np.fromfile(path, np.uint8)
    if raw[:4].tobytes() == b"RIFX":
        raise FileError(f"{path.name} is a big-endian WAV file, which is not supported.")
    position, layout, data, comment, long_size = 12, b"", None, b"", 0
    while position + 8 <= len(raw):
        name = raw[position : position + 4].tobytes()
        (size,) = struct.unpack("<I", raw[position + 4 : position + 8].tobytes())
        position += 8
        if name == b"ds64" and size >= 16:
            (long_size,) = struct.unpack("<Q", raw[position + 8 : position + 16].tobytes())
        elif name == b"fmt ":
            layout = raw[position : position + min(size, 64)].tobytes()
        elif name == b"LIST" and raw[position : position + 4].tobytes() == b"INFO":
            comment = raw[position + 4 : position + min(size, 1 << 20)].tobytes()
        elif name == b"data":
            if size == 0xFFFFFFFF:
                size = long_size or len(raw) - position
            data = raw[position : position + size] if size else raw[position:]
            size = len(data)
        position += size + size % 2
    if len(layout) < 16 or data is None:
        raise ValueError("no format or no data chunk")
    return layout, data, comment


def _wav_samples(data: np.ndarray, code: int, bits: int, channels: int) -> np.ndarray:
    """float32 samples of shape (n, channels), full scale = 1."""
    width = (bits + 7) // 8
    if (code, width) not in {(1, 1), (1, 2), (1, 3), (1, 4), (3, 4), (3, 8)}:
        raise FileError(f"WAV files with {bits} bits per sample are not supported.")
    count = len(data) // (width * channels)
    if count * channels > MAX_SAMPLES:
        raise FileError("The WAV file is too long.")
    data = data[: count * channels * width]
    if code == 3:
        return np.frombuffer(data.tobytes(), f"<f{width}").astype(np.float32).reshape(count, channels)
    if width == 1:
        return ((data.astype(np.float32) - 128) / 128).reshape(count, channels)
    if width == 3:
        parts = data.reshape(-1, 3)
        wide = np.zeros((len(parts), 4), np.uint8)
        wide[:, 1:] = parts  # the sign ends up in the top bit
        values = wide.view("<i4")[:, 0]
    else:
        values = np.frombuffer(data.tobytes(), f"<i{width}")
    full = 2.0**31 if width >= 3 else 2.0**15
    return (values / full).astype(np.float32).reshape(count, channels)


def _wav_info(comment: bytes) -> dict[str, Any] | None:
    """The description that our own export stores in the comment field."""
    start = comment.find(WAV_TAG.encode("ascii"))
    if start < 0:
        return None
    try:
        text = comment[start + len(WAV_TAG) :].split(b"\0")[0].decode("ascii")
        data = json.loads(text)
        entries = [
            {**c, "scale": float(c["scale"]), "name": str(c["name"]), "unit": str(c["unit"])}
            for c in data["channels"]
        ]
        info = {name: float(data[name]) for name in ("t0", "dt", "acquired", "rate", "samples")}
    except (ValueError, KeyError, TypeError):
        return None
    if not (info["dt"] > 0 and all(math.isfinite(v) for v in info.values())):
        return None
    if not all(math.isfinite(c["scale"]) for c in entries):
        return None
    return {**info, "channels": entries, "overrun": data.get("overrun") is True}


# --------------------------------------------------------------------------------------
# sigrok
# --------------------------------------------------------------------------------------


def _load_sigrok(path: Path, options: ImportOptions) -> Imported:
    """Session versions 1 and 2, read as in libsigrok's ``session_file.c`` and ``session_driver.c``."""
    notices: list[str] = []
    with zipfile.ZipFile(path) as archive:
        unpacked_size(archive, path, MAX_TOTAL_BYTES)
        if (version := archive.read("version").strip()) not in (b"1", b"2"):
            raise FileError(
                f"Version {version[:8].decode('ascii', 'replace')} of sigrok sessions is unknown."
            )
        if archive.getinfo("metadata").file_size > 1 << 20:
            raise ValueError("the metadata are too long")
        meta = configparser.ConfigParser(
            interpolation=None,
            delimiters=("=",),
            comment_prefixes=("#",),
            strict=False,
            empty_lines_in_values=False,
        )
        meta.optionxform = str  # keys are case-sensitive
        try:
            meta.read_string(archive.read("metadata").decode("utf-8", errors="replace"))
        except configparser.Error as error:
            raise ValueError(str(error)) from error
        section = next((s for s in meta.sections() if s.startswith("device ")), None)
        if section is None:
            raise ValueError("no device section")
        device = meta[section]
        rate = _sigrok_rate(device.get("samplerate", ""))
        dt = 1.0 / rate if rate > 0 else _interval(options, path)
        extra = meta["global"] if meta.has_section("global") else {}
        t0 = _float(extra.get("scopestudio t0", ""), 0.0)
        units = [str(unit) for unit in _json(extra.get("scopestudio units", ""), list)]
        flags = _json(extra.get("scopestudio flags", ""), dict)
        probes = int(_float(device.get("total probes", ""), 0))
        names = set(archive.namelist())

        analog, logic = [], []
        for number, name in _numbered(device, "analog"):
            data = _sigrok_chunks(archive, names, f"analog-1-{number}")
            y = np.frombuffer(data[: len(data) // 4 * 4], "<f4").astype(np.float32)
            unit = units[len(analog)] if len(analog) < len(units) else "V"
            if len(y):
                analog.append(_Signal(name, y, dt, t0, unit))
        captured = device.get("capturefile", "")
        if captured and probes and (not analog or not units):
            size = max(1, int(_float(device.get("unitsize", ""), (probes + 7) // 8)))
            data = _sigrok_chunks(archive, names, captured)
            rows = np.frombuffer(data[: len(data) // size * size], np.uint8).reshape(-1, size)
            for number, name in _numbered(device, "probe")[: MAX_TRACES - len(analog)]:
                if (number - 1) // 8 < size and len(rows):
                    level = (rows[:, (number - 1) // 8] >> ((number - 1) % 8)) & 1
                    logic.append(_Signal(name, level.astype(np.float32), dt, t0, ""))
    if logic:
        notices.append("Logic channels were read as waveforms with the levels 0 and 1.")
    if not analog and not logic:
        raise FileError(f"{path.name} holds no samples.")
    if units:  # written by us: "CH1 clock" is the name and the label
        for signal in analog:
            key, _, label = signal.name.partition(" ")
            if _OWN_KEY.match(key):
                signal.name = key
                notices += [f"{key} is {label}."] if label else []
        clipped = flags.get("clipped")
        for signal, pair in zip(analog, clipped if isinstance(clipped, list) else (), strict=False):
            if isinstance(pair, list) and len(pair) == 2:
                signal.clipped_low, signal.clipped_high = pair[0] is True, pair[1] is True
    frame = _frame(analog + logic, path, notices, overrun=flags.get("overrun") is True)
    return Imported(frame, "sigrok session", notices)


def _numbered(section: Mapping[str, str], prefix: str) -> list[tuple[int, str]]:
    found = [(int(k[len(prefix) :]), v) for k, v in section.items() if re.fullmatch(prefix + r"\d{1,4}", k)]
    return sorted((n, name) for n, name in found if n > 0)


def _sigrok_chunks(archive: zipfile.ZipFile, names: set[str], base: str) -> bytes:
    """The unchunked file ``base``, or ``base-1``, ``base-2`` ... joined."""
    parts = [base] if base in names else []
    while not parts or parts[0] != base:
        name = f"{base}-{len(parts) + 1}"
        if name not in names:
            break
        parts.append(name)
    if sum(archive.getinfo(p).file_size for p in parts) > 8 * MAX_SAMPLES:
        raise FileError("The sigrok session is too long.")
    return b"".join(archive.read(p) for p in parts)


def _sigrok_rate(text: str) -> float:
    m = re.fullmatch(r"\s*([\d.]+)\s*([kKmMgGtT]?)\s*(Hz|hz|HZ)?\s*", text)
    if not m:
        return 0.0
    return _float(m.group(1), 0.0) * {"": 1.0, "k": 1e3, "m": 1e6, "g": 1e9, "t": 1e12}[m.group(2).lower()]


def _float(text: str, default: float) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _json(text: str, kind: type) -> Any:
    """The value in ``text`` if it is a ``kind``, else an empty one."""
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return kind()
    return data if isinstance(data, kind) else kind()


# --------------------------------------------------------------------------------------
# Text: reading and recognising the layout
# --------------------------------------------------------------------------------------

_NUMBER = r"[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?"
_IS_NUMBER = {
    ".": re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$|[+-]?(?:nan|inf(?:inity)?)$", re.IGNORECASE),
    ",": re.compile(r"[+-]?(?:\d+,?\d*|,\d+)(?:[eE][+-]?\d+)?$|[+-]?(?:nan|inf(?:inity)?)$", re.IGNORECASE),
}
#: Unit words of oscilloscope files -> (unit, factor)
_UNIT_WORDS = {
    "volt": ("V", 1.0), "volts": ("V", 1.0), "ampere": ("A", 1.0), "amp": ("A", 1.0), "amps": ("A", 1.0),
    "second": ("s", 1.0), "seconds": ("s", 1.0), "sec": ("s", 1.0), "sekunden": ("s", 1.0),
    "sequence": ("#", 1.0), "sample": ("#", 1.0), "samples": ("#", 1.0), "point": ("#", 1.0),
    "min": ("s", 60.0), "h": ("s", 3600.0),
    "watt": ("W", 1.0), "watts": ("W", 1.0), "hertz": ("Hz", 1.0), "degree": ("\N{DEGREE SIGN}", 1.0),
}  # fmt: skip
_PLAIN_UNITS = (
    "V",
    "A",
    "W",
    "s",
    "S",
    "Hz",
    "Ohm",
    "\N{GREEK CAPITAL LETTER OMEGA}",
    "\N{OHM SIGN}",
    "Pa",
    "g",
)
_PREFIX = {"n": 1e-9, "u": 1e-6, "\N{MICRO SIGN}": 1e-6, "\N{GREEK SMALL LETTER MU}": 1e-6, "m": 1e-3, "k": 1e3, "M": 1e6}  # fmt: skip
_COLUMN = re.compile(r"^(?P<name>.*?)\s*(?:\((?P<a>[^()]*)\)|\[(?P<b>[^\[\]]*)\]|\s/\s*(?P<c>[^/\s]+)|\bin\s+(?P<d>\S+))\s*$")  # fmt: skip
_TIME_COLUMN = re.compile(
    r"^(x|t|time|times|zeit|temps|tiempo|tempo|second|seconds|timebase|elapsed)\b", re.IGNORECASE
)
_SPECTRUM_COLUMN = re.compile(r"^(f|freq|frequency)$", re.IGNORECASE)
_INDEX_COLUMN = re.compile(r"^(x|n|nr|no|index|sample|samples|sequence|point|points|#)\b\.?$", re.IGNORECASE)
_STEP_KEY = re.compile(
    r"\b(sample|sampling|time|horizontal|record|x)\s*(interval|increment|step|period)$"
    r"|^(clock|dt|ts|tinc|interval|increment)$"
)
_RATE_KEY = re.compile(r"(sample|sampling)\s*(rate|frequency|freq)$|^(fs|samplerate|sa rate)$")
_START_KEY = re.compile(r"^(t0|start|start time|x origin|xorigin|trigger offset)$")


def _read_text(path: Path) -> str:
    size = path.stat().st_size
    if size > MAX_TEXT_FILE:
        raise FileError(
            f"{path.name} is too large ({size / 1024**3:.1f} GB).",
            "Split it, or use a binary format such as WAV.",
        )
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


@dataclass
class _Layout:
    separator: str  # "" = white space
    decimal: str
    start: int  # index of the first line with numbers
    fields: int

    def split(self, line: str) -> list[str]:
        if not self.separator:
            return line.split()
        if '"' in line:
            return [f.strip() for f in next(csv.reader([line], delimiter=self.separator), [])]
        return [f.strip() for f in line.split(self.separator)]


def _numeric_fields(fields: Sequence[str], decimal: str) -> int:
    """Number of numeric fields, or 0 if one of them is something else than a number or empty."""
    pattern = _IS_NUMBER[decimal]
    count = 0
    for text in fields:
        if not text:
            continue
        if not pattern.match(text):
            return 0
        count += 1
    return count


def _find_layout(lines: Sequence[str], options: ImportOptions) -> _Layout | None:
    """Separator, decimal sign and first line of the numbers; None if there are none."""
    filled = [i for i in range(len(lines) // 2, len(lines), max(1, len(lines) // 400)) if lines[i].strip()]
    tail = [line for line in lines[-50:] if line.strip()]
    # Headers are over in the second half of the file, unless there are only a few samples.
    for picks in ([lines[i] for i in filled[:200]], tail[-5:], tail[-1:]):
        layout = _best_layout(picks, options)
        if layout is None:
            continue
        for number, line in enumerate(lines):
            fields = layout.split(line)
            if len(fields) == layout.fields and _numeric_fields(fields, layout.decimal):
                layout.start = number
                return layout
    return None


def _best_layout(lines: Sequence[str], options: ImportOptions) -> _Layout | None:
    """The layout that turns most of ``lines`` into the same number of numbers."""
    separators = [options.separator.strip(" ")] if options.separator else ["\t", ";", ",", "|", ""]
    decimals = [options.decimal] if options.decimal else [".", ","]
    best: tuple[tuple[float, ...], _Layout] | None = None
    for rank, separator in enumerate(separators):
        for decimal in decimals:
            if separator == decimal:
                continue
            layout = _Layout(separator, decimal, 0, 0)
            rows = [layout.split(line) for line in lines]
            counts = [_numeric_fields(row, decimal) for row in rows]
            useful = [c for c in counts if c]
            if len(useful) < max(1, 0.5 * len(counts)):
                continue
            typical = max(set(useful), key=useful.count)
            share = useful.count(typical) / len(counts)
            signs = sum(line.count(decimal) for line in lines)
            plausible = decimal == "." or _is_decimal_comma(lines, separator)
            score = (round(share, 1), plausible, min(typical, 2), signs > 0, -rank)
            if best is None or score > best[0]:
                widths = [len(row) for row, count in zip(rows, counts, strict=True) if count]
                layout.fields = max(set(widths), key=widths.count)
                best = score, layout
    return best[1] if best else None


def _is_decimal_comma(lines: Sequence[str], separator: str) -> bool:
    """Are commas decimal signs?  ``0,05;1,2`` says yes, ``1,2,3`` no, ``1,250`` is a guess."""
    if any("." in line for line in lines):
        return False
    if separator:
        return True
    fields = [f for line in lines for f in line.split()]
    if any(f.count(",") > 1 for f in fields):
        return False
    tails = [f.split(",")[1] for f in fields if "," in f]
    if not tails:
        return False
    return any(len(t) > 1 and t.startswith("0") for t in tails) or max(map(len, tails)) > 3


# --------------------------------------------------------------------------------------
# Text: header
# --------------------------------------------------------------------------------------


@dataclass
class _Header:
    names: list[str] = field(default_factory=list)
    units: list[tuple[str, float]] = field(default_factory=list)  # unit and factor per column
    facts: dict[str, str] = field(default_factory=dict)  # lower-case keys
    dt: float = 0.0
    t0: float | None = None
    settings: ScopeSettings | None = None
    axes: set[int] | None = None  # the time columns; None in files of other programs: they are guessed


def _split_unit(text: str, name: str = "", first: bool = False) -> tuple[str, float] | None:
    """``"mV" -> ("V", 0.001)``; None if ``text`` is no unit.

    ``name`` of the column, and whether it is the ``first`` one, tell seconds from siemens, and
    minutes from a minimum.
    """
    text = text.strip().strip("()[]")
    time = bool(_TIME_COLUMN.match(name))
    if (word := text.lower()) in _UNIT_WORDS:
        return _UNIT_WORDS[word] if time or first or word not in ("min", "h") else None
    found = None
    for unit in _PLAIN_UNITS:
        if text == unit:
            found = unit, 1.0
        elif text[1:] == unit and text[0] in _PREFIX:
            found = unit, _PREFIX[text[0]]
    if found is None:
        found = next(((unit, 1.0) for unit in _PLAIN_UNITS if unit.lower() == text.lower()), None)
    return ("s", found[1]) if found and found[0] == "S" and time else found


def _parse_column(title: str, first: bool = False) -> tuple[str, tuple[str, float] | None]:
    """``"CH1 (mV)" -> ("CH1", ("V", 0.001))``, also ``CH1 / V``, ``t in ms``, ``V(out)``."""
    title = title.strip().strip('"').strip()
    simulator = re.match(r"^([VI])\(.+\)$", title, re.IGNORECASE)
    if simulator:
        return title, ("V" if simulator.group(1).upper() == "V" else "A", 1.0)
    rigol = re.match(r"^(CH\d)\s*([mu]?[VAW])$", title, re.IGNORECASE)
    if rigol:
        return rigol.group(1).upper(), _split_unit(rigol.group(2))
    m = _COLUMN.match(title)
    if m and m.group("name"):
        text = next(g for g in (m.group("a"), m.group("b"), m.group("c"), m.group("d")) if g is not None)
        name = m.group("name").strip()
        unit = _split_unit(text, name, first)
        if unit or not m.group("d"):
            return name, unit or (text.strip(), 1.0)
    return title, None


def _quantity(text: str) -> float | None:
    """A number with an optional unit, such as ``1.00E-06``, ``2.5us`` or ``10 MSa/s``."""
    m = re.match(rf"\s*({_NUMBER})\s*([^\s,;]*)", text)
    if not m:
        return None
    number, suffix = m.group(1).replace(",", "."), m.group(2)
    suffix = re.sub(r"(sa/s|s/s|samples/s|sps|hz|sec|s)$", "", suffix, flags=re.IGNORECASE)
    try:
        return parse_si(f"{number}{suffix}", "s")
    except ValueError:
        return float(number)


def _read_header(lines: Sequence[str], layout: _Layout) -> _Header:
    header = _Header()
    rows: list[list[str]] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        comment = line.startswith(("#", "%", "!", ";", "'", "//"))
        plain = line.lstrip("#%!;'/ ") if comment else line
        # "Settings: {...}" of our own files, before anything takes the JSON apart.
        if m := re.match(r'Settings(?::\s*|\t)"?(\{.*\})"?$', plain):
            header.settings = _settings_from_text(m.group(1))
            continue
        for key, value in re.findall(rf"\b(t0|tinc)\s*=\s*({_NUMBER})", plain, re.IGNORECASE):
            header.facts[key.lower()] = value
        plain = re.sub(rf"\b(t0|tinc)\s*=\s*{_NUMBER}\s*s?", "", plain, flags=re.IGNORECASE)
        m = re.match(r"\s*([A-Za-z][^:=\t]{0,40}?)\s*[:=]\s*(.*)$", plain)
        fields = layout.split(plain)
        if m and (comment or len(fields) < layout.fields or layout.fields == 1):
            header.facts.setdefault(m.group(1).strip().lower(), m.group(2).strip().strip('"'))
            continue
        if m := re.match(r'"?([A-Za-z][^,;\t"]{0,40})"?[,;\t]\s*([^,;\t]+)', plain):
            # "Sample Interval,2.0E-9" and "Vertical Units,CH1:V,CH2:V"
            header.facts.setdefault(m.group(1).strip().lower(), m.group(2).strip())
        rows.append(fields)
    _name_columns(header, rows, layout)
    _find_timing(header)
    return header


def _settings_from_text(text: str) -> ScopeSettings | None:
    for candidate in (text, text.replace('""', '"')):
        try:
            data = json.loads(candidate)
        except (ValueError, RecursionError):
            continue
        if isinstance(data, dict):
            return settings_from_json(data)
    return None


def _own_header(lines: Sequence[str], layout: _Layout, log: bool) -> _Header | None:
    """Header of our own CSV and TSV files and measurement logs, None if the file is none of them.

    Their titles are taken literally: only what is called a time is one, and every unit stays as it is.
    """
    facts: dict[str, str] = {}
    for line in lines:
        # A spreadsheet appends empty cells to a comment, and quotes it if it contains the separator.
        if line.startswith('"# '):
            line = layout.split(line)[0]
        if line.startswith("# "):
            name, found, value = line[2:].rstrip(layout.separator).partition(": ")
        else:
            name, found, value = line.partition("\t")
            value = _unquote(value.strip())
        if found:
            facts.setdefault(name.strip().lower(), value.strip())
    last = next((line for line in reversed(lines) if line.strip()), "#")
    if last.startswith("#") or not (log or facts.get("program", "").startswith(APP_NAME)):
        return None
    header = _Header(facts=facts, axes=set())
    titles = layout.split(last) if layout.fields > 1 else [last]
    for index, title in enumerate(map(_unquote, titles)):
        unit = ""
        if title.endswith(")") and " (" in title:
            # The name of a logged value may have parentheses, the name of a trace has none.
            parts = title[:-1].rpartition(" (") if log else title[:-1].partition(" (")
            title, _, unit = parts
        header.names.append(title)
        header.units.append((unit, 1.0))
        is_time = index == 0 if log else unit == "s" and re.fullmatch(r"Time( \d+)?", title)
        if is_time:
            header.axes.add(index)
    header.dt = _quantity(facts.get("sample interval", "")) or 0.0
    header.t0 = _quantity(facts.get("start time", ""))
    if m := re.search(r"\{.*\}", facts.get("settings", "")):
        header.settings = _settings_from_text(m.group())
    return header


def _unquote(cell: str) -> str:
    """Inverse of :func:`~scopestudio.io.exporters.quote_cell`."""
    if len(cell) > 1 and cell[0] == cell[-1] == '"':
        cell = cell[1:-1].replace('""', '"')
    return cell[1:] if cell[:1] == "'" and cell[1:2] in ("=", "+", "-", "@") else cell


def _name_columns(header: _Header, rows: list[list[str]], layout: _Layout) -> None:
    """Column titles are in the last row above the data, units in the title or in a row of their own."""
    rows = [row for row in rows if any(row)]
    if not rows:
        return
    last = rows[-1]
    words = [f for f in last if f]
    units = [_split_unit(f, first=True) for f in words if not re.fullmatch(_NUMBER, f)]
    names = last
    unit_row: list[str] = []
    if units and all(units) and len(rows) > 1 and any(rows[-2]):
        unit_row = last
        names = rows[-2]
        if names and names[0].lower() == "source":  # Siglent
            names = ["time", *names[1:]]
    if len([n for n in names if n]) < min(2, layout.fields) or len(names) > layout.fields + 4:
        return
    parsed = [_parse_column(n, first=i == 0) for i, n in enumerate(names)]
    header.names = [name for name, _ in parsed]
    unit_row = unit_row + [""] * (len(parsed) - len(unit_row))
    header.units = [
        inline or (_split_unit(below, name, first=i == 0) if below else None) or ("", 1.0)
        for i, ((name, inline), below) in enumerate(zip(parsed, unit_row, strict=False))
    ]
    lower = [n.lower() for n in header.names]
    if "increment" in lower and "start" in lower:  # Rigol: the values are one row below the titles
        for name in ("start", "increment"):
            index = lower.index(name)
            if index < len(last):
                header.facts[name] = last[index]


def _find_timing(header: _Header) -> None:
    for key, text in header.facts.items():
        key = re.sub(r"\s*[(\[].*", "", key).strip()
        value = _quantity(text.split(":")[-1])  # "Analog:2.0E-9"
        if value is None:
            continue
        if _STEP_KEY.search(key) and value > 0:
            header.dt = value
        elif _RATE_KEY.search(key) and value > 0 and not header.dt:
            header.dt = 1.0 / value
        elif _START_KEY.search(key):
            header.t0 = value


# --------------------------------------------------------------------------------------
# Text: numbers
# --------------------------------------------------------------------------------------


def _read_numbers(lines: list[str], layout: _Layout, notices: list[str]) -> np.ndarray:
    """All rows as float64 of shape (rows, fields); empty cells are nan."""
    if len(lines) * layout.fields > 2 * MAX_SAMPLES:
        raise FileError("The file holds too many samples.")
    source = lines
    if layout.decimal == ",":
        source = [line.replace(",", ".") for line in lines]
    # Rigol fills columns that are used only in the header with empty cells.
    probe = [layout.split(line) for line in lines[:: max(1, len(lines) // 200)]]
    empty = [i for i in range(layout.fields) if not any(i < len(row) and row[i] for row in probe)]
    if empty:  # or a value that could rarely be measured, which the probe has missed
        for line in lines:
            row = layout.split(line)
            empty = [i for i in empty if i >= len(row) or not row[i]]
            if not empty:
                break
    used = [i for i in range(layout.fields) if i not in empty]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            numbers = np.loadtxt(
                source, delimiter=layout.separator or None, ndmin=2, comments=None, usecols=used
            )
        if len(used) == layout.fields:
            return numbers
        data = np.full((len(numbers), layout.fields), np.nan)
        data[:, used] = numbers
        return data
    except ValueError:
        pass  # empty cells, remarks between the data or a truncated last line
    skipped = 0
    rows = np.full((len(lines), layout.fields), np.nan)
    count = 0
    for line in lines:
        fields = layout.split(line)
        values = [_cell(f, layout.decimal) for f in fields[: layout.fields]]
        if not any(math.isfinite(v) for v in values):
            skipped += bool(line.strip())
            continue
        rows[count, : len(values)] = values
        count += 1
    if skipped:
        notices.append(f"{skipped} lines without numbers were skipped.")
    return rows[:count]


def _cell(text: str, decimal: str) -> float:
    try:
        return float(text.replace(",", ".") if decimal == "," else text)
    except ValueError:
        return math.nan


# --------------------------------------------------------------------------------------
# Text: formats
# --------------------------------------------------------------------------------------


def _load_text(path: Path, options: ImportOptions) -> Imported:
    lines = _read_text(path).splitlines()
    notices: list[str] = []
    if any(
        re.match(r"\s*#(CLOCK|CHANNEL|VOLTDIV|VDIV|SIZE)\s*[:=]", line, re.IGNORECASE) for line in lines[:50]
    ):
        return _load_hantek(path, lines, options)
    if any(line.startswith("Step Information:") for line in lines[:3]):
        steps = [i for i, line in enumerate(lines) if line.startswith("Step Information:")]
        end = steps[1] if len(steps) > 1 else len(lines)
        lines = lines[: steps[0]] + lines[steps[0] + 1 : end]
        notices.append(f"Only the first of {len(steps)} simulation runs was read.")
    if lines and re.match(r"Freq\.?\s", lines[0]):
        raise FileError(f"{path.name} is a frequency response, not a waveform.")
    lines, log = _without_log_columns(lines)
    layout = _find_layout(lines, options)
    if layout is None:
        raise FileError(
            f"No columns of numbers were found in {path.name}.",
            "Check that it is a text export, or set the separator and the decimal sign.",
        )
    if lines[0].startswith(("Record Length,", '"Record Length",')) and layout.fields >= 5:
        # Tektronix: the header is in the first three columns, beside the data.
        table = _read_numbers(
            ["0,0,0," + ",".join(layout.split(x)[3:5]) for x in lines], _Layout(",", ".", 0, 5), []
        )
        data, header = table[:, 3:5], _Header(names=["time", "CH1"], units=[("s", 1.0), ("V", 1.0)])
    else:
        above = lines[: layout.start]
        header = _own_header(above, layout, log) or _read_header(above, layout)
        data = _read_numbers(lines[layout.start :], layout, notices)
        if log:
            data = _until_restart(data, notices)
    signals = _signals_from_table(path, data, header, options, notices, envelopes=not log)
    if header.axes is not None:
        # Without a direction, as older versions wrote it, both are meant.
        marks = re.findall(r"(\w+)((?: low| high)*)", header.facts.get("clipped", ""))
        clipped = {name: words.split() or ["low", "high"] for name, words in marks}
        for signal in signals:
            signal.label = header.facts.get(f"{signal.name.lower()} label", "")
            signal.clipped_low = "low" in clipped.get(signal.name, ())
            signal.clipped_high = "high" in clipped.get(signal.name, ())
    frame = _frame(signals, path, notices)
    frame.settings = header.settings
    frame.overrun = header.axes is not None and "warning" in header.facts
    if (acquired := _wall_time(header.facts.get("acquired", ""))) is not None:
        frame.wall_time = acquired
    frame.triggered = header.facts.get("triggered") == "yes"
    return Imported(frame, "text table", notices, header.settings)


def _without_log_columns(lines: list[str]) -> tuple[list[str], bool]:
    """Files of our measurement logger: drop date, Unix time and alarm texts, keep the elapsed time.

    Returns the lines and whether they are such a file.
    """
    start = next((i for i, line in enumerate(lines[:200]) if line and not line.startswith("#")), 0)
    m = re.match(r"Local time(.)Elapsed \(s\)\1Unix time \(s\)\1", lines[start]) if lines else None
    if m is None:
        return lines, False
    separator = m.group(1)
    titles, *rows = csv.reader(lines[start:], delimiter=separator)
    stop = len(titles) - (titles[-1] == "Alarms")
    kept = [separator.join(quote_cell(title, separator) for title in [titles[1], *titles[3:stop]])]
    kept += [separator.join([row[1], *row[3:stop]]) for row in rows if len(row) >= stop]
    return kept, True


def _until_restart(data: np.ndarray, notices: list[str]) -> np.ndarray:
    """The rows of a log before its elapsed time jumps back, as after a change of the PC clock."""
    known = np.flatnonzero(np.isfinite(data[:, 0]))
    back = np.flatnonzero(np.diff(data[known, 0]) < 0)
    if not len(back):
        return data
    stop = int(known[back[0] + 1])
    notices.append(f"{len(data) - stop} rows were left out, because the elapsed time starts again there.")
    return data[:stop]


def _signals_from_table(
    path: Path,
    data: np.ndarray,
    header: _Header,
    options: ImportOptions,
    notices: list[str],
    *,
    envelopes: bool = True,
) -> list[_Signal]:
    columns = data.shape[1]
    names = (header.names + [""] * columns)[:columns]
    units = (header.units + [("", 1.0)] * columns)[:columns]
    filled = np.isfinite(data).any(axis=0)
    own = header.axes is not None
    spectra = [i for i in range(columns - 1) if _begins_spectrum(names[i], units[i][0], data[:, i])]
    if spectra[:1] == [0]:
        raise FileError(f"{path.name} holds a spectrum, not a waveform.")
    if own:
        usable = [i for i in range(columns) if filled[i] or (names[i] and i not in header.axes)]
    else:
        end = spectra[0] if spectra else columns
        usable = [i for i in range(end) if filled[i] and names[i].lower() not in ("start", "increment")]
        if spectra:
            notices.append(f"The spectrum in the last {columns - end} columns was left out.")
    if not usable:
        raise FileError(f"{path.name} holds no waveform.")
    # "CH1 min" and "CH1 max" belong to "CH1", but one of them alone is a signal like any other.
    bases = {n for n in names if envelopes and f"{n} min" in names and f"{n} max" in names}

    signals: list[_Signal] = []
    axis: tuple[float, float, np.ndarray | None, np.ndarray | None] | None = None
    for position, index in enumerate(usable):
        column = data[:, index]
        if own:
            is_time, scale = index in header.axes, 1.0
        else:
            is_time, scale = _time_role(
                names[index], units[index], column, first=position == 0, alone=len(usable) == 1
            )
        if is_time:
            axis = _axis_from_column(column, scale, header, options, path, notices)
            continue
        if axis is None:
            dt = header.dt or _interval(options, path)
            axis = (header.t0 or 0.0, dt, None, None)
        t0, dt, grid, stamps = axis
        if own and stamps is not None:
            length = len(stamps)  # there is a time for every sample, even for an undefined one
        else:
            known = np.flatnonzero(np.isfinite(column))
            length = int(known[-1]) + 1 if len(known) else len(column)
        y = column[:length]
        if grid is not None and stamps is not None:
            y = np.interp(grid, stamps[: len(y)], y[: len(stamps)])
        unit, factor = units[index]
        y = _compact(y * factor if factor != 1.0 else y)
        name = names[index] or f"Column {index + 1}"
        base, _, what = name.rpartition(" ")
        partner = next((s for s in signals if s.name == base), None)
        if base in bases and what in ("min", "max") and partner is not None and len(partner.y) == len(y):
            setattr(partner, f"y_{what}", y)
            continue
        signals.append(_Signal(name, y, dt, t0, unit if header.names else "V"))
    if not signals:
        raise FileError(f"{path.name} holds a time column but no signal.")
    for signal in signals:
        if signal.y_min is None or signal.y_max is None:
            signal.y_min = signal.y_max = None
        if not own and not signal.unit and _OWN_KEY.match(signal.name.upper()):
            signal.unit = "V"
    return signals


def _begins_spectrum(name: str, unit: str, column: np.ndarray) -> bool:
    """Is this column a frequency axis?  OpenHantek appends the spectrum: ``f / Hz``, ``CH1 / dB``."""
    if unit != "Hz" or not _SPECTRUM_COLUMN.match(name):
        return False
    known = column[np.isfinite(column)]
    if not _increases(known):
        return False
    even = np.linspace(known[0], known[-1], len(known))
    return bool(np.abs(known - even).max() <= 0.75 * (even[1] - even[0]))


def _time_role(
    name: str, unit: tuple[str, float], column: np.ndarray, *, first: bool, alone: bool
) -> tuple[bool, float | None]:
    """Is this column a time axis?  With the factor to seconds, None for a sample counter."""
    if alone:
        return False, 1.0
    known = column[np.isfinite(column)]
    if unit[0] == "#" or (_INDEX_COLUMN.match(name) and unit[0] != "s" and first):
        return first and _increases(known), None
    named = bool(_TIME_COLUMN.match(name))
    if unit[0] == "s" or (unit[0] == "" and named):
        if first and named and name.lower() != "x":
            return True, unit[1]  # if it does not increase, the file is damaged
        # Periods and pulse widths are in seconds, too.
        return _increases(known) and (first or named or bool((np.diff(known) > 0).all())), unit[1]
    # Without a title only a first column of evenly rising numbers can be the time.
    return first and not name and _looks_like_time(known), 1.0


def _axis_from_column(
    column: np.ndarray,
    scale: float | None,
    header: _Header,
    options: ImportOptions,
    path: Path,
    notices: list[str],
) -> tuple[float, float, np.ndarray | None, np.ndarray | None]:
    """``(t0, dt, grid, stamps)``; the last two only for unevenly spaced samples."""
    known = np.flatnonzero(np.isfinite(column))
    stamps = column[: known[-1] + 1]
    if len(known) < len(stamps):  # missing time stamps between others
        stamps = np.interp(np.arange(len(stamps)), known, column[known])
    if scale is None:
        if header.dt or options.sample_rate > 0:
            return header.t0 or 0.0, header.dt or 1.0 / options.sample_rate, None, None
        if len(stamps) > 1 and np.allclose(np.diff(stamps), 1.0):
            _interval(options, path)  # a counter says nothing about time
        scale = 1.0
    stamps = stamps * scale
    if len(stamps) == 1:
        return float(stamps[0]), header.dt or _interval(options, path), None, None
    t0, dt, grid, note = _uniform(stamps)
    if note:
        notices.append(note)
    # The header may state the interval more exactly than rounded time stamps do.
    if grid is None and header.dt and abs(header.dt - dt) * len(stamps) <= 2 * dt:
        dt = header.dt
    return t0, dt, grid, stamps


def _load_hantek(path: Path, lines: list[str], options: ImportOptions) -> Imported:
    """Text files of the Hantek programs: ``#KEY=value`` or ``#KEY:value`` lines, then numbers."""
    notices = ["Reading Hantek text files is experimental: compare the scale with the original."]
    starts = [i for i, line in enumerate(lines) if re.match(r"\s*#CHANNEL\s*[:=]", line, re.IGNORECASE)]
    if len(starts) < 2 or any(b - a < 3 for a, b in itertools.pairwise(starts)):
        starts = [0]
    signals: list[_Signal] = []
    for begin, end in zip(starts, [*starts[1:], len(lines)], strict=True):
        signals += _hantek_block(path, lines[begin:end], options, notices)
    return Imported(_frame(signals, path, notices), "Hantek text file", notices)


def _hantek_block(path: Path, lines: list[str], options: ImportOptions, notices: list[str]) -> list[_Signal]:
    facts = {}
    for line in lines[:100]:
        if m := re.match(r"\s*#\s*([A-Za-z_ ]+?)\s*[:=]\s*(.*?)\s*$", line):
            facts[m.group(1).upper()] = m.group(2)
    rest = [line for line in lines if not line.lstrip().startswith("#")]
    layout = _find_layout(rest, options)
    if layout is None:
        raise FileError(f"No samples were found in {path.name}.")
    dt = _quantity(facts.get("CLOCK", "")) or _interval(options, path)
    unit, factor = _split_unit(facts.get("UNITS", "V")) or (facts["UNITS"], 1.0)
    header = _read_header(rest[: layout.start], layout)
    data = _read_numbers(rest[layout.start :], layout, notices)
    names = (header.names + [""] * layout.fields)[: layout.fields]
    if layout.fields == 1:
        names = [facts.get("CHANNEL", "").replace(" ", "") or "CH1"]
    signals = []
    for index, name in enumerate(names):
        column = data[:, index]
        if not np.isfinite(column).any() or (index == 0 and _TIME_COLUMN.match(name)):
            continue
        used = column[: int(np.flatnonzero(np.isfinite(column))[-1]) + 1]
        signals.append(_Signal(name or f"CH{index + 1}", _compact(used * factor), dt, 0.0, unit))
    if (
        "VOLTDIV" not in facts
        and "VDIV" not in facts
        and all(np.array_equal(s.y, np.rint(s.y)) for s in signals)
    ):
        notices.append("The file has no vertical scale and only whole numbers: these may be converter codes.")
    return signals


def file_filters() -> str:
    """Filter for a file dialog."""
    known: Iterable[str] = ("s6022", "s6rec", "csv", "tsv", "txt", "json", "npz", "npy", "mat", "wav", "sr")
    return f"Waveforms ({' '.join(f'*.{s}' for s in known)});;All files (*)"
