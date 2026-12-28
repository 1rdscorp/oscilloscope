# SPDX-License-Identifier: GPL-3.0-or-later
"""Session files (``.s6022``): settings, waveforms, history, references, decoded data and notes.

A session is an ordinary ZIP archive, so its content stays accessible without this program::

    manifest.json              format, versions, time, and where every trace is
    settings.json              ScopeSettings
    traces/CH1.npy             samples in channel units; CH1.min.npy / CH1.max.npy = envelope
    history/00012/CH1.npy      older frames
    references/REF1.npy
    annotations.json           decoded data, one list per decoder
    notes.txt

Reading is safe for files from strangers: arrays are parsed without ``pickle``, sizes are
checked before memory is allocated, and nothing is ever unpacked to disk.  Unknown content
is ignored and damaged parts are left out with a warning, so that newer or partly broken
files still open.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import logging
import math
import os
import re
import time
import tokenize
import zipfile
import zlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import IO, Any

import numpy as np

from .. import APP_NAME, __version__
from ..core.types import (
    Frame,
    MathSettings,
    ReferenceSettings,
    ScopeSettings,
    Trace,
    from_dict,
    to_dict,
)
from ..decoders.base import Annotation
from ..dsp.mask import Mask
from .paths import FileError, atomic_path, read_error

log = logging.getLogger(__name__)

SUFFIX = ".s6022"
FORMAT = "scopestudio-session"
#: Version written.  Raise ``MIN_READER`` only if older programs would misread new files.
FORMAT_VERSION = 1
MIN_READER = 1

#: Largest sum of the unpacked parts that is accepted, in bytes.
MAX_TOTAL_BYTES = 4 * 1024**3
#: Largest unpacked JSON or text part in bytes.
MAX_TEXT_BYTES = 256 * 1024**2
#: Longest trace in samples.
MAX_SAMPLES = 256 * 1024**2

#: What reading a damaged archive can raise.
DAMAGED = (zipfile.BadZipFile, zlib.error, ValueError, EOFError, KeyError, NotImplementedError, RuntimeError)
_FRAME_FIELDS = {
    "seq": int, "triggered": bool, "sample_rate": float, "wall_time": float, "stream_time": float,
    "roll": bool, "segment": int, "segments": int, "averages": int, "overrun": bool,
}  # fmt: skip


@dataclass
class Session:
    """Everything a session file holds."""

    settings: ScopeSettings = field(default_factory=ScopeSettings)
    frame: Frame | None = None
    history: list[Frame] = field(default_factory=list)  # oldest first
    references: dict[str, Trace] = field(default_factory=dict)
    annotations: list[list[Annotation]] = field(default_factory=list)  # one list per decoder
    notes: str = ""
    title: str = ""
    device: str = ""
    extra: dict[str, Any] = field(default_factory=dict)  # JSON values of the caller, e.g. window layout
    created: float = 0.0  # Unix time, filled in when loading
    app_version: str = ""
    warnings: list[str] = field(default_factory=list)  # parts that could not be read


# --------------------------------------------------------------------------------------
# JSON helpers, shared with the other file formats
# --------------------------------------------------------------------------------------


def json_ready(value: Any) -> Any:
    """``value`` reduced to what standard JSON can hold; NaN and infinity become None."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: json_ready(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, enum.Enum):
        return json_ready(value.value)
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    if isinstance(value, Iterable):
        return [json_ready(v) for v in value]
    return str(value)


def dump_json(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(json_ready(value), ensure_ascii=False, allow_nan=False, indent=indent)


def settings_from_json(data: Any) -> ScopeSettings:
    """ScopeSettings from untrusted JSON.  Always complete: missing or bad values are defaults."""
    settings = from_dict(ScopeSettings, json_ready(data) if isinstance(data, dict) else {})
    for values, kind in ((settings.math, MathSettings), (settings.references, ReferenceSettings)):
        values[:] = [v if v is not None else kind() for v in values[:4]]
        values.extend(kind() for _ in range(4 - len(values)))
    settings.measurements = [m for m in settings.measurements if m is not None]
    settings.decoders = [d for d in settings.decoders if d is not None]
    settings.spectrum.sources = [s for s in settings.spectrum.sources if isinstance(s, str)]
    return settings


def pack_mask(mask: Mask | None) -> dict[str, Any]:
    """The mask of the mask test as ``extra`` of a session or of the saved state."""
    return {"mask": mask.to_json()} if mask is not None else {}


def unpack_mask(extra: Mapping[str, Any]) -> Mask | None:
    """The mask in ``extra``, None if there is none or if it is damaged."""
    data = extra.get("mask")
    if not data:
        return None
    try:
        # Files of failed waveforms hold the mask as an object instead of a text.
        return Mask.from_json(data) if isinstance(data, str) else Mask.from_dict(data)
    except (TypeError, ValueError) as error:
        log.warning("the mask was left out: %s", error)
        return None


def local_time(unix: float) -> str:
    """ISO 8601 local time with UTC offset and milliseconds; empty if ``unix`` is out of range."""
    try:
        return datetime.fromtimestamp(unix).astimezone().isoformat(timespec="milliseconds")
    except (OverflowError, OSError, ValueError):
        return ""


def _number(data: Mapping[str, Any], key: str, default: float) -> float:
    value = data.get(key)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            value = float(value)
        except OverflowError:
            return default
        return value if math.isfinite(value) else default
    return default


def trace_info(trace: Trace) -> dict[str, Any]:
    """Everything about a trace except its samples."""
    return {
        "name": trace.name,
        "label": trace.label,
        "unit": trace.unit,
        "dt": float(trace.dt),
        "t0": float(trace.t0),
        "lsb": float(trace.lsb),
        "clipped_low": bool(trace.clipped_low),
        "clipped_high": bool(trace.clipped_high),
        "enob_gain": float(trace.enob_gain),
    }


def trace_from_info(
    info: Mapping[str, Any],
    y: np.ndarray,
    y_min: np.ndarray | None = None,
    y_max: np.ndarray | None = None,
) -> Trace:
    """Inverse of :func:`trace_info`.  Raises ValueError if the time axis is unusable."""
    dt = _number(info, "dt", 0.0)
    if dt <= 0:
        raise ValueError("the sample interval is missing")
    if y_min is None or y_max is None or len(y_min) != len(y) or len(y_max) != len(y):
        y_min = y_max = None
    return Trace(
        name=str(info.get("name", "")),
        y=y,
        dt=dt,
        t0=_number(info, "t0", 0.0),
        unit=str(info.get("unit", "V")),
        label=str(info.get("label", "")),
        y_min=y_min,
        y_max=y_max,
        lsb=_number(info, "lsb", 0.0),
        clipped_low=info.get("clipped_low") is True,
        clipped_high=info.get("clipped_high") is True,
        enob_gain=_number(info, "enob_gain", 0.0),
    )


def frame_info(frame: Frame) -> dict[str, Any]:
    """Everything about a frame except traces and settings."""
    return {name: kind(getattr(frame, name)) for name, kind in _FRAME_FIELDS.items()}


def frame_from_info(
    info: Mapping[str, Any], traces: dict[str, Trace], settings: ScopeSettings | None
) -> Frame:
    values: dict[str, Any] = {}
    for name, kind in _FRAME_FIELDS.items():
        if kind is bool:
            values[name] = info.get(name) is True
        elif name in info:
            values[name] = kind(_number(info, name, 1 if name in ("segments", "averages") else 0))
    values.setdefault("seq", 0)
    if not values.get("sample_rate", 0.0) > 0:
        values["sample_rate"] = next((t.sample_rate for t in traces.values()), 0.0)
    return Frame(traces=traces, settings=settings, **values)


# --------------------------------------------------------------------------------------
# Arrays inside ZIP archives
# --------------------------------------------------------------------------------------


def write_npy(archive: zipfile.ZipFile, name: str, array: np.ndarray) -> None:
    array = np.ascontiguousarray(array)
    with archive.open(_member(name), "w", force_zip64=array.nbytes > 2**31 - 2**20) as stream:
        np.lib.format.write_array(stream, array, allow_pickle=False)


def _member(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, time.localtime()[:6])
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    # Samples of an 8-bit converter shrink a lot at any level; the fastest is ten times quicker.
    setattr(info, "compress_level" if hasattr(info, "compress_level") else "_compresslevel", 1)
    return info


def unpacked_size(archive: zipfile.ZipFile, path: Path, max_bytes: int) -> int:
    """Sum of all members in bytes.  Raises FileError if that is more than ``max_bytes``."""
    total = sum(info.file_size for info in archive.infolist())
    if total > max_bytes:
        raise FileError(f"{path.name} needs {total / 1024**3:.1f} GB of memory; that is too much.")
    return total


def read_npy(archive: zipfile.ZipFile, name: str, kinds: str = "fiub") -> np.ndarray:
    """One ``.npy`` member with a dtype of ``kinds``, by default plain numbers.

    Raises ValueError, or one of the zipfile exceptions, if the member is damaged.
    """
    info = archive.getinfo(name)
    with archive.open(info) as stream:
        return read_npy_stream(stream, info.file_size, name, kinds)


def read_npy_stream(stream: IO[bytes], size: int, name: str, kinds: str = "fiub") -> np.ndarray:
    """Array from ``stream`` of ``size`` bytes.  The size in its header is checked before memory is allocated."""
    shape, fortran, dtype = _npy_header(stream)
    count = math.prod(shape)
    if any(n < 0 for n in shape):
        raise ValueError(f"{name} has an invalid header")
    if dtype.hasobject or dtype.kind not in kinds:
        raise ValueError(f"{name} does not hold plain numbers")
    if count > MAX_SAMPLES:
        raise ValueError(f"{name} is larger than {MAX_SAMPLES} samples")
    if count * dtype.itemsize > size:
        raise ValueError(f"{name} is shorter than its header says")
    data = stream.read(count * dtype.itemsize)
    if len(data) != count * dtype.itemsize:
        raise ValueError(f"{name} is truncated")
    array = np.frombuffer(bytearray(data), dtype=dtype)
    array = array.astype(dtype.newbyteorder("="), copy=False)
    return array.reshape(shape, order="F" if fortran else "C")


def _npy_header(stream: IO[bytes]) -> tuple[tuple[int, ...], bool, np.dtype]:
    version = np.lib.format.read_magic(stream)
    try:
        if version == (1, 0):
            return np.lib.format.read_array_header_1_0(stream)
        if version == (2, 0):
            return np.lib.format.read_array_header_2_0(stream)
    except (SyntaxError, tokenize.TokenError) as error:
        raise ValueError("the header is damaged") from error
    raise ValueError("unknown version of the NumPy format")


# --------------------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------------------


def save_session(path: str | os.PathLike[str], session: Session) -> Path:
    """Write ``session`` and return the path, with ``.s6022`` added if it had no suffix.

    An existing file is replaced only when the new one is complete.  Raises FileError.
    """
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(SUFFIX)
    created = time.time()
    manifest: dict[str, Any] = {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "min_reader": MIN_READER,
        "app": APP_NAME,
        "app_version": __version__,
        "created": local_time(created),
        "created_unix": created,
        "title": session.title,
        "device": session.device,
        "extra": session.extra,
    }
    with atomic_path(path) as temporary, zipfile.ZipFile(temporary, "w") as archive:
        writer = _Writer(archive)
        manifest["frame"] = writer.frame(session.frame, "traces") if session.frame else None
        manifest["history"] = [
            writer.frame(frame, f"history/{index:05d}") for index, frame in enumerate(session.history)
        ]
        manifest["references"] = writer.traces(session.references, "references")
        manifest["frame_settings"] = writer.settings
        writer.text("settings.json", dump_json(to_dict(session.settings), indent=1))
        if any(session.annotations):
            writer.text("annotations.json", dump_json(session.annotations))
        if session.notes:
            writer.text("notes.txt", session.notes)
        writer.text("manifest.json", dump_json(manifest, indent=1))
    return path


class _Writer:
    def __init__(self, archive: zipfile.ZipFile) -> None:
        self.archive = archive
        self.settings: list[dict[str, Any]] = []  # frames mostly share their settings
        self._known: dict[str, int] = {}
        self._by_identity: dict[int, int] = {}

    def text(self, name: str, text: str) -> None:
        self.archive.writestr(_member(name), text.encode("utf-8", errors="replace"))

    def frame(self, frame: Frame, folder: str) -> dict[str, Any]:
        info = frame_info(frame)
        info["settings"] = self._settings_index(frame.settings)
        info["traces"] = self.traces(frame.traces, folder)
        return info

    def _settings_index(self, settings: ScopeSettings | None) -> int | None:
        if settings is None:
            return None
        if id(settings) not in self._by_identity:
            data = json_ready(to_dict(settings))
            text = json.dumps(data, sort_keys=True)
            if text not in self._known:
                self._known[text] = len(self.settings)
                self.settings.append(data)
            self._by_identity[id(settings)] = self._known[text]
        return self._by_identity[id(settings)]

    def traces(self, traces: Mapping[str, Trace], folder: str) -> dict[str, Any]:
        entries: dict[str, Any] = {}
        used: set[str] = set()
        for key, trace in traces.items():
            stem = re.sub(r"[^A-Za-z0-9_-]", "_", key) or "trace"
            while stem.lower() in used:
                stem += "_"
            used.add(stem.lower())
            entry = trace_info(trace)
            for part, array in (("file", trace.y), ("min", trace.y_min), ("max", trace.y_max)):
                if array is None:
                    continue
                entry[part] = f"{folder}/{stem}{'' if part == 'file' else '.' + part}.npy"
                write_npy(self.archive, entry[part], np.asarray(array))
            entries[key] = entry
        return entries


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def load_session(
    path: str | os.PathLike[str], *, history: bool = True, max_bytes: int = MAX_TOTAL_BYTES
) -> Session:
    """Read a session.  Parts that cannot be read are left out and named in ``warnings``.

    Raises FileError if the file is no session, was made for a newer program, or is larger
    than ``max_bytes`` when unpacked.
    """
    path = Path(path)
    try:
        with zipfile.ZipFile(path) as archive:
            return _Reader(archive, path, max_bytes).session(history)
    except zipfile.BadZipFile as error:
        raise FileError(
            f"{path.name} is not a session file, or it is damaged.",
            "If it was copied or downloaded, the copy may be incomplete.",
        ) from error
    except MemoryError as error:
        raise FileError(f"{path.name} is too large for the memory of this computer.") from error
    except OSError as error:
        raise read_error(path, error) from error


class _OverBudget(Exception):
    """More arrays were asked for than the file holds."""


class _Reader:
    def __init__(self, archive: zipfile.ZipFile, path: Path, max_bytes: int) -> None:
        self.archive, self.path = archive, path
        self.warnings: list[str] = []
        # Bytes of arrays that may still be unpacked.  A manifest can name the same member again and
        # again, but files of this program never do.
        self.budget = unpacked_size(archive, path, max_bytes)

    def session(self, with_history: bool) -> Session:
        manifest = self._manifest()
        settings_data = self._json("settings.json")
        if settings_data is None:
            self.warnings.append("The settings are missing or damaged; defaults are used.")
        table = manifest.get("frame_settings")
        self.frame_settings = [settings_from_json(s) for s in table] if isinstance(table, list) else []
        session = Session(
            settings=settings_from_json(settings_data),
            notes=self._text("notes.txt") or "",
            title=str(manifest.get("title") or ""),
            device=str(manifest.get("device") or ""),
            created=_number(manifest, "created_unix", 0.0),
            app_version=str(manifest.get("app_version") or ""),
            extra=manifest["extra"] if isinstance(manifest.get("extra"), dict) else {},
        )
        if isinstance(manifest.get("frame"), dict):
            session.frame = self._frame(manifest["frame"], "The waveform")
        entries = manifest.get("history")
        if with_history and isinstance(entries, list):
            frames = (self._frame(e, f"History frame {i + 1}") for i, e in enumerate(entries))
            session.history = [frame for frame in frames if frame is not None]
        session.references = self._traces(manifest.get("references"), "Reference")
        session.annotations = self._annotations()
        session.warnings = self.warnings
        for warning in self.warnings:
            log.warning("%s: %s", self.path.name, warning)
        return session

    def _manifest(self) -> dict[str, Any]:
        manifest = self._json("manifest.json")
        if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
            raise FileError(f"{self.path.name} is not a session of {APP_NAME}.")
        if _number(manifest, "min_reader", 1) > FORMAT_VERSION:
            version = manifest.get("app_version") or "a newer version"
            raise FileError(
                f"{self.path.name} was saved by {APP_NAME} {version} and cannot be read by {__version__}.",
                "Install the current version of the program.",
            )
        if _number(manifest, "version", 1) > FORMAT_VERSION:
            self.warnings.append("The file comes from a newer version; parts of it may be missing.")
        return manifest

    def _text(self, name: str) -> str | None:
        try:
            info = self.archive.getinfo(name)
        except KeyError:
            return None
        if info.file_size > MAX_TEXT_BYTES:
            self.warnings.append(f"{name} is too large and was ignored.")
            return None
        try:
            return self.archive.read(info).decode("utf-8", errors="replace")
        except DAMAGED:
            self.warnings.append(f"{name} is damaged and was ignored.")
            return None

    def _json(self, name: str) -> Any:
        text = self._text(name)
        if text is None:
            return None
        try:
            return json.loads(text)
        except (ValueError, RecursionError):
            return None

    def _frame(self, entry: Any, what: str) -> Frame | None:
        if not isinstance(entry, dict):
            return None
        traces = self._traces(entry.get("traces"), what + ",")
        if not traces:
            return None
        index = entry.get("settings")
        known = isinstance(index, int) and 0 <= index < len(self.frame_settings)
        return frame_from_info(entry, traces, self.frame_settings[index] if known else None)

    def _traces(self, entries: Any, what: str) -> dict[str, Trace]:
        traces: dict[str, Trace] = {}
        for key, entry in entries.items() if isinstance(entries, dict) else ():
            if self.budget < 0:
                break
            try:
                arrays = [
                    self._array(entry[part]) if entry.get(part) else None for part in ("file", "min", "max")
                ]
                if arrays[0] is None:
                    raise ValueError("no samples")
                traces[key] = trace_from_info(entry, *arrays)
            except _OverBudget:
                self.warnings.append(
                    f"{what} {key} and everything after it was left out:"
                    " the file lists the same samples several times."
                )
            except (*DAMAGED, TypeError, AttributeError) as error:
                log.debug("trace %s cannot be read", key, exc_info=True)
                self.warnings.append(f"{what} {key} is damaged and was left out ({error}).")
        return traces

    def _array(self, name: Any) -> np.ndarray:
        self.budget -= self.archive.getinfo(str(name)).file_size
        if self.budget < 0:
            raise _OverBudget
        array = read_npy(self.archive, str(name))
        if array.ndim != 1:
            raise ValueError("not a waveform")
        return array

    def _annotations(self) -> list[list[Annotation]]:
        data = self._json("annotations.json")
        if not isinstance(data, list):
            return []
        return [
            [a for a in map(annotation_from_json, group) if a is not None] if isinstance(group, list) else []
            for group in data
        ]


def annotation_from_json(data: Any) -> Annotation | None:
    """Annotation from untrusted JSON, None if it has no valid position."""
    if not isinstance(data, dict):
        return None
    start, stop = _number(data, "t_start", math.nan), _number(data, "t_stop", math.nan)
    if not (math.isfinite(start) and math.isfinite(stop)):
        return None
    value = data.get("value")
    return Annotation(
        t_start=start,
        t_stop=stop,
        kind=str(data.get("kind", "")),
        text=str(data.get("text", "")),
        short=str(data.get("short", "")),
        value=value if isinstance(value, int) and not isinstance(value, bool) else None,
        row=str(data.get("row", "data")),
        error=data.get("error") is True,
        detail=data["detail"] if isinstance(data.get("detail"), dict) else {},
    )
