# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the program keeps its files, and how it replaces them without losing the old ones.

=============  ==================================  =======================================
Folder         Windows                             Linux (XDG)
=============  ==================================  =======================================
config         ``%APPDATA%\\ScopeStudio6022``       ``~/.config/scopestudio6022``
data           ``%LOCALAPPDATA%\\ScopeStudio6022``  ``~/.local/share/scopestudio6022``
logs           ``<data>\\logs``                     ``~/.local/state/scopestudio6022/logs``
calibration    ``<config>\\calibration``            ``<config>/calibration``
export         ``Documents\\Scope Studio 6022``     ``~/Documents/Scope Studio 6022``
=============  ==================================  =======================================

The environment variable ``SCOPESTUDIO_HOME`` moves all of them below one folder.  So does
portable mode: if ``portable.flag`` lies next to the program, everything goes into the
folder ``data`` beside it.  If that folder cannot be written, the table applies, and
:func:`storage_notice` says so.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import logging
import os
import re
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

from .. import APP_ID, APP_NAME

log = logging.getLogger(__name__)

ENV_HOME = "SCOPESTUDIO_HOME"
PORTABLE_FLAG = "portable.flag"

_FORBIDDEN = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_RESERVED = re.compile(r"^(con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³])(\..*)?$", re.IGNORECASE)
_REPLACE_ATTEMPTS = 6  # virus scanners and indexers keep new files open for a moment


class FileError(Exception):
    """A problem with a file; the message can be shown to the user as it is."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.hint = hint


# --------------------------------------------------------------------------------------
# Folders
# --------------------------------------------------------------------------------------


def program_dir() -> Path | None:
    """Folder of the packaged program, None when running from source."""
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else None


def _portable_folder() -> Path | None:
    """Where the files belong in portable mode, whether that works or not."""
    folder = program_dir()
    return folder / "data" if folder is not None and (folder / PORTABLE_FLAG).is_file() else None


@functools.lru_cache(maxsize=8)  # one answer for as long as the program runs, or its files would be scattered
def _can_keep_files(root: Path) -> bool:
    """Whether files can be created in ``root`` and its folder for settings.

    Only trying it out tells: the folders may be there from an earlier start on a medium that is write-protected now, or
    belong to an administrator.
    """
    for folder in (root, root / "config"):
        probe = folder / f".{uuid.uuid4().hex[:8]}.tmp"
        try:
            folder.mkdir(exist_ok=True)
            probe.write_bytes(b"x")
            probe.unlink()
        except OSError as error:
            log.warning("portable mode is off, %s cannot be written: %s", folder, error)
            return False
    return True


def portable_root() -> Path | None:
    """Folder for all files in portable mode, else None."""
    root = _portable_folder()
    # E.g. copied to a CD or to C:\Program Files: working is better than insisting.
    return root if root is not None and _can_keep_files(root) else None


def _override() -> Path | None:
    value = os.environ.get(ENV_HOME, "").strip()
    return Path(value).expanduser().absolute() if value else None


def _single_root() -> Path | None:
    return _override() or portable_root()


def storage_notice() -> str:
    """What the user has to know about the place of the files, "" if they are where they belong."""
    root = _portable_folder()
    if root is None or _override() is not None or _can_keep_files(root):
        return ""
    return (
        f"The folder {root} cannot be written, so this portable version keeps its settings in your user profile on this "
        "PC. Copy the program to a folder that can be written to take them along."
    )


def _environment_dir(name: str, default: Path) -> Path:
    """Folder from an environment variable; relative values are invalid by the XDG rules."""
    value = os.environ.get(name, "")
    return Path(value) if value and Path(value).is_absolute() else default


def make_dir(path: Path) -> Path:
    """Create ``path`` with its parents if necessary.  Raises FileError."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise FileError(
            f"The folder {path} cannot be created: {error.strerror or error}.",
            f"Check the permissions, or set the environment variable {ENV_HOME} to another folder.",
        ) from error
    return path


def config_dir() -> Path:
    """Settings, presets and the autosaved state."""
    root = _single_root()
    if root is not None:
        return make_dir(root / "config")
    if sys.platform == "win32":
        return make_dir(_environment_dir("APPDATA", Path.home() / "AppData" / "Roaming") / APP_ID)
    return make_dir(_environment_dir("XDG_CONFIG_HOME", Path.home() / ".config") / APP_ID.lower())


def data_dir() -> Path:
    """Large or machine-specific files."""
    root = _single_root()
    if root is not None:
        return make_dir(root / "data")
    if sys.platform == "win32":
        return make_dir(_environment_dir("LOCALAPPDATA", Path.home() / "AppData" / "Local") / APP_ID)
    return make_dir(_environment_dir("XDG_DATA_HOME", Path.home() / ".local" / "share") / APP_ID.lower())


def log_dir() -> Path:
    """Program log files."""
    root = _single_root()
    if root is not None:
        return make_dir(root / "logs")
    if sys.platform == "win32":
        return make_dir(data_dir() / "logs")
    state = _environment_dir("XDG_STATE_HOME", Path.home() / ".local" / "state")
    return make_dir(state / APP_ID.lower() / "logs")


def calibration_dir() -> Path:
    """Calibration files, one per scope."""
    root = _single_root()
    return make_dir((root if root is not None else config_dir()) / "calibration")


def preset_dir() -> Path:
    """The user's named presets."""
    return make_dir(config_dir() / "presets")


def export_dir() -> Path:
    """Default folder offered for exports, sessions, recordings and reports."""
    root = _single_root()
    if root is not None:
        return make_dir(root / "export")
    return make_dir(_documents() / APP_NAME)


def _documents() -> Path:
    if sys.platform == "win32":
        found = _known_folder_documents()
        if found is not None:
            return found
    folder = Path.home() / "Documents"
    return folder if folder.is_dir() or sys.platform == "win32" else Path.home()


def _known_folder_documents() -> Path | None:
    """The Documents folder as Windows knows it; it is often moved to OneDrive or another drive."""
    import ctypes

    guid = (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID("{FDD39AD0-238F-46AF-ADB4-6C85480369C7}").bytes_le)
    result = ctypes.c_wchar_p()
    try:
        status = ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(result))
        path = result.value
        ctypes.windll.ole32.CoTaskMemFree(result)
    except (AttributeError, OSError):
        return None
    return Path(path) if status == 0 and path else None


# --------------------------------------------------------------------------------------
# File names
# --------------------------------------------------------------------------------------


def safe_filename(name: str, default: str = "unnamed") -> str:
    """``name`` as a file name without suffix that is valid on Windows and Linux."""
    cleaned = _FORBIDDEN.sub("_", name).strip().rstrip(". ")[:100].rstrip(". ")
    if not cleaned:
        return default
    return f"_{cleaned}" if _RESERVED.match(cleaned) else cleaned


def unique_path(path: str | os.PathLike[str]) -> Path:
    """``path``, or ``name_002.ext``, ``name_003.ext`` ... if it already exists."""
    path = Path(path)
    candidate, number = path, 1
    while candidate.exists():
        number += 1
        candidate = path.with_name(f"{path.stem}_{number:03d}{path.suffix}")
    return candidate


# --------------------------------------------------------------------------------------
# Safe replacement of files
# --------------------------------------------------------------------------------------


def largest_file(folder: Path) -> int:
    """Largest file in bytes that the drive of ``folder`` can hold: 4 GB on FAT, 0 = no such limit."""
    return 2**32 - 1 if _file_system(folder).upper().startswith("FAT") else 0


def _file_system(folder: Path) -> str:
    """Name of the file system as Windows calls it, e.g. ``NTFS`` or ``FAT32``; empty if unknown."""
    if sys.platform != "win32":
        return ""
    import ctypes

    kernel = ctypes.windll.kernel32
    root, name = ctypes.create_unicode_buffer(1024), ctypes.create_unicode_buffer(64)
    if not kernel.GetVolumePathNameW(str(folder.absolute()), root, len(root)):
        return ""
    found = kernel.GetVolumeInformationW(root, None, 0, None, None, None, name, len(name))
    return name.value if found else ""


def write_cause(error: OSError) -> str:
    """Why writing failed, as the end of a sentence."""
    if error.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", None)):
        return "the disk is full"
    if error.errno == errno.EFBIG:
        return "the file system does not allow files of this size"
    if isinstance(error, PermissionError):
        return "access to the file was denied"
    if isinstance(error, FileNotFoundError):
        return "the folder no longer exists"
    return str(error.strerror or error)


def write_error(path: Path, error: OSError) -> FileError:
    """Explain why ``path`` could not be written."""
    if isinstance(error, PermissionError):
        return FileError(
            f"{path.name} cannot be written.",
            "Close it in other programs (Excel locks open files), or choose a folder you may write to.",
        )
    if isinstance(error, FileNotFoundError):
        return FileError(f"The folder {path.parent} does not exist.", "Choose another folder.")
    hint = ""
    if error.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", None)):
        hint = "Free some space or choose another drive."
    elif error.errno == errno.EFBIG:
        hint = "FAT32 drives stop at 4 GB; use a drive formatted with NTFS or exFAT."
    return FileError(f"{path.name} was not saved: {write_cause(error)}.", hint)


def read_error(path: Path, error: OSError) -> FileError:
    """Explain why ``path`` could not be read."""
    if isinstance(error, FileNotFoundError):
        return FileError(f"{path.name} does not exist.")
    if isinstance(error, IsADirectoryError) or path.is_dir():
        return FileError(f"{path.name} is a folder, not a file.")
    if isinstance(error, PermissionError):
        return FileError(f"{path.name} cannot be opened.", "It may be in use by another program.")
    return FileError(f"{path.name} cannot be read: {error.strerror or error}.")


@contextlib.contextmanager
def atomic_path(target: str | os.PathLike[str]) -> Iterator[Path]:
    """Temporary path in the folder of ``target`` that takes its place when the block succeeds.

    If the block raises, or the power fails, an existing ``target`` is left as it was.
    Raises :class:`FileError` for problems with the disk.
    """
    target = Path(target)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        try:
            yield temporary
            with open(temporary, "r+b") as stream:
                os.fsync(stream.fileno())
            _replace(temporary, target)
        except OSError as error:
            raise write_error(target, error) from error
    finally:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)


def _replace(source: Path, target: Path) -> None:
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1 or target.is_dir():
                raise
            time.sleep(0.02 * 2**attempt)


def write_text(target: str | os.PathLike[str], text: str) -> None:
    """Replace ``target`` by ``text`` in UTF-8, atomically and with unchanged line ends."""
    with atomic_path(target) as temporary:
        temporary.write_bytes(text.encode("utf-8", errors="replace"))
