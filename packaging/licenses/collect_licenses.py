# SPDX-License-Identifier: GPL-3.0-or-later
"""Puts the licence texts of everything in the finished package into its folder ``licenses``.

``packaging/scopestudio.spec`` calls :func:`collect` with the files that PyInstaller is going to bundle, so the
result always describes the package that is being built:

* Every file is traced to the Python distribution it belongs to.  The licence texts are taken from the installed
  distribution.
* ``components.toml`` describes what is not a distribution or has no text in its wheel, with texts in ``texts``.

The build stops with :class:`LicenceError` when a distribution or component has no text, or when nobody knows where a
file comes from.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import sys
import sysconfig
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatch
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEXTS = HERE / "texts"
TABLE = tomllib.loads((HERE / "components.toml").read_text(encoding="utf-8"))

_TEXT_NAME = re.compile(r"licen[cs]e|copying|copyright|notice|legal code", re.IGNORECASE)
_NO_TEXT = (".py", ".pyc", ".pyi", ".json", ".toml")
_REPOSITORY = "https://github.com/1rdscorp/oscilloscope"


class LicenceError(Exception):
    """The package must not be published as it is.  The message lists everything that is missing."""


@dataclass
class Item:
    """An entry of the list, with ``texts`` as path in the folder ``licenses`` -> content."""

    name: str
    version: str = ""
    licence: str = ""
    homepage: str = ""
    source: str = ""
    note: str = ""
    texts: dict[str, bytes] = field(default_factory=dict)
    text_in: Sequence[str] = ()

    @property
    def folder(self) -> str:
        return re.sub(r"[^\w.+-]+", "-", self.name).strip("-")


def normal(name: str) -> str:
    """Name of a distribution as pip compares it."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _key(path) -> str:
    return os.path.normcase(os.path.abspath(path))


def _owners() -> dict[str, metadata.Distribution]:
    return {
        _key(dist.locate_file(file)): dist for dist in metadata.distributions() for file in dist.files or ()
    }


def _python_folders() -> list[str]:
    folders = {sysconfig.get_path("stdlib"), sysconfig.get_path("platstdlib")}
    if sys.platform == "win32":
        folders.add(sys.base_prefix)  # there the DLLs are not below the standard library
    return [_key(folder) + os.sep for folder in folders]


def _ignored(path: str) -> bool:
    return any(fnmatch(path, pattern) for pattern in TABLE["ignore"])


def distribution_item(dist: metadata.Distribution) -> Item:
    """What a distribution says about itself, and all licence texts in it."""
    info = dist.metadata
    name = info["Name"]
    links = dict(
        reversed([part.strip() for part in link.split(",", 1)]) for link in info.get_all("Project-URL", [])
    )
    classifiers = [
        c.rpartition(" :: ")[2] for c in info.get_all("Classifier", []) if c.startswith("License ::")
    ]
    homepage = info.get("Home-page") or next(
        (url for url, label in links.items() if re.search(r"home|source|repo|code", label, re.IGNORECASE)), ""
    )
    item = Item(
        name=name,
        version=dist.version,
        licence=TABLE["licences"].get(normal(name))
        or info.get("License-Expression")
        or info.get("License")
        or ", ".join(classifiers),
        homepage=homepage,
        source=f"https://pypi.org/project/{name}/{dist.version}/#files",
    )
    texts: dict[str, bytes] = {}
    # The texts of the distribution as a whole come first, so that copies of them in subfolders are left out.
    for file in sorted(
        dist.files or (), key=lambda f: (".dist-info" not in f.parts[0], len(f.parts), str(f))
    ):
        path = file.as_posix()
        if not _TEXT_NAME.search(file.name) or file.suffix in _NO_TEXT or _ignored(path):
            continue
        content = Path(dist.locate_file(file)).read_bytes()
        if content.strip() and content not in texts.values():
            path = re.sub(r"^[^/]+\.dist-info/(licenses/)?", "", path)
            texts[path if path.endswith((".txt", ".md")) else path + ".txt"] = content
    item.texts = {f"{item.folder}/{path}": content for path, content in texts.items()}
    return item


def component_item(entry: dict, problems: list[str]) -> Item:
    """An entry of ``components.toml``."""
    if "version_of" in entry:
        try:
            version = metadata.version(entry["version_of"])
        except metadata.PackageNotFoundError:
            version = ""
            problems.append(f"{entry['name']}: the distribution {entry['version_of']} is not installed.")
    else:
        version = platform.python_version() if entry.get("python") else entry.get("version", "")
    numbers = {"version": version, "series": version.rpartition(".")[0]}
    item = Item(
        name=entry["name"],
        version=version,
        licence=entry["licence"],
        homepage=entry["homepage"],
        source=entry.get("source", "").format(**numbers),
        note=entry.get("note", "").strip(),
        text_in=entry.get("text_in", ()),
    )
    for name in (text.format(**numbers) for text in entry.get("texts", ())):
        path = ROOT / "LICENSE" if name == "GPL-3.0.txt" else TEXTS / name
        if path.is_file():
            item.texts[f"{item.folder}/{name}"] = path.read_bytes()
        else:
            hint = f" Run: python packaging/licenses/qt_notices.py {version}" if "qt-notices" in name else ""
            problems.append(f"{item.name} {version}: {path.relative_to(ROOT)} is missing.{hint}")
    return item


def collect(entries: Iterable[tuple[str, str | None]], *, strict: bool = True) -> list[Item]:
    """The components of a package that consists of ``entries``: ``(name in the package, source file)``.

    With ``strict`` a file of unknown origin is an error.  Without it, for test builds on other systems than Windows,
    it is taken for a library of the system.
    """
    owners, python_folders = _owners(), _python_folders()
    program = [_key(ROOT / folder) + os.sep for folder in ("src", "packaging")]
    distributions: dict[str, metadata.Distribution] = {}
    components: dict[str, dict] = {}
    by_distribution = {normal(d): c for c in TABLE["component"] for d in c.get("distributions", ())}
    unknown = []
    for name, source in entries:
        name = name.replace("\\", "/")
        matches = [
            c for c in TABLE["component"] if any(fnmatch(name.lower(), p.lower()) for p in c.get("files", ()))
        ]
        components |= {c["name"]: c for c in matches}
        if not source or source == "-":  # a namespace package
            continue
        key = _key(source)
        if dist := owners.get(key):
            distributions[normal(dist.metadata["Name"])] = dist
        elif key.startswith(tuple(program)):
            pass
        elif name == "base_library.zip" or (
            key.startswith(tuple(python_folders)) and "site-packages" not in key
        ):
            components |= {c["name"]: c for c in TABLE["component"] if c.get("python")}
        elif not matches:
            unknown.append(f"{name} (from {source})")
    distributions.pop("scopestudio", None)

    problems: list[str] = []
    items = []
    for name in sorted(distributions):
        if name in by_distribution:
            components[by_distribution[name]["name"]] = by_distribution[name]
            continue
        items.append(distribution_item(distributions[name]))
    items += [component_item(c, problems) for c in TABLE["component"] if c["name"] in components]

    available = {path for item in items for path in item.texts}
    for item in items:
        problems += [
            f"{item.name}: there is no text {path}." for path in item.text_in if path not in available
        ]
        if not item.texts and not item.text_in:
            problems.append(
                f"{item.name} {item.version} has no licence text. Add it to packaging/licenses/components.toml."
            )
    if strict and unknown:
        problems.append(
            "Nobody knows the licence of these files. Leave them out in scopestudio.spec or describe them in "
            "packaging/licenses/components.toml: " + ", ".join(sorted(unknown))
        )
    if problems:
        raise LicenceError("The licences of the package are not complete.\n* " + "\n* ".join(problems))
    return sorted(items, key=lambda item: item.name.lower())


def overview(items: Sequence[Item], version: str) -> str:
    """Text of the file ``README.txt`` in the folder."""
    out = [
        f"Components of Scope Studio 6022 {version} and their licences\n"
        "\n"
        "Scope Studio 6022 is free software under the GNU General Public License, version 3 or later, see the file\n"
        f"LICENSE beside this folder. Its source code: {_REPOSITORY}/tree/v{version}\n"
        "\n"
        "This list was made while the package was built, from the files that are in it. The texts are in the folders\n"
        "named below. For each component under the GPL or LGPL the line 'Source' leads to the complete source code of\n"
        "the version in this package.\n"
        "\n"
        "Qt, Qt for Python, libusb and python-libusb1 are under the GNU Lesser General Public License. They are\n"
        "separate files, and you may replace them with changed versions that have the same interface:\n"
        "  Qt, Qt for Python   _internal\\PySide6, _internal\\shiboken6\n"
        "  libusb              _internal\\libusb-1.0.dll\n"
        "  python-libusb1      _internal\\usb1\n"
    ]
    for item in items:
        lines = [f"{item.name} {item.version}".strip()]
        for label, value in (("Licence", item.licence), ("Home", item.homepage), ("Source", item.source)):
            if value:
                lines.append(f"  {label + ':':<10}{value}")
        texts = sorted(item.texts) + list(item.text_in)
        lines += [f"  {'Text:' if not n else '':<10}{path}" for n, path in enumerate(texts)]
        lines += [f"  {line}" for line in item.note.splitlines()]
        out.append("\n".join(lines) + "\n")
    return "\n".join(out)


def write(items: Sequence[Item], target: Path, version: str) -> None:
    """Make the folder ``target`` new."""
    if target.exists():
        shutil.rmtree(target)
    for item in items:
        for name, content in item.texts.items():
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    (target / "README.txt").write_text(overview(items, version), encoding="utf-8")
