# SPDX-License-Identifier: GPL-3.0-or-later
"""Writes the notices of the software inside of Qt: ``texts/qt-notices-VERSION.txt``.

    python packaging/licenses/qt_notices.py 6.12.1

The PySide6 wheels contain Qt but not the licences of the libraries that are compiled into it, such as FreeType,
HarfBuzz, PCRE2 or libpng.  Qt describes them in the files ``qt_attribution.json`` of its source code, with the
licence texts beside them.  This script loads the source archives of the modules that we ship, about 60 MB, and
puts everything that concerns Windows into one file.

The file belongs to the repository.  It has to be made again when ``requirements-windows.txt`` gets another version
of PySide6; the build stops when it is missing.
"""

from __future__ import annotations

import io
import json
import posixpath
import sys
import tarfile
import urllib.request
from pathlib import Path

TEXTS = Path(__file__).resolve().parent / "texts"
#: Modules whose libraries and plug-ins are in the package.
MODULES = ("qtbase", "qtsvg", "qtimageformats")
#: Parts of other operating systems and of the build, by a folder in their path.
NOT_SHIPPED = {
    "android", "cmake", "cocoa", "dbus", "forkfd", "gradle", "linux", "sqlite", "tests", "testinternal",
    "valgrind", "wasm", "wayland", "xcb",
}  # fmt: skip
RULE = "=" * 100


def source_archive(module: str, version: str) -> str:
    series = version.rpartition(".")[0]
    name = f"{module}-everywhere-src-{version}.tar.xz"
    return f"https://download.qt.io/archive/qt/{series}/{version}/submodules/{name}"


def licence_files(archive: bytes) -> dict[str, bytes]:
    """The descriptions and texts of a source archive, by their path in the module."""
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:xz") as tar:
        for member in tar:
            path = member.name.partition("/")[2]
            small = member.isfile() and member.size < 300_000
            text = not path.endswith((".c", ".cpp", ".cc", ".h", ".hpp", ".png", ".svg", ".ttf"))
            if small and text and (path.startswith("LICENSES/") or "3rdparty" in path or "LICEN" in path.upper()
                                   or path.endswith("qt_attribution.json")):  # fmt: skip
                files[path] = tar.extractfile(member).read()
    return files


def as_list(value) -> list:
    return value if isinstance(value, list) else [value] if value else []


def notices(files: dict[str, bytes]) -> list[tuple[str, str]]:
    """``(heading, licence text)`` of the parts of one module."""
    found = []
    for path in sorted(files):
        folder, name = posixpath.split(path)
        if name != "qt_attribution.json" or NOT_SHIPPED & set(folder.split("/")):
            continue
        for part in as_list(json.loads(files[path].decode("utf-8"), strict=False)):
            if "libs" not in part.get("QtParts", ["libs"]):
                continue
            named = [posixpath.normpath(posixpath.join(folder, n))
                     for n in as_list(part.get("LicenseFile")) + as_list(part.get("LicenseFiles"))]  # fmt: skip
            for word in "" if named else part["LicenseId"].replace("(", " ").replace(")", " ").split():
                if word not in ("AND", "OR", "WITH"):
                    named.append(f"LICENSES/{word}.txt")
            copyright_ = part.get("Copyright")
            if not copyright_ and part.get("CopyrightFile"):
                copyright_ = files[posixpath.join(folder, part["CopyrightFile"])].decode("utf-8")
            heading = [
                " ".join(filter(None, (part["Name"], part.get("Version", "")))),
                f"Use:       {' '.join(part.get('QtUsage', '').split())}",
                f"Licence:   {part.get('License', '')} ({part['LicenseId']})",
                f"Home page: {part.get('Homepage', '')}",
                "\n".join(line.strip() for line in "\n".join(as_list(copyright_)).splitlines()).strip(),
            ]
            text = "\n\n".join(files[n].decode("utf-8", "replace").strip("\r\n") for n in named)
            found.append(("\n".join(heading), text.replace("\r\n", "\n")))
    return found


def document(version: str, parts: list[tuple[str, str]]) -> str:
    out = [
        f"Software inside of Qt {version}\n\n"
        "The Qt libraries of this package contain the parts below. The list was made from the source code of\n"
        f"{', '.join(MODULES)} by packaging/licenses/qt_notices.py.\n"
    ]
    first_with: dict[str, int] = {}
    for number, (heading, text) in enumerate(parts, 1):
        if text in first_with:
            text = f"The licence text is the same as in number {first_with[text]}."
        else:
            first_with[text] = number
        out.append(f"{RULE}\n{number}. {heading}\n\n{text}\n")
    return "\n".join(out)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    version = sys.argv[1]
    parts = []
    for module in MODULES:
        address = source_archive(module, version)
        print("loading", address)
        with urllib.request.urlopen(address) as response:
            parts += notices(licence_files(response.read()))
    target = TEXTS / f"qt-notices-{version}.txt"
    target.write_text(document(version, parts), encoding="utf-8", newline="\n")
    for old in TEXTS.glob("qt-notices-*.txt"):
        if old != target:
            old.unlink()
    print(f"wrote {target} with {len(parts)} parts")


if __name__ == "__main__":
    main()
