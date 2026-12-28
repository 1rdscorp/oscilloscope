# SPDX-License-Identifier: GPL-3.0-or-later
"""Writes ``requirements-windows.txt``: the exact Python packages of the Windows package, with SHA-256 sums.

    python packaging/lock_requirements.py

``packaging/windows/build.ps1`` installs from that file with ``pip --require-hashes``, so a build takes the same files
from PyPI every time, and refuses changed ones.  Run this script to update the packages on purpose, on any system:
pip chooses the newest versions that ``pyproject.toml`` and the list below allow, for 64-bit Windows and the version
of Python below.  Then look at the difference, build, and commit the file.

After an update of PySide6 or Python the licence texts have to be updated too; the build says so when it is necessary.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from email.parser import HeaderParser
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

HERE = Path(__file__).resolve().parent
TARGET = HERE / "requirements-windows.txt"
PYTHON = "3.13"
#: What the build needs in addition to the dependencies of the program.
BUILD = (
    "PySide6-Essentials==6.12.*",  # the last series of Qt that supports Windows 10
    "pyinstaller>=6.22",
    "setuptools>=77",  # build system of the program
)
#: Values for environment markers; pip would take those of the computer it runs on.
WINDOWS = {
    "implementation_name": "cpython",
    "os_name": "nt",
    "platform_machine": "AMD64",
    "platform_python_implementation": "CPython",
    "platform_system": "Windows",
    "python_full_version": f"{PYTHON}.0",
    "python_version": PYTHON,
    "sys_platform": "win32",
    "extra": "",
}


def download(requirements: list[str], folder: Path) -> None:
    command = [
        sys.executable, "-m", "pip", "download", "--quiet", "--disable-pip-version-check", "--dest", str(folder),
        "--platform", "win_amd64", "--implementation", "cp", "--python-version", PYTHON, "--only-binary=:all:",
    ]  # fmt: skip
    subprocess.run([*command, *requirements], check=True)


def read_wheel(path: Path) -> tuple[str, str, list[Requirement]]:
    """Name, version and what the wheel needs on Windows."""
    with zipfile.ZipFile(path) as wheel:
        name = next(n for n in wheel.namelist() if re.fullmatch(r"[^/]+\.dist-info/METADATA", n))
        head = HeaderParser().parsestr(wheel.read(name).decode("utf-8"))
    needs = [Requirement(text) for text in head.get_all("Requires-Dist", [])]
    return head["Name"], head["Version"], [r for r in needs if r.marker is None or r.marker.evaluate(WINDOWS)]


def resolve(roots: list[str], folder: Path) -> list[tuple[str, str, str]]:
    """Name, version and SHA-256 of the roots and of everything they need."""
    wanted = list(roots)
    while True:
        for old in folder.iterdir():
            old.unlink()
        download(wanted, folder)
        wheels = {}
        for path in folder.glob("*.whl"):
            name, version, needs = read_wheel(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            wheels[canonicalize_name(name)] = (name, version, digest, needs)
        # pip leaves out what only Windows needs when it runs on another system.
        missing = [
            str(r) for *_, needs in wheels.values() for r in needs if canonicalize_name(r.name) not in wheels
        ]
        if not missing:
            break
        wanted += [re.sub(r"\s*;.*", "", text) for text in missing]
    needed, queue = set(), [canonicalize_name(Requirement(text).name) for text in roots]
    while queue:
        if (name := queue.pop()) not in needed:
            needed.add(name)
            queue += [canonicalize_name(r.name) for r in wheels[name][3]]
    return [wheels[name][:3] for name in sorted(needed)]


def main() -> None:
    project = tomllib.loads((HERE.parent / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    with tempfile.TemporaryDirectory() as folder:
        packages = resolve([*project["dependencies"], *BUILD], Path(folder))
    lines = [
        f"# Python packages of the Windows package, for Python {PYTHON} on 64-bit Windows.",
        "# Made by packaging/lock_requirements.py. Do not edit.",
    ]
    lines += [f"{name}=={version} \\\n    --hash=sha256:{digest}" for name, version, digest in packages]
    TARGET.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {TARGET} with {len(packages)} packages")


if __name__ == "__main__":
    main()
