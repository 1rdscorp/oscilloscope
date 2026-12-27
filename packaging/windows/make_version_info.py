# SPDX-License-Identifier: GPL-3.0-or-later
"""Write the Windows version resource for PyInstaller: ``make_version_info.py OUTPUT``."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    source = (ROOT / "src/scopestudio/__init__.py").read_text(encoding="utf-8")
    version = re.search(r'__version__ = "([^"]+)"', source)[1]
    numbers = ([int(n) for n in re.findall(r"\d+", version)] + [0] * 4)[:4]
    strings = {
        "CompanyName": "Scope Studio 6022 contributors",
        "FileDescription": "Scope Studio 6022 - oscilloscope for the Hantek 6022BE",
        "FileVersion": version,
        "InternalName": "ScopeStudio6022",
        "LegalCopyright": "GPL-3.0-or-later",
        "OriginalFilename": "ScopeStudio6022.exe",
        "ProductName": "Scope Studio 6022",
        "ProductVersion": version,
    }
    table = ", ".join(f"StringStruct({k!r}, {v!r})" for k, v in strings.items())
    text = (
        f"VSVersionInfo(ffi=FixedFileInfo(filevers={tuple(numbers)}, prodvers={tuple(numbers)}),\n"
        f"  kids=[StringFileInfo([StringTable('040904B0', [{table}])]),\n"
        f"        VarFileInfo([VarStruct('Translation', [1033, 1200])])])\n"
    )
    target = Path(sys.argv[1])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
