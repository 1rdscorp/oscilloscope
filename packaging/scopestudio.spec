# SPDX-License-Identifier: GPL-3.0-or-later
# pyinstaller --noconfirm --clean packaging/scopestudio.spec
# One folder with two programs that share all libraries: the GUI and a console tool, and beside them the folder
# "licenses" with the licence texts of everything in it.
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent
# collect_submodules() imports the package, and finds nothing if it is not installed.
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "packaging" / "licenses")]
import collect_licenses

APP = "ScopeStudio6022"
WINDOWS = sys.platform == "win32"

# numpy.f2py and scipy.optimize._highspy look unused but SciPy imports them.
EXCLUDES = [
    "tkinter", "matplotlib", "IPython", "pytest", "setuptools", "pkg_resources", "cupy", "numba", "h5py",
    "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets", "PySide6.QtWebEngineCore",
    "scipy.datasets", "scipy.odr", "pyqtgraph.examples", "pyqtgraph.opengl", "OpenGL",
]
DROP = re.compile(
    r"(Qt6?(Quick|Qml|VirtualKeyboard|Pdf)|[\\/]qmltooling[\\/]|[\\/]platforminputcontexts[\\/]"
    r"|PySide6[\\/](Qt[\\/])?translations[\\/]|[\\/]tests[\\/]|-asio\.dll$|libportaudio(32bit|arm64|\.dylib)"
    # The program draws without OpenGL and has no network connections of its own.  PyInstaller would take the
    # OpenSSL for Qt from the PATH of the computer that builds.
    r"|[\\/]opengl32sw\.dll$|[\\/]tls[\\/](lib)?qopensslbackend|^lib(crypto|ssl)-3-x64\.dll$)",
    re.IGNORECASE,
)
# libusb 1.0.30+ is needed for gapless streaming (RAW_IO); the libusb1 wheel carries an older one.
LIBUSB = ROOT / "build" / "libusb" / "libusb-1.0.dll"
# Python packages under the LGPL stay separate files, which can be replaced, instead of a part of the EXE.
SEPARATE = {"usb1": "py", "PySide6": "py", "shiboken6": "py"}


def analyse(script):
    a = Analysis(
        [str(ROOT / "packaging" / script)],
        pathex=[str(ROOT / "src")],
        # The hooks miss ReportLab's fallback font for PDF reports.  Its other fonts are not used, and most of them
        # may not be distributed.
        datas=collect_data_files("scopestudio")
        + collect_data_files("reportlab", includes=["fonts/Vera*.ttf", "fonts/bitstream-vera-license.txt"]),
        binaries=[(str(LIBUSB), ".")] if LIBUSB.exists() else [],
        # Decoders are imported by name.
        hiddenimports=collect_submodules("scopestudio"),
        excludes=EXCLUDES,
        module_collection_mode=SEPARATE,
    )
    a.binaries = [entry for entry in a.binaries if not DROP.search(entry[0])]
    if LIBUSB.exists():
        a.binaries = [entry for entry in a.binaries if not re.match(r"usb1[\\/]libusb", entry[0])]
    a.datas = [entry for entry in a.datas if not DROP.search(entry[0])]
    return a


options = dict(exclude_binaries=True, strip=False, upx=False)
if WINDOWS:
    options.update(
        icon=str(ROOT / "packaging" / "windows" / "scopestudio.ico"),
        version=str(ROOT / "build" / "version_info.txt"),
    )

gui = analyse("run_gui.py")
cli = analyse("run_cli.py")
try:
    licenses = collect_licenses.collect(
        [entry[:2] for a in (gui, cli) for toc in (a.scripts, a.pure, a.binaries, a.datas) for entry in toc],
        strict=WINDOWS,
    )
except collect_licenses.LicenceError as error:
    sys.exit(str(error))
gui_exe = EXE(PYZ(gui.pure), gui.scripts, name=APP, console=False, **options)
cli_exe = EXE(PYZ(cli.pure), cli.scripts, name=APP + "-cli", console=True, **options)
COLLECT(gui_exe, cli_exe, gui.binaries, gui.datas, cli.binaries, cli.datas, name=APP, upx=False)

version = re.search(r'__version__ = "([^"]+)"', (ROOT / "src/scopestudio/__init__.py").read_text(encoding="utf-8"))[1]
collect_licenses.write(licenses, Path(DISTPATH) / APP / "licenses", version)
