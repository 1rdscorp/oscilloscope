# SPDX-License-Identifier: GPL-3.0-or-later
# pyinstaller --noconfirm --clean packaging/scopestudio.spec
# One folder with two programs that share all libraries: the GUI and a console tool.
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent
# collect_submodules() imports the package, and finds nothing if it is not installed.
sys.path.insert(0, str(ROOT / "src"))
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
    r"|PySide6[\\/](Qt[\\/])?translations[\\/]|[\\/]tests[\\/]|-asio\.dll$|libportaudio(32bit|arm64))",
    re.IGNORECASE,
)
# libusb 1.0.30+ is needed for gapless streaming (RAW_IO); the libusb1 wheel carries an older one.
LIBUSB = ROOT / "build" / "libusb" / "libusb-1.0.dll"


def analyse(script):
    a = Analysis(
        [str(ROOT / "packaging" / script)],
        pathex=[str(ROOT / "src")],
        # The hooks miss ReportLab's fallback font for PDF reports.
        datas=collect_data_files("scopestudio") + collect_data_files("reportlab", includes=["fonts/*"]),
        binaries=[(str(LIBUSB), ".")] if LIBUSB.exists() else [],
        # Decoders are imported by name.
        hiddenimports=collect_submodules("scopestudio"),
        excludes=EXCLUDES,
    )
    a.binaries = [entry for entry in a.binaries if not DROP.search(entry[0])]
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
gui_exe = EXE(PYZ(gui.pure), gui.scripts, name=APP, console=False, **options)
cli_exe = EXE(PYZ(cli.pure), cli.scripts, name=APP + "-cli", console=True, **options)
COLLECT(gui_exe, cli_exe, gui.binaries, gui.datas, cli.binaries, cli.datas, name=APP, upx=False)
