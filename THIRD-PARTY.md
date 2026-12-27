# Third-party components

Scope Studio 6022 is free software under the GNU General Public License, version 3 or later (see `LICENSE`).
It contains or uses the following components. Their licences are compatible with the GPL-3.0.

| Component | Used for | Licence | Source |
|---|---|---|---|
| Hantek6022API firmware by Jochen Hoenicke, Martin Homuth-Rosemann and others | firmware uploaded to the scope's RAM (`device/firmware/*.hex`, unmodified) | GPL-2.0-or-later / LGPL-2.1-or-later parts, distributed under GPL-3.0 | <https://github.com/Ho-Ro/Hantek6022API> |
| fx2lib by Ubixum, Inc. | part of that firmware | LGPL-2.1-or-later | <https://github.com/djmuhlestein/fx2lib> |
| libusb 1.0 | USB access | LGPL-2.1-or-later | <https://libusb.info> |
| python-libusb1 | Python binding for libusb | LGPL-2.1-or-later | <https://github.com/vpelletier/python-libusb1> |
| Qt 6 and PySide6 | user interface | LGPL-3.0 | <https://www.qt.io>, <https://code.qt.io/cgit/pyside/pyside-setup.git> |
| pyqtgraph | plotting | MIT | <https://www.pyqtgraph.org> |
| NumPy, SciPy (with OpenBLAS) | signal processing | BSD-3-Clause | <https://numpy.org>, <https://scipy.org> |
| ReportLab, Pillow | PDF reports | BSD-3-Clause, MIT-CMU | <https://www.reportlab.com/opensource/> |
| python-sounddevice, PortAudio | sound card output for frequency response | MIT | <https://python-sounddevice.readthedocs.io> |
| Python | runtime | PSF-2.0 | <https://www.python.org> |
| PyInstaller boot loader | start of the packaged program | GPL-2.0 with exception | <https://pyinstaller.org> |

All libraries are separate files in the program folder and can be replaced, as the LGPL requires.

Protocol knowledge comes from [OpenHantek6022](https://github.com/OpenHantek/OpenHantek6022),
[Hantek6022API](https://github.com/Ho-Ro/Hantek6022API) and the
[sigrok project](https://sigrok.org/wiki/Hantek_6022BE). Thank you.

Hantek is a trademark of its owner. This project is not affiliated with Hantek.
