# Third-party components

Scope Studio 6022 is free software under the GNU General Public License, version 3 or later (see `LICENSE`).
It contains or uses the following components. Their licences are compatible with the GPL-3.0.

The packages for Windows have a folder `licenses` in the program folder with the complete licence text of every component,
its exact version, and the address of its source code. `licenses\README.txt` is the list. The build makes this folder from
the files that are really in the package, and stops if a text is missing.

| Component | Used for | Licence | Copyright | Source |
|---|---|---|---|---|
| Hantek6022API firmware | loaded into the RAM of the scope (`device/firmware/*.hex`, unmodified) | LGPL-2.1-or-later, parts GPL-2.0-or-later | Ubixum, Inc.; Jochen Hoenicke; Stefan Brüns; Uwe Hermann; Martin Homuth-Rosemann | [Commit cf6a103](https://github.com/Ho-Ro/Hantek6022API/tree/cf6a1032f1064397b98da6f297f7ba6f71b5fb78/Firmware) |
| fx2lib | part of that firmware | LGPL-2.1-or-later | Ubixum, Inc. | in the same commit |
| libusb | USB access | LGPL-2.1-or-later | Johannes Erdfelt, Daniel Drake, Peter Stuge, Nathan Hjelm, Pete Batard and others | <https://libusb.info> |
| python-libusb1 | Python binding for libusb | LGPL-2.1-or-later | Vincent Pelletier | <https://github.com/vpelletier/python-libusb1> |
| Qt 6 | user interface | LGPL-3.0 | The Qt Company Ltd. and others | <https://download.qt.io/archive/qt/> |
| PySide6, shiboken6 | Python binding for Qt | LGPL-3.0 | The Qt Company Ltd. | <https://code.qt.io/cgit/pyside/pyside-setup.git/> |
| Libraries inside of Qt: FreeType, HarfBuzz, libjpeg-turbo, libpng, libtiff, libwebp, PCRE2, zlib and others | text and pictures | permissive; the notices are in `licenses\Qt` | see there | in the source code of Qt |
| pyqtgraph | plots of the panels | MIT | University of North Carolina at Chapel Hill; Luke Campagnola and others | <https://www.pyqtgraph.org> |
| CET colour maps | part of pyqtgraph | CC-BY-4.0 | Peter Kovesi | <https://colorcet.com> |
| Turbo colour map | part of pyqtgraph | Apache-2.0 | Google LLC | [Article](https://research.google/blog/turbo-an-improved-rainbow-colormap-for-visualization/) |
| Colour maps viridis, magma, plasma, inferno, cividis | part of pyqtgraph | CC0-1.0 | none | <https://bids.github.io/colormap/> |
| numpy | signal processing | BSD-3-Clause | NumPy Developers | <https://numpy.org> |
| scipy | signal processing | BSD-3-Clause, parts under other permissive licences | Enthought, Inc.; SciPy Developers | <https://scipy.org> |
| OpenBLAS, with LAPACK and the GCC run-time library | part of numpy and scipy | BSD-3-Clause; GPL-3.0 with the GCC run-time exception | The OpenBLAS Project; University of Tennessee and others; Free Software Foundation, Inc. | <https://github.com/OpenMathLib/OpenBLAS> |
| reportlab | PDF reports | BSD-3-Clause | ReportLab Inc. | <https://www.reportlab.com/opensource/> |
| Bitstream Vera fonts | PDF reports | Bitstream Vera licence | Bitstream, Inc. | <https://download.gnome.org/sources/ttf-bitstream-vera/1.10/> |
| pillow | pictures in PDF reports | MIT-CMU | Secret Labs AB; Fredrik Lundh; Jeffrey A. Clark and contributors | <https://python-pillow.org> |
| charset-normalizer | needed by reportlab | MIT | TAHRI Ahmed R. | <https://github.com/jawah/charset_normalizer> |
| sounddevice | sound card output | MIT | Matthias Geier | <https://python-sounddevice.readthedocs.io> |
| PortAudio | part of sounddevice | MIT | Ross Bencina and Phil Burk | <https://www.portaudio.com> |
| cffi, pycparser | needed by sounddevice | MIT-0; BSD-3-Clause | Armin Rigo, Maciej Fijalkowski; Eli Bendersky | <https://cffi.readthedocs.io>, <https://github.com/eliben/pycparser> |
| colorama | needed by pyqtgraph | BSD-3-Clause | Jonathan Hartley | <https://github.com/tartley/colorama> |
| Python, with expat, libffi, libmpdec, zlib and others | runtime | PSF-2.0 and permissive licences | Python Software Foundation | <https://www.python.org> |
| OpenSSL | part of Python | Apache-2.0 | The OpenSSL Authors; Eric A. Young; Tim J. Hudson | <https://www.openssl.org> |
| bzip2, XZ Utils (liblzma) | part of Python | bzip2 licence; public domain | Julian R. Seward; Lasse Collin | <https://sourceware.org/bzip2/>, <https://tukaani.org/xz/> |
| pyinstaller, pyinstaller-hooks-contrib | start of the packaged program | GPL-2.0-or-later with an exception for the packaged programs; Apache-2.0 | PyInstaller Development Team; Giovanni Bajo; McMillan Enterprises, Inc. | <https://pyinstaller.org> |
| Microsoft Visual C++ and Universal C run-time libraries | needed by the libraries above | Microsoft licence terms for distributable code | Microsoft Corporation | none |

Only the packages for Windows contain the components from Python to the end of the table. Whoever installs the program from
source gets the libraries from the Python Package Index.

**Replacing a library.** As the LGPL requires, Qt, PySide6, shiboken6, libusb and python-libusb1 are separate files in the
folder `_internal` of the program and can be replaced with changed versions that have the same interface. The Python code of
the other packages is inside of the program files; `packaging\windows\build.ps1` makes these from the source code.

Protocol knowledge comes from [OpenHantek6022](https://github.com/OpenHantek/OpenHantek6022),
[Hantek6022API](https://github.com/Ho-Ro/Hantek6022API) and the
[sigrok project](https://sigrok.org/wiki/Hantek_6022BE). Thank you.

Hantek is a trademark of its owner. This project is not affiliated with Hantek.
