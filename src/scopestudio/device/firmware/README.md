# Firmware for the Hantek 6022 family

The scopes have no program memory for their USB controller (Cypress FX2LP). The host loads a firmware into its RAM
after every power-up; unplugging the scope removes it completely. These two files are unmodified copies from the
**Hantek6022API** project. They were not built by us.

| File | For | USB ID when running | Version (`bcdDevice`) | SHA-256 |
|---|---|---|---|---|
| `dso6022be-firmware.hex` | Hantek DSO-6022BE, Voltcraft DSO-2020 | `04B5:6022` | `0x0210` | `7773d886de861e2a95b159f103135b06391a6433adf0727d3d1e23aec9e65cfd` |
| `dso6022bl-firmware.hex` | Hantek DSO-6022BL (scope mode) | `04B5:602A` | `0x0210` | `9f00b3e26fb4abd2cbd75ed96431ea449f6ce21f7ae3704266c624a60eb35da6` |

The program checks the SHA-256 (calculated with LF line ends) when it loads a file and refuses a changed one. Whoever
replaces a file on purpose has to change the value in `device/protocol.py` too.

## Origin and corresponding source

* Repository: <https://github.com/Ho-Ro/Hantek6022API>, commit `cf6a1032f1064397b98da6f297f7ba6f71b5fb78`
* Files there: `Firmware/DSO6022BE/dso6022be-firmware.hex`, `Firmware/DSO6022BL/dso6022bl-firmware.hex`
* Source: the directories `Firmware/DSO6022BE`, `Firmware/DSO6022BL` and `Firmware/fx2lib` of the same commit
* Direct download of the complete source:
  <https://github.com/Ho-Ro/Hantek6022API/archive/cf6a1032f1064397b98da6f297f7ba6f71b5fb78.tar.gz>

To build it, install `sdcc` and `make` and run `make -C Firmware/DSO6022BE`. The result works like the shipped file but
is not identical byte by byte unless exactly the same SDCC version compiled all parts of it.

## Licence

Copyright (C) 2009 Ubixum, Inc.; (C) 2015 Jochen Hoenicke; (C) 2016 Stefan Brüns; (C) 2016 Uwe Hermann;
(C) 2019-2024 Martin Homuth-Rosemann.

The firmware is derived from the sigrok project's `sigrok-firmware-fx2lafw`. According to the headers of its source
files it is under the GNU Lesser General Public License, version 2.1 or later (`dso6022*.c`, `scope6022.inc`, the library
`fx2lib`), with parts (USB descriptors) under the GNU General Public License, version 2 or later. The Hantek6022API
repository as a whole is under the GNU General Public License, version 3. All of this may be distributed together with
this program under the GPL, version 3 or later. There is no warranty. The licence texts are in the repository above and
in the file `LICENSE` of this program.
