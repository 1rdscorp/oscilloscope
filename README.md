# Scope Studio 6022

Scope Studio 6022 is an oscilloscope program for the **Hantek 6022BE** USB scope on Windows 10 and 11. It replaces the
original program: it brings its own driver setup and adds real pre-trigger, 11 trigger types, 21 protocol decoders,
measurements, spectrum, recording and automation to this simple two-channel front end.

![Main window with two signals, cursors and measurements](docs/images/main.png)

It is free software (GPL-3.0-or-later). No scope at hand? The [demo mode](#demo-mode) simulates one, with 46 example
signals. The program was built from the specification in [PROMPT.md](PROMPT.md), which you can use to rebuild or extend it.

> **Status.** Version 1.0.3 works with a first real Hantek 6022BE: its owner reports that it connects and shows the test
> signal correctly. Earlier versions could not connect to it. Everything else is tested only against software models of the
> scope, and the automatic tests of the installer run on Windows Server.
> See [What has not been verified](#what-has-not-been-verified). Reports from real scopes are welcome.

**Contents:** [Features](#features) · [Install](#install) · [First measurement](#first-measurement-in-five-minutes) ·
[Safety](#safety) · [Limits](#limits-of-the-hardware) · [Automation](#automation) ·
[Building](#building-from-source) · [Documentation](#documentation) · [Licence](#licence-and-credits)

## Features

**Trigger and acquisition**

* Trigger types: edge, pulse width, runt, window, slope time, timeout, interval, Nth edge, pattern, serial bus, video;
  with hold-off, hysteresis and five kinds of coupling
* True pre-trigger, because the program searches a continuous stream
* Sample, peak detect, high resolution, average, envelope and equivalent-time sampling
* 5 ns to 1000 s per division, up to 16 million samples per channel, roll mode
* Segmented memory; history of past waveforms to browse, overlay and search

**Display**

* Persistence with colour grading, XY, zoom window, four reference traces, cursors that snap to edges
* Dark, light, high-contrast and print themes; colours that can be told apart with red-green colour blindness

**Measurement and analysis**

* 79 automatic measurements with statistics, trend and histogram; reciprocal counter, voltmeter, totaliser
* Four math channels with 59 functions; everything works on math traces too
* Spectrum with 14 windows, peak table, THD, SNR, ENOB; spectrogram
* Mask test, power analysis with harmonics, jitter and eye diagram, frequency response with the sound card, I-V curves

**Decoders**, also as trigger: UART, I²C, SPI, CAN and CAN FD, LIN, 1-Wire, I²S, Manchester, DMX512, MIDI, Modbus RTU,
SENT, NEC and RC-5 infrared, WS2812, PWM, DALI, DCC, PS/2, quadrature encoder, two-line state

**Files and automation**

* Gapless recording to disk, data logger with alarms, sessions, presets, PDF report
* Export: CSV, TSV, Excel, JSON, NumPy, MATLAB, WAV, VCD, sigrok, PNG, SVG
* SCPI server, Python scripts, command line

| | |
|---|---|
| ![I2C decoder](docs/images/i2c.png) I²C decoder with event table | ![Eye diagram](docs/images/eye.png) Persistence and eye diagram |
| ![Spectrum](docs/images/spectrum.png) Spectrum with peak table | ![Power analysis](docs/images/power.png) Harmonics with IEC 61000-3-2 limits |
| ![Frequency response](docs/images/bode.png) Frequency response of a filter | ![Mask test](docs/images/mask.png) Mask test finds a runt pulse |

More pictures: [measurements](docs/images/measurements.png), [XY](docs/images/xy.png),
[pulse width trigger and history](docs/images/glitch.png), [calibration](docs/images/calibration.png),
[light theme with zoom window](docs/images/light.png). All of them show the demo device.

## Install

1. Download `ScopeStudio6022-<version>-setup.exe` from the
   [Releases page](https://github.com/1rdscorp/oscilloscope/releases). If there is no release yet, open the newest green
   run under [Actions](https://github.com/1rdscorp/oscilloscope/actions/workflows/build.yml) and download the artifact
   `ScopeStudio6022-windows` (this needs a GitHub account).
2. Start it. Windows SmartScreen may say *Windows protected your PC*, because the setup is not signed with a purchased
   certificate. Compare the SHA-256 sum with `SHA256SUMS.txt` of the release if you like, then choose
   *More info > Run anyway*.
3. Leave *Set up the USB driver* ticked. Connect the scope and start the program.

You need 64-bit Windows 10 (version 1809 or later) or Windows 11.

**What the driver step does.** It tells Windows to use its own WinUSB driver for the scope. No foreign driver is installed.
Windows wants a signature for this, so the step creates a certificate on your PC, signs one description file with it and
destroys the private key. While WinUSB is assigned, the original program from Hantek cannot find the scope.

**Undoing it.** *Help > USB driver assistant > Remove driver*, or uninstall the program. Both remove the certificate too.

**Without this step.** Untick it and assign WinUSB with [Zadig](https://zadig.akeo.ie) or the Device Manager, once for the
USB ID `04B4:6022` and, after the firmware was loaded, once for `04B5:6022`. The
[manual](docs/MANUAL.md#assigning-the-driver-by-hand) has the steps.

**Portable version.** Unpack `ScopeStudio6022-<version>-portable.zip` anywhere and start `ScopeStudio6022.exe`. All settings
stay in this folder, if it can be written. The driver still has to be set up once per PC, from the Help menu.

**Windows for ARM** accepts only drivers that Microsoft has signed, so the driver step does not work there. Assign WinUSB with
the Device Manager. Nobody has tried the program on such a PC.

### Demo mode

Choose *Demo mode* in the welcome window or in the Tools menu, or start the program with `--demo`. *Tools > Demo signals*
has 46 examples, from a noisy sine to a CAN bus, each with matching settings. Your own settings are put aside and come back
when you connect the scope.

## First measurement in five minutes

1. Put the probe on CH1. Slide its switch to ×10 and choose *Probe ×10* in the CH1 section at the right.
2. Hold the tip to the test terminal of the scope and clip the ground to the terminal beside it.
3. Press **Auto set** (Ctrl+A). You see a square wave of 1 kHz from 0 to 2 V.
4. If the corners are not square: *Tools > Probe assistant* shows how to turn the trimmer.
5. Turn the knobs with the mouse wheel, with Shift for fine steps. **Space** stops and starts.
6. Before the first serious measurement: *Tools > Calibration > Zero*, ten seconds with shorted inputs.

## Safety

> **Never connect the scope to mains voltage.**
>
> * Measuring range: **±5 V** at the socket (±50 V with a ×10 probe).
> * Absolute maximum: **±35 V** at the socket. More destroys the input.
> * The ground clip **is** the ground of the PC and mains earth. On a live part it makes a short circuit through your PC.
>   It can kill you.
> * For mains, motor drives and switching power supplies use an isolated differential probe.

## Limits of the hardware

No software can change these:

| Limit | Consequence |
|---|---|
| 8 bits | One step is about 40 mV in the ±5 V range and 4 mV in the ±0.5 V range |
| 20 MHz analog bandwidth (vendor figure) | Faster signals are weakened and rounded |
| 24 MS/s with one channel, 12 MS/s with two, for a continuous stream | A 5 MHz square wave looks like a sine |
| 30 MS/s (15 MS/s with two channels) only in blocks | Blind between the blocks |
| 48 MS/s only 2000 samples at a time | Experimental, switched off by default |
| No trigger circuit | The trigger works on samples. Events between two samples are not seen |
| No coupling capacitor | *AC* is calculated; the input still takes the whole voltage |
| The converter does not report lost samples | The program compares the received amount with the time and shows the **link quality** |

What this program does **not** do: other scopes than those below, logic analyser mode of the 6022BL, more than two
channels or several scopes at once, a signal generator output (apart from the test terminal and the sound card),
other systems than Windows as a finished package. From source it also starts on Linux. The manual lists
[further limits](docs/MANUAL.md#limits-of-the-program).

## What has not been verified

**Tested automatically** on virtual machines with Windows Server 2022 and Windows Server 2025 (build 26100, the same
generation as Windows 11 24H2): installation, installation and removal of the driver package, self-test of the installed
program with the demo device, and its removal. On Windows Server 2022 also that Windows assigns WinUSB to all USB IDs, with
stand-in devices that have only the ID.

**Not verified:**

* More than one real scope. One 6022BE connects and shows its 1 kHz test signal correctly (user report, December 2026).
  The 6022BL and the DSO-2020 have not been tried
* Accuracy of voltage and time on a real scope
* Gap-free streaming at 24 MB/s on real Windows PCs, over hours
* Windows 10 and Windows 11 as they are installed on PCs, and Windows for ARM
* The first driver installation on many different PCs
* Behaviour with bad cables, hubs and unusual USB controllers

**How you can check it:** *Tools > Connect or change scope > Details* shows USB speed, RAW_IO, link quality and the number of
gaps. The status bar has a lamp for the link quality: green means that at least 98.5 % of the samples arrive. Run at 24 MS/s
for some minutes and see whether *dropped* stays at 0. [docs/TESTING.md](docs/TESTING.md) has a checklist.

**How to report it:** press *Copy report* on the Details page and paste it into an
[issue](https://github.com/1rdscorp/oscilloscope/issues). "Everything works" is useful too.

## Supported devices

| Device | USB ID before / after the firmware is loaded |
|---|---|
| Hantek 6022BE | `04B4:6022` / `04B5:6022` |
| Hantek 6022BL (scope mode only) | `04B4:602A` / `04B5:602A` |
| Voltcraft DSO-2020 | `04B4:2020` / `04B5:6022` |

The firmware is loaded into the RAM of the scope at every connection. Nothing is changed permanently.

## Keyboard shortcuts

Space run/stop · Enter single · T force trigger · Ctrl+T level 50 % · Ctrl+A auto set · arrow keys time and volts per
division · 1, 2 channels · C cursors · Z zoom · F1 manual · F2 spectrum · F3 recorder · F4 mask test · F5 measurements ·
F6 decoder · F7 XY · F8 history · F9 persistence · F12 screenshot · Ctrl+Z undo. All can be changed under
*Help > Keyboard shortcuts*.

## Automation

**A script** in the program (*Tools > Script console*) or with `scopestudio-cli script file.py`:

```python
scope.autoset()
scope.capture(timeout=5)
print("Frequency:", scope.measure("freq", "CH1"), "Hz")
scope.save("trace.csv")
```

**SCPI** over TCP, like a bench instrument. Switch it on in the preferences, or start `scopestudio-cli scpi --demo`, which
sets the scope running too:

```python
import socket

with socket.create_connection(("127.0.0.1", 5025), timeout=10) as connection:
    connection.sendall(b"*IDN?;:MEASure:VPP? CH1\n")
    print(connection.recv(1000).decode())
```

**Command line**, for scripts and scheduled tasks (`ScopeStudio6022-cli.exe` in the program folder):

```
scopestudio-cli capture -o trace.csv --autoset --demo
scopestudio-cli measure freq vpp vrms --repeat 10 --interval 1 --format csv --demo
scopestudio-cli decode uart --scenario "UART 115200"
```

Leave out `--demo` and `--scenario` to use a real scope.

## Building from source

You need Python 3.12 or 3.13.

```
git clone https://github.com/1rdscorp/oscilloscope.git
cd oscilloscope
python -m pip install -e .[dev]
python -m scopestudio --demo
python -m pytest -n auto
```

The tests need no scope and no display (`QT_QPA_PLATFORM=offscreen`). `scopestudio-cli self-test` checks an installation.

`packaging\windows\build.ps1` builds the program folder, the installer and the portable ZIP on Windows. It needs 64-bit
Python 3.13 and [Inno Setup 6](https://jrsoftware.org/isinfo.php). GitHub Actions runs the same script, installs the
result, runs its self-test and uninstalls it.

The build takes exactly the packages of `packaging/requirements-windows.txt` and checks their SHA-256 sums. To update them,
run `python packaging/lock_requirements.py`, look at what changed, and build. The script also collects the licence texts of
everything it packs; it stops and says what to do if one is missing. The actions in `.github/workflows/build.yml` are
pinned to commits; `git ls-remote --tags https://github.com/actions/checkout` shows newer ones.

## Repository layout

| Folder | Content |
|---|---|
| `src/scopestudio` | The program. Everything outside `ui/` works without a window |
| `tests` | Tests; `tests/usbip` is a simulated scope on a USB/IP server |
| `docs` | Documentation, and the scripts that make its tables, pictures and HTML |
| `examples` | Python programs that use the scope |
| `packaging` | PyInstaller, pinned packages, licence texts, driver package, installer |
| `PROMPT.md` | The specification |

## Documentation

* [User manual](docs/MANUAL.md), also in the program with F1
* [Remote control with SCPI](docs/SCPI.md) and [scripting with Python](docs/SCRIPTING.md)
* [PROMPT.md](PROMPT.md): the specification, with all features and their numbers
* [Architecture](docs/ARCHITECTURE.md), [hardware and protocol](docs/HARDWARE.md), [testing](docs/TESTING.md)

## Licence and credits

Copyright (C) Scope Studio 6022 contributors. Licensed under the
[GNU General Public License, version 3](LICENSE) or later. There is no warranty.

This program stands on the work of others:

* [OpenHantek6022](https://github.com/OpenHantek/OpenHantek6022) and
  [Hantek6022API](https://github.com/Ho-Ro/Hantek6022API): firmware, protocol knowledge and years of experience with
  this scope
* [sigrok](https://sigrok.org): the origin of the firmware, and protocol knowledge
* [libusb](https://libusb.info), [Qt](https://www.qt.io), [pyqtgraph](https://www.pyqtgraph.org),
  [NumPy](https://numpy.org) and [SciPy](https://scipy.org)

[THIRD-PARTY.md](THIRD-PARTY.md) lists all components with their licences. The packages for Windows contain the complete
texts, and the addresses of the source code, in the folder `licenses`.

Hantek and Voltcraft are trademarks of their owners. This project is not affiliated with them and not endorsed by them.
