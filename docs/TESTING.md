# Testing

The first half is for developers. If you have a real scope and want to help, go to
[Checklist for a real scope](#checklist-for-a-real-scope).

## Running the tests

```
python -m pip install -e .[dev]
python -m pytest -n auto
```

The tests need no scope, no display and no sound card. Windows are drawn off screen (`QT_QPA_PLATFORM=offscreen` is set by
`tests/conftest.py`). No test touches your settings: every test gets a folder of its own through `SCOPESTUDIO_HOME`.

```
python -m pytest tests/test_trigger_types.py      # one module
python -m pytest -k "i2c and not trigger"         # by name
python -m pytest tests/ui                         # only the window
ruff check . && ruff format --check .             # style, as in CI
```

## How they are organised

| Files | What they check | How |
|---|---|---|
| `test_measurements`, `test_spectrum`, `test_filters`, `test_power`, `test_jitter`, `test_bode`, … | Signal processing | Synthetic signals whose result is known in closed form |
| `test_decoder_*`, `test_decoders_misc_*`, `test_logic` | Decoders | Bit streams from transmitters that were written independently of the decoders, also with errors, noise and cut frames |
| `test_trigger_*` | Trigger | Constructed signals with known positions |
| `test_protocol` | Tables and coding | Compared with the firmware source |
| `test_hantek_emulated`, `test_reconnect`, `test_discovery`, `test_calibration` | The real driver | On an emulated USB bus, see below |
| `test_fx2_model` | The real driver again | On a second, independent model |
| `test_acquisition_engine`, `test_planner`, `test_ring`, `test_processing`, `test_autoset` | Acquisition | A fake device with known signals |
| `test_export_import`, `test_session`, `test_recorder_logger`, `test_io_regressions`, `test_report_presets` | Files | Round trips, damaged files, full disks |
| `test_scpi`, `test_script_cli` | Automation | Every SCPI command over real sockets; every command of the command line |
| `test_instrument`, `test_demo_device`, `test_siggen` | The whole headless program | On the demo device |
| `test_*_regressions`, `test_second_review_*`, `test_integration_details` | Errors that were found once | The smallest case that showed the error |
| `test_driver_setup` | The driver setup | With a stand-in for PowerShell and Windows |
| `ui/` | The window | Driven like a user does, with mouse, wheel and keys |
| `test_selftest` | The self-test itself | Also that it notices failures and always ends |
| `test_packaging` | The Windows package | Licence texts, pinned packages, and that spec, scripts, installer and workflow fit together |
| `test_docs` | Documentation | Links, pictures, anchors, tables and commands |

## The two models of the scope

There was no hardware during the development. So the driver runs against two models that were written independently of each
other, both from the firmware source. An error in one of them shows up as a disagreement.

**`src/scopestudio/device/emulator.py`** models one or more scopes at the level of USB transfers: loader and firmware,
every vendor request, the FIFO with stale data and silent overflow, the re-enumeration, the EEPROM, noise and calibration
errors. Time is virtual, so waiting costs nothing. It can inject faults: unplugging, stalls, short transfers, lost packets,
failing requests, a broken EEPROM.

```python
from scopestudio.device.discovery import open_device
from scopestudio.device.emulator import EmulatedBus

bus = EmulatedBus()
bus.add_device()
scope = open_device(backend=bus)  # the real driver class, Hantek6022
```

**`tests/usbip/fx2_usbip_server.py`** is a USB/IP server that behaves like the FX2 chip. A USB/IP client makes the operating
system believe that a real USB device was plugged in. Then everything below our Python code takes part: driver package,
WinUSB, libusb, firmware upload, re-enumeration and queued bulk transfers. The tests use it with the small client in
`tests/usbip/client.py`. On a test machine it works with any USB/IP client:

```
python tests/usbip/fx2_usbip_server.py                # listens on 127.0.0.1:3240
usbip list -r 127.0.0.1
usbip attach -r 127.0.0.1 -b 1-1                      # again after the firmware upload
```

On Linux the client is the package `usbip` with the kernel module `vhci-hcd`. On Windows a USB/IP client needs a kernel
driver of its own, so use a virtual machine. The option `--pattern counter` sends a running number instead of a signal,
which shows every lost byte. The model cannot show timing problems of real USB hardware.

## Self-test

```
scopestudio-cli self-test report.json
```

It checks an installed program: all modules, libusb, firmware files, driver on the emulated bus, triggers, decoders,
formats, SCPI, scripts, and every panel and dialog of the window. It needs no scope, never opens one that is connected, and
ends after 55 seconds at the latest. The report is JSON; a picture of the window is saved beside it. In the Windows
package the program is `ScopeStudio6022-cli.exe`; `ScopeStudio6022.exe --self-test report.json` does the same.

## Continuous integration

`.github/workflows/build.yml` has these jobs:

| Job | Runs on | What it checks |
|---|---|---|
| `test` | Ubuntu, Windows Server 2025 | Style and all tests |
| `driver` | Windows Server 2022 and 2025 | The driver script on its own: install, install again as an update, remove. No private key, certificate or package is left. On Server 2022, Windows also has to choose WinUSB for the five USB IDs, with stand-in devices made by `devgen` |
| `package` | Windows Server 2025 | Builds program folder, installer and portable ZIP |
| `install-test` | Windows Server 2022 and 2025 | Silent installation with the driver, licence texts, self-test of the installed program, silent removal within a minute that leaves nothing behind |

Windows Server 2025 is build 26100, the same generation as Windows 11 24H2. `devgen` belongs to the Windows Driver Kit, which
only the older machine has. No job sees a real scope, a client edition of Windows 10 or 11, or Windows for ARM.

## Checklist for a real scope

Thank you for testing. Read the [safety rules](MANUAL.md#safety) first. You need the scope, its probe and 20 minutes. A
multimeter and a battery help. Every item says what should happen. Please report also what works, in an
[issue](https://github.com/1rdscorp/oscilloscope/issues), with the text of *Copy report* (step 3).

**Driver and connection**

- [ ] 1. Install the program with the driver step, then plug in the scope. It connects within a minute. Note whether Windows
      asked anything, how long it took, and the version of Windows.
- [ ] 2. The LED blinks red when stopped and is green when running.
- [ ] 3. *Tools > Connect or change scope > Details*: speed 480 Mbit/s, driver WinUSB, RAW_IO on. Press *Copy report*.
- [ ] 4. Pull the cable while it runs, and once while it is stopped. The program says so within a second or two and keeps the
      waveform. Plug it in again, also into another port: it continues with the same settings.
- [ ] 5. Put the PC to sleep and wake it up, once while it runs and once while it is stopped. It continues. Note whether you
      had to press a button twice.

**Stream**

- [ ] 6. CH1 only, 1 ms/div: 24 MS/s. Let it run for ten minutes. Note *Link* and *dropped* in the status bar.
- [ ] 7. The same with both channels: 12 MS/s.
- [ ] 8. The same while you copy a large file and move windows.
- [ ] 9. Record one minute at 12 MS/s with two channels (F3). Note *Gaps*.
- [ ] 10. Choose 30 MS/s by hand. It says *Link: bursts*, and the picture is stable.

**Signal**

- [ ] 11. Probe ×10 on the test terminal, *Auto set*: 1 kHz, 0 to 2 V, stable.
- [ ] 12. *Tools > Probe assistant*: the corner reaches the green range when you turn the trimmer.
- [ ] 13. *Preferences > Device > Calibration output*: 10 kHz, then 100 Hz. The measured frequency follows.
- [ ] 14. Both channels on the test terminal: the edges lie on top of each other.
- [ ] 15. Change volts per division from 5 V to 20 mV with the input shorted: the line stays at zero after step 16.

**Accuracy**

- [ ] 16. *Tools > Calibration > Zero* with both inputs shorted. Note the table.
- [ ] 17. Measure a battery at ×1 (1.5 V) and with the multimeter. Note both values for ±5 V and ±2.5 V.
- [ ] 18. *Counter*: if you have an accurate frequency, note what the program shows.

**Open questions** for people with experience: the list in [HARDWARE.md](HARDWARE.md#open-questions).

Things that went wrong: note what you did last, copy the details of an error window, and attach
`%LOCALAPPDATA%\ScopeStudio6022\logs\scopestudio.log`.
