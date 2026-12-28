# Build prompt: Scope Studio 6022

> This is the prompt the program in this repository was built from. It is self-contained: paste it into
> a capable coding agent, together with nothing else, to rebuild, extend or re-target the project.
> The feature IDs (`TRG-04` and so on) are short names for talking about a feature.

---

## Role and goal

You are a senior engineer who has written instrument software before. Build **Scope Studio 6022**, a
desktop oscilloscope application for the **Hantek 6022BE** USB scope that installs on **Windows 10/11 x64**
with one setup program, needs no other download, and gives this cheap front end every feature that can be
done in software. It must replace the vendor program for daily use and beat it on the things its owners
complain about: driver installation, unstable triggering, no real pre-trigger, no logging, no decoding.

Be honest in the UI and docs. The front end is 8 bits, 48 MS/s peak, ±5 V, DC coupled, with no hardware
trigger. Never present a software workaround as a hardware capability.

## Hardware facts (verified against firmware source; do not re-derive from memory)

| Topic | Fact |
|---|---|
| Controller | Cypress FX2LP, no program flash. Firmware is uploaded to RAM after every power-up |
| USB IDs | `04B4:6022` before upload, `04B5:6022` after. The stock firmware uses the same second ID, so check `bcdDevice == 0x0210` |
| Upload | Vendor request `0xA0`: hold CPU (`0xE600 <- 1`), write segments, release (`0xE600 <- 0`). Device leaves the bus for ~1.6 s. The first time on a PC, Windows then has to install the driver for the second ID; allow it a minute before you report a missing driver |
| Commands | `E0/E1` gain CH1/CH2 (1, 2, 5, 10) · `E2` rate code · `E3` 1 = start, 0 = stop · `E4` channels (1, 2) · `E5` AC/DC (modified units) · `E6` calibration output · `A2` EEPROM |
| Trap 1 | **Every vendor request (`A2`, `E0`–`E7`) stops sampling.** Apply all pending settings, then send `E3 01` last |
| Trap 2 | **FIFO overflow is silent.** No flag, no counter. Compare received samples with elapsed time and tell the user |
| Trap 3 | Discard the first 4096 bytes after each start. `E3 01` itself runs the stop routine, which commits stale FIFO bytes as a short packet: either submit the reads right *after* it, or send `E3 00`, submit, `E3 01`, discard 4096 + 2048 bytes and restart that count at a short packet. The FIFO is only 2 KB, so be quick |
| Trap 4 | WinUSB serialises queued reads unless the `RAW_IO` pipe policy is set (libusb ≥ 1.0.30) |
| Trap 5 | Rate code 164 is documented as 640 kS/s but produces 400 kS/s. Do not offer it |
| Trap 6 | EEPROM bytes 0–7 are the USB boot record. Never write them |
| Data | Bulk IN `0x86`. Two channels: `CH1 CH2 CH1 CH2 …`; one channel: CH1 only. CH2 alone is not possible |
| Rates | 20 k … 24 MS/s with one channel and up to 12 MS/s with two are expected to stream without gaps (show the measured link quality, do not promise); 30 MS/s (1 ch) and 15 MS/s (2 ch) only in re-armed blocks; 48 MS/s is experimental |
| Scaling | 24.75 / 49.5 / 126.25 / 250 counts per volt for gain 1 / 2 / 5 / 10; offset binary around 128; 0 and 255 mean clipped |
| Calibration | EEPROM 8–23 offsets (< 30 MS/s), 24–39 offsets (≥ 30 MS/s), 40–55 gain, 56–71 and 72–87 fine offsets; `0x00`/`0xFF` = not set, validated byte by byte |
| Cal output | `f = 2 MHz / floor(2 MHz / request)`, 32 Hz … 100 kHz; show the real value |
| Limits | ±5 V measurable at ×1; **±35 V absolute maximum**; BNC ground is PC ground is mains earth |

## Architecture rules

1. Python 3.13, PySide6, pyqtgraph, NumPy/SciPy, python-libusb1. Licence GPL-3.0-or-later, which fits the firmware (LGPL-2.1-or-later, parts GPL-2.0-or-later).
2. Everything except `ui/` is headless and never imports Qt. The GUI, the SCPI server and user scripts all drive the same `Instrument` façade.
3. One data model (`core/types.py`): settings are dataclasses that round-trip through JSON; a `Frame` is a set of traces that share the trigger instant `t = 0`.
4. Signal path: device thread → ring buffer → trigger search → frame → analysis worker → GUI. The GUI thread never touches USB and never runs DSP. When analysis falls behind, frames are dropped, never queued without limit.
5. Changing a setting while stopped re-processes the frozen raw record. Only the analog range, rate and channel count need new data.
6. Numerics are vectorised; no per-sample Python loops in the live path.
7. An emulator implements the firmware's request set at transport level, including its traps, so the real driver code runs in CI without a scope. A demo device lets anybody try every feature without hardware.

## Features

### Device — `DEV`
- DEV-01 Detect the scope in every state (no driver, no firmware, foreign firmware, ready, busy) and say what to do about each.
- DEV-02 Automatic firmware upload, hot-plug, reconnect after unplug or sleep with all settings restored.
- DEV-03 Models: 6022BE, 6022BL (scope mode), Voltcraft DSO-2020; several scopes attached, chosen by serial number.
- DEV-04 Continuous streaming and burst mode chosen automatically; live link quality (received / expected samples).
- DEV-05 Calibration: factory values from EEPROM, guided offset and gain wizard, per-serial file, optional EEPROM write with backup and read-back, OpenHantek file import/export.
- DEV-06 Calibration output 32 Hz … 100 kHz, real frequency shown.
- DEV-07 AC/DC relay control for modified units; software AC for all others, labelled as such.
- DEV-08 Demo device with a virtual signal generator: standard waveforms, modulation, noise, glitches, runts, serial buses, power waveforms, PRBS.

### Vertical — `VRT`
- VRT-01 5 mV … 5 V/div in 1-2-5 steps with fine control; position by drag; probe ×0.1 … ×1000 and custom; units V, A or custom with scale and offset.
- VRT-02 Invert, label, colour, deskew, software bandwidth limit, low/high/band-pass and notch filters.
- VRT-03 Clipping shown on the trace, on the channel badge and as a hatched zone where the ADC cannot reach.

### Horizontal and acquisition — `ACQ`
- ACQ-01 5 ns … 1000 s/div; automatic or manual sample rate; record length up to 16 M samples.
- ACQ-02 Trigger position 0–100 % with true pre-trigger; delay; trigger-to-centre button.
- ACQ-03 Modes: sample, peak detect, high resolution (with effective bits shown), average, envelope, equivalent-time sampling for repetitive signals.
- ACQ-04 Run, stop, single, force, auto-set that finds signal, range, timebase and trigger level.
- ACQ-05 Roll mode with no gaps; automatic change-over at slow timebases.
- ACQ-06 Segmented memory and a history of past frames: browse, replay, overlay, search.
- ACQ-07 Zoom window with overview strip; wheel zoom at the pointer; pan through the whole record.

### Trigger — `TRG`
- TRG-01 Auto, normal, single, free-run; hold-off; adjustable hysteresis; sub-sample interpolation of the trigger instant.
- TRG-02 Edge (rising, falling, either) with DC, AC, LF-reject, HF-reject and noise-reject coupling; set-to-50 %.
- TRG-03 Pulse width (<, >, =, inside, outside). TRG-04 Runt. TRG-05 Window enter/leave. TRG-06 Slope time.
- TRG-07 Timeout/dropout. TRG-08 Interval. TRG-09 Nth edge after idle. TRG-10 Pattern of both channels.
- TRG-11 Serial: start, address, data value with mask, error — for every decoder. TRG-12 Video line and field (PAL/NTSC).

### Display — `DSP`
- DSP-01 60 fps drawing of min/max-decimated traces; sinc, linear, step and dot modes; grid styles; intensity.
- DSP-02 Digital phosphor with decay and infinite persistence with colour grading.
- DSP-03 XY mode with phase readout. DSP-04 Reference traces (4) that can be saved, loaded and scaled.
- DSP-05 Cursors: time, voltage, both, tracking; readouts ΔT, 1/ΔT, ΔV, ΔV/ΔT; snap to edge.
- DSP-06 Dark, light, high-contrast and print themes; colour-blind-safe channel palette; per-monitor DPI.

### Measure — `MEA`
- MEA-01 At least 50 automatic measurements with IEEE-181 definitions: voltage, time, area, count, two-channel delay and phase.
- MEA-02 Statistics (current, mean, min, max, σ, count), trend graph, histogram; gating by screen, cursors or whole record.
- MEA-03 Reciprocal counter with better than 6 digits of resolution on clean signals (accuracy is limited by the scope's crystal; user correction in ppm), DVM view, totaliser.
- MEA-04 Limits with alarm; measurement log to CSV.

### Mathematics — `MTH`
- MTH-01 Four math channels with a safe expression language: arithmetic, comparison, `d/dt`, integral, filters, `abs`, `sqrt`, `log`, `delay`, `avg`, `envelope`, resampling, constants.
- MTH-02 Presets for the usual ones. MTH-03 Math traces can be measured, decoded, triggered on and transformed.

### Spectrum — `FFT`
- FFT-01 Nine or more windows with correct amplitude and noise-density scaling; dBV, dBu, dBm, dBc, V, V/√Hz; linear or log frequency axis.
- FFT-02 Peak table, harmonic markers; averages: RMS, exponential, peak-hold. FFT-03 THD, THD+N, SNR, SINAD, SFDR, ENOB. FFT-04 Spectrogram.

### Decode — `DEC`
- DEC-01 UART, I²C, SPI (2- and 3-wire within two channels), CAN, LIN, 1-Wire, I²S (data + clock), Manchester, DMX512, MIDI, SENT, NEC/RC-5 IR, WS2812, PWM, DALI, DCC, PS/2, Modbus RTU, quadrature encoder.
- DEC-02 Annotations on the trace, event table with search and jump, export. DEC-03 Automatic baud rate and threshold.

### Analysis — `ANA`
- ANA-01 Mask/limit test with auto-mask, counters, stop/save/beep on failure. ANA-02 Power analysis: P, S, Q, PF, crest, energy, harmonics with IEC 61000-3-2 limits, switching loss.
- ANA-03 Jitter: period, cycle-cycle, TIE, histogram; eye diagram with height and width. ANA-04 Frequency response (Bode) with the sound card as source. ANA-05 Component I-V curve in XY.

### Record and exchange — `REC`
- REC-01 Stream to disk without gaps; open recordings larger than memory. REC-02 Data logger of measurements, seconds to weeks.
- REC-03 Export: CSV, TSV, JSON, NumPy, MATLAB, WAV, VCD, sigrok, Excel, PNG, SVG, PDF report, clipboard. REC-04 Import: own formats, CSV, WAV, sigrok, vendor text.
- REC-05 Session files with settings and waveforms; named presets; autosave of the last state.

### Automation — `AUT`
- AUT-01 SCPI server on TCP (local only by default) with `*IDN?`, all settings, waveform and measurement queries. AUT-02 Script console and Python scripts against the `Instrument` API. AUT-03 Command line for headless capture.

### Windows — `WIN`
- WIN-01 One setup.exe with Start-menu entry, uninstaller, file association, silent mode. WIN-02 Optional step that assigns WinUSB, which is part of Windows, to the USB IDs of all models before and after the upload; undone by the uninstaller. It needs an INF with a signature that Windows trusts: a certificate made on the PC, whose private key is destroyed after signing. Windows for ARM does not accept that. WIN-03 The same step from inside the program, and manual instructions for people who do not want it.

## Engineering requirements

- Tests for every module: synthetic signals with known answers for DSP, round trips for files, generated bit streams for decoders, emulator tests for the driver including unplug, stall, short transfer and sample loss, and GUI smoke tests that open every window.
- CI on Linux and Windows. The Windows job builds the installer, installs it silently, runs the installed program's self-test and uninstalls it.
- No telemetry and no network access except the opt-in SCPI server.
- User-visible errors say what happened and what to do. Settings files that are damaged or from another version never prevent the start.
- README: what it is, screenshots, installation including the driver, first measurement, feature list, honest limits, safety, building, licence and credits.

## Definition of done

The installer is built by CI from the tagged source, installs on a clean Windows machine, starts, runs the demo device, and passes its self-test; all tests pass on Linux and Windows; every feature above works in demo mode or is listed as missing in the README; what could not be verified without a physical scope is stated plainly.
