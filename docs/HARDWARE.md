# Hardware and USB protocol of the Hantek 6022BE

For developers. This page collects what the driver in `src/scopestudio/device` relies on. Every fact comes from public
source code or documents and was checked against them; a few were computed from the firmware image. **No real scope was
available.** Since then one user has confirmed that a 6022BE connects and shows its test signal with version 1.0.3. What still has to be confirmed on hardware is listed under [Open questions](#open-questions).

Sources, with the short names used below:

| Name | Repository | Relevant files |
|---|---|---|
| API | [Ho-Ro/Hantek6022API](https://github.com/Ho-Ro/Hantek6022API) | `Firmware/DSO6022BE/`, `Firmware/fx2lib/`, `PyHT6022/LibUsbScope.py`, `docs/README.md`, `hardware/` |
| OpenHantek | [OpenHantek/OpenHantek6022](https://github.com/OpenHantek/OpenHantek6022) | `openhantek/src/hantekdso/`, `openhantek/src/usb/`, `docs/` |
| sigrok | [sigrok.org/wiki/Hantek_6022BE](https://sigrok.org/wiki/Hantek_6022BE) | wiki page |

In this program the facts are in `device/protocol.py` (tables and coding, no I/O), `device/hantek.py` (sequences) and
`device/emulator.py` (a model that behaves like the scope, traps included).

## Read this first: the traps

1. **Every vendor request stops sampling**, also EEPROM reads and the frequency of the test output.
   `handle_vendorcommand()` calls `stop_sampling()` before it looks at the command (API `scope6022.inc`). Apply all pending
   settings, then send `E3 01` last.
2. **Overflow is silent.** There is no flag, counter or sequence number. Samples vanish at 512-byte packet boundaries.
   The only general check is received bytes against elapsed time.
3. **The first 4096 bytes after a start are useless.** The FIFO holds 2048 bytes, which is 68 µs at 30 MB/s, so a gap at
   stream offset 2048 is normal. [OpenHantek issue #485](https://github.com/OpenHantek/OpenHantek6022/issues/485) has
   measurements.
4. **`E3 01` itself runs the stop routine.** It commits old bytes of the FIFO as a short packet. Reads that are already
   queued then receive stale data. See [Starting](#starting-and-stopping).
5. **WinUSB serialises queued reads** unless the pipe policy `RAW_IO` is set. libusb offers this from version 1.0.30 on.
   Without it, many small transfers are the worst choice on Windows.
6. **Rate code 164 is not 640 kS/s.** The waveform table in the firmware is identical to that of code 140: 400 kS/s. The
   program does not offer it.
7. **`04B5:6022` does not prove that the open firmware runs.** The stock firmware uses the same ID with
   `bcdDevice` 0x0000. Check for 0x0210.
8. **EEPROM bytes 0 to 7 are the USB boot record.** Never write them.
9. **Factory EEPROMs hold only whole-number offsets**; gain and fine bytes are 0xFF. Validate every byte on its own.
   OpenHantek ignores the factory offsets in this case, the Python API takes 0xFF as an offset of +127.
10. **±35 V** at the input is the absolute maximum according to the OpenHantek user manual. The range is ±5 V.

## Parts

| Item | Value |
|---|---|
| USB controller | Cypress CY7C68013A (FX2LP), 24 MHz crystal, 16 KB RAM, no program memory |
| Converter | AD9288, two channels of 8 bits, offset binary, sampled at the same instant |
| Front end | 1 MΩ, 25 pF; divider 909k/100k with clamp diodes; AD8065 buffer and gain stage; 74HC4051 selects the gain |
| Memory | 24LC02B, 256 bytes, I²C address 0x51 |
| Bandwidth | 20 MHz, figure of the vendor |
| Trigger, sample memory, AC coupling | none |

CH1 is on port B of the FX2 (FD0-7), CH2 on port D (FD8-15). A sample of both channels is one 16-bit word, so CH2 alone is
not possible.

## Identities

| Device | After power-up | With the open firmware | File |
|---|---|---|---|
| DSO-6022BE | `04B4:6022` | `04B5:6022` | `dso6022be-firmware.hex` |
| DSO-6022BL | `04B4:602A` | `04B5:602A` | `dso6022bl-firmware.hex` |
| Voltcraft DSO-2020 | `04B4:2020` | `04B5:6022` | BE file |
| Any of them with an erased EEPROM | `04B4:8613` | depends on the file | the user has to know the model |

Rule of the program: right ID and `bcdDevice == 0x0210` is ready; the same ID with another version gets the firmware
again; a loader ID gets it for the first time. Upload over a running firmware works, because request `A0` is part of
the chip, not of the firmware.

String 1 is `OpenHantek`, string 2 the model, string 3 the serial number: 12 hexadecimal digits of the chip's unique ID,
low nibble first in every byte. Treat it as an opaque name. Before the upload there is no serial number, so two scopes
without firmware can only be told apart by their USB port.

There is no Microsoft OS descriptor. Windows never binds WinUSB by itself, and **both** IDs need a driver package.

## Loading the firmware

| Step | Type | Request | wValue | Data |
|---|---|---|---|---|
| Hold the 8051 in reset | 0x40 | `A0` | 0xE600 | `01` |
| Write RAM, repeated | 0x40 | `A0` | address | up to 1023 bytes |
| Release | 0x40 | `A0` | 0xE600 | `00` |

- The hex file has 6924 bytes in 283 records, addresses 0x0000 to 0x3FB7, no extended addresses. Check every checksum.
- The RAM can be read back with `0xC0` / `A0`, but **only from even addresses**: the chip takes an odd one for the even one
  below (EZ-USB Technical Reference Manual 001-13670, 2.3.11). Writing works from any address. Versions up to 1.0.2 read
  from odd addresses as well and therefore most likely refused every real scope with "The firmware did not reach the scope
  intact". Since 1.0.3 the check only repairs and reports; what counts is that the scope comes back with version 0x0210.
- The last write may fail with an I/O error, because the device disappears. That is success.
- The device leaves the bus for about 1.6 s (calculated from `RENUMERATE_UNCOND()`), then Windows enumerates it. On
  first use, and on a port that is new to it, Windows also installs the driver for the second ID. Until then libusb does not
  list the scope at all. The program allows it 60 s (`DRIVER_GRACE`) before it reports a missing driver.
- The firmware lives in RAM. After unplugging or sleep the scope is back at its first ID. It cannot be bricked this way.

## Vendor requests

Recipient device, `bmRequestType` 0x40, `wValue` 0, at least one data byte. The firmware looks at the first byte only.

| Request | Function | Data | Invalid value |
|---|---|---|---|
| `A2` | EEPROM; 0x40 writes, 0xC0 reads, `wValue` = address | bytes | STALL on a failed write, **failed reads are not reported** |
| `E0`, `E1` | Gain of CH1, CH2 | 1, 2, 5, 10 | STALL |
| `E2` | Sample rate | see below | STALL |
| `E3` | 1 = start, everything else = stop | | never |
| `E4` | Channels | 1 or 2 | STALL, **but the value is stored**: never send anything else |
| `E5` | Coupling of modified units: bit 0 = CH1 DC, bit 4 = CH2 DC | 0x00, 0x01, 0x10, 0x11 | never |
| `E6` | Frequency of the test output | see below | STALL |

Never send `E0` to `E6` without data: the handler waits for it in a loop. After boot both gains are 1, the rate is 1 MS/s with
two channels, coupling is DC and the test output 1 kHz. Settings survive closing the device, so always send all of
them after opening it.

## Sample rates

The rate is the GPIF clock (30 or 48 MHz) divided by the length of the waveform program, so all are exact divisions of
the crystal.

| Code | Rate | Code | Rate | Code | Rate |
|---|---|---|---|---|---|
| 48 | 48 MS/s | 5 | 5 MS/s | 113 | 128 kS/s |
| 30 | 30 MS/s | 4 | 4 MS/s | 110 | 100 kS/s |
| 24 | 24 MS/s | 3 | 3 MS/s | 106 | 64 kS/s |
| 16 | 16 MS/s | 2 | 2 MS/s | 105 | 50 kS/s |
| 15 | 15 MS/s | 1 | 1 MS/s | 104 | 40 kS/s |
| 12 | 12 MS/s | 150 | 500 kS/s | 103 | 32 kS/s |
| 10 | 10 MS/s | 140 | 400 kS/s | 102 | 20 kS/s |
| 8 | 8 MS/s | 164 | 400 kS/s (see trap 6) | | |
| 6 | 6 MS/s | 120 | 200 kS/s | | |

| Data rate | Expected |
|---|---|
| up to 24 MB/s | Continuous (24 MS/s with one channel, 12 MS/s with two). Not proven on Windows |
| 30 MB/s | Blocks: 30 MS/s with one channel, 15 MS/s with two |
| above | Overruns. 48 MS/s only as a snapshot of about 2000 samples from the FIFO |

## Data stream

Bulk endpoint `0x86`, 512-byte packets, interface 0, alternate setting 0, four packets of FIFO. The alternate settings 1
to 7 offer isochronous transfers on `0x82`; this program does not use them.

- Two channels: `CH1 CH2 CH1 CH2 …`. One channel: only CH1.
- 0x80 is 0 V, 0x00 and 0xFF mean clipped.
- A short packet appears only when sampling was stopped.
- Losses are whole packets of 256 pairs, so channels cannot be swapped by them. Only stale bytes of a one-channel run can
  do that, which is another reason to throw them away.

### Starting and stopping

`E3 01` aborts the GPIF, commits the partly filled packet, resets the FIFO, waits about 0.8 ms and starts. Two sequences are
safe:

1. No read is queued: settings, `E3 01`, submit the reads at once, discard 4096 bytes. OpenHantek works like this.
2. Reads are waiting: `E3 00`, submit, `E3 01`, discard 4096 + 2048 bytes, and start counting again whenever a short packet
   arrives. This program works like this (`_arm` and `_acquire` in `device/hantek.py`), because it leaves the host more
   time.

Never submit reads while an old stream is still running. To stop, cancel the transfers, wait for them, then send `E3 00`.

While nothing is sampled, no transfer tells that the cable was pulled, and a request would be a poor test because it stops
sampling. The program looks once a second whether the device is still on the bus (`connected`). After a sleep of the PC the
device can still be listed although its handle is dead; only the next request finds that out.

## Scaling

| Gain code | Counts per volt | Volts per count | Range |
|---|---|---|---|
| 1 | 24.75 | 40.4 mV | ±5 V |
| 2 | 49.5 | 20.2 mV | ±2.5 V |
| 5 | 126.25 | 7.92 mV | ±1 V |
| 10 | 250 | 4 mV | ±0.5 V |

`volts = (raw - zero) / counts_per_volt * gain_correction`. The resistors have 5 % tolerance, so an uncalibrated unit can be
off by 7 to 10 %.

## EEPROM

Index `i` = 0 … 7 stands for 20 mV, 50 mV, 100 mV, 200 mV, 500 mV, 1 V, 2 V, 5 V per division, which use the gain codes 10, 10,
10, 5, 2, 1, 1, 1. `c` is 0 for CH1 and 1 for CH2. 0x80 is neutral, 0x00 and 0xFF mean *not set*.

| Address | Content | Address of a value | From the factory |
|---|---|---|---|
| 0-7 | Boot record `C0 B4 04 22 60 00 00 00` (6022BE) | | set, **never write** |
| 8-23 | Offset in counts, below 30 MS/s | 8 + 2i + c | set |
| 24-39 | Offset in counts, from 30 MS/s | 24 + 2i + c | set |
| 40-55 | Gain: 1 + (value - 128) / 500 | 40 + 2i + c | 0xFF |
| 56-71 | Fine offset in 1/250 counts, below 30 MS/s | 56 + 2i + c | 0xFF |
| 72-87 | Fine offset in 1/250 counts, from 30 MS/s | 72 + 2i + c | 0xFF |
| 88-255 | Unknown | | probably 0xFF |

`zero = offset + (fine - 128) / 250`; the fine byte counts only if the offset byte is valid. Values that share a gain code
are redundant: write all copies.

Check byte 0 for `C0` before you trust the content, because failed reads are silent. A write takes about 10 ms per byte. The
program saves all 256 bytes in a file, writes only what changed, reads back and compares, and refuses addresses below 8.

OpenHantek keeps its calibration in `DSO-6022BE_<serial>_calibration.ini`; `device/calibration.py` reads and writes this
format.

## Test output

A square wave of about 0 to 2 V, made in a timer interrupt.

| Byte | Requested frequency |
|---|---|
| 0 | 100 Hz |
| 1 … 100 | byte × 1 kHz |
| 101, 102 | rejected |
| 103 | 32 Hz |
| 104 … 200 | (byte - 100) × 10 Hz |
| 201 … 255 | (byte - 200) × 100 Hz |

The real frequency is `2 MHz / floor(2 MHz / requested)`, at worst 4.7 % too high (91 gives 95.24 kHz). The edges jitter by about
±250 ns.

## AC/DC modification

Request `E5` drives the pins PE3 (CH1) and PE0 (CH2). On an unmodified scope they are not connected, and the host cannot
find out. The modification puts 100 nF into the input and shorts it with a relay for DC (API
`docs/HANTEK6022_AC_Modification.pdf`). The program therefore has a switch for it in the preferences.

## LED

Red and blinking: the firmware runs and waits. Green: sampling. The host cannot control it.

## Windows

- The INF in `packaging/windows/driver` binds `winusb.inf` to all identities, with one device interface GUID.
- libusb 1.0.30 or later is shipped as a separate DLL, because the one inside the `libusb1` wheel was older and had no
  `RAW_IO`. `device/transport.py` calls the three functions through `ctypes` and works without them, too.
- Without `RAW_IO` the driver uses few large transfers, with it many smaller ones (`plan_transfers`).

## Open questions

These need a real scope. If you can answer one, please open an [issue](https://github.com/1rdscorp/oscilloscope/issues).

1. Best size and number of transfers on Windows, and whether 24 MB/s run without gaps.
2. Time for the re-enumeration, and for the first driver installation: are 60 s enough?
3. `bcdDevice` before the upload.
4. Content of the EEPROM from address 88 on.
5. Error of the crystal.
6. Accuracy below 1 MS/s: the converter then runs slower than it was probably designed for.
7. Whether the first 2048 bytes after a start are good enough for 48 MS/s.
8. Whether a real unit confirms 400 kS/s for rate code 164.
