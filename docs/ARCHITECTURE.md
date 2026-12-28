# Architecture

How the program is built, for people who want to change it. It describes the code as it is; details are in the docstring
at the top of every module. The specification is [PROMPT.md](../PROMPT.md), the protocol of the scope is in
[HARDWARE.md](HARDWARE.md), the tests are in [TESTING.md](TESTING.md).

## Layers

`src/scopestudio/` is layered. A module imports only from its own layer or from lines above it in this table.

| Layer | Package | Content | Imports from |
|---|---|---|---|
| 1 | `core/` | Data model (`types.py`), SI formatting and parsing (`units.py`) | nothing |
| 2 | `device/` | USB, driver, emulator, demo device, calibration, driver setup | core |
| 2 | `dsp/` | Pure signal processing | core |
| 2 | `decoders/` | Protocol decoding | core |
| 3 | `trigger/` | Software trigger | core, decoders |
| 3 | `acquisition/` | Ring buffer, planner, engine, history, auto set | core, device, dsp, trigger |
| 4 | `io/` | Files, recordings, presets, reports, folders | core, device, dsp, decoders, acquisition |
| 5 | `instrument.py` | The oscilloscope as one object | all above |
| 6 | `automation/`, `cli.py`, `selftest.py`, `audio.py` | SCPI, scripts, command line, self-test, sound output | all above |
| 7 | `ui/` | The window. The only package that needs Qt | all above |

`selftest.py` opens the window too, but imports Qt only for that part.

**Rules**

* No Qt outside of `ui/`. The GUI, the SCPI server, scripts and the command line drive the same `Instrument`.
* No per-sample Python loops in the live path.
* Library code raises, the user interface reports. Errors for the user carry a finished text and a `hint`
  (`DeviceError`, `io.paths.FileError`, `ScopeError`).
* No `print`, use `logging.getLogger(__name__)`.
* Numeric functions accept float32 and float64, never modify their input, and cope with empty arrays, constant signals and
  NaN without warnings. *Not measurable* is `float("nan")`.

## Data model

`core/types.py` is the contract between all parts.

* `ScopeSettings` is a tree of dataclasses with everything the user can set. It round-trips through JSON (`to_dict`,
  `from_dict`). Unknown keys are ignored, missing or wrong values become defaults, so old and damaged files load.
* `LIMITS` and `CHOICES` say which values a setting may have. `from_dict` and `Instrument.update` apply them: numbers are
  moved to the nearest limit; an unknown word becomes the default in a file and is an error in an update.
* Settings are addressed by dotted paths: `ch1.volts_per_div`, `trigger.level`, `math.0.expression`.
* `Trace` is one waveform in channel units with `dt`, `t0`, an optional envelope (`y_min`, `y_max`), the size of an ADC step
  (`lsb`) and clip flags.
* `Frame` is one acquisition: a set of traces that share the trigger instant **t = 0**. Frames and their arrays are
  shared between threads and must not be modified.
* Channel names are `CH1`, `CH2`, `MATH1` to `MATH4`, `REF1` to `REF4`.

## Signal path and threads

```
USB event thread          copies received data into a queue
      │
device reader thread      drops the start-up transient, restarts after errors
      │  on_data(samples, discontinuity)
      ├──▶ stream taps    recorder, counter and voltmeter
      ▼
RingBuffer                raw ADC codes, reduced for slow time bases
      ▼
engine thread             trigger search, record to frame, average / envelope / ETS
      ├──▶ frame taps     mask test, persistence: every processed trigger
      ├──▶ FrameHistory
      │  Frame, at most 60 per second
      ▼
analysis thread           measurements, math, spectrum, decoders, mask
      │  AnalysisResult
      ▼
GUI thread                queued Qt signal, draws the newest result
```

* Between engine, analysis and GUI there is a mailbox for **one** item. When a stage falls behind, older frames are
  replaced, never queued without limit.
* The GUI thread never touches USB and never runs signal processing. Slow work goes through `AppState.run_in_background`.
* Callbacks of the engine run in order on the engine thread, without a lock held. They may call any method of the engine.
* Only the GUI thread destroys widgets. Python would clean up forgotten objects on any thread, which can block the program
  for good; `Housekeeper` in `ui/app.py` switches that off and does it with a timer. `tests/conftest.py` does the same.
* After a stop, and while the scope waits for a trigger, the raw record on display is processed again whenever a setting
  changes (`reprocess`). Older records and files are rescaled from their traces. Only input range, sample rate and number of
  channels need new samples.

## Packages

### `device/`

| Module | Content |
|---|---|
| `base.py` | `ScopeDevice` (abstract), `DeviceConfig`, `Capabilities`, `Calibration`, `DeviceInfo`, errors |
| `protocol.py` | Pure tables and coding: IDs, rate codes, hex parser, upload plan, EEPROM layout, test output |
| `transport.py` | `UsbBackend` and `UsbTransport` (abstract), the libusb implementation with optional `RAW_IO` |
| `hantek.py` | `Hantek6022`: firmware upload, streaming, blocks, repair after errors, reconnect |
| `discovery.py` | `find_devices`, `open_device`, `diagnose` with texts for the user |
| `emulator.py` | `EmulatedBus`: behaves like the FX2 loader and firmware 0x0210, with fault injection, for tests |
| `demo.py`, `siggen.py` | `DemoDevice` with a model of the front end, signals and 46 scenarios |
| `calibration.py` | Files per serial number, zero and gain calibrators, EEPROM backup, OpenHantek files |
| `driver_setup.py` | Runs `packaging/windows/driver/scope-driver.ps1` with administrator rights |
| `firmware/` | Unmodified firmware images of the Hantek6022API project, checked by SHA-256 |

A `ScopeDevice` is configured with `configure(DeviceConfig)`, started with `start(on_data, on_error)`, and delivers
blocks of `uint8` samples of shape (n, channels) on its own thread. A block with `discontinuity=True` does not follow the
one before it. `connected` tells whether an idle device is still there; the engine asks once a second. The engine owns the
device while it is set; others use `engine.call_device(function)`.

### `trigger/`

`engine.find_triggers(TriggerInput, TriggerSettings, start=, stop=, max_hits=)` returns ascending sample positions with
fractions. It knows nothing about modes, hold-off or delay; these belong to the acquisition engine. `conditioning.py` has
the coupling filters and the comparator, `video.py` the sync separation, and `serial.py` runs a decoder and fires on its
annotations, so trigger and display always agree.

### `acquisition/`

| Module | Content |
|---|---|
| `planner.py` | `plan(settings, capabilities) -> AcquisitionPlan`: rate, channels, ranges, record, roll, blocks, and notes for the user why something differs from the wish. A pure function |
| `ring.py` | Ring buffer with absolute sample indices and gap marks |
| `processing.py` | ADC codes to traces, reduction, average, envelope, equivalent time |
| `engine.py` | `AcquisitionEngine`: `run`, `stop`, `single`, `force_trigger`, `reprocess`, `add_stream_tap`, `add_frame_tap`, `call_device`, statistics |
| `messages.py` | How long messages of the serial protocols are, for the live serial trigger |
| `stored.py` | Finished traces under changed channel settings, for history, files and averages |
| `history.py` | Past frames, limited by number and memory |
| `autoset.py` | Looks at both inputs and proposes settings |

Only a change of `AcquisitionPlan.device_config` restarts the stream.

### `dsp/`

| Module | Main interface |
|---|---|
| `measurements.py` | `REGISTRY` of all kinds, `measure`, `measure_many`, `cycle_values`, `levels`, `edges`, `format_value` |
| `statistics.py` | Running and windowed statistics, histogram, trend buffer |
| `filters.py` | `apply_filter`, `response` |
| `interpolation.py` | sin(x)/x and linear resampling, min/max reduction for drawing |
| `spectrum.py` | `WINDOWS`, `compute_spectrum`, `SpectrumAverager`, `find_peaks`, `trace_quality`, `spectrogram` |
| `math_channels.py` | `evaluate`, `validate`, `FUNCTIONS`, `PRESETS`. Expressions are parsed with `ast` against a list of allowed elements, never with `eval` |
| `phase.py` | Phase, delay and coherence of two signals |
| `counter.py` | Reciprocal counter over a gapless stream |
| `power.py`, `jitter.py`, `mask.py`, `bode.py` | The analysis tools |
| `persistence.py` | Intensity map with decay |

### `decoders/`

One module per protocol. A decoder is a class with `id`, `name`, `lines`, `options` and `trigger_events`, registered with
`@register`; its method `decode(signals)` turns `LogicSignal` objects into a list of `Annotation`. The forms of the decoder
panel and of the serial trigger, the SCPI commands, the command line and the table in the manual are all built from this
description. `run_decoder(settings, traces)` does wiring, thresholds and decoding.

### `io/`

| Module | Content |
|---|---|
| `paths.py` | Folders (also portable mode), atomic writing, `FileError` |
| `session.py` | `.s6022`, a ZIP with JSON and NumPy arrays |
| `recorder.py` | `.s6rec`: `StreamRecorder` writes, `RecordingReader` opens files larger than the memory |
| `logger.py` | Measured values at an interval as CSV, with alarms |
| `exporters.py`, `importers.py` | All other formats; files are recognised by their content |
| `presets.py` | Built-in and own presets, and the state that is restored at the next start |
| `report.py` | PDF |

### `instrument.py`

`Instrument` owns device, engine, analysis thread and settings.

```python
scope = Instrument()
scope.connect(DemoDevice())
scope.update("ch1.volts_per_div", 0.5)
result = scope.capture(timeout=2.0)
print(scope.measure("freq", "CH1"))
unsubscribe = scope.subscribe("result", callback)  # called on a worker thread
```

Events: `result`, `state`, `settings`, `error`, `device`, `references`, `mask`, `mask_fail`. When the scope is unplugged, the
instrument tries to open it again every second and continues what was going on. A record that was put on display with
`show_frame` or `show_session` is marked `stored` and takes no part in statistics and averages.

### `automation/`

| Module | Content |
|---|---|
| `scpi.py` | The command table, the parser and the TCP server. The table also makes `docs/SCPI.md` and checks every value |
| `script.py` | `ScopeApi`, the object `scope` of the scripts, and `ScriptRunner`, which runs a script on its own thread and can stop it |

Several settings that come in one message or call are checked first and then changed together, or not at all.

### `ui/`

| Part | Content |
|---|---|
| `app.py` | Start: log file, crash reports, high-DPI, `QApplication` |
| `state.py` | `AppState`: instrument events as Qt signals on the GUI thread; `bind(widget, "path")` connects a widget with a setting in both directions |
| `connector.py` | Searches, connects and releases the scope; banner, welcome and device window follow it |
| `borrow.py` | Whose settings are in use: puts those of the user aside for demo signals and files, and lends them to tools |
| `main_window.py`, `actions.py`, `undo.py` | Menus, toolbar, docks, banner, commands and shortcuts, undo |
| `control_panel.py`, `info_strip.py` | The controls and the line of badges |
| `scope_view.py`, `scope_items.py`, `overview.py`, `cursors.py`, `annotations.py` | The screen, painted with QPainter |
| `docks/` | One module per panel; `registry.py` lists them, `base.py` and `common.py` have the shared parts |
| `dialogs/` | One module per dialog; `help.py` has their common frame |
| `theme.py`, `widgets.py`, `plots.py`, `icons.py`, `files.py` | Colours, controls, plots, icons, file dialogs |

Widgets never keep settings. They show what the instrument says and ask it to change something. Panels are built when they
are shown for the first time; one that fails is replaced by an explanation and does not stop the program. A panel gets
results only while the user can see it, and rests after every update, so that the live display comes first
(`docks/base.py`).

**Settings of the user.** `SettingsKeeper` in `borrow.py` knows them, whatever is on display; `keeper.own` is what gets
saved. Code that shows a file does so inside of `looking_at_file(state)`. A tool that drives the scope, like the frequency
sweep, calls `borrow_settings(state)`, changes settings through the loan only, and gives it back in any case.

## How to add something

| What | Where |
|---|---|
| A measurement | A function and an entry in `dsp/measurements.py` |
| A decoder | A module in `decoders/`, imported in `decoders/__init__.py` |
| A math function | `FUNCTIONS` in `dsp/math_channels.py` |
| A panel | A class in `ui/docks/` and a `DockSpec` in `ui/docks/registry.py` |
| A dialog | A class in `ui/dialogs/` and a line in `DIALOGS` of `ui/main_window.py` |
| An export format | `EXPORTERS` in `io/exporters.py` |
| A demo signal | `device/siggen.py`, and a scenario in `device/demo.py` |

Menus, forms, SCPI commands and self-test pick them up. Then update the generated documentation:

```
python docs/make_tables.py
python -m scopestudio.automation.scpi > docs/SCPI.md
python -m scopestudio.automation.script docs/SCRIPTING.md
python docs/make_screenshots.py
python docs/make_screenshots.py --manual
```

Tests fail when a table or a command list is out of date. Look at the pictures before you commit them.

## Packaging

`packaging/windows/build.ps1` needs 64-bit Python 3.13 on Windows. It works in this order:

1. It installs exactly the packages of `packaging/requirements-windows.txt` with `--require-hashes`.
   `packaging/lock_requirements.py` makes this list.
2. It downloads the official release of libusb and checks its SHA-256.
3. It runs PyInstaller with `packaging/scopestudio.spec`.
4. It copies driver package, documents and licence beside the program.
5. It builds the installer with Inno Setup (`installer.iss`) and a portable ZIP, which is the same folder with the file
   `portable.flag`.

Inno Setup and 7-Zip are those of the machine; their versions are not pinned.

**Licence texts.** The spec calls `packaging/licenses/collect_licenses.py`. It traces every bundled file to its origin, writes
the folder `licenses`, and stops the build if a text is missing. `packaging/licenses/components.toml` describes the parts
that bring no text of their own. After an update of PySide6, run `python packaging/licenses/qt_notices.py VERSION`: it
collects the notices of the libraries inside of Qt.

The Start menu entry *User manual* opens `docs\MANUAL.html`. It is made by

```
python docs\make_html.py --output dist\ScopeStudio6022\docs
```

which needs nothing but Python and has to run after `docs` was copied. The HTML files are not in the repository.

The workflow `.github/workflows/build.yml` tests on Linux and Windows, builds the packages, installs them silently,
checks the driver package, runs the self-test of the installed program and uninstalls it. A tag `v…`
makes a release. If it was published on the website, the build adds its files to it.
