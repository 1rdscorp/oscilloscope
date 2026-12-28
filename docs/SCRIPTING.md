# Scripting with Python

There are three ways to automate Scope Studio 6022 with Python:

| Where | Good for |
|---|---|
| **Script console** in the program (*Tools > Script console*) | trying things, repeating a measurement, small loggers |
| **Command line**: `scopestudio-cli script file.py` | scheduled jobs without a window |
| **Your own Python program**, with this repository installed (`pip install .`) | anything bigger, with any other package |

Programs in other languages use the [SCPI server](SCPI.md). For a single capture or measurement you need no script at
all: see `scopestudio-cli capture --help` and `scopestudio-cli measure --help`. In the installed Windows program the
command line tool is `ScopeStudio6022-cli.exe` in the program folder.

## Safety

**A script is a Python program with all your rights.** It can read, change and delete your files. Only run scripts that
you wrote or understand. The program never starts a script by itself: session files, presets and saved settings contain
none, and opening a file in the console only shows it. A script starts when you press *Run*, and not before.

## First steps

Open *Tools > Script console*, choose *Examples > Capture and measure* and press *Run* (Ctrl+Enter in the editor):

```python
scope.autoset()
frame = scope.capture(timeout=5)
print("Triggered:", frame.triggered)
print("Frequency:", scope.measure("freq", "CH1"), "Hz")
```

* The object `scope` is the oscilloscope. NumPy is there as `np`, and `print` writes to the output of the console.
* Settings have the names that `scopestudio-cli list settings` prints, e.g. `ch1.volts_per_div` or `trigger.level`. The
  *Reference* tab beside the output lists them together with all functions and measurements.
* Values can be numbers or text with a unit: `scope.set("timebase.seconds_per_div", "200 us")`.
* Results belong to the newest record. `scope.capture()` waits for a new one; after a change of settings the stopped
  record is computed again before the next result is returned.
* `capture()` returns an average, an envelope or a set of segments when it is complete. That takes as long as the triggers
  need, so give it time: `scope.capture(timeout=60)`.
* When something is not possible you get a `ScopeError` whose text says why. The console marks the line. This is also
  what happens when you press *Stop* or *Run* on the scope while a script waits in `capture()`: an old record is never
  returned as a new one.
* A bad value or a name that does not exist changes no setting at all, also if other settings in the same call are right.
* *Stop* ends a script at its next Python instruction. Use `scope.sleep()` instead of `time.sleep()`, because a script
  in `time.sleep()` only stops when that is over. To go on after an error, write `except ScopeError:`. A bare `except:`
  also catches *Stop*, and the script ends half a second later. That is also the time that a `finally:` block has for
  cleaning up.
* A script that computes without a pause takes processor time from the display, which then shows fewer pictures per second.
  A short `scope.sleep(0.01)` now and then avoids that.
* Files without a folder in their name go to *Documents/Scope Studio 6022*, and with the command line to the current
  folder.
* A script and the window work on the same oscilloscope: you see what the script does, and you can turn a knob
  meanwhile.

The console of the installed program can use what comes with it: NumPy, SciPy and those parts of the Python standard
library that the program needs itself. If an import fails there, use your own Python with this repository installed.

## Reading the samples

```python
t, y = scope.arrays("CH1")            # NumPy arrays, seconds and volts
trace = scope.trace("CH2")            # the same with more information
print(len(y), "samples,", trace.sample_rate, "per second, in", trace.unit)
above = y > 1.0
print("High for", 100 * above.mean(), "% of the time")
```

The trigger is at `t = 0`. A missing sample is NaN. You get what the screen shows; `scope.arrays("CH1", everything=True)`
returns the whole record. `trace.slice(-1e-3, 1e-3)` cuts out a part.

## A loop that runs until you press Stop

```python
scope.run()
while True:
    scope.wait()                       # the next record
    if scope.measure("vmax") > 3.5:
        path = scope.save(f"overvoltage_{int(scope.trace().y.max() * 1000)}mV.csv")
        scope.log("saved", path)
    scope.sleep(0.2)
```

## Without the window

```
scopestudio-cli script --demo log.py
```

The options `--set`, `--preset`, `--scenario` and `--serial` go in front of the file name; what follows it is passed to
the script as the list `args`. In a program of your own, open the scope yourself:

```python
from scopestudio.automation.script import open_scope

with open_scope(demo=True) as scope:   # demo=False uses the first real scope
    scope.set({"ch1.volts_per_div": 0.5, "timebase.seconds_per_div": "200 us"})
    scope.capture()
    print(scope.measure_all("CH1"))
```

The folder [`examples`](../examples) has complete programs.

## Beyond `scope`

`scope.instrument` is the full [`Instrument`](../src/scopestudio/instrument.py) with events, history, mask test and the
acquisition engine. Its analysis modules can be used directly, e.g. `scopestudio.dsp.power.analyze_power` or
`scopestudio.dsp.jitter.eye_diagram`. These interfaces may change between versions; `scope` is meant to stay.

<!-- The reference below is generated: python -m scopestudio.automation.script docs/SCRIPTING.md -->
## Reference

### Run control

**`scope.capture(timeout=5.0)`**

Wait for a trigger and return the new record. ScopeError if none comes within `timeout` seconds.

All samples are newer than the call. An average, an envelope or a set of segments is returned when it is
complete; allow enough time for it. In the trigger mode *auto* you get a record without a trigger if not a
single trigger comes for a moment; then `frame.triggered` is False. When somebody presses Stop or Run in the
window meanwhile, or the scope is disconnected, you get a ScopeError and never an old record.

**`scope.run()`**

Acquire continuously.

**`scope.stop()`**

Stop. The last record stays and can be measured, saved and decoded.

**`scope.single()`**

Arm for one acquisition and return at once. Usually `capture()` is what you want.

**`scope.force()`**

Take a record now, without a trigger.

**`scope.wait(timeout=5.0)`**

Wait for the next record while the scope runs and return it.

After `single()` it returns the record of that acquisition.

**`scope.autoset()`**

Find a set-up for the connected signals. False if there is no signal.

**`scope.running`**

Is the scope acquiring?

**`scope.state`**

stopped, armed (waiting for a trigger), triggered, auto, roll, disconnected or error.

### Settings

**`scope.set(path, value=None)`**

Change a setting: `set("ch1.volts_per_div", 0.5)`. Text with units works too: `"500m"`, `"200 us"`.

A dictionary changes several settings in one step: `set({"ch1.probe": 10, "trigger.level": 1.5})`.

**`scope.get(path)`**

Value of a setting, e.g. `get("timebase.seconds_per_div")`.

**`scope.preset(name)`**

Apply a preset by its name.

**`scope.reset()`**

Factory settings for everything but the display and the device.

### Data

**`scope.measure(kind, source='CH1', source2='')`**

Measure the newest record, e.g. `measure("freq")` or `measure("phase_rr", "CH1", "CH2")`.

The result is NaN if the value cannot be measured.

**`scope.measure_all(source='CH1')`**

All one-channel measurements of a source as a dictionary.

**`scope.arrays(source='CH1', everything=False)`**

Times and values as NumPy arrays: `t, y = scope.arrays("CH1")`. See `trace` for `everything`.

**`scope.trace(source='CH1', everything=False)`**

A waveform with the fields `t` (seconds), `y` (values), `dt`, `sample_rate` and `unit`.

Sources are CH1, CH2, MATH1 to MATH4 and REF1 to REF4. The trigger is at t = 0. You get what the screen
shows. `everything=True` returns the whole record: after a capture that is all that was in the memory
before and after the trigger, so its length varies. A waveform from a file is always complete.

**`scope.spectrum(source='CH1', **settings)`**

Spectrum of the newest record: `s.freq` in Hz and `s.values()` in the unit of the settings.

Settings of the FFT can be changed for this call: `spectrum("CH1", window="flattop", units="dBV")`.

**`scope.quality(source='CH1')`**

Distortion and noise: `thd_percent`, `snr_db`, `sinad_db`, `sfdr_db`, `enob` and more.

**`scope.decode(protocol='', lines=None, **options)`**

Decode the newest record: `decode("uart", {"tx": "CH1"}, baud=9600)`.

Every entry has `t_start`, `t_stop`, `kind`, `text`, `value` and `error`. Without arguments you get
the data of the decoders that are set up in the program.

**`scope.math(number, expression, unit='')`**

Switch on math channel 1 to 4: `math(1, "CH1 * CH2", "W")`.

**`scope.reference(number, source='CH1')`**

Keep a copy of a trace as REF1 to REF4.

### Files

**`scope.save(path, everything=False, **options)`**

Save the newest record. The ending chooses the format and the full path is returned.

.csv .tsv .xlsx .json .npz .mat .wav .vcd .sr = data that the screen shows, .s6022 = session, .pdf =
report, .png = picture of the screen. `everything=True` saves the whole record, see `trace`; sessions
always hold it. Options for data: `traces=["CH1"]`, `t_start=0`, `t_stop=1e-3`, `decimal=","`,
`separator=";"`, `notes="..."`.

**`scope.load(path, sample_rate=0.0, settings=False)`**

Show the waveforms of a file. `settings=True` also takes over the settings stored in it.

`sample_rate` is only needed for files without a time column.

**`scope.record(path, seconds)`**

Write every sample of the next `seconds` to a recording (.s6rec).

The status has `samples`, `seconds`, `gaps` and `bytes_written`. Set the sample rate first with
`set("timebase.sample_rate", "1M")`; gaps appear when USB or the disk are too slow for it.

**`scope.folder`**

Folder for files without a full path: *Documents/Scope Studio 6022* unless set otherwise.

### Demo device

**`scope.scenario(name)`**

Load signals and a matching set-up on the demo device, e.g. `scenario("I2C sensor")`.

**`scope.scenarios()`**

Names of all demo scenarios.

**`scope.signal(channel, name, **parameters)`**

Connect a signal to a channel of the demo device: `signal("CH1", "sine", frequency=2e3)`.

**`scope.signal_pair(name, **parameters)`**

Connect a pair of signals to both channels of the demo device: `signal_pair("filter")`.

### Script

**`scope.sleep(seconds)`**

Pause. Unlike `time.sleep` it ends at once when Stop is pressed.

**`scope.log(*values)`**

Print with the time in front.

**`scope.device`**

Model and serial number of the connected scope, None without one.
