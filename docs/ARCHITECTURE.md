# Architecture

`src/scopestudio/` is layered. A module may import from its own layer or from layers above it in this table.

| Layer | Package | Content |
|---|---|---|
| 1 | `core/types.py`, `core/units.py` | data model, SI formatting |
| 2 | `device/`, `dsp/`, `decoders/` | hardware access; pure signal processing; protocol decoding |
| 3 | `trigger/`, `acquisition/` | software trigger; ring buffer, engine, history, auto-set |
| 4 | `io/`, `instrument.py` | files; the headless façade that owns engine, analysis and settings |
| 5 | `automation/`, `cli.py` | SCPI server, script API, command line |
| 6 | `ui/` | the only package that imports Qt |

Rules: no Qt outside `ui/`; no per-sample Python loops in the live path; library code raises, UI code reports;
no `print`, use `logging.getLogger(__name__)`; every numeric function accepts float32 and float64 arrays, never
modifies its input, and copes with empty arrays, constant signals and NaN without warnings or exceptions.
"Not measurable" is `float("nan")`.

## Threads

```
device reader ──on_data──▶ RingBuffer ──▶ engine thread ──Frame──▶ analysis thread ──AnalysisResult──▶ GUI (queued signal)
                                │                                     latest-only mailbox: old frames are dropped
                                └──▶ StreamRecorder (disk)
```

## Contracts

Signatures below are binding. Extra optional keyword arguments and helpers are fine.

### `device/`

* `base.py`: `ScopeDevice`, `DeviceConfig`, `Calibration`, `Capabilities`, errors. Read it first.
* `protocol.py`: pure functions and tables. `parse_ihex(text) -> list[tuple[int, bytes]]`,
  `upload_plan(records, max_chunk=1023)`, `RATE_CODES: dict[float, int]` (without code 164),
  `encode_cal_frequency(hz) -> tuple[int, float]` (byte, real frequency), `decode_calibration(eeprom: bytes) -> Calibration`,
  `encode_calibration(cal, eeprom: bytes) -> bytes` (never changes bytes 0–7).
* `transport.py`: `UsbTransport` (abstract: `control_write`, `control_read`, `start_bulk`, `stop_bulk`, `close`, …), `list_usb()`
  returning `UsbDeviceEntry(vid, pid, bcd, serial, location, accessible, error)`; `LibUsbTransport` on python-libusb1 with optional `RAW_IO`.
* `emulator.py`: `EmulatedBus` / `EmulatedTransport`, a behavioural model of the FX2 loader and firmware 0x0210, with fault injection.
* `siggen.py`: `SignalSource.samples(start_index: int, n: int, rate: float) -> np.ndarray` volts, phase-continuous for any
  sequence of calls. `SIGNALS: dict[str, SignalSource factory]`, serial-bus generators included.
* `hantek.py`: `Hantek6022(ScopeDevice)`. `demo.py`: `DemoDevice(ScopeDevice)` with `set_signal(channel, key, **params)`.
* `discovery.py`: `find_devices() -> list[FoundDevice]`, `open_device(found) -> ScopeDevice`, `diagnose() -> Diagnosis`.
* `calibration.py`: per-serial JSON store, OpenHantek INI import/export, `OffsetCalibrator` and `GainCalibrator`, which run on any `ScopeDevice`.

### `trigger/engine.py`

```python
@dataclass
class TriggerInput:
    signals: dict[str, np.ndarray]        # channel units, equal length, any subset of CH1/CH2/MATHn
    dt: float
    volts_per_div: dict[str, float]       # channel units per division, for hysteresis
def find_triggers(inp: TriggerInput, s: TriggerSettings, *, start: int = 0, stop: int | None = None,
                  max_hits: int | None = None) -> np.ndarray   # ascending float64 sample positions (sub-sample)
def level_50_percent(y: np.ndarray) -> float
```
A hit at position `p` means that the trigger condition became true at time `p * dt`. Hold-off and delay are applied by the engine.

### `acquisition/`

* `ring.py`: `RingBuffer(channels, capacity)`: `append(samples_uint8_2d, discontinuity)`, absolute sample indices (`first`, `end`),
  `read(channel_index, start, stop) -> np.ndarray` copy, `contiguous_from(index) -> int`, thread-safe, `wait_for(index, timeout)`.
* `planner.py`: `plan(settings: ScopeSettings, caps: Capabilities) -> AcquisitionPlan` (sample rate, hardware channels, gain codes,
  record samples, pre-trigger samples, decimation, roll, block). `available_rates(settings, caps)`.
* `processing.py`: `raw_to_trace(...)`, high-res/peak decimation, `Averager`, `EnvelopeAccumulator`, `EtsAccumulator`, `apply_channel(...)`.
* `engine.py`:

```python
class AcquisitionEngine:
    def __init__(self, on_frame: Callable[[Frame], None], on_state: Callable[[RunState], None],
                 on_error: Callable[[Exception], None]) -> None
    def set_device(self, device: ScopeDevice | None) -> None
    def update_settings(self, settings: ScopeSettings) -> None   # cheap; restarts the stream only if the plan changed
    def run(self) / stop(self) / single(self) / force_trigger(self)
    def reprocess(self) -> Frame | None                          # frozen raw record with the current settings
    state: RunState;  plan: AcquisitionPlan;  statistics: EngineStatistics   # fps, triggers/s, link quality
    history: FrameHistory
    def add_stream_tap(self, tap: Callable[[np.ndarray, bool, AcquisitionPlan], None]) -> Callable[[], None]
    def close(self)
```
* `history.py`: `FrameHistory(depth)`; `autoset.py`: `autoset(engine_or_device, settings) -> ScopeSettings`.

### `dsp/`

| Module | Main interface |
|---|---|
| `measurements.py` | `REGISTRY: dict[str, MeasurementDef(kind, label, group, unit, two_channel, description)]`, `measure(kind, trace, trace2=None, *, thresholds=(0.1, 0.5, 0.9)) -> float`, `measure_many(requests, traces) -> list[float]` with shared intermediate results; `levels(y) -> (base, top)`; `edges(...)` |
| `statistics.py` | `RunningStats` (count, mean, σ, min, max, last), `histogram(values, bins)` |
| `filters.py` | `apply_filter(y, dt, FilterSettings) -> np.ndarray`, `response(settings, dt, f)` |
| `interpolation.py` | `sinc_resample(y, t0, dt, t_new)`, `decimate_minmax(y, buckets) -> (index, lo, hi)` |
| `spectrum.py` | `WINDOWS`, `compute_spectrum(trace, SpectrumSettings) -> Spectrum`, `SpectrumAverager`, `find_peaks`, `quality(spectrum) -> SpectralQuality` (THD, SNR, SINAD, SFDR, ENOB), `spectrogram(trace, …)` |
| `math_channels.py` | `evaluate(expression, traces, dt=None) -> Trace`, `validate(expression) -> str or None`, `PRESETS`, `FUNCTIONS` (help texts). Parsed with `ast`, never `eval` |
| `phase.py` | two-channel phase and delay, Lissajous |
| `power.py` | `analyze_power(v, i, …) -> PowerResult`, harmonics with IEC 61000-3-2 limits, switching loss |
| `jitter.py` | `period_jitter`, `cycle_to_cycle`, `tie`, `eye_diagram(trace, ui, …) -> EyeResult` |
| `mask.py` | `Mask`, `mask_from_trace(trace, dx, dy)`, `mask.test(trace) -> MaskResult`, JSON round trip |
| `persistence.py` | `PersistenceMap(width, height)`: `add(xs, ys)`, `decay(dt)`, `image` |
| `counter.py` | reciprocal frequency counter over long streams, totaliser |
| `bode.py` | sweep planning and complex gain by single-bin correlation; no sound-card access here |

### `decoders/`

`base.py` (read it first), `logic.py`: `to_logic(trace, threshold=None, hysteresis=None) -> LogicSignal`,
`auto_threshold(y) -> (threshold, hysteresis)`, `estimate_baud(signal) -> float`; `__init__.py` imports every decoder module so that
`REGISTRY` is complete; `run_decoder(settings: DecoderSettings, traces) -> list[Annotation]`. One module per protocol.

### `io/`

`session.py` (`.s6022` ZIP container: `manifest.json`, `settings.json`, one `.npy` per trace), `exporters.py`
(`EXPORTERS: dict[str, Exporter(key, label, suffix, function)]`, `export(path, frame, …)`), `importers.py` (`load_any(path) -> Frame`),
`recorder.py` (`StreamRecorder`, `RecordingReader`), `logger.py` (`MeasurementLogger`), `report.py` (PDF), `presets.py`, `paths.py`.

### `instrument.py`

`Instrument` owns the device, the engine, the analysis worker and the current `ScopeSettings`. All observers use
`subscribe(event, callback)`. `update(path, value)` changes one setting, e.g. `update("trigger.level", 1.2)`.

## Tests

`tests/` mirrors the package. `pytest -q` runs headless (`QT_QPA_PLATFORM=offscreen`). Tests use synthetic data with known answers and
do not sleep for real time where a wait on a condition will do.
