# Examples

| File | Shows |
|---|---|
| `capture_to_csv.py` | capture records and save them as CSV files |
| `uart_log.py` | decode a serial line and write its text with time stamps to a file |
| `long_term_logger.py` | log measurements for hours or weeks, surviving unplugged cables and restarts |
| `bode_scpi.py` | frequency response over the SCPI server, with nothing but Python's own `socket` |
| `pyvisa_capture.py` | the SCPI server with PyVISA: settings, waveform, measurements |

The first three use the Python package directly: run `pip install .` in the root of this repository first, and close the
program window, because only one program can use the scope at a time. The last two talk to a running program (switch on
the SCPI server in the preferences) or to `scopestudio-cli scpi`. They run on any computer and need nothing of this
repository.

Every example understands `--help` and works without a scope: add `--demo`, or start the server with
`scopestudio-cli scpi --demo`.
