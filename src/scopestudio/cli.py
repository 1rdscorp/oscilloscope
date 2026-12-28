# SPDX-License-Identifier: GPL-3.0-or-later
"""``scopestudio-cli``: the oscilloscope without a window, for scripts and scheduled jobs.

Data go to standard output, everything meant for the person at the keyboard to standard error, so that
``scopestudio-cli measure freq > result.txt`` holds nothing but the result.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import logging
import math
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from scopestudio import APP_NAME, __version__
from scopestudio.automation.scpi import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    SOURCES,
    ScpiServer,
    annotation_dict,
    decoder_options,
    screen_range,
    settings_table,
)
from scopestudio.automation.script import (
    ScopeApi,
    ScopeError,
    ScriptRunner,
    connect,
    export_details,
    record_stream,
)
from scopestudio.core import types as T
from scopestudio.core.units import format_compact, parse_si
from scopestudio.decoders import REGISTRY as DECODERS
from scopestudio.decoders import decoder_list
from scopestudio.decoders.base import Annotation
from scopestudio.device.base import DeviceError
from scopestudio.dsp.measurements import REGISTRY as MEASUREMENTS
from scopestudio.dsp.measurements import format_value, unit_for
from scopestudio.instrument import Instrument
from scopestudio.io.exporters import EXPORTERS, export
from scopestudio.io.importers import ImportOptions, import_file
from scopestudio.io.paths import FileError, read_error
from scopestudio.io.presets import PresetStore
from scopestudio.io.session import dump_json

#: Rows of decoded data, and those that are printed without --rows.
ROWS = ("bits", "data", "frame", "warning")

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_TIMEOUT, EXIT_INTERRUPTED = 0, 1, 2, 3, 130

_EPILOG = """\
exit codes: 0 done, 1 device, file or test failed, 2 wrong arguments, 3 no trigger in time, 130 interrupted

examples:
  scopestudio-cli list
  scopestudio-cli capture -o trace.csv --set ch1.volts_per_div=500m --set timebase.seconds_per_div=200us
  scopestudio-cli measure freq vpp CH2.duty_pos --repeat 10 --interval 1 --format csv
  scopestudio-cli decode uart --option baud=9600 --scenario "UART 115200"
  scopestudio-cli convert recording.s6rec part.wav --start 1.5 --stop 2.5
  scopestudio-cli scpi --demo

"scopestudio-cli COMMAND --help" explains a command.
"""


class UsageError(Exception):
    """The arguments do not make sense; exit code 2."""


def _say(text: str = "") -> None:
    print(text, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------------------


def _seconds(text: str) -> float:
    """``10``, ``500ms``, ``1.5h``"""
    factors = {"min": 60.0, "h": 3600.0, "d": 86400.0}
    unit = next((u for u in factors if text.strip().endswith(u)), "")
    try:
        value = parse_si(text.strip().removesuffix(unit), "" if unit else "s") * factors.get(unit, 1.0)
    except ValueError:
        value = math.nan
    if not value >= 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a duration, write for example 10, 500ms or 1.5h")
    return value


def _time(text: str) -> float:
    try:
        return parse_si(text, "s")
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a time, write for example -2ms") from None


def _rate(text: str) -> float:
    try:
        return parse_si(text, "S/s")
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a sample rate, write for example 1M") from None


def _names(text: str) -> list[str]:
    return [name.strip().upper() for name in text.split(",") if name.strip()]


def _traces(text: str) -> list[str]:
    names = _names(text)
    for name in names:
        if name not in SOURCES:
            raise argparse.ArgumentTypeError(f"{name!r} is not a trace, use some of {', '.join(SOURCES)}")
    return names


def _rows(text: str) -> list[str]:
    rows = [name.lower() for name in _names(text)]
    if not rows or not set(rows) <= set(ROWS):
        raise argparse.ArgumentTypeError(f"{text!r} is not a list of rows, use some of {', '.join(ROWS)}")
    return rows


def _whole_number(low: int, high: float = math.inf) -> Callable[[str], int]:
    """Type of an argument between ``low`` and ``high``."""

    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            value = None
        if value is None or not low <= value <= high:
            limits = f"from {low} to {high}" if math.isfinite(high) else f"of at least {low}"
            raise argparse.ArgumentTypeError(f"{text!r} is not a whole number {limits}")
        return value

    return parse


def _pairs(entries: Iterable[str], example: str) -> dict[str, str]:
    """``["ch1.probe=10"]`` -> ``{"ch1.probe": "10"}``"""
    result = {}
    for entry in entries:
        name, equals, value = entry.partition("=")
        if not equals or not name.strip():
            raise UsageError(f"{entry!r} should look like {example}")
        result[name.strip()] = value.strip()
    return result


def _add_device_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("oscilloscope")
    group.add_argument("--serial", default="", metavar="NUMBER", help="use the scope with this serial number")
    group.add_argument("--demo", action="store_true", help="use the demo device instead of a scope")
    group.add_argument(
        "--scenario", metavar="NAME", help='demo signals with their set-up, see "list scenarios"'
    )
    group = parser.add_argument_group("settings, applied in this order")
    group.add_argument("--settings", metavar="FILE", help="settings from a session, an export or a JSON file")
    group.add_argument("--preset", metavar="NAME", help='a preset, see "list presets"')
    group.add_argument("--set", action="append", default=[], metavar="PATH=VALUE", dest="changes", help='one setting, may be repeated, e.g. ch1.volts_per_div=500m; see "list settings"')  # fmt: skip
    group.add_argument("--autoset", action="store_true", help="find a set-up for the connected signals")


def _add_capture_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--timeout", type=_seconds, default=10.0, metavar="SECONDS", help="how long to wait for a trigger (default: 10)")  # fmt: skip
    parser.add_argument("--force", action="store_true", help="do not wait for a trigger")


def _add_input_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", metavar="FILE", help="use the waveforms of a file instead of a scope")
    parser.add_argument("--sample-rate", type=_rate, default=0.0, metavar="RATE", help="for files without a time column")  # fmt: skip


def _add_export_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--format", choices=sorted(EXPORTERS), help="format of the file (default: by its ending)"
    )
    parser.add_argument("--traces", type=_traces, metavar="CH1,CH2", help="write only these traces")
    parser.add_argument(
        "--start", type=_time, metavar="TIME", help="first time to write; the trigger is at 0"
    )
    parser.add_argument("--stop", type=_time, metavar="TIME", help="last time to write")
    parser.add_argument("--separator", default=",", help='column separator of CSV files (default: ",")')
    parser.add_argument("--decimal", choices=(".", ","), default=".", help='decimal sign (default: ".")')


def _export_options(args: argparse.Namespace) -> dict[str, Any]:
    separator = args.separator
    if args.decimal == "," and separator == ",":
        separator = ";"
    return {
        "traces": args.traces,
        "t_start": args.start,
        "t_stop": args.stop,
        "separator": separator.replace("\\t", "\t"),
        "decimal": args.decimal,
    }


def build_parser() -> argparse.ArgumentParser:
    raw = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(
        prog=Path(sys.executable).stem if getattr(sys, "frozen", False) else "scopestudio-cli",
        description=f"{APP_NAME}: capture, measure, decode, record and convert without a window.",
        epilog=_EPILOG,
        formatter_class=raw,
    )
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show log messages")
    commands = parser.add_subparsers(title="commands", metavar="COMMAND", required=True)

    def add(name: str, run: Callable[[argparse.Namespace], int], text: str, more: str = "") -> Any:
        sub = commands.add_parser(name, help=text, description=f"{text[0].upper()}{text[1:]}. {more}".strip(), formatter_class=raw)  # fmt: skip
        sub.set_defaults(run=run)
        return sub

    p = add("list", _list, "list devices, scenarios, presets, measurements, protocols, formats or settings")
    p.add_argument("what", nargs="?", choices=tuple(_LISTS), default="devices")
    p.add_argument("--json", action="store_true", help="print JSON")

    p = add(
        "diagnose", _diagnose, "explain why a scope cannot be used", "Exit code 1 if there is none ready."
    )
    p.add_argument("--json", action="store_true", help="print JSON")

    p = add("capture", _capture, "capture a record and save it")
    p.add_argument("-o", "--output", action="append", required=True, metavar="FILE", help="file to write, may be repeated; the ending chooses the format (also .pdf for a report); - is standard output")  # fmt: skip
    p.add_argument("--whole-record", action="store_true", help="write everything that was in the memory (up to 4 million samples, or the whole record if a longer one is chosen) instead of what the screen would show")  # fmt: skip
    p.add_argument(
        "--count",
        type=_whole_number(1),
        default=1,
        metavar="N",
        help="capture N records; the files are numbered",
    )
    _add_capture_options(p)
    _add_export_options(p)
    _add_device_options(p)

    p = add("measure", _measure, "measure and print values", 'Without names it prints the measurements of the set-up, else frequency, peak-peak, mean and RMS of CH1. "list measurements" shows all names.')  # fmt: skip
    p.add_argument("items", nargs="*", metavar="[SOURCE.]NAME", help="for example freq, CH2.vpp, MATH1.vrms or CH1-CH2.phase_rr")  # fmt: skip
    p.add_argument("--format", choices=("text", "csv", "json"), default="text", help="text has units, csv one row and json one object per record")  # fmt: skip
    p.add_argument(
        "--repeat", type=_whole_number(0), default=1, metavar="N", help="number of records; 0 = until Ctrl+C"
    )
    p.add_argument(
        "--interval", type=_seconds, default=0.0, metavar="SECONDS", help="time between two records"
    )
    _add_input_option(p)
    _add_capture_options(p)
    _add_device_options(p)

    p = add("decode", _decode, "decode a serial protocol", 'Without a protocol it uses the decoders of the set-up. "list protocols" shows lines and options.')  # fmt: skip
    p.add_argument("protocol", nargs="?", default="", help="for example uart, i2c, spi or can")
    p.add_argument("--line", action="append", default=[], metavar="LINE=CH1", help="connect a line of the protocol to a channel, e.g. scl=CH2")  # fmt: skip
    p.add_argument("--option", action="append", default=[], metavar="NAME=VALUE", help="option of the decoder, e.g. baud=9600")  # fmt: skip
    p.add_argument("--rows", type=_rows, default=list(ROWS[1:]), metavar="ROWS", help=f"of {','.join(ROWS)} (default: all but bits)")  # fmt: skip
    p.add_argument("--format", choices=("text", "csv", "json"), default="text")
    p.add_argument(
        "--repeat", type=_whole_number(0), default=1, metavar="N", help="number of records; 0 = until Ctrl+C"
    )
    _add_input_option(p)
    _add_capture_options(p)
    _add_device_options(p)

    p = add("record", _record, "write the sample stream to disk without gaps", "The file can be opened in the program, whatever its size, or converted.")  # fmt: skip
    p.add_argument("-o", "--output", required=True, metavar="FILE", help="recording to write (.s6rec)")
    p.add_argument("--duration", type=_seconds, required=True, metavar="SECONDS", help="for example 10, 5min or 2h")  # fmt: skip
    p.add_argument("--rate", type=_rate, default=0.0, metavar="RATE", help="sample rate, e.g. 1M (default: from the time base)")  # fmt: skip
    p.add_argument("--note", default="", help="text stored in the file")
    _add_device_options(p)

    p = add("convert", _convert, "convert a waveform file", "Reads sessions, recordings and all export formats, CSV of other programs, WAV and sigrok files.")  # fmt: skip
    p.add_argument("source", metavar="INPUT")
    p.add_argument("target", metavar="OUTPUT", help="the ending chooses the format; - is standard output")
    p.add_argument("--sample-rate", type=_rate, default=0.0, metavar="RATE", help="for files without a time column")  # fmt: skip
    _add_export_options(p)

    p = add("scpi", _scpi, "run a SCPI server without a window until Ctrl+C", "The scope is running from the start. The commands are described in docs/SCPI.md.")  # fmt: skip
    p.add_argument("--host", default=DEFAULT_HOST, help=f"address to listen on (default: {DEFAULT_HOST}, this computer only)")  # fmt: skip
    p.add_argument("--port", type=_whole_number(0, 65535), default=DEFAULT_PORT, help=f"TCP port (default: {DEFAULT_PORT}); 0 = any free one")  # fmt: skip
    _add_device_options(p)

    p = add("script", _script, "run a Python script with the object scope", "The script runs with all your rights: only run scripts you trust. See docs/SCRIPTING.md.")  # fmt: skip
    p.add_argument("file", metavar="FILE.py")
    p.add_argument("arguments", nargs=argparse.REMAINDER, metavar="...", help="passed to the script as args")
    _add_device_options(p)

    p = add("calibrate", _calibrate, "correct the zero line of all ranges", "Remove the probes or short both inputs first. Takes about ten seconds.")  # fmt: skip
    p.add_argument("--offset", action="store_true", required=True, help="measure and store the zero offsets")
    p.add_argument("--yes", action="store_true", help="do not ask, the inputs are free")
    p.add_argument("--dry-run", action="store_true", help="only show the result, store nothing")
    p.add_argument("--serial", default="", metavar="NUMBER", help="use the scope with this serial number")
    p.add_argument("--demo", action="store_true", help="use the demo device instead of a scope")

    p = add("self-test", _self_test, "check the installation", "Needs no scope and takes less than a minute. Exit code 1 if something failed.")  # fmt: skip
    p.add_argument("report", nargs="?", default="", metavar="REPORT.json", help="file for the report; a picture of the window is saved beside it")  # fmt: skip
    p.add_argument("--no-window", action="store_true", help="leave out the checks of the user interface")
    return parser


# --------------------------------------------------------------------------------------
# Setting up
# --------------------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as error:
        raise read_error(path, error) from error
    except (ValueError, RecursionError) as error:
        raise FileError(f"{path} is no valid JSON: {error}.") from error


def _apply_settings_file(scope: ScopeApi, path: str) -> None:
    """Settings as JSON, all or some of them, or those in a file with waveforms."""
    data = _read_json(Path(path)) if path.lower().endswith(".json") else {"format": "not JSON"}
    if not isinstance(data, dict):
        raise FileError(f"{path} holds no settings.")
    if "format" not in data:  # an exported waveform says what it is
        try:
            scope.set(data)
        except ScopeError as error:
            raise FileError(f"{path}: {error}", 'See "scopestudio-cli list settings".') from error
        return
    settings = import_file(path).settings
    if settings is None:
        raise FileError(f"{path} holds no settings.")
    scope.instrument.apply_settings(settings)


def _check_setup(args: argparse.Namespace) -> None:
    """Find names that do not exist before a device is opened."""
    if args.scenario and args.scenario not in {row["name"] for row in _scenario_rows()}:
        raise UsageError(f'there is no scenario {args.scenario!r}, see "scopestudio-cli list scenarios"')
    if args.preset:
        try:
            PresetStore().get(args.preset)
        except KeyError:
            raise UsageError(
                f'there is no preset {args.preset!r}, see "scopestudio-cli list presets"'
            ) from None


def _apply_settings(scope: ScopeApi, args: argparse.Namespace) -> None:
    if args.settings:
        _apply_settings_file(scope, args.settings)
    if args.scenario:
        scope.scenario(args.scenario)
    if args.preset:
        scope.preset(args.preset)
    changes = _pairs(args.changes, "PATH=VALUE, e.g. ch1.volts_per_div=500m")
    if changes:
        _set(scope, changes)
    if args.autoset and not scope.autoset():
        _say("Auto set found no signal; the default settings are used.")


def _set(scope: ScopeApi, changes: dict[str, Any]) -> None:
    """Settings from the arguments."""
    try:
        scope.set(changes)
    except ScopeError as error:
        raise UsageError(str(error)) from error


@contextlib.contextmanager
def _open(args: argparse.Namespace) -> Iterator[ScopeApi]:
    """The connected and configured scope, or a file that takes its place."""
    _check_setup(args)
    instrument = Instrument()
    instrument.subscribe("error", lambda error: _say(f"Problem: {error}"))
    scope = ScopeApi(instrument, folder=Path.cwd())
    try:
        source = getattr(args, "input", None)
        if source:
            _apply_settings(scope, args)
            scope.load(source, sample_rate=args.sample_rate)
        else:
            info = connect(instrument, args.serial, demo=args.demo or bool(args.scenario))
            _say(f"Using {info.model} {info.serial}".rstrip())
            _apply_settings(scope, args)
        yield scope
    finally:
        scope._close()
        instrument.close()


def _next_record(scope: ScopeApi, args: argparse.Namespace) -> None:
    if getattr(args, "input", None):
        return
    if args.force:
        scope.single()
        scope.force()
        scope.wait(args.timeout)
    else:
        scope.capture(args.timeout)


def _repeat(scope: ScopeApi, args: argparse.Namespace) -> Iterator[int]:
    """Capture records as long as asked for; yields their numbers from 0."""
    wanted = 1 if args.input else args.repeat
    interval = getattr(args, "interval", 0.0)
    begin, number = time.monotonic(), 0
    while wanted == 0 or number < wanted:
        _next_record(scope, args)
        yield number
        number += 1
        pause = begin + number * interval - time.monotonic()
        if pause > 0 and (wanted == 0 or number < wanted):
            time.sleep(pause)


# --------------------------------------------------------------------------------------
# list, diagnose
# --------------------------------------------------------------------------------------


def _device_rows() -> list[dict[str, Any]]:
    from scopestudio.device.discovery import find_devices

    return [
        {
            "device": d.label,
            "serial": d.serial,
            "location": d.location,
            "state": d.state.value.replace("_", " "),
            "message": d.message,
        }
        for d in find_devices(include_demo=True)
    ]


def _scenario_rows() -> list[dict[str, Any]]:
    from scopestudio.device.demo import SCENARIOS

    return [{"name": s.name, "group": s.group, "description": s.description} for s in SCENARIOS.values()]


def _preset_rows() -> list[dict[str, Any]]:
    return [{"name": p.name, "group": p.group, "description": p.description} for p in PresetStore().presets()]


def _measurement_rows() -> list[dict[str, Any]]:
    return [
        {"name": d.kind, "group": d.group, "unit": d.unit, "description": f"{d.label}: {d.description}"}
        for d in MEASUREMENTS.values()
    ]


def _protocol_rows() -> list[dict[str, Any]]:
    return [
        {
            "name": d.id,
            "lines": " ".join(line.key + ("?" if line.optional else "") for line in d.lines),
            "options": " ".join(f"{o.key}={o.default}" for o in d.options),
        }
        for d in decoder_list()
    ]


def _format_rows() -> list[dict[str, Any]]:
    return [{"name": e.key, "ending": e.suffix, "description": e.label} for e in EXPORTERS.values()]


_LISTS: dict[str, Callable[[], list[dict[str, Any]]]] = {
    "devices": _device_rows,
    "scenarios": _scenario_rows,
    "presets": _preset_rows,
    "measurements": _measurement_rows,
    "protocols": _protocol_rows,
    "formats": _format_rows,
    "settings": settings_table,
}


def _print_table(rows: Sequence[dict[str, Any]]) -> None:
    """Columns as wide as their content; the last one is free."""
    if not rows:
        return
    names = [name for name in rows[0] if any(str(row[name]) for row in rows)]
    widths = [max(len(name), *(len(str(row[name])) for row in rows)) for name in names]
    _say("  ".join(name.upper().ljust(w) for name, w in zip(names, widths, strict=True)).rstrip())
    for row in rows:
        print("  ".join(str(row[n]).ljust(w) for n, w in zip(names, widths, strict=True)).rstrip())


def _list(args: argparse.Namespace) -> int:
    rows = _LISTS[args.what]()
    if args.json:
        print(dump_json(rows, indent=2))
    else:
        _print_table(rows)
    return EXIT_OK


def _diagnose(args: argparse.Namespace) -> int:
    from scopestudio.device.discovery import diagnose

    found = diagnose()
    if args.json:
        print(dump_json(found, indent=2))
    else:
        print(found.title)
        if found.hint:
            print(found.hint)
        for device in found.devices[1:] if len(found.devices) > 1 else ():
            print(f"\n{device.title}\n{device.hint}".rstrip())
        print(f"libusb: {found.libusb_version or 'not found'}")
    return EXIT_OK if found.state.usable else EXIT_ERROR


# --------------------------------------------------------------------------------------
# capture, measure, decode
# --------------------------------------------------------------------------------------


def _numbered(path: str, number: int, count: int) -> str:
    if count == 1 or path == "-":
        return path
    target = Path(path)
    return str(target.with_name(f"{target.stem}_{number + 1:0{max(3, len(str(count)))}}{target.suffix}"))


def _capture(args: argparse.Namespace) -> int:
    _check_targets(args)
    with _open(args) as scope:
        for number in range(args.count):
            _next_record(scope, args)
            _check_sources(scope, args.traces or ())
            for output in args.output:
                _write_capture(scope, _numbered(output, number, args.count), args)
    return EXIT_OK


def _check_targets(args: argparse.Namespace) -> None:
    """Find mistakes in the file names before waiting for a trigger."""
    known = {e.suffix for e in EXPORTERS.values()} | {".pdf", ".txt"}
    for output in args.output:
        suffix = Path(output).suffix.lower()
        if output != "-" and not args.format and suffix not in known:
            raise UsageError(f"{output}: unknown ending, use one of {', '.join(sorted(known))} or --format")
        if output != "-" and not Path(output).absolute().parent.is_dir():
            raise UsageError(f"{output}: there is no such folder")
    _check_range(args)


def _check_range(args: argparse.Namespace) -> None:
    if args.start is not None and args.stop is not None and args.start >= args.stop:
        raise UsageError("--start must be before --stop")


def _check_sources(scope: ScopeApi, names: Iterable[str], from_file: bool = False) -> None:
    """A source without a waveform is a mistake, and not just a value that cannot be measured."""
    result = scope.instrument.last
    for source in names:
        if source in result.frame.traces:
            continue
        reason = result.errors.get(source, "")
        if not reason and source.startswith("MATH"):
            reason = f"switch it on with --set math.{int(source[-1]) - 1}.enabled=on"
        elif not reason and source in T.CHANNELS and not from_file:
            reason = f"switch it on with --set {source.lower()}.enabled=on"
        raise UsageError(f"there is no waveform of {source}" + (f": {reason}" if reason else ""))


def _write_capture(scope: ScopeApi, output: str, args: argparse.Namespace) -> None:
    result, suffix = scope.instrument.last, Path(output).suffix.lower()
    if suffix == ".pdf" and not args.format:
        _write_report(scope, output, args)
        return
    frame, options = result.frame, {**export_details(result, scope.instrument), **_export_options(args)}
    everything = args.whole_record or "s6022" in (args.format, suffix.lstrip("."))
    if not everything and args.start is None and args.stop is None:
        options["t_start"], options["t_stop"] = screen_range(scope.instrument)
    if output == "-":
        _export_to_stdout(frame, args.format or "csv", options)
        return
    saved = export(output, frame, args.format, **options)
    for notice in saved.notices:
        _say(f"Note: {notice}")
    _say(f"Saved {saved.path}")


def _write_report(scope: ScopeApi, output: str, args: argparse.Namespace) -> None:
    """The picture in a report shows the part that was asked for; the rest tells about the whole record."""
    options: dict[str, Any] = {"traces": args.traces}
    if args.whole_record or args.start is not None or args.stop is not None:
        traces = scope.instrument.last.frame.traces.values()
        begin, end = min(t.t0 for t in traces), max(t.t0 + t.duration for t in traces)
        first, last = (begin, end) if args.whole_record else screen_range(scope.instrument)
        start, stop = first if args.start is None else args.start, last if args.stop is None else args.stop
        if max(start, begin) >= min(stop, end):
            raise FileError(
                "There are no samples in this time range.",
                f"The record begins at {format_compact(begin, 's')} and ends at {format_compact(end, 's')}.",
            )
        options["time_range"] = start, stop
    scope.save(output, **options)
    _say(f"Saved {output}")


def _export_to_stdout(frame: T.Frame, key: str, options: dict[str, Any]) -> None:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"data{EXPORTERS[key].suffix}"
        export(path, frame, key, **options)
        with open(path, "rb") as file:
            sys.stdout.flush()
            shutil.copyfileobj(file, sys.stdout.buffer)
    sys.stdout.flush()


def _parse_item(text: str) -> T.MeasurementRequest:
    """``freq``, ``CH2.vpp`` or ``CH1-CH2.phase_rr``"""
    sources, dot, kind = text.rpartition(".")
    if kind not in MEASUREMENTS:
        raise UsageError(f'there is no measurement {kind!r}, see "scopestudio-cli list measurements"')
    first, dash, second = (sources.upper() if dot else "CH1").partition("-")
    for source in (first, second) if dash else (first,):
        if source not in SOURCES:
            raise UsageError(f"{text}: there is no source {source!r}, use one of {', '.join(SOURCES)}")
    if dash and not MEASUREMENTS[kind].two_channel:
        raise UsageError(f"{text}: {kind} measures one source, not two")
    if MEASUREMENTS[kind].two_channel and not dash:
        if first not in T.CHANNELS:
            raise UsageError(f"{text}: {kind} compares two sources, write for example {first}-CH2.{kind}")
        second = next(channel for channel in T.CHANNELS if channel != first)
    return T.MeasurementRequest(kind, first, second)


def _measure(args: argparse.Namespace) -> int:
    requests = [_parse_item(item) for item in args.items]
    with _open(args) as scope:
        chosen = [] if requests else [r for r in scope.instrument.settings.measurements if r.enabled]
        requests = requests or chosen or [_parse_item(kind) for kind in ("freq", "vpp", "vavg", "vrms")]
        printer = {"text": _print_text_values, "csv": _print_csv_values, "json": _print_json_values}
        for number in _repeat(scope, args):
            if not chosen:
                sources = [name for r in requests for name in (r.source, r.source2) if name]
                _check_sources(scope, sources, from_file=bool(args.input))
            values = [scope.measure(r.kind, r.source, r.source2) for r in requests]
            printer[args.format](scope, requests, values, number)
            sys.stdout.flush()
    return EXIT_OK


def _item_name(r: T.MeasurementRequest) -> str:
    return f"{r.source}{'-' + r.source2 if r.source2 else ''}.{r.kind}"


def _unit(scope: ScopeApi, r: T.MeasurementRequest) -> str:
    trace = scope.instrument.last.frame.traces.get(r.source)
    return trace.unit if trace is not None else "V"


def _print_text_values(scope: ScopeApi, requests: list, values: list[float], number: int) -> None:
    if number:
        print()
    width = max(len(_item_name(r)) for r in requests)
    for r, value in zip(requests, values, strict=True):
        text = format_value(r.kind, value, _unit(scope, r), digits=6)
        print(f"{_item_name(r).ljust(width)}  {text}")


def _print_csv_values(scope: ScopeApi, requests: list, values: list[float], number: int) -> None:
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if number == 0:
        units = [unit_for(r.kind, _unit(scope, r)) for r in requests]
        titles = [
            f"{_item_name(r)} ({u})" if u else _item_name(r) for r, u in zip(requests, units, strict=True)
        ]
        writer.writerow(["time", *titles])
    when = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(scope.instrument.last.frame.wall_time))
    writer.writerow([when, *("" if math.isnan(v) else f"{v:.9g}" for v in values)])


def _print_json_values(scope: ScopeApi, requests: list, values: list[float], number: int) -> None:
    row = {_item_name(r): v for r, v in zip(requests, values, strict=True)}
    print(dump_json({"time": scope.instrument.last.frame.wall_time, **row}))


def _decode(args: argparse.Namespace) -> int:
    lines = _pairs(args.line, "LINE=CHANNEL, e.g. scl=CH2")
    options = _pairs(args.option, "NAME=VALUE, e.g. baud=9600")
    if (lines or options) and not args.protocol:
        raise UsageError("--line and --option need a protocol")
    if args.protocol:
        _check_protocol(args.protocol, lines, options)
    errors, failed = 0, False
    with _open(args) as scope:
        if not args.protocol and not any(d.enabled for d in scope.instrument.settings.decoders):
            raise UsageError('name a protocol, see "scopestudio-cli list protocols"')
        for number in _repeat(scope, args):
            found = scope.decode(args.protocol, lines, **options)
            if not args.protocol:
                for name, problem in scope.instrument.last.errors.items():
                    failed = failed or name.startswith("decoder")
                    _say(f"Problem: {problem}")
            errors += sum(a.error for a in found)
            _print_annotations(found, args, number)
            sys.stdout.flush()
    if errors:
        _say(f"{errors} protocol error{'s' if errors > 1 else ''}")
    return EXIT_ERROR if failed else EXIT_OK


def _check_protocol(protocol: str, lines: dict[str, str], options: dict[str, str]) -> None:
    try:
        decoder_options(protocol, options)
    except ValueError as error:
        raise UsageError(f'{error} See "scopestudio-cli list protocols".') from error
    known = [line.key for line in DECODERS[protocol].lines]
    for line, source in lines.items():
        if line not in known:
            raise UsageError(f"{protocol} has no line {line!r}, use one of {', '.join(known)}")
        if source.upper() not in SOURCES:
            raise UsageError(f"{line}={source}: there is no such trace, use one of {', '.join(SOURCES)}")


def _print_annotations(found: list[Annotation], args: argparse.Namespace, number: int) -> None:
    rows = [a for a in found if a.row.partition("/")[0] in args.rows]
    if args.format == "json":
        print(dump_json([annotation_dict(a) for a in rows]))
    elif args.format == "csv":
        writer = csv.writer(sys.stdout, lineterminator="\n")
        if number == 0:
            writer.writerow(["record", "start_s", "stop_s", "row", "kind", "value", "text", "error"])
        for a in rows:
            value = "" if a.value is None else a.value
            writer.writerow([number + 1, f"{a.t_start:.9g}", f"{a.t_stop:.9g}", a.row, a.kind, value, a.text, int(a.error)])  # fmt: skip
    else:
        for a in rows:
            mark = "  <- error" if a.error else ""
            print(f"{format_compact(a.t_start, 's'):>12}  {a.row:8} {a.text}{mark}")


# --------------------------------------------------------------------------------------
# record, convert
# --------------------------------------------------------------------------------------


def _record(args: argparse.Namespace) -> int:
    target = Path(args.output)
    target = target if target.suffix else target.with_suffix(".s6rec")
    if target.suffix.lower() != ".s6rec":
        raise UsageError('a recording has the ending .s6rec; use "convert" for other formats afterwards')
    if args.duration <= 0:
        raise UsageError("--duration must be longer than 0")
    with _open(args) as scope:
        if args.rate:
            _set(scope, {"timebase.sample_rate": args.rate})
        last_shown = 0.0

        def show(status: Any) -> None:
            nonlocal last_shown
            if time.monotonic() - last_shown >= 1:
                last_shown = time.monotonic()
                _say(f"{status.seconds:8.1f} s  {status.bytes_written / 1e6:10.1f} MB  {status.gaps} gaps")

        status = record_stream(scope.instrument, target, args.duration, note=args.note, progress=show)
        rate = scope.instrument.engine.plan.sample_rate
    _say(
        f"Saved {target}: {status.samples} samples per channel at {format_compact(rate, 'S/s')}, "
        f"{status.seconds:.3f} s, {status.gaps} gaps"
    )
    if status.state == "error" or status.seconds < 0.99 * args.duration:
        _say(status.reason or "The recording ended early.")
        return EXIT_ERROR
    return EXIT_OK


def _convert(args: argparse.Namespace) -> int:
    _check_range(args)
    options = _export_options(args)
    if args.source.lower().endswith(".s6rec") and args.target != "-":
        return _convert_recording(args, options)
    imported = import_file(args.source, ImportOptions(sample_rate=args.sample_rate))
    for notice in imported.notices:
        _say(f"Note: {notice}")
    if args.target == "-":
        _export_to_stdout(imported.frame, args.format or "csv", options)
        return EXIT_OK
    result = export(args.target, imported.frame, args.format, **options)
    for notice in result.notices:
        _say(f"Note: {notice}")
    _say(f"Saved {result.path}")
    return EXIT_OK


def _convert_recording(args: argparse.Namespace, options: dict[str, Any]) -> int:
    """Recordings may be larger than the memory, so they are converted in blocks."""
    from scopestudio.io.recorder import RecordingReader

    start, stop, traces = options.pop("t_start"), options.pop("t_stop"), options.pop("traces")
    with RecordingReader(args.source) as reader:
        for warning in reader.warnings:
            _say(f"Note: {warning}")
        result = reader.export_range(
            args.target,
            reader.t_start if start is None else start,
            reader.t_stop if stop is None else stop,
            args.format,
            channels=traces,
            **options,
        )
    for notice in result.notices:
        _say(f"Note: {notice}")
    _say(f"Saved {result.path}")
    return EXIT_OK


# --------------------------------------------------------------------------------------
# scpi, script, calibrate, self-test
# --------------------------------------------------------------------------------------


def _scpi(args: argparse.Namespace) -> int:
    with _open(args) as scope:
        server = ScpiServer(scope.instrument, args.host, args.port)
        try:
            host, port = server.start()
        except (OSError, OverflowError) as error:
            _say(f"The server cannot listen on {args.host} port {args.port}: {error}.")
            _say("Choose another port with --port, or stop the program that uses it.")
            return EXIT_ERROR
        try:
            scope.run()
            _say(f"SCPI server on {host} port {port}. Press Ctrl+C to stop.")
            if host not in ("127.0.0.1", "::1"):
                _say("Everybody in your network can now control the scope; there is no password.")
            _wait_for_signal()
        finally:
            server.stop()
    return EXIT_OK


def _wait_for_signal() -> None:
    """Return at Ctrl+C or when the system asks the program to end."""
    stopped = threading.Event()
    previous = {}
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        number = getattr(signal, name, None)
        if number is not None:
            previous[number] = signal.signal(number, lambda *_: stopped.set())
    try:
        while not stopped.wait(0.2):
            pass
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def _script(args: argparse.Namespace) -> int:
    path = Path(args.file)
    try:
        source = path.read_text(encoding="utf-8-sig")
    except OSError as error:
        raise read_error(path, error) from error
    except UnicodeDecodeError:
        raise FileError(f"{path} is no text file in UTF-8.") from None

    def write(text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    with _open(args) as scope:
        runner = ScriptRunner(scope.instrument, write, folder=Path.cwd())
        outcome = runner.run(source, str(path), args.arguments)
    if outcome.status == "stopped":
        return EXIT_INTERRUPTED
    return EXIT_OK if outcome.ok else EXIT_ERROR


def _calibrate(args: argparse.Namespace) -> int:
    from scopestudio.device.calibration import CalibrationStore, OffsetCalibrator
    from scopestudio.io.paths import calibration_dir

    if not args.yes:
        _say("Remove the probes from both inputs, or short the inputs.")
        try:
            input("Press Enter when that is done, Ctrl+C to cancel. ")
        except EOFError:
            raise UsageError("use --yes when nobody can answer") from None
    instrument = Instrument()
    try:
        info = connect(instrument, args.serial, demo=args.demo)
        device = instrument.device
        if args.demo:  # the virtual probes are removed as well
            for channel in T.CHANNELS:
                device.set_signal(channel, "dc", voltage=0.0)
        report = instrument.engine.call_device(
            lambda d: OffsetCalibrator(d, progress=_progress).run(), timeout=120
        )
        _say()
        _print_offsets(report)
        for problem in report.problems:
            _say(f"Problem: {problem}")
        voltages = {channel: report.connected_voltage(channel) for channel in T.CHANNELS}
        for channel, volts in voltages.items():
            if volts:
                _say(f"{channel} sees {format_compact(volts, 'V')}. Is something still connected?")
        if any(voltages.values()) or not any(r.accepted for r in report.results):
            _say("Nothing was stored.")
            return EXIT_ERROR
        if not args.dry_run:
            device.calibration = report.merged(device.calibration)
            store = CalibrationStore(calibration_dir())
            store.save(info.serial, device.calibration)
            _say(f"Stored in {store.path(info.serial)}")
        return EXIT_OK if report.ok else EXIT_ERROR
    finally:
        instrument.close()


def _progress(fraction: float, text: str) -> None:
    print(f"\r{100 * fraction:3.0f} %  {text:50.50}", end="", file=sys.stderr, flush=True)


def _print_offsets(report: Any) -> None:
    rows = [
        {
            "input": r.channel,
            "gain": f"x{r.gain_code}",
            "rates": "30 MS/s up" if r.high_speed else "all others",
            "error before": f"{1000 * r.error_before:+.2f} mV",
            "error after": f"{1000 * r.error_after:+.2f} mV" if math.isfinite(r.error_after) else "-",
            "noise": f"{r.noise:.2f} counts",
            "result": "ok" if r.accepted else "rejected",
        }
        for r in report.results
    ]
    _print_table(rows)


def _self_test(args: argparse.Namespace) -> int:
    from scopestudio import selftest

    return selftest.run(args.report or None, window=not args.no_window)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def _join_negative_times(argv: Sequence[str]) -> list[str]:
    """``--start -2ms`` -> ``--start=-2ms``; argparse takes -2ms for an unknown option."""
    joined: list[str] = []
    for text in argv:
        if (
            joined
            and joined[-1] in ("--start", "--stop")
            and text[:1] == "-"
            and text[1:2] in tuple(".0123456789")
        ):
            joined[-1] += f"={text}"
        else:
            joined.append(text)
    return joined


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # A console with an old code page must not crash on a micro sign, and files are written in UTF-8 as
        # everywhere else, also on Windows.
        with contextlib.suppress(AttributeError, ValueError):
            encoding = None if stream.isatty() else "utf-8"
            stream.reconfigure(encoding=encoding, errors="replace")  # type: ignore[union-attr]
    args = build_parser().parse_args(_join_negative_times(sys.argv[1:] if argv is None else argv))
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.CRITICAL,
        format="%(relativeCreated)8.0f ms %(name)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        return args.run(args)
    except UsageError as error:
        _say(f"scopestudio-cli: {error}")
        return EXIT_USAGE
    except ScopeError as error:
        _say(str(error))
        return EXIT_TIMEOUT if isinstance(error.__cause__, TimeoutError) else EXIT_ERROR
    except (DeviceError, FileError) as error:
        _say(str(error))
        if error.hint:
            _say(error.hint)
        return EXIT_ERROR
    except BrokenPipeError:
        # The reader, e.g. "head", has seen enough.  Python would complain at exit otherwise.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return EXIT_OK
    except KeyboardInterrupt:
        _say("Interrupted.")
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
