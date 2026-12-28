# SPDX-License-Identifier: GPL-3.0-or-later
"""Script API, script runner, examples and the command line."""

import csv
import io
import json
import math
import re
import runpy
import socket
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from scopestudio import __version__, cli
from scopestudio.automation import script
from scopestudio.automation.scpi import ScpiServer, coerce_setting, settings_table
from scopestudio.automation.script import EXAMPLES, ScopeApi, ScopeError, ScriptRunner, open_scope
from scopestudio.core import types as T
from scopestudio.device.demo import DemoDevice
from scopestudio.instrument import Instrument
from scopestudio.io.importers import import_file
from scopestudio.io.recorder import RecordingReader

ROOT = Path(__file__).parents[1]


@pytest.fixture
def instrument():
    found = Instrument()
    device = DemoDevice()
    device.set_signal("CH1", "sine", frequency=1000.0, amplitude=2.0)
    device.set_signal("CH2", "square", frequency=1000.0, amplitude=2.0)
    found.connect(device)
    found.update_many({"ch1.volts_per_div": 0.5, "timebase.seconds_per_div": 5e-4})
    yield found
    found.close()


@pytest.fixture
def scope(instrument, tmp_path):
    api = ScopeApi(instrument, folder=tmp_path, screenshot=lambda: b"\x89PNG")
    yield api
    api._close()


# --------------------------------------------------------------------------------------
# Settings from text
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "value", "result"),
    [
        ("ch1.volts_per_div", "500m", 0.5), ("timebase.seconds_per_div", "200 us", 2e-4), ("ch1.invert", "on", True),
        ("timebase.sample_rate", "1M", 1e6), ("timebase.sample_rate", "auto", 0.0), ("trigger.nth", "3", 3),
        ("trigger.type", "pulse", T.TriggerType.PULSE), ("trigger.type", "PULSE", T.TriggerType.PULSE),
        ("trigger.coupling", "lf_reject", T.TriggerCoupling.LF_REJECT), ("spectrum.window", "FLATTOP", "flattop"),
        ("ch1.label", "12", "12"), ("spectrum.sources", '["CH2"]', ["CH2"]), ("ch1.probe", 10, 10.0),
        ("trigger.serial.options.baud", "9600", 9600.0), ("trigger.serial.options.parity", "even", "even"),
        ("math.1.expression", "CH1*2", "CH1*2"), ("ch1.hw_range", 5, 5),
    ],
)  # fmt: skip
def test_settings_from_text(instrument, path, value, result):
    converted = coerce_setting(instrument, path, value)
    assert converted == result and type(converted) is type(result)
    instrument.update(path, converted)
    assert instrument.get(path) == result


@pytest.mark.parametrize(
    ("path", "value", "error"),
    [
        ("ch1.volts_per_div", "0", ValueError), ("ch1.volts_per_div", 1000, ValueError), ("no.such", 1, KeyError),
        ("ch1.volts_per_div", "a lot", ValueError), ("ch1.volts_per_div", float("nan"), ValueError),
        ("trigger.type", "banana", ValueError), ("ch1.invert", 5, ValueError), ("trigger.nth", 1.5, ValueError),
        ("trigger.source", "CH7", ValueError), ("spectrum.window", "banana", ValueError),
        ("measurements", "{", ValueError), ("measurements", 5, ValueError), ("ch9.probe", 1, KeyError),
        ("ch1.hw_range", 3, ValueError), ("ch1.color", "red", ValueError),
    ],
)  # fmt: skip
def test_bad_settings_are_refused(instrument, path, value, error):
    with pytest.raises(error) as caught:
        coerce_setting(instrument, path, value)
    assert path.split(".")[0] in str(caught.value)


def test_table_of_settings_is_complete(instrument):
    rows = {row["path"]: row for row in settings_table()}
    assert len(rows) > 150 and rows["ch1.volts_per_div"]["allowed"] == "5 mV to 5 V"
    instrument.apply_settings(T.ScopeSettings())
    for path, row in rows.items():
        assert row["allowed"], path
        assert coerce_setting(instrument, path, row["default"]) == instrument.get(path), path


# --------------------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------------------


def test_capture_measure_arrays(scope):
    frame = scope.capture()
    assert frame.triggered and scope.state == "stopped"
    assert scope.measure("freq") == pytest.approx(1000, rel=1e-3)
    t, y = scope.arrays("CH1")
    assert len(t) == len(y) and y.max() == pytest.approx(1, abs=0.1)
    assert (t[0], t[-1]) == pytest.approx(
        (-2.5e-3, 2.5e-3), abs=1e-6
    )  # the screen, whatever the memory holds
    assert scope.trace("CH1", everything=True).duration >= scope.trace("CH1").duration
    assert scope.trace("ch2").unit == "V" and "vpp" in scope.measure_all("CH2")
    spectrum = scope.spectrum("CH1", window="flattop", units="Vrms")
    assert spectrum.window == "flattop" and spectrum.values().max() == pytest.approx(
        1 / math.sqrt(2), rel=0.03
    )
    assert scope.quality().enob > 4


def test_results_follow_the_settings(scope):
    scope.capture()
    before = scope.measure("vpp")
    scope.set("ch1.probe", 10)
    assert scope.measure("vpp") == pytest.approx(10 * before, rel=1e-3)
    scope.math(2, "CH1 - CH1", "V")
    assert scope.measure("vpp", "MATH2") == 0
    scope.reference(1, "CH1")
    assert scope.measure("vpp", "REF1") == pytest.approx(10 * before, rel=1e-3)


def test_capture_without_trigger(scope):
    scope.set({"trigger.level": 100, "trigger.mode": "auto"})
    assert not scope.capture(5).triggered  # AUTO takes a record anyway
    scope.set("trigger.mode", "normal")
    with pytest.raises(ScopeError, match=r"no trigger within 0\.2 s"):
        scope.capture(0.2)
    assert not scope.running


def test_wait_returns_new_records(scope):
    scope.run()
    first, second = scope.wait(), scope.wait()
    assert second.seq > first.seq and scope.running
    scope.stop()
    with pytest.raises(ScopeError, match="no new record"):
        scope.settled = scope.wait(0.3) and scope.wait(0.3)


@pytest.mark.parametrize("name", ["a.csv", "a.tsv", "a.npz", "a.json", "a.mat", "a.wav", "a.s6022", "a.sr"])
def test_save_and_load(scope, name):
    scope.set("measurements", [{"kind": "freq", "source": "CH1"}])
    scope.capture()
    frequency = scope.measure("freq")
    path = scope.save(name, traces=["CH1"], notes="bench 3") if name == "a.csv" else scope.save(name)
    assert path.is_absolute() and path.stat().st_size > 1000
    if name == "a.csv":
        assert "bench 3" in path.read_text(encoding="utf-8") and "Frequency" in path.read_text(
            encoding="utf-8"
        )
    scope.instrument.engine.clear()
    frame = scope.load(name)
    assert scope.measure("freq") == pytest.approx(frequency, rel=1e-3)
    scope.set("display.grid", "none")
    assert len(scope.arrays("CH1")[0]) == len(frame["CH1"].y)  # nothing of a file is left out
    if name != "a.s6022":
        assert frame["CH1"].duration == pytest.approx(5e-3, rel=0.01)


def test_save_report_picture_and_mistakes(scope):
    with pytest.raises(ScopeError, match="no record"):
        scope.save("a.csv")
    scope.scenario("I2C sensor")
    scope.capture()
    assert scope.save("a.pdf", title="Test").read_bytes().startswith(b"%PDF")
    assert scope.save("a.png").read_bytes() == b"\x89PNG"
    for name, options in (
        ("a.foo", {}),
        ("a.csv", {"colour": 1}),
        ("a.pdf", {"colour": 1}),
        ("no/a.csv", {}),
    ):
        with pytest.raises(ScopeError):
            scope.save(name, **options)
    with pytest.raises(ScopeError, match="does not exist"):
        scope.load("nothing.csv")


def test_decode(scope):
    scope.scenario("UART 115200")
    scope.capture()
    found = scope.decode("uart", {"tx": "CH1"}, baud="115200")
    assert "H" in [a.text for a in found] and scope.decode()
    for protocol, options in (
        ("banana", {}),
        ("uart", {"banana": 1}),
        ("uart", {"parity": "banana"}),
        ("uart", {"inverted": "banana"}),
        ("uart", {"baud": "banana"}),
        ("spi", {}),
    ):
        lines = {"clk": "CH2"} if protocol == "spi" else None
        if protocol == "spi":
            scope.set("ch2.enabled", False)
            scope.capture()
        with pytest.raises(ScopeError):
            scope.decode(protocol, lines, **options)


def test_record(scope):
    scope.set("timebase.sample_rate", "1M")
    status = scope.record("r.s6rec", 0.2)
    assert status.samples == pytest.approx(200_000, rel=0.01) and status.gaps == 0
    with RecordingReader(scope.folder / "r.s6rec") as reader:
        assert reader.channels == ("CH1", "CH2")


def test_open_scope_and_missing_device():
    with open_scope(demo=True) as scope:
        assert scope.device.is_demo and scope.folder == Path.cwd()
    with pytest.raises(script.DeviceNotFound) as caught, open_scope("0815"):
        pass
    assert caught.value.hint or "0815" in str(caught.value)


def test_documentation_lists_the_whole_api():
    listed = {name for _, names in script.API_GROUPS for name in names}
    public = {name for name in vars(ScopeApi) if not name.startswith("_")}
    assert listed == public
    text = (ROOT / "docs" / "SCRIPTING.md").read_text(encoding="utf-8")
    assert text.endswith(script.reference_markdown()), (
        "python -m scopestudio.automation.script docs/SCRIPTING.md"
    )
    assert "all your rights" in text and "never starts a script by itself" in text
    for _, entries in script.api_reference():
        assert all(entry.text for entry in entries)


# --------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------


class Console:
    def __init__(self):
        self.pieces = []

    def __call__(self, text):
        self.pieces.append(text)

    def __str__(self):
        return "".join(self.pieces)


def run_script(instrument, source, **options):
    console = Console()
    return ScriptRunner(instrument, console, **options).run(source), str(console)


def test_script_prints_to_the_console(instrument, capsys):
    source = "print('a', 1, sep='-', end='!')\nprint()\nscope.log('x')\nprint(np.pi > 3, __name__, args)"
    outcome, text = run_script(instrument, source)
    assert (
        outcome.ok and text.startswith("a-1!\n") and text.endswith("True __main__ []\n") and "  x\n" in text
    )
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("source", "line", "text"),
    [
        ("x = 1\ny = x / 0\n", 2, "ZeroDivisionError"),
        ("def f():\n    scope.set('ch1.foo', 1)\n\nf()\n", 2, "There is no setting 'ch1.foo'"),
        ("a = 1\nif a\n    b\n", 2, "SyntaxError"),
        ("\n\nimport json\njson.loads('{')", 4, "JSONDecodeError"),
        ("raise SystemExit('finished early')", 1, "finished early"),
        ("input('?')", 1, "cannot ask questions"),
        ("scope.measure('banana')", 1, "There is no measurement"),
        ("a\0b", 0, "null"),
    ],
)
def test_errors_point_at_the_line(instrument, source, line, text):
    outcome, console = run_script(instrument, source)
    assert outcome.status == "failed" and outcome.line == line
    assert text in console and "scopestudio" not in console


def test_exit_without_error(instrument):
    assert run_script(instrument, "raise SystemExit")[0].ok


@pytest.mark.parametrize(
    "source",
    [
        "while True: pass",
        "sleep(60)",
        "scope.set({'trigger.level': 100, 'trigger.mode': 'normal'})\nscope.capture(60)",
        "while True:\n    try:\n        scope.sleep(1)\n    except Exception:\n        pass",
        "scope.record('x.s6rec', 60)",
        "while True: print('x' * 100)",
    ],
)
def test_stop(instrument, tmp_path, source):
    outcomes = []
    runner = ScriptRunner(instrument, Console(), outcomes.append, folder=tmp_path)
    runner.start(source)
    assert runner.running
    with pytest.raises(RuntimeError):
        runner.start("pass")
    time.sleep(0.3)
    runner.stop()
    assert runner.wait(3) and outcomes[0].status == "stopped"
    runner.start("print(1)")  # and the next one runs
    assert runner.wait(3) and outcomes[1].ok


def test_stop_at_any_moment(instrument):
    """The exception that stops a script must never hit the runner itself."""
    outcomes = []
    for delay in np.linspace(0, 4e-3, 40):
        runner = ScriptRunner(instrument, Console(), outcomes.append)
        runner.start("for k in range(20_000): pass")
        time.sleep(delay)
        runner.stop()
        assert runner.wait(3)
    assert len(outcomes) == 40 and {o.status for o in outcomes} <= {"stopped", "finished"}


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_examples_of_the_console(instrument, tmp_path, name):
    if "UART" in name:
        instrument.load_scenario("UART 115200")
    source = EXAMPLES[name].replace("interval, duration = 1.0, 60.0", "interval, duration = 0.05, 0.15")
    source = source.replace("10_000, 9", "10_000, 3").replace("count = 5", "count = 2")
    outcome, text = run_script(instrument, source, folder=tmp_path)
    assert outcome.ok, text
    assert text and "nan" not in text


# --------------------------------------------------------------------------------------
# Example programs
# --------------------------------------------------------------------------------------


def run_example(monkeypatch, name, *arguments):
    monkeypatch.setattr(sys, "argv", [name, *map(str, arguments)])
    runpy.run_path(str(ROOT / "examples" / name), run_name="__main__")


def test_example_capture(monkeypatch, tmp_path, capsys):
    run_example(monkeypatch, "capture_to_csv.py", "--demo", "--count", 2, "--folder", tmp_path / "out")
    assert len(list((tmp_path / "out").glob("*.csv"))) == 2 and "Hz" in capsys.readouterr().out


def test_example_uart(monkeypatch, tmp_path):
    run_example(monkeypatch, "uart_log.py", "--demo", "--messages", 2, tmp_path / "log.txt")
    lines = (tmp_path / "log.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and all("Hello, world!" in line for line in lines)


def test_example_logger(monkeypatch, tmp_path):
    options = ["--demo", "--interval", 0.1, "--duration", 0.5, "--folder", tmp_path]
    run_example(monkeypatch, "long_term_logger.py", *options, "CH1.freq", "CH1.vpp")
    (path,) = tmp_path.glob("*.csv")
    rows = [line for line in path.read_text(encoding="utf-8-sig").splitlines() if not line.startswith("#")]
    assert len(rows) >= 3 and "CH1.freq (Hz)" in rows[0]


@pytest.fixture
def server(instrument):
    found = ScpiServer(instrument, port=0)
    found.start()
    yield found
    found.stop()


def test_example_bode(monkeypatch, tmp_path, server):
    target = tmp_path / "bode.csv"
    run_example(monkeypatch, "bode_scpi.py", "--port", server.address[1], "--points", 3, "--csv", target)
    rows = [[float(x) for x in row] for row in list(csv.reader(target.open()))[1:]]
    assert rows[1] == pytest.approx([1000, -3.01, -45], abs=0.5)


class FakeResource:
    """The few functions of a PyVISA socket resource that the example uses."""

    def __init__(self, server):
        self.stream = socket.create_connection(server.address, timeout=10).makefile("rwb")

    def write(self, text):
        self.stream.write(text.encode() + b"\n")
        self.stream.flush()

    def query(self, text):
        self.write(text)
        return self.stream.readline().decode().rstrip("\n")

    def query_ascii_values(self, text, separator):
        return [float(x) for x in self.query(text).split(separator)]

    def query_binary_values(self, text, datatype, container):
        self.write(text)
        assert self.stream.read(2) == b"#9" and datatype == "f"
        data = self.stream.read(int(self.stream.read(9)))
        assert self.stream.read(1) == b"\n"
        return container(np.frombuffer(data, "<f4"))


def test_example_pyvisa(monkeypatch, capsys, server):
    manager = types.SimpleNamespace(open_resource=lambda address, **options: FakeResource(server))
    monkeypatch.setitem(sys.modules, "pyvisa", types.SimpleNamespace(ResourceManager=lambda library: manager))
    run_example(monkeypatch, "pyvisa_capture.py")
    out = capsys.readouterr().out
    assert re.search(r" Hz, 2\.[12]\d+ V", out) and '0,"No error"' in out


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------


@pytest.fixture
def run_cli(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def run(*arguments, code=0):
        try:
            result = cli.main([str(a) for a in arguments])
        except SystemExit as error:  # argparse
            result = error.code
        captured = capsys.readouterr()
        assert result == code, captured.err
        return captured

    return run


def test_version_and_help(run_cli):
    assert __version__ in run_cli("--version").out
    assert "exit codes" in run_cli("--help").out
    for command in ("list", "diagnose", "capture", "measure", "decode", "record", "convert", "scpi", "script",
                    "calibrate", "self-test"):  # fmt: skip
        text = run_cli(command, "--help").out
        assert "usage: scopestudio-cli" in text and "%(" not in text
    run_cli(code=2)
    run_cli("nonsense", code=2)


@pytest.mark.parametrize(
    "what", ["devices", "scenarios", "presets", "measurements", "protocols", "formats", "settings"]
)
def test_list(run_cli, what):
    table = run_cli("list", what)
    assert table.out and table.err  # titles go to stderr
    assert len(json.loads(run_cli("list", what, "--json").out)) == len(table.out.splitlines())


def test_diagnose(run_cli):
    found = json.loads(run_cli("diagnose", "--json", code=1).out)
    assert found["title"] and found["hint"]
    assert found["title"] in run_cli("diagnose", code=1).out


def test_capture_command(run_cli, tmp_path):
    out = run_cli(
        "capture", "--demo", "-o", "a.csv", "-o", "b.pdf", "--count", 2, "--set", "ch1.volts_per_div=500m"
    )
    assert out.out == "" and "Demo" in out.err
    assert {p.name for p in tmp_path.iterdir()} >= {"a_001.csv", "a_002.csv", "b_001.pdf", "b_002.pdf"}
    first = import_file(tmp_path / "a_001.csv")
    assert first.settings.ch1.volts_per_div == 0.5
    assert first.frame["CH1"].duration == pytest.approx(0.01, rel=0.01)  # one screen
    run_cli("capture", "--demo", "-o", "all.npz", "--whole-record")
    assert import_file(tmp_path / "all.npz").frame["CH1"].duration > 0.0101


def test_capture_to_stdout(run_cli):
    lines = run_cli(
        "capture", "--demo", "-o", "-", "--traces", "CH1", "--start", "-1ms", "--stop", "1ms"
    ).out.splitlines()
    data = [line for line in lines if not line.startswith("#")]
    assert len(data) > 100 and data[0].count(",") == 1
    assert float(data[1].split(",")[0]) == pytest.approx(-1e-3, abs=1e-5)


def test_capture_mistakes(run_cli):
    assert "unknown ending" in run_cli("capture", "--demo", "-o", "a.foo", code=2).err
    assert "no such folder" in run_cli("capture", "--demo", "-o", "x/a.csv", code=2).err
    assert "foo" in run_cli("capture", "--demo", "-o", "a.csv", "--set", "foo.bar=1", code=2).err
    assert "PATH=VALUE" in run_cli("capture", "--demo", "-o", "a.csv", "--set", "foo", code=2).err
    assert "no preset" in run_cli("capture", "--demo", "-o", "a.csv", "--preset", "foo", code=2).err
    assert "no scenario" in run_cli("capture", "--scenario", "foo", "-o", "a.csv", code=2).err
    never = ("--set", "trigger.mode=normal", "--set", "trigger.level=4", "--timeout", "200ms")
    assert "no trigger" in run_cli("capture", "--demo", "-o", "a.csv", *never, code=3).err
    assert "No oscilloscope" in run_cli("capture", "-o", "a.csv", code=1).err


def test_forced_capture(run_cli, tmp_path):
    run_cli(
        "capture",
        "--demo",
        "-o",
        "a.npz",
        "--force",
        "--set",
        "trigger.mode=normal",
        "--set",
        "trigger.level=4",
    )
    assert (tmp_path / "a.npz").exists()


def test_measure_command(run_cli):
    text = run_cli("measure", "--demo", "freq", "CH2.vpp", "CH1-CH2.phase_rr").out.splitlines()
    assert text[0].split() == ["CH1.freq", "1.00000", "kHz"] and len(text) == 3
    rows = list(
        csv.reader(io.StringIO(run_cli("measure", "--demo", "freq", "--repeat", 3, "--format", "csv").out))
    )
    assert (
        rows[0] == ["time", "CH1.freq (Hz)"]
        and len(rows) == 4
        and float(rows[3][1]) == pytest.approx(1000, rel=1e-3)
    )
    values = json.loads(run_cli("measure", "--demo", "--format", "json").out)
    assert values["CH1.freq"] == pytest.approx(1000, rel=1e-3) and "CH1.vrms" in values
    assert "no measurement" in run_cli("measure", "--demo", "banana", code=2).err


def test_decode_command(run_cli, tmp_path):
    text = run_cli("decode", "--scenario", "UART 115200").out
    assert "Hello, world!" in text
    run_cli("capture", "--scenario", "UART 115200", "-o", "u.s6022")
    found = json.loads(run_cli("decode", "uart", "--input", "u.s6022", "--line", "tx=CH1", "--option", "baud=115200", "--format", "json").out)  # fmt: skip
    assert {"data", "frame"} <= {a["row"] for a in found}
    rows = list(csv.reader(io.StringIO(run_cli("decode", "uart", "--input", "u.s6022", "--rows", "frame", "--format", "csv").out)))  # fmt: skip
    assert rows[0][0] == "record" and {row[3] for row in rows[1:]} == {"frame"}
    assert "banana" in run_cli("decode", "banana", "--input", "u.s6022", code=2).err
    run_cli("decode", "--demo", "--option", "baud=1", code=2)


def test_record_and_convert(run_cli, tmp_path):
    out = run_cli("record", "--demo", "-o", "r", "--duration", "300ms", "--rate", "1M")
    assert "300000 samples" in out.err and "0 gaps" in out.err
    run_cli("convert", "r.s6rec", "r.csv", "--start", "100ms", "--stop", "110ms", "--traces", "CH2")
    frame = import_file(tmp_path / "r.csv").frame
    assert list(frame.traces) == ["CH2"] and len(frame["CH2"].y) == pytest.approx(10_000, abs=2)
    run_cli("convert", "r.csv", "r.npz")
    assert len(import_file(tmp_path / "r.npz").frame["CH2"].y) == len(frame["CH2"].y)
    assert run_cli("convert", "r.npz", "-", "--decimal", ",").out.splitlines()[-1].count(";") == 1
    assert "does not exist" in run_cli("convert", "nothing.csv", "x.npz", code=1).err
    run_cli("record", "--demo", "-o", "r.csv", "--duration", 1, code=2)
    run_cli("record", "--demo", "-o", "r", "--duration", "soon", code=2)


def test_settings_file(run_cli, tmp_path):
    (tmp_path / "s.json").write_text(
        json.dumps(T.to_dict(T.ScopeSettings(ch1=T.ChannelSettings(probe=10.0))))
    )
    volts = float(
        json.loads(run_cli("measure", "--demo", "vpp", "--settings", "s.json", "--format", "json").out)[
            "CH1.vpp"
        ]
    )
    assert volts > 10
    run_cli("measure", "--demo", "vpp", "--settings", "nothing.json", code=1)


def test_script_command(run_cli, tmp_path):
    (tmp_path / "s.py").write_text("print(args)\nscope.capture()\nscope.save('x.csv')\n")
    assert run_cli("script", "--demo", "s.py", "a", "--b").out == "['a', '--b']\n"
    assert (tmp_path / "x.csv").exists()
    (tmp_path / "s.py").write_text("1/0")
    assert "ZeroDivisionError" in run_cli("script", "--demo", "s.py", code=1).out
    run_cli("script", "--demo", "nothing.py", code=1)


def test_scpi_command(run_cli, monkeypatch, instrument):
    replies = []

    def wait():
        server = next(o for o in servers)
        with socket.create_connection(server.address, timeout=5) as connection:
            connection.sendall(b"*IDN?\n")
            replies.append(connection.makefile().readline())

    servers = []
    original = ScpiServer.start
    monkeypatch.setattr(ScpiServer, "start", lambda self: (servers.append(self), original(self))[1])
    monkeypatch.setattr(cli, "_wait_for_signal", wait)
    assert "SCPI server on 127.0.0.1" in run_cli("scpi", "--demo", "--port", 0).err
    assert replies[0].startswith("Scope Studio 6022,Demo")
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        assert "cannot listen" in run_cli("scpi", "--demo", "--port", busy.getsockname()[1], code=1).err


def test_waiting_for_a_signal():
    timer = threading.Timer(0.2, lambda: __import__("signal").raise_signal(2))
    timer.start()
    begin = time.monotonic()
    cli._wait_for_signal()
    assert 0.1 < time.monotonic() - begin < 3


def test_calibrate_command(run_cli, tmp_path):
    from scopestudio.device.calibration import CalibrationStore
    from scopestudio.io.paths import calibration_dir

    run_cli("calibrate", "--offset", "--demo", "--yes", "--dry-run")
    store = CalibrationStore(calibration_dir())
    assert store.load("DEMO6022") is None
    table = run_cli("calibrate", "--offset", "--demo", "--yes").out
    assert len(table.splitlines()) == 12 and "rejected" not in table
    assert store.load("DEMO6022") is not None
    run_cli("calibrate", code=2)
