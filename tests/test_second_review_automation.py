# SPDX-License-Identifier: GPL-3.0-or-later
"""Automation: fresh and complete records, checked settings, clients that give up, scripts that must end."""

import json
import re
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

from scopestudio import cli
from scopestudio.automation import scpi
from scopestudio.automation.scpi import ScpiServer, ScpiSession, setting_changes, settings_table
from scopestudio.automation.script import ScopeApi, ScopeError, ScriptRunner
from scopestudio.core import types as T
from scopestudio.decoders import REGISTRY as DECODERS
from scopestudio.device.demo import SCENARIOS, DemoDevice
from scopestudio.instrument import Instrument
from scopestudio.io.importers import import_file
from scopestudio.io.presets import BUILTIN
from scopestudio.io.session import load_session

ROOT = Path(__file__).parents[1]
OUT_OF_REACH = {"trigger.mode": "normal", "trigger.level": 3}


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
    api = ScopeApi(instrument, folder=tmp_path)
    yield api
    api._close()


@pytest.fixture
def session(instrument):
    found = ScpiSession(instrument)
    yield found
    found.close()


def ask(session, message):
    """Answer to a message that must not cause an error."""
    answer = session.execute(message).decode()
    assert not session.errors, (message, list(session.errors))
    return answer


def fail(session, message):
    """The only error that the message causes, and nothing else."""
    assert session.execute(message) == b""
    assert len(session.errors) == 1, (message, list(session.errors))
    code, text = session.errors.popleft()
    return code, text


def later(seconds, action):
    timer = threading.Timer(seconds, action)
    timer.start()
    return timer


def wait_until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


# --------------------------------------------------------------------------------------
# Records are new and complete
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("action", "reason"),
    [("stop", "was stopped before"), ("run", "continuous running"), ("disconnect", "disconnected")],
)
def test_capture_never_returns_an_old_record(scope, instrument, action, reason):
    scope.capture()
    scope.set(OUT_OF_REACH)
    begin = time.monotonic()
    later(0.3, getattr(instrument, action))
    with pytest.raises(ScopeError, match=reason) as caught:
        scope.capture(10)
    assert time.monotonic() - begin < 5 and not isinstance(caught.value.__cause__, TimeoutError)
    assert instrument.running == (action == "run")  # what somebody else wanted goes on


def test_half_an_average_is_no_result(scope, instrument):
    scope.set({"trigger.mode": "normal", "acquisition.mode": "average", "acquisition.average_count": 60_000})
    later(0.4, instrument.stop)
    with pytest.raises(ScopeError, match=r"stopped after \d+ of 60000 records"):
        scope.capture(20)
    with pytest.raises(ScopeError, match=r"only \d+ records within 0\.4 s"):
        scope.capture(0.4)
    assert not scope.running


def test_a_single_by_somebody_else_is_no_problem(scope, instrument):
    first = scope.capture()
    scope.set(OUT_OF_REACH)
    later(0.2, instrument.single)
    later(0.4, lambda: instrument.update("trigger.level", 0.0))
    assert scope.capture(10).seq > first.seq


@pytest.mark.parametrize(("mode", "count"), [("average", 64), ("envelope", 48)])
def test_auto_mode_waits_for_the_whole_average(scope, mode, count):
    name = "average_count" if mode == "average" else "envelope_count"
    scope.set({"trigger.mode": "auto", "acquisition.mode": mode, f"acquisition.{name}": count})
    for _ in range(2):
        frame = scope.capture(20)
        assert frame.triggered and frame.averages == count


def test_impatience_never_cuts_an_average_short(scope, instrument):
    """The request for a record without a trigger can come when the first records are in already."""
    scope.set({"trigger.mode": "auto", "acquisition.mode": "average", "acquisition.average_count": 32})
    ending = threading.Event()

    def impatient():
        while not ending.wait(0.001):
            instrument.engine.force_if_quiet()

    thread = threading.Thread(target=impatient)
    thread.start()
    try:
        for volts in (2.0, 1.0, 2.0, 1.0):  # each changes the input range, and the sampling begins anew
            scope.set("ch1.volts_per_div", volts)
            frame = scope.capture(20)
            assert frame.triggered and frame.averages == 32
        scope.set({"trigger.level": 3, "acquisition.mode": "sample"})
        assert not scope.capture(10).triggered  # there is no trigger at all
    finally:
        ending.set()
        thread.join()


def test_a_new_record_is_not_averaged_again(scope, instrument, monkeypatch):
    """The work that a change of settings has caused belongs to the record before."""
    scope.set({"trigger.mode": "auto", "acquisition.mode": "average", "acquisition.average_count": 4})
    scope.capture()
    real = instrument.engine.reprocess

    def slow():
        time.sleep(0.3)  # the new record comes meanwhile, and so does the second change
        return real()

    monkeypatch.setattr(instrument.engine, "reprocess", slow)
    for mode in ("normal", "auto"):
        scope.set("trigger.mode", mode)
        time.sleep(0.05)
        scope.set("ch1.position_div", 0.5 if mode == "auto" else 1.0)
        scope.set("trigger.level", 0.1 if mode == "auto" else 0.2)
        assert scope.capture(20).averages == 4


def test_auto_mode_takes_all_segments(scope):
    scope.set({"trigger.mode": "auto", "acquisition.segments": 40, "trigger.holdoff_s": 0.01})
    frame = scope.capture(20)  # 0.4 s, four times as long as the scope waits for the first trigger
    assert (frame.segment, frame.segments) == (39, 40)


def test_auto_mode_waits_for_a_record_that_has_been_triggered(scope):
    scope.set({"trigger.mode": "auto", "trigger.delay_s": 0.5})
    assert scope.capture(10).triggered
    scope.set({"trigger.delay_s": 0.0, "trigger.level": 3})
    begin = time.monotonic()
    assert not scope.capture(10).triggered and time.monotonic() - begin < 3


def test_wait_after_run_returns_a_record_of_this_run(scope, instrument):
    scope.capture()
    for number in range(6):
        old = instrument.last.frame.seq
        scope.set("ch1.volts_per_div", (0.5, 1.0)[number % 2])  # the old record is computed again
        scope.run()
        assert scope.wait().seq != old
        scope.stop()


def test_the_first_measurement_of_a_run_is_new(session):
    ask(session, ":SING;*OPC?")
    for frequency in (3000, 5000, 7000):
        ask(session, f":STOP;*WAI;:DEMO:SIGN1 sine,frequency={frequency},amplitude=2")
        assert float(ask(session, ":RUN;:MEAS:FREQ? CH1")) == pytest.approx(frequency, rel=1e-2)


def test_the_first_measurement_after_auto_set_is_new(session, scope):
    ask(session, ":AUT;:STOP;*WAI")
    for amplitude in (2.1, 2.0):  # too small a change for other settings
        ask(session, f":DEMO:SIGN1 sine,frequency={1000 * amplitude},amplitude={amplitude}")
        assert float(ask(session, ":AUT;:MEAS:FREQ? CH1")) == pytest.approx(1000 * amplitude, rel=1e-2)
        ask(session, ":STOP;*WAI")


def test_wait_returns_the_record_of_single(scope, instrument):
    scope.capture()
    scope.single()
    wait_until(lambda: not instrument.pending)  # it is there before anybody asks for it
    assert scope.wait(2).seq == instrument.last.frame.seq
    with pytest.raises(ScopeError, match=r"The scope is stopped, start it with run\(\)"):
        scope.wait(0.2)
    scope.set(OUT_OF_REACH)
    scope.single()
    scope.force()
    assert not scope.wait(5).triggered


# --------------------------------------------------------------------------------------
# What the screen shows
# --------------------------------------------------------------------------------------


def test_data_follow_the_moved_screen(scope, session, instrument):
    scope.set("trigger.position", 0.0)
    scope.capture()
    ask(session, ":TIM:VIEW 2ms")
    assert instrument.settings.timebase.view_offset_s == 2e-3
    t, _ = scope.arrays("CH1")
    assert (t[0], t[-1]) == pytest.approx((2e-3, 7e-3), abs=1e-6)
    assert float(ask(session, ":WAV:XOR?")) == pytest.approx(2e-3, abs=1e-6)
    saved = import_file(scope.save("part.npz")).frame["CH1"]
    assert saved.t0 == pytest.approx(2e-3, abs=1e-6) and saved.duration == pytest.approx(5e-3, rel=1e-2)


def test_moving_the_view_does_not_wait_for_a_record():
    def same(gate="screen", **changes):
        first = T.ScopeSettings()
        first.analysis.gate = gate
        second = first.copy()
        for path, value in changes.items():
            group, name = path.split("__")
            setattr(getattr(second, group), name, value)
        return scpi._same_analysis(first, second)

    assert same(timebase__view_offset_s=1.0, timebase__zoom_center=1.0, cursors__t1=5.0, display__dots=True)
    assert not same("zoom", timebase__zoom_center=1.0) and not same("cursors", cursors__t1=5.0)
    assert not same(timebase__seconds_per_div=1.0) and not same(ch1__probe=10.0)


def test_session_keeps_the_mask(scope, instrument):
    scope.capture()
    instrument.mask_from_current()
    assert load_session(scope.save("mask.s6022")).extra["mask"] == instrument.mask.to_json()


# --------------------------------------------------------------------------------------
# Settings as JSON
# --------------------------------------------------------------------------------------


def test_json_settings_understand_units(session, instrument):
    ask(session, """:SYST:SETT '{"trigger": {"level": "2 V"}, "ch1": {"volts_per_div": "500m"}}'""")
    assert instrument.settings.trigger.level == 2 and instrument.settings.ch1.volts_per_div == 0.5
    ask(session, """:SETT 'trigger','{"level": "300 mV", "slope": "falling"}'""")
    assert instrument.settings.trigger.level == 0.3 and instrument.settings.trigger.slope is T.Slope.FALLING


@pytest.mark.parametrize(
    ("patch", "culprit"),
    [
        ({"trigger": {"level": "a lot"}}, "trigger.level"), ({"timebase": {"seconds_per_div": 0}}, "timebase.seconds_per_div"),
        ({"ch1": {"volts_per_div": 100}}, "ch1.volts_per_div"), ({"ch1": {"volts_per_dv": 1}}, "ch1.volts_per_dv"),
        ({"chanel": {}}, "chanel"), ({"ch1": 5}, "ch1"), ({"trigger": {"level": None}}, "trigger.level"),
        ({"trigger": {"level": float("nan")}}, "trigger.level"), ({"trigger": {"type": "banana"}}, "trigger.type"),
        ({"trigger": {"position": 1e300}}, "trigger.position"), ({"trigger": {"source": ""}}, "trigger.source"),
        ({"ch1": {"invert": "maybe"}}, "ch1.invert"), ({"ch1": {"label": ["x"]}}, "ch1.label"),
        ({"measurements": [{"kind": "bogus"}]}, "measurements.0.kind"), ({"measurements": {}}, "measurements"),
        ({"measurements": [{"kind": "vpp", "source": "CH9"}]}, "measurements.0.source"),
        ({"decoders": [{"protocol": "uart"}, {"protocol": "nope"}]}, "decoders.1.protocol"),
        ({"decoders": [{"protocol": "uart", "options": {"nope": 1}}]}, "decoders.0.options"),
        ({"decoders": [{"protocol": "uart", "sources": {"nope": "CH1"}}]}, "decoders.0.sources"),
        ({"decoders": [{"protocol": "uart", "thresholds": {"CH1": "x"}}]}, "decoders.0.thresholds"),
        ({"decoders": [{}] * 9}, "decoders"), ({"math": [{"expression": "import os"}]}, "math.0.expression"),
        ({"math": [{}] * 5}, "math"), ({"references": [None]}, "references.0"),
        ({"spectrum": {"sources": ["CH9"]}}, "spectrum.sources"), ({"display": {"theme": "pink"}}, "display.theme"),
        ({"trigger": {"serial": {"event": "nope"}}}, "trigger.serial.event"),
        ({"trigger": {"serial": {"options": {"parity": "maybe"}}}}, "trigger.serial.options"),
    ],
)  # fmt: skip
def test_wrong_json_settings_change_nothing(session, instrument, patch, culprit):
    ask(session, ":CHAN2:PROB 10;:TRIG:LEV 1")
    before = instrument.settings.copy()
    text = json.dumps({"ch2": {"probe": 100}, **patch})
    code, message = fail(session, f":SYST:SETT {scpi.block_text(text)}")
    assert code in (-222, -224) and culprit in message
    group, value = next(iter(patch.items()))
    code, message = fail(session, f":SETT '{group}',{scpi.block_text(json.dumps(value))}")
    assert code in (-222, -224) and culprit.split(".")[0] in message
    assert instrument.settings == before


def test_deep_json_is_no_system_error(session):
    assert fail(session, ":SYST:SETT '" + "[" * 50_000 + "'")[0] == -224


def test_json_leaves_the_rest_of_lists_alone(session, instrument):
    ask(session, ":MATH1:EXPR 'CH1 * 2';:MATH2:EXPR 'CH2 * 3';:MATH2:LAB 'twice'")
    ask(session, """:SYST:SETT '{"math": [{}, {"label": "three times"}]}'""")
    math = instrument.settings.math
    assert [m.expression for m in math[:2]] == ["CH1 * 2", "CH2 * 3"] and math[1].label == "three times"
    assert len(math) == 4
    ask(session, """:SETT 'math','[{"enabled": true}]'""")
    assert len(instrument.settings.math) == 4 and instrument.settings.math[0].enabled


def test_only_real_changes_are_reported(session, instrument):
    seen = []
    instrument.subscribe("settings", seen.append)
    ask(
        session, """:SYST:SETT '{"device": {"has_ac_mod": true}, "ch1": {"probe": 1}, "ch2": {"probe": 5}}'"""
    )
    assert seen == [{"device.has_ac_mod", "ch2.probe"}]


def test_another_protocol_begins_with_its_defaults(session, scope, instrument):
    ask(session, ":TRIG:SER:PROT uart;OPT baud,9600;LINE tx,CH1")
    scope.set({"trigger.serial.event": "address", "trigger.serial.protocol": "i2c"})  # in any order
    serial = instrument.settings.trigger.serial
    assert (serial.protocol, serial.event, serial.options, serial.sources) == ("i2c", "address", {}, {})
    ask(session, """:SYST:SETT '{"trigger": {"serial": {"protocol": "spi"}}}'""")
    serial = instrument.settings.trigger.serial
    assert serial.protocol == "spi" and serial.event in DECODERS["spi"].trigger_events
    with pytest.raises(ScopeError, match=r"trigger\.serial\.options"):
        scope.set("trigger.serial.options.baud", 9600)


def as_the_controls_allow():
    """Settings at the limits of the controls in the window."""
    s = T.ScopeSettings()
    s.ch1.position_div, s.ch1.probe, s.ch2.probe, s.ch2.unit_per_volt = 50.0, 1e-6, 1e6, -1e3
    s.ch1.filter.high_hz, s.timebase.zoom_seconds_per_div, s.timebase.zoom_center = 50e6, 1e-12, 2e5
    s.math[0].position_div, s.math[1].units_per_div, s.references[0].time_offset_s = -100.0, 1e-12, 2e5
    s.trigger.nth, s.power.iec_class, s.cursors.y1, s.cursors.y2 = 1_000_000, "", 1e9, -1e9
    s.trigger.serial.value, s.timebase.view_offset_s, s.xy.component_test = 9007199254740993, -3.0, True
    s.decoders = [
        T.DecoderSettings(protocol="i2c", sources={"scl": "CH2", "sda": ""}, thresholds={"CH1": 1.5})
    ]
    s.measurements = [T.MeasurementRequest("phase_rr", "CH1", "CH2"), T.MeasurementRequest(enabled=False)]
    return s


def test_every_set_up_survives_lrn(session, instrument):
    setups = {preset.name: preset.apply(T.ScopeSettings()) for preset in BUILTIN}
    for name, scenario in SCENARIOS.items():
        setups[name] = T.ScopeSettings()
        found = scenario.apply_to(setups[name])
        setups[name] = found if found is not None else setups[name]
    setups["controls"] = as_the_controls_allow()
    for name, wanted in setups.items():
        instrument.apply_settings(wanted)
        wanted, stored = instrument.settings.copy(), session.execute("*LRN?")
        ask(session, "*RST")
        session.execute(":DEC1:PROT uart;OPT baud,9600;:MEAS:ITEM vpp,CH1;:TRIG:SER:OPT baud,300")
        assert session.execute(stored) == b"" and not session.errors, (name, list(session.errors))
        assert instrument.settings == wanted, name


def test_defaults_are_valid_and_change_nothing(instrument):
    instrument.apply_settings(T.ScopeSettings())
    assert setting_changes(instrument, T.to_dict(T.ScopeSettings())) == {}
    assert setting_changes(instrument, {row["path"]: row["default"] for row in settings_table()}) == {}


def test_scripts_change_all_or_nothing(scope, instrument):
    before = instrument.settings.copy()
    for wrong in (
        {"trigger.lvel": 1},
        {"trigger.level": "x"},
        {"math.0.expression": "CH1*"},
        {"trigger": {"x": 1}},
    ):
        with pytest.raises(ScopeError):
            scope.set({"ch1.probe": 10, **wrong})
    assert instrument.settings == before
    scope.set({"ch1": {"probe": 10}, "trigger.source": "ch2"})
    assert instrument.settings.ch1.probe == 10 and instrument.settings.trigger.source == "CH2"
    with pytest.raises(ScopeError, match="math channels 1 to 4"):
        scope.math(5, "CH1")


# --------------------------------------------------------------------------------------
# SCPI clients
# --------------------------------------------------------------------------------------


@pytest.fixture
def server(instrument):
    instrument.update_many(OUT_OF_REACH)
    found = ScpiServer(instrument, port=0)
    found.start()
    yield found
    found.stop()


class Client:
    """A program that gives up waiting for an answer after a time, like PyVISA."""

    def __init__(self, server, timeout=5.0):
        self.socket = socket.create_connection(server.address, timeout=timeout)
        self.received = b""

    def write(self, text):
        self.socket.sendall(text.encode() + b"\n")

    def read(self, timeout=5.0):
        self.socket.settimeout(timeout)
        while b"\n" not in self.received:
            self.received += self.socket.recv(65536)
        line, _, self.received = self.received.partition(b"\n")
        return line.decode()

    def ask(self, text, timeout=5.0):
        self.write(text)
        return self.read(timeout)

    def give_up(self, text, timeout=0.8):
        with pytest.raises(TimeoutError):
            self.ask(text, timeout)


def test_a_program_that_has_given_up_waiting_is_heard(server, instrument):
    client = Client(server)
    client.give_up(":SING;*OPC?")
    assert client.ask(":SYST:ERR?").startswith('-410,"Query INTERRUPTED')
    assert client.ask(":SYST:ERR?;:TRIG:STAT?") == '0,"No error";WAIT'  # the scope still waits
    client.give_up("*OPC?")
    client.write(":STOP")
    assert client.ask("*OPC?;:TRIG:STAT?") == "1;STOP"
    client.give_up(":SING;*OPC?")
    assert client.ask(":FORC;*OPC?") == "1"
    assert not instrument.last.frame.triggered
    client.give_up(":SING;*WAI;:MEAS:FREQ? CH1")
    assert client.ask("*IDN?").startswith("Scope Studio 6022")  # and not the frequency
    client.socket.close()
    wait_until(lambda: not server.clients)


def test_urgent_commands_get_through_wai(server, instrument):
    client = Client(server)
    client.write(":SING;*WAI")
    wait_until(lambda: instrument.running)
    time.sleep(0.7)
    client.write(":CHAN2:PROB 10")  # this has to wait
    time.sleep(0.2)
    assert instrument.settings.ch2.probe == 1
    client.write(":STOP")
    wait_until(lambda: not instrument.running)
    assert client.ask(":CHAN2:PROB?") == "10"


def test_messages_sent_in_one_go_are_not_interrupted(server, instrument):
    client = Client(server)
    client.socket.sendall(b":SING\n*OPC?\n:MEAS:FREQ? CH1\n:STOP\n")
    time.sleep(0.1)
    client.write("*IDN?")
    later(1.0, lambda: instrument.update("trigger.level", 0.0))
    assert client.read() == "1"
    assert float(client.read()) == pytest.approx(1000, rel=1e-2)
    assert client.read().startswith("Scope Studio") and client.ask(":SYST:ERR?").startswith("0,")


def test_a_program_that_has_left_leaves_its_place(server, instrument, monkeypatch):
    monkeypatch.setattr(ScpiServer, "LINGER_S", 0.2)
    for last in (":STOP", None):
        client = Client(server)
        client.give_up(":SING;*OPC?", 0.6)
        if last:
            client.write(last)
        client.socket.close()
        wait_until(lambda: not server.clients)
        assert instrument.running == (last is None)


def test_measuring_without_a_record_is_an_error(session):
    for query in (":MEAS:VPP? CH1", ":MEAS? freq,CH2", ":MEAS:FREQ?"):
        code, text = fail(session, query)
        assert code == -230 and "SINGle or RUN" in text
    assert fail(session, ":MASK:CRE")[0] == -230


def test_readme_example_prints_a_voltage(monkeypatch, capsys):
    """With the server as the README starts it, right after the start."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    code = next(block for block in re.findall(r"```python\n(.*?)```", text, re.DOTALL) if "socket" in block)
    servers, answers = [], []
    start, connect = ScpiServer.start, socket.create_connection
    monkeypatch.setattr(ScpiServer, "start", lambda self: (servers.append(self), start(self))[1])

    def program():
        monkeypatch.setattr(
            socket, "create_connection", lambda _, timeout: connect(servers[0].address, timeout)
        )
        exec(code, {"print": answers.append})

    monkeypatch.setattr(cli, "_wait_for_signal", program)
    assert cli.main(["scpi", "--demo", "--port", "0"]) == 0
    name, _, volts = answers[0].strip().partition(";")
    assert name.startswith("Scope Studio 6022,Demo") and 1 < float(volts) < 10


# --------------------------------------------------------------------------------------
# Scripts
# --------------------------------------------------------------------------------------

STUBBORN = {
    "pass": "while True:\n    try:\n        scope.capture()\n    except:\n        pass\n",
    "one line": "while True:\n    try: scope.measure('freq')\n    except: pass\n",
    "nested": (
        "def inner():\n    while True:\n        try:\n            scope.sleep(0.01)\n        except:\n            pass\n"
        "while True:\n    try:\n        inner()\n    except BaseException:\n        pass\n"
    ),
    "finally": "while True:\n    try:\n        scope.capture()\n    finally:\n        continue\n",
}


@pytest.fixture
def escaped(monkeypatch):
    """Exceptions that nobody has caught in a thread; the program would show them as its own errors."""
    found = []
    monkeypatch.setattr(threading, "excepthook", found.append)
    return found


@pytest.mark.filterwarnings("ignore::SyntaxWarning")
@pytest.mark.parametrize("name", list(STUBBORN))
def test_a_script_cannot_catch_the_stop(instrument, escaped, name):
    outcomes = []
    runner = ScriptRunner(instrument, lambda text: None, outcomes.append)
    for _ in range(3):
        runner.start(STUBBORN[name])
        time.sleep(0.2)
        begin = time.monotonic()
        runner.stop()
        assert runner.wait(5), "it goes on"
        assert time.monotonic() - begin < 3
    assert [o.status for o in outcomes] == ["stopped"] * 3 and not escaped


def test_a_stopped_script_can_clean_up(instrument, escaped):
    printed = []
    runner = ScriptRunner(instrument, printed.append)
    runner.start("try:\n    while True: sleep(1)\nfinally:\n    np.arange(3)\n    print('closed')\n")
    time.sleep(0.2)
    runner.stop()
    runner.stop()  # an impatient user
    assert runner.wait(5) and "".join(printed) in ("closed\n", "") and not escaped
    runner.start("print('next')")
    assert runner.wait(5) and printed[-1] == "next\n"


def test_a_script_that_computes_leaves_time_for_the_rest(instrument):
    usual, printed = sys.getswitchinterval(), []
    runners = [ScriptRunner(instrument, printed.append) for _ in range(2)]
    for runner in runners:
        runner.start("print('on')\nwhile True: pass")
    wait_until(lambda: len(printed) == 2)
    assert sys.getswitchinterval() < 0.001
    runners[0].stop()
    assert runners[0].wait(5) and sys.getswitchinterval() < 0.001  # the other one still computes
    runners[1].stop()
    assert runners[1].wait(5) and sys.getswitchinterval() == pytest.approx(usual)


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


BROKEN_MATH = ("--set", "math.0.enabled=on", "--set", "math.0.expression=CH1*")


@pytest.mark.parametrize(
    ("arguments", "text"),
    [
        (("measure", "CH7.freq", "--demo"), "CH7"), (("measure", "CH1-CH9.phase_rr", "--demo"), "CH9"),
        (("measure", "CH1-CH2.freq", "--demo"), "one source"), (("measure", "MATH1.phase_rr", "--demo"), "two sources"),
        (("measure", "MATH1.vpp", "--demo", *BROKEN_MATH), "math.0.expression"),
        (("measure", "MATH1.vpp", "--demo"), "math.0.enabled=on"),
        (("measure", "CH2.vpp", "--demo", "--set", "ch2.enabled=off"), "no waveform of CH2"),
        (("measure", "freq", "--demo", "--repeat", "-3"), "--repeat"),
        (("measure", "freq", "--demo", "--scenario", "Nope"), "list scenarios"),
        (("measure", "freq", "--demo", "--preset", "Nope"), "list presets"),
        (("decode", "uart", "--demo", "--rows", "nope"), "nope"), (("decode", "nope", "--demo"), "no protocol 'nope'"),
        (("decode", "uart", "--demo", "--option", "nope=1"), "no option 'nope'"),
        (("decode", "uart", "--demo", "--option", "baud=x"), "baud"),
        (("decode", "uart", "--demo", "--line", "nope=CH1"), "no line 'nope'"),
        (("decode", "uart", "--demo", "--line", "rx=CH9"), "CH9"),
        (("capture", "--demo", "-o", "a.csv", "--traces", "CH9"), "CH9"),
        (("capture", "--demo", "-o", "a.pdf", "--traces", "CH1,MATH2"), "no waveform of MATH2"),
        (("capture", "--demo", "-o", "a.csv", "--start", "2ms", "--stop", "1ms"), "before --stop"),
        (("capture", "--demo", "-o", "a.csv", "--count", "0"), "--count"),
        (("record", "--demo", "-o", "a", "--duration", "1", "--rate", "1G"), "sample_rate"),
        (("scpi", "--demo", "--port", "70000"), "--port"),
    ],
)  # fmt: skip
def test_wrong_arguments_end_with_2(run_cli, tmp_path, arguments, text):
    captured = run_cli(*arguments, code=2)
    assert text in captured.err and not captured.out and not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["auto", "normal"])
def test_captured_average_is_complete(run_cli, tmp_path, mode):
    average = ("--set", "acquisition.mode=average", "--set", "acquisition.average_count=50")
    trigger = ("--set", "trigger.level=1", "--set", f"trigger.mode={mode}")
    run_cli("capture", "--demo", "-o", "a.json", *trigger, *average)
    assert json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))["frame"]["averages"] == 50


def test_settings_from_a_json_file(run_cli, tmp_path):
    file = tmp_path / "s.json"
    for content, text in (
        ({"ch1": {"volts_per_div": "abc"}}, "ch1.volts_per_div"), ({"ch1": {"volt": 1}}, "ch1.volt"),
        ({"timebase": {"seconds_per_div": 0}}, "seconds_per_div"), ([1], "no settings"), ("{", "no valid JSON"),
    ):  # fmt: skip
        file.write_text(content if content == "{" else json.dumps(content))
        captured = run_cli("measure", "freq", "--demo", "--settings", file, code=1)
        assert text in captured.err and not captured.out
    file.write_text(json.dumps({"ch1": {"probe": 10}}))  # a part is enough
    found = json.loads(run_cli("measure", "vpp", "--demo", "--settings", file, "--format", "json").out)
    assert found["CH1.vpp"] > 10


def test_report_shows_the_range(run_cli, tmp_path, monkeypatch):
    from scopestudio.io import report

    seen = []
    create = report.create_report
    monkeypatch.setattr(
        report, "create_report", lambda path, data: (seen.append(data), create(path, data))[1]
    )
    run_cli("capture", "--demo", "-o", "a.pdf", "--traces", "CH1", "--start", "0", "--stop", "100us")
    run_cli("capture", "--demo", "-o", "b.pdf", "--start", "1ms")
    run_cli("capture", "--demo", "-o", "c.pdf")
    assert [d.time_range for d in seen] == [(0, pytest.approx(1e-4)), (1e-3, pytest.approx(5e-3)), None]
    run_cli("capture", "--demo", "-o", "d.pdf", "--start", "5s", "--stop", "6s", code=1)
    assert not (tmp_path / "d.pdf").exists()


def test_decoder_of_the_set_up_that_cannot_run_is_an_error(run_cli):
    off = ("--set", 'decoders=[{"protocol":"i2c"}]', "--set", "ch2.enabled=off")
    assert "SDA" in run_cli("decode", "--demo", *off, code=1).err
