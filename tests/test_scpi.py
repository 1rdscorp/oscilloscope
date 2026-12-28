# SPDX-License-Identifier: GPL-3.0-or-later
"""SCPI: parser, every command of the table, waveform formats, and the server with real sockets."""

import contextlib
import json
import math
import random
import socket
import struct
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from scopestudio.automation import scpi
from scopestudio.automation.scpi import MessageReader, ScpiError, ScpiServer, ScpiSession, parse_number
from scopestudio.core import types as T
from scopestudio.device.base import DeviceError
from scopestudio.device.demo import DemoDevice
from scopestudio.dsp.measurements import REGISTRY
from scopestudio.instrument import Instrument
from timing import budget

ROOT = Path(__file__).parents[1]


@pytest.fixture
def scope():
    instrument = Instrument()
    device = DemoDevice()
    device.set_signal("CH1", "sine", frequency=1000.0, amplitude=2.0)
    device.set_signal("CH2", "square", frequency=1000.0, amplitude=2.0)
    instrument.connect(device)
    yield instrument
    instrument.close()


@pytest.fixture
def session(scope):
    found = ScpiSession(scope, lambda: b"\x89PNG picture")
    yield found
    found.close()


@pytest.fixture
def captured(session):
    """A session with one record and useful scales."""
    ask(session, ":CHAN1:SCAL 0.5;:CHAN2:SCAL 0.5;:TIM:SCAL 500us;:SING;*OPC?")
    return session


def ask(session: ScpiSession, message: str) -> str:
    """Answer to a message that must not cause an error."""
    answer = session.execute(message).decode()
    assert not session.errors, (message, list(session.errors))
    return answer


def fail(session: ScpiSession, message: str) -> int:
    """Code of the only error that the message causes."""
    assert session.execute(message) == b""
    assert len(session.errors) == 1, (message, list(session.errors))
    return session.errors.popleft()[0]


# --------------------------------------------------------------------------------------
# Syntax
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "unit", "value"),
    [
        ("1.5", "V", 1.5), ("-2E-3", "V", -2e-3), (".5", "", 0.5), ("500mV", "V", 0.5), ("500 MV", "V", 0.5),
        ("10us", "s", 1e-5), ("10 \N{MICRO SIGN}s", "s", 1e-5), ("2.5kHz", "Hz", 2500), ("1MHz", "Hz", 1e6),
        ("1M", "Hz", 1e6), ("1M", "s", 1e-3), ("10MSa/s", "S/s", 1e7), ("4k", "pts", 4000), ("5MA", "V", 5e-3),
        ("1Mohm", "ohm", 1e6), ("50 %", "%", 50), ("#HFF", "", 255), ("#B101", "", 5), ("#Q17", "", 15), ("3S", "s", 3),
    ],
)  # fmt: skip
def test_numbers(text, unit, value):
    assert parse_number(text, unit) == pytest.approx(value)


@pytest.mark.parametrize("text", ["", "abc", "1..2", "5 bananas", "#HXY", "1e999", "nan", "--1", "0x10"])
def test_bad_numbers(text):
    with pytest.raises(ScpiError):
        parse_number(text, "V")


def test_short_long_and_optional_forms(session):
    for header in ("CHAN1:SCAL", ":channel1:scale", ":CHANnel1:SCAL", "chan:scal"):
        assert ask(session, f"{header} 2;{header}?") == "2"
    ask(session, ":TRIG:EDGE:LEV:HIGH 0.25")
    assert ask(session, ":TRIGger:LEVel?") == "0.25"
    assert ask(session, "CHAN2:DISP OFF;:CHANnel2?") == "0"
    assert fail(session, ":CHANN1:SCAL 2") == -113  # neither short nor long


def test_relative_headers(session):
    ask(session, ":CHAN1:FILT:TYPE LPAS;HIGH 20kHz;LOW 10")
    assert session.instrument.settings.ch1.filter.high_hz == 20e3
    ask(session, ":CHAN2:SCAL 0.2;*CLS;POS 1;:TIM:SCAL 1ms;TRIG:LEV 0.1")  # common commands keep the level
    assert session.instrument.settings.ch2.position_div == 1
    assert session.instrument.settings.trigger.level == 0.1


def test_strings_and_blocks(session):
    ask(session, ':CHAN1:LAB "a;b,c ""quoted"" µ"')
    assert session.instrument.settings.ch1.label == 'a;b,c "quoted" µ'
    assert ask(session, ":CHAN1:LAB?") == '"a;b,c ""quoted"" µ"'
    ask(session, ":CHAN1:LAB 'it''s'")
    assert session.instrument.settings.ch1.label == "it's"
    text = "x;\"y' µ"
    ask(session, f":CHAN1:LAB #2{len(text.encode()):02d}{text};:CHAN1:INV ON")
    assert session.instrument.settings.ch1.label == text and session.instrument.settings.ch1.invert


@pytest.mark.parametrize(
    ("message", "code"),
    [
        ("NONSENSE", -113), ("MEAS:VPP CH1", -113), ("RUN?", -113), ("CHAN3:SCAL 1", -114), ("MATH0:SCAL 1", -114),
        ("CHAN1:SCAL", -109), ("CHAN1:SCAL 1,2", -108), ("CHAN1:SCAL ,", -109), ("CHAN1:SCAL abc", -104),
        ("CHAN1:SCAL 5 apples", -131), ("CHAN1:SCAL 100", -222), ("TIM:SCAL -1", -222), ("CHAN1:COUP XY", -224),
        ('CHAN1:LAB "open', -151), ("CHAN1:LAB #3999x", -161), ("CHAN1:INV maybe", -224), ("$$$", -102),
        ('CHAN1:LAB "a"b', -102), ("DEC1:DATA?", -221), ("WAV:DATA?", -230), ("TRIG:SOUR REF1", -224),
        ("TRIG:NEDG:COUN 1.5", -104), ("MEAS:VPP? CH7", -224), ('SETT "no.such",1', -224), ("HCOP:DATA? 1", -108),
        ('MATH1:EXPR "CH1 +"', -224), ("SYST:SETT 'x'", -224), ("DEM:SCEN 'x'", -113), ("DEMO:SCEN 'x'", -224),
        ("DEMO:SIGN1 sine,frequency=1e99", -224), ("DEMO:SIGN1 sine,colour=red", -224), ("CHAN1:COL red", -224),
    ],
)  # fmt: skip
def test_mistakes_are_reported(session, message, code):
    assert fail(session, message) == code


def test_the_rest_of_a_message_is_executed_after_a_mistake(session):
    session.execute("CHAN1:NONSENSE 1;:CHAN1:PROB 10;:CHAN9:PROB 1;:CHAN2:PROB 100")
    assert session.instrument.settings.ch1.probe == 10 and session.instrument.settings.ch2.probe == 100
    assert [code for code, _ in session.errors] == [-113, -114]


def test_error_queue_and_status(session):
    assert ask(session, "*ESR?;*ESR?") == "128;0"
    session.execute("*ESE 32;*SRE 32;NONSENSE")
    assert session.execute("*STB?") == b"100"  # error queue, event, summary
    assert session.execute("SYST:ERR:COUN?") == b"1"
    assert session.execute("SYST:ERR?") == b'-113,"Undefined header;NONSENSE"'
    assert session.execute("SYST:ERR?") == b'0,"No error"'
    assert session.execute("*ESR?;*ESE?;*SRE?") == b"32;32;32"
    for _ in range(100):
        session.execute("NONSENSE")
    assert len(session.errors) == session.QUEUE_LENGTH and session.errors[-1][0] == -350
    session.execute("*CLS")
    assert session.execute("SYST:ERR?;*ESR?") == b'0,"No error";0'


def test_errors_of_the_device_arrive(session):
    session.instrument._emit("error", DeviceError("The scope was unplugged."))
    assert session.next_error() == '-300,"Device-specific error;The scope was unplugged."'
    assert session.read_events() & 8


# --------------------------------------------------------------------------------------
# Table
# --------------------------------------------------------------------------------------


def test_documentation_is_up_to_date():
    stored = (ROOT / "docs" / "SCPI.md").read_text(encoding="utf-8")
    assert stored == scpi.generate_documentation(), "python -m scopestudio.automation.scpi > docs/SCPI.md"


def leaves(value, path=""):
    if isinstance(value, list) and value and hasattr(value[0], "__dataclass_fields__"):
        for index, item in enumerate(value):
            yield from leaves(item, f"{path}.{index}")
    elif hasattr(value, "__dataclass_fields__"):
        for name in value.__dataclass_fields__:
            yield from leaves(getattr(value, name), f"{path}.{name}" if path else name)
    else:
        yield path


def test_every_setting_has_a_command():
    covered = {path for command in scpi.all_commands() for path in command.path.split()}
    general = {
        path.replace("ch1.", "ch{n}.")
        .replace("math.0.", "math.{i}.")
        .replace("references.0.", "references.{i}.")
        for path in leaves(T.ScopeSettings())
        if not path.startswith(
            ("ch2.", "math.1", "math.2", "math.3", "references.1", "references.2", "references.3")
        )
    }
    assert general - covered == {"measurements", "decoders"}  # made with MEASure:ITEM and DECode<n>:PROTocol


def simple_settings():
    return [c for c in scpi.all_commands() if c.kind and c.path and c.read and c.write and " " not in c.path]


def spelled(command: scpi.Command) -> str:
    """The shortest spelling of a header."""
    shortest = min(scpi._spellings(command.header), key=len)
    return ":" + shortest.replace("#", "1")


def test_every_setting_can_be_written_and_read(session):
    """What a query answers must be accepted by the command and change nothing."""
    ask(session, "DEC1:PROT uart")
    for command in simple_settings():
        header = spelled(command)
        before = session.instrument.get(scpi._path(command.path, 1))
        answer = ask(session, f"{header}?")
        ask(session, f"{header} {answer or '0'}")
        assert session.instrument.get(scpi._path(command.path, 1)) == before, header
        kind = command.kind
        if isinstance(kind, scpi.Number):
            for word, limit in (("MIN", kind.low), ("MAX", kind.high)):
                assert float(ask(session, f"{header}? {word}")) == pytest.approx(
                    limit * kind.factor, rel=1e-6
                )
            assert fail(session, f"{header} 1E30") == -222
        elif isinstance(kind, scpi.Words):
            for word in kind.words:
                assert ask(session, f"{header} {word};{header}?") == kind.format(kind.words[word])
        elif isinstance(kind, scpi.Switch):
            assert ask(session, f"{header} ON;{header}?;{header} OFF;{header}?") == "1;0"
        ask(session, f"{header} {answer or '0'}")


def test_every_query_answers(captured):
    """No query of the table may fail without a reason or raise."""
    ask(captured, "DEC1:PROT uart;:MEAS:ITEM vpp,CH1;:MASK:CRE;:MASK ON;:REF1:SAVE CH1;:SPEC ON;*WAI")
    parameters = {
        "<kind>[,<source>[,<source2>]]": "vpp,CH1", "<Hz>": "1000", "<option>": "baud", "<line>": "tx",
        "CH<n>|MATH<n>|REF<n>": "CH1",
        "CURRent|MEAN|MINimum|MAXimum|STDev|COUNt,<kind>[,<source>[,<source2>]]": "MEAN,vpp,CH1",
    }  # fmt: skip
    for command in scpi.all_commands():
        if command.read is None:
            continue
        needed = parameters[command.query] if command.query_needs[0] else ""
        header = spelled(command).replace(":*", "*")
        answer = captured.execute(f"{header}? {needed}".strip())
        if command.header == "DEVice:CATalog":
            json.loads(answer)
        assert answer and not captured.errors, (header, answer, list(captured.errors))
        if command.returns == "<JSON>":
            json.loads(answer)


def test_header_list_and_uniqueness(session):
    data = session.execute("SYST:HELP:HEAD?")
    assert data.startswith(b"#9") and int(data[2:11]) == len(data) - 11
    assert b":CHANnel<n>:SCALe\n" in data and b"*IDN?/qonly/" in data
    assert len(scpi._table()) > 1000  # building it raises if two commands share a spelling


# --------------------------------------------------------------------------------------
# Instrument
# --------------------------------------------------------------------------------------


def test_scale_follows_the_probe(session):
    ask(session, ":CHAN1:SCAL 0.5;PROB 10")
    assert ask(session, ":CHAN1:SCAL?;SCAL? MIN;SCAL? MAX") == "5;0.05;50"
    ask(session, ":CHAN1:SCAL 2;OFFS 4")
    assert session.instrument.settings.ch1.volts_per_div == pytest.approx(0.2)
    assert ask(session, ":CHAN1:POS?;OFFS?") == "2;4"


def test_single_waits_for_the_record(session):
    started = time.time()
    assert ask(session, ":CHAN1:SCAL 0.5;:TIM:SCAL 500us;:SING;*OPC?;:TRIG:STAT?") == "1;STOP"
    assert session.instrument.last.frame.wall_time >= started
    assert float(ask(session, ":MEAS:FREQ? CH1")) == pytest.approx(1000, rel=1e-3)


def test_opc_sets_the_event_bit(session):
    ask(session, "*ESR?;*OPC")
    assert ask(session, "*ESR?") == "1"
    ask(session, ":TRIG:MODE NORM;LEV 100;:SING;*OPC")
    assert ask(session, "*ESR?") == "0"
    ask(session, ":TRIG:LEV 0")
    deadline = time.monotonic() + 5
    while ask(session, "*ESR?") != "1":
        assert time.monotonic() < deadline
        time.sleep(0.02)


def test_waiting_ends_when_somebody_stops(session):
    ask(session, ":TRIG:MODE NORM;LEV 100;:SING")
    threading.Timer(0.2, session.instrument.stop).start()
    assert ask(session, "*OPC?") == "1"


def test_settings_apply_before_the_next_query(captured):
    before = float(ask(captured, ":MEAS:VPP? CH1"))
    for probe in (10, 2, 100, 1):
        assert float(ask(captured, f":CHAN1:PROB {probe};:MEAS:VPP? CH1")) == pytest.approx(
            before * probe, rel=1e-3
        )
    ask(captured, ':MATH1:EXPR "CH1 * 3";DISP ON')
    assert float(ask(captured, ":MEAS:VPP? MATH1")) == pytest.approx(3 * before, rel=1e-3)


def test_all_measurement_kinds(captured):
    assert ask(captured, ":MEAS:CAT?").split(",") == list(REGISTRY)
    for kind in REGISTRY:
        value = float(ask(captured, f":MEAS:{kind.upper()}? CH1,CH2"))
        expected = captured.instrument.measure(kind, "CH1", "CH2")
        assert value == pytest.approx(expected, rel=1e-6) or (math.isnan(expected) and value == 9.91e37)
    assert float(ask(captured, ":MEAS:PHAS? CH1,CH2")) == pytest.approx(0, abs=2)


def test_measurement_items(captured):
    ask(captured, ":MEAS:ITEM freq,CH1;ITEM vpp,CH2;ITEM freq,CH1")
    assert [m["kind"] for m in json.loads(ask(captured, ":MEAS:LIST?"))] == ["freq", "vpp"]
    ask(captured, ":RUN")
    wait_until(lambda: float(ask(captured, ":MEAS:STAT:ITEM? COUN,freq,CH1")) >= 2)
    assert float(ask(captured, ":MEAS:ITEM? freq,CH1")) == pytest.approx(1000, rel=1e-2)
    ask(captured, ":STOP;:MEAS:CLE 1")
    assert fail(captured, ":MEAS:ITEM? freq,CH1") == -221
    ask(captured, ":MEAS:CLE;THR 20,50,80")
    assert ask(captured, ":MEAS:LIST?;THR?") == "[];20,50,80"
    assert fail(captured, ":MEAS:THR 50,20,80") == -222


def read_block(data: bytes) -> bytes:
    assert data[:2] == b"#9" and int(data[2:11]) == len(data) - 11
    return data[11:]


def decode_wave(session: ScpiSession, form: str) -> np.ndarray:
    preamble = [float(x) for x in ask(session, f":WAV:FORM {form};PRE?").split(",")]
    data = session.execute(":WAV:DATA?")
    if form == "ASC":
        values = np.array([float(x) for x in data.split(b",")])
        return np.where(values == 9.91e37, np.nan, values)
    if form == "REAL":
        return np.frombuffer(read_block(data), "<f4")
    codes = np.frombuffer(read_block(data), "u1" if form == "BYTE" else "<u2")
    values = (codes - preamble[9]) * preamble[7] + preamble[8]
    return np.where(codes == 0, np.nan, values)


@pytest.mark.parametrize("form", ["ASC", "BYTE", "WORD", "REAL"])
def test_waveform_formats(captured, form):
    trace = captured.instrument.last.frame["CH1"]
    ask(captured, ":WAV:SOUR CHAN1;POIN 5000;RANG REC")
    values = decode_wave(captured, form)
    step = math.ceil(len(trace.y) / 5000)
    # BYTE is exact because one code is one step of the ADC.
    np.testing.assert_allclose(values, trace.y[::step], atol=2e-4)
    preamble = [float(x) for x in ask(captured, ":WAV:PRE?").split(",")]
    assert preamble[0] == {"ASC": 4, "BYTE": 0, "WORD": 1, "REAL": 2}[form]
    assert preamble[2] == len(values)
    assert preamble[4] == pytest.approx(trace.dt * step) and preamble[5] == pytest.approx(trace.t0)


def test_waveform_is_what_the_screen_shows(captured):
    """The length of a stopped record depends on chance, that of the screen does not."""
    points, start, step = (float(captured.execute(":WAV:PRE?").split(b",")[k]) for k in (2, 5, 4))
    assert start == pytest.approx(-2.5e-3, abs=2 * step) and points * step == pytest.approx(5e-3, rel=1e-3)
    ask(captured, ":TRIG:POS 0")
    assert float(ask(captured, ":WAV:XOR?")) == pytest.approx(0, abs=2 * step)
    ask(captured, ":WAV:RANG REC")
    assert float(ask(captured, ":WAV:PRE?").split(",")[2]) == len(captured.instrument.last.frame["CH1"].y)


def test_waveform_part_and_byte_order(captured):
    trace = captured.instrument.last.frame["CH2"]
    ask(captured, ":WAV:SOUR CH2;RANG REC;FORM REAL;BORD MSBF;STAR 101;STOP 200")
    values = struct.unpack(">100f", read_block(captured.execute(":WAV:DATA?")))
    np.testing.assert_allclose(values, trace.y[100:200], rtol=1e-6)
    assert float(ask(captured, ":WAV:XOR?")) == pytest.approx(trace.t0 + 100 * trace.dt)
    assert fail(captured, ":WAV:STAR 900000000;DATA?") == -222
    assert fail(captured, ":WAV:STAR 1;TYPE MIN;DATA?") == -230  # no envelope


def show(session, y, **options):
    ask(session, ":WAV:RANG REC")
    session.completion.show(T.Frame(7, {"CH1": T.Trace("CH1", np.asarray(y), 1e-6, **options)}, 1e6))


@pytest.mark.parametrize("form", ["ASC", "BYTE", "WORD", "REAL"])
def test_waveforms_with_gaps_and_odd_shapes(session, form):
    y = np.array([0.0, 1.0, np.nan, -2.0, 3.0], np.float32)
    show(session, y)
    np.testing.assert_allclose(decode_wave(session, form), y, atol=0.03)
    for odd in ([5.0, 5.0, 5.0], [np.nan, np.nan], [1.0]):
        show(session, np.array(odd, np.float32))
        np.testing.assert_allclose(decode_wave(session, form), odd, atol=1e-6)


def test_five_million_samples(session):
    y = np.sin(np.arange(5_000_000) * 1e-3).astype(np.float32)
    show(session, y)
    begin = time.perf_counter()
    data = read_block(session.execute(":WAV:FORM WORD;DATA?"))
    assert len(data) == 2 * len(y) and time.perf_counter() - begin < budget(3)
    assert len(ask(session, ":WAV:FORM ASC;POIN 1000;DATA?").split(",")) == 1000


def test_spectrum(captured):
    peaks = [float(x) for x in ask(captured, ":FFT:PEAK? CH1").split(",")]
    assert peaks[0] == pytest.approx(1000, rel=0.01)
    assert peaks[1] == pytest.approx(20 * math.log10(1 / math.sqrt(2)), abs=0.3)
    levels = np.frombuffer(read_block(captured.execute(":WAV:FORM REAL;:SPEC:DATA? CH1")), "<f4")
    assert np.argmax(levels) * float(ask(captured, ":SPEC:XINC?")) == pytest.approx(1000, rel=0.05)
    assert float(ask(captured, ":SPEC:THD?")) < -40 and 4 < float(ask(captured, ":SPEC:ENOB?")) < 9
    assert json.loads(ask(captured, ":SPEC:QUAL?"))["harmonics"]


def test_decoder(session):
    ask(session, ':DEMO:SCEN "UART 115200";:SING;*OPC?')
    assert '"H"' in ask(session, ":DEC1:TEXT?")
    found = json.loads(ask(session, ":DEC1:DATA? 'data|frame'"))
    assert {a["row"] for a in found} == {"data", "frame"}
    ask(session, ":DEC2:PROT uart;OPT baud,9600;LINE tx,CH1;THR CH1,1.5;LAB 'slow'")
    second = session.instrument.settings.decoders[1]
    assert (
        second.options == {"baud": 9600}
        and second.sources == {"tx": "CH1"}
        and second.thresholds == {"CH1": 1.5}
    )
    assert ask(session, ":DEC2:OPT? baud;OPT? parity;LINE? tx;THR? CH1;THR? CH2") == "9600;none;CH1;1.5;AUTO"
    assert fail(session, ":DEC2:OPT nonsense,1") == -224
    assert fail(session, ":DEC4:PROT i2c") == -114
    ask(session, ":DEC2:DEL")
    assert ask(session, ":DEC:COUN?") == "1"


def test_serial_trigger(session):
    ask(session, ":TRIG:TYPE SER;SER:PROT i2c;EVEN address;VAL #H48;MASK #H7F;LINE scl,CH2;LINE sda,CH1")
    trigger = session.instrument.settings.trigger
    assert trigger.type is T.TriggerType.SERIAL and trigger.serial.protocol == "i2c"
    assert (trigger.serial.event, trigger.serial.value, trigger.serial.mask) == ("address", 0x48, 0x7F)
    assert trigger.serial.sources == {"scl": "CH2", "sda": "CH1"}
    ask(session, ":TRIG:SER:VAL 9007199254740993")  # more than a float can hold
    assert ask(session, ":TRIG:SER:VAL?") == "9007199254740993"
    assert fail(session, ":TRIG:SER:EVEN nonsense") == -224


def test_mask_references_history(captured):
    ask(captured, ":MASK:X 0.3;Y 0.5;CRE;:MASK ON;*WAI")
    assert ask(captured, ":MASK:VERD?") == "PASS"
    mask = ask(captured, ":MASK:DATA?")
    ask(captured, ":MASK:CLE")
    assert fail(captured, ":MASK:DATA?") == -221
    ask(captured, f":MASK:DATA {scpi.block_text(mask)}")
    assert captured.instrument.mask is not None
    ask(captured, ":REF2:SAVE CH1")
    assert float(ask(captured, ":MEAS:FREQ? REF2")) == pytest.approx(1000, rel=1e-3)
    ask(captured, ":REF2:CLE")
    assert ask(captured, ":REF2:VAL?;:MEAS:FREQ? REF2") == "0;9.91E37"


def test_history_shows_a_past_record(captured):
    history = captured.instrument.engine.history
    ask(captured, ":RUN")
    wait_until(lambda: len(history) > 4)
    ask(captured, ":ACQ:HIST:SHOW 3")  # while running
    assert ask(captured, "*OPC?;:TRIG:STAT?") == "1;STOP"
    ask(captured, ":ACQ:HIST:SHOW 2;*OPC?")
    assert captured.instrument.last.frame.seq == history[-2].seq
    assert fail(captured, ":ACQ:HIST:SHOW 100000") == -222


def test_generic_settings(session):
    ask(session, 'SETT "ch1.filter.high_hz",20kHz;:SETT "trigger.type","pulse";:SETT "ch1.invert",ON')
    settings = session.instrument.settings
    assert settings.ch1.filter.high_hz == 20e3 and settings.ch1.invert
    assert settings.trigger.type is T.TriggerType.PULSE
    assert ask(session, 'SETT? "trigger.type";:SETT? "ch1.invert"') == '"pulse";1'
    assert json.loads(ask(session, 'SETT? "ch1.filter"'))["high_hz"] == 20e3
    ask(session, """SETT "measurements",'[{"kind": "freq", "source": "CH2"}]'""")
    assert session.instrument.settings.measurements == [T.MeasurementRequest("freq", "CH2")]
    assert fail(session, 'SETT "ch1.volts_per_div",0') == -224
    assert fail(session, 'SETT "ch1.__class__",0') == -224


def test_settings_round_trip(session):
    ask(session, ":CHAN1:PROB 10;LAB 'Vµ';:TRIG:TYPE PULS;:DEC1:PROT can")
    stored = session.execute("*LRN?")
    wanted = session.instrument.settings.copy()
    ask(session, "*RST")
    assert session.instrument.settings.ch1.probe == 1 and not session.instrument.settings.decoders
    assert session.execute(stored) == b"" and not session.errors
    assert session.instrument.settings == wanted
    ask(session, """SYST:SETT '{"ch2": {"probe": 100}}'""")  # a part leaves the rest alone
    assert session.instrument.settings.ch2.probe == 100 and session.instrument.settings.ch1.probe == 10


def test_reset_keeps_display_and_device(session):
    ask(session, ":DISP:THEM light;:DEV:ACM ON;:CHAN1:PROB 10;:RUN;*RST")
    settings = session.instrument.settings
    assert settings.display.theme == "light" and settings.device.has_ac_mod and settings.ch1.probe == 1
    assert not session.instrument.running


def test_presets_and_autoset(session):
    assert '"Default"' in ask(session, ":PRES:CAT?")
    ask(session, ":CHAN1:PROB 10;:PRES:SAVE 'My set-up';:CHAN1:PROB 1;:PRES:LOAD 'my SET-up'")
    assert session.instrument.settings.ch1.probe == 10
    assert fail(session, ":PRES:LOAD 'nothing'") == -224
    ask(session, ":AUT;:STOP")
    for channel in (1, 2):
        ask(session, f":DEMO:SIGN{channel} dc,voltage=0")
    assert fail(session, ":AUT") == -200


def test_pictures(session, scope):
    assert read_block(session.execute(":HCOP:DATA?")) == b"\x89PNG picture"
    without = ScpiSession(scope)
    assert fail(without, ":DISP:DATA?") == -200
    without.close()


def test_without_device():
    instrument = Instrument()
    session = ScpiSession(instrument)
    try:
        assert ask(session, "*IDN?").split(",")[1] == "no device"
        assert ask(session, ":DEV:INFO?;:TRIG:STAT?") == "null;NODEV"
        for command in (":RUN", ":SING", ":DEMO:PAIR filter", ":DEMO:SCEN 'Music'"):
            assert fail(session, command) == -241
        assert fail(session, ":DEV:CONN '0815'") == -241
        assert ask(session, "*OPC?;:DEV:CONN DEMO;:DEV:INFO?").startswith('1;{"model"')
    finally:
        session.close()
        instrument.close()


def test_power_jitter_bode(session):
    ask(session, ":DEMO:SCEN 'Mains power';:SING;*OPC?")
    assert 0.5 < json.loads(ask(session, ":POW:DATA?"))["power_factor"] <= 1
    ask(session, "*RST;:DEMO:PAIR filter,frequency=1000,corner=1000;:TIM:SCAL 1ms;:SING;*OPC?")
    frequency, gain, phase = map(float, ask(session, ":BODE:MEAS? 1kHz").split(","))
    assert (frequency, gain, phase) == pytest.approx((1000, -3.01, -45), abs=0.5)
    for kind in ("TIE", "PER", "CYCL", "HALF"):
        assert json.loads(ask(session, f":JITT:TYPE {kind};DATA?"))["count"] >= 5
    json.loads(ask(session, ":JITT:TYPE EYE;DATA?"))


# --------------------------------------------------------------------------------------
# Framing
# --------------------------------------------------------------------------------------


def test_messages_are_cut_at_line_feeds_outside_blocks():
    reader = MessageReader()
    stream = b"*IDN?\r\nA #14x\ny\n;B\n\nC '#9'\n#HFF\nlast"
    assert list(reader.feed(stream)) == [b"*IDN?", b"A #14x\ny\n;B", b"", b"C '#9'", b"#HFF"]
    whole = [m for byte in stream for m in MessageReader.feed(reader, bytes([byte]))]
    assert whole[0] == b"last*IDN?" and whole[1:] == [b"A #14x\ny\n;B", b"", b"C '#9'", b"#HFF"]


def test_overlong_messages_are_dropped():
    reader = MessageReader(longest=1000)
    assert list(reader.feed(b"x" * 5000)) == [None]
    assert list(reader.feed(b"x" * 5000 + b"\n*IDN?\n")) == [b"*IDN?"]
    assert list(reader.feed(b"#9999999999abc\n*RST\n")) == [b"#9999999999abc", b"*RST"]


def test_garbage_never_raises(session):
    random.seed(1)
    alphabet = "*:;,?#\"' \t0129.eE+-CHANSCALMEASVPP<>{}[]\\\x00\x7fµ"
    headers = [c.header for c in scpi.all_commands()]
    for _ in range(1500):
        text = "".join(random.choices(alphabet, k=random.randrange(40)))
        if random.random() < 0.3:
            text = random.choice(headers) + text
        session.execute(text)
    session.execute(bytes(range(256)))
    session.execute("*CLS")
    assert ask(session, "*OPC?") == "1"


# --------------------------------------------------------------------------------------
# Server
# --------------------------------------------------------------------------------------


@pytest.fixture
def server(scope):
    found = ScpiServer(scope, port=0)
    assert not found.running and found.address is None
    found.start()
    yield found
    found.stop()


class Client:
    def __init__(self, server):
        self.socket = socket.create_connection(server.address, timeout=10)
        self.stream = self.socket.makefile("rwb")

    def write(self, data):
        self.stream.write(data if isinstance(data, bytes) else data.encode() + b"\n")
        self.stream.flush()

    def ask(self, text):
        self.write(text)
        return self.stream.readline().decode().rstrip("\n")

    def close(self):
        self.stream.close()
        self.socket.close()


def wait_until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_server_serves_several_clients(server, scope):
    assert server.address[0] == "127.0.0.1"
    clients = [Client(server) for _ in range(3)]
    wait_until(lambda: len(server.clients) == 3)
    assert all(c.ask("*IDN?").startswith("Scope Studio 6022,") for c in clients)
    clients[0].write("NONSENSE")
    assert clients[1].ask("SYST:ERR?") == '0,"No error"'  # the queue belongs to the connection
    assert clients[0].ask("SYST:ERR?").startswith("-113")

    def add(client, kinds):
        for kind in kinds:
            client.ask(f":MEAS:ITEM {kind},CH1;*OPC?")

    kinds = list(REGISTRY)[:24]
    threads = [threading.Thread(target=add, args=(c, kinds[i::3])) for i, c in enumerate(clients)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    assert {m.kind for m in scope.settings.measurements} == set(kinds)
    for client in clients:
        client.close()
    wait_until(lambda: not server.clients)


def test_binary_data_over_the_socket(server):
    client = Client(server)
    assert client.ask(":CHAN1:SCAL 0.5;:SING;*OPC?") == "1"
    client.write(":WAV:FORM REAL;DATA?")
    assert client.stream.read(2) == b"#9"
    size = int(client.stream.read(9))
    assert len(client.stream.read(size)) == size and client.stream.read(1) == b"\n"
    client.close()


def test_connection_limit(server, monkeypatch):
    monkeypatch.setattr(ScpiServer, "MAX_CLIENTS", 2)
    first, second = Client(server), Client(server)
    wait_until(lambda: len(server.clients) == 2)
    refused = Client(server)
    assert refused.stream.read() == b""
    first.close()
    wait_until(lambda: len(server.clients) == 1)
    assert Client(server).ask("*OPC?") == "1"
    second.close()


def test_long_lines_and_browsers(server, monkeypatch):
    client = Client(server)
    client.write(b"x" * (scpi.MAX_MESSAGE + 100_000) + b"\n")
    assert client.ask("SYST:ERR?").startswith("-363")
    browser = Client(server)
    browser.write(b"POST / HTTP/1.1\r\nHost: localhost:5025\r\n\r\n:CHAN1:PROB 10\n")
    with contextlib.suppress(ConnectionResetError):
        assert browser.stream.read() == b""
    assert client.ask(":CHAN1:PROB?") == "1"


def test_an_answer_reaches_a_client_that_has_finished_sending(server):
    """echo ":SING;*OPC?" | nc -N 127.0.0.1 5025"""
    client = Client(server)
    client.write(":CHAN1:SCAL 0.5;:SING;*OPC?;:MEAS:FREQ?")
    client.socket.shutdown(socket.SHUT_WR)
    done, frequency = client.stream.read().decode().split(";")
    assert done == "1" and float(frequency) == pytest.approx(1000, rel=1e-2)


def test_a_waiting_client_can_leave(server, scope, monkeypatch):
    monkeypatch.setattr(ScpiServer, "LINGER_S", 0.1)
    client = Client(server)
    client.write(":TRIG:MODE NORM;LEV 100;:SING;*OPC?")
    wait_until(lambda: scope.running)
    client.close()
    wait_until(lambda: not server.clients)


def test_stop_ends_waiting_clients(server, scope):
    client = Client(server)
    client.write(":TRIG:MODE NORM;LEV 100;:SING;*OPC?")
    wait_until(lambda: scope.running)
    begin = time.monotonic()
    server.stop()
    assert time.monotonic() - begin < 2 and server.address is None
    with contextlib.suppress(ConnectionResetError):
        assert client.stream.read() == b""
    server.start()  # and it can be started again
    assert Client(server).ask("*OPC?") == "1"


def test_port_in_use(server, scope):
    with pytest.raises(OSError):
        ScpiServer(scope, port=server.address[1]).start()
