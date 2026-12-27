# SPDX-License-Identifier: GPL-3.0-or-later
import json

import numpy as np
import pytest

from scopestudio.core import types as T
from scopestudio.core.units import format_compact, format_si, parse_si, step_125


def test_settings_survive_json():
    s = T.ScopeSettings()
    s.trigger.type = T.TriggerType.RUNT
    s.ch2.filter.kind = T.FilterKind.LOWPASS
    s.measurements.append(T.MeasurementRequest("freq", "CH2"))
    s.decoders.append(T.DecoderSettings(options={"baud": 9600}, thresholds={"CH1": 1.5}))
    data = json.loads(json.dumps(T.to_dict(s)))
    back = T.from_dict(T.ScopeSettings, data)
    assert T.to_dict(back) == T.to_dict(s)
    assert back.trigger.type is T.TriggerType.RUNT
    assert back.measurements[0].source == "CH2"


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"trigger": {"type": "nonsense", "level": "abc", "holdoff_s": float("nan")}},
        {"ch1": 5, "timebase": None, "math": {}, "measurements": "x"},
        {"future": {"x": 1}, "display": {"grid": 3, "antialias": "yes"}},
    ],
)
def test_damaged_settings_fall_back_to_defaults(bad):
    s = T.from_dict(T.ScopeSettings, bad)
    assert s.trigger.type is T.TriggerType.EDGE
    assert s.trigger.level == 0.0 and s.trigger.holdoff_s == 0.0
    assert s.timebase.seconds_per_div == 1e-3
    assert len(s.math) == 4


def test_copy_is_deep():
    a = T.ScopeSettings()
    b = a.copy()
    b.ch1.volts_per_div = 5.0
    b.math[0].expression = "CH1"
    assert a.ch1.volts_per_div == 1.0 and a.math[0].expression == "CH1 + CH2"


def test_trace_slice_keeps_time():
    tr = T.Trace("CH1", np.arange(100.0), dt=0.1, t0=-5.0)
    part = tr.slice(-1.0, 1.0)
    assert part.t[0] == pytest.approx(-1.0) and part.t[-1] == pytest.approx(1.0)
    assert part.y[0] == 40.0
    assert len(tr.slice(50, 60).y) == 0


@pytest.mark.parametrize(
    ("value", "unit", "text"),
    [
        (0.00123, "V", "1.230 mV"),
        (0.99996, "V", "1.000 V"),
        (999.99, "V", "1.000 kV"),
        (-3.2, "dB", "-3.200 dB"),
        (0, "V", "0.000 V"),
        (float("nan"), "V", "---"),
    ],
)
def test_format_si(value, unit, text):
    assert format_si(value, unit) == text


def test_parse_si():
    assert parse_si("2.5 mV", "V") == pytest.approx(2.5e-3)
    assert parse_si("3us", "s") == pytest.approx(3e-6)
    assert parse_si("5 kHz", "Hz") == 5000
    assert parse_si("1,5") == 1.5
    with pytest.raises(ValueError):
        parse_si("abc")


def test_steps():
    assert step_125(0.2, 1) == 0.5 and step_125(5e-9, 1) == 1e-8 and step_125(1, -1) == 0.5
    assert format_compact(5e-4, "s") == "500 µs"
