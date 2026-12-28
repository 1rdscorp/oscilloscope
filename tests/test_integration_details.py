# SPDX-License-Identifier: GPL-3.0-or-later
"""Details that connect modules written by different people."""

import sys

import numpy as np
import pytest

from scopestudio.core.types import Trace
from scopestudio.core.units import format_compact
from scopestudio.dsp.math_channels import evaluate
from scopestudio.dsp.phase import lissajous


@pytest.mark.parametrize("cycles", [0.8, 1.0, 1.3, 2.0, 5.5, 40.0])
@pytest.mark.parametrize("phase", [-170.0, -90.0, -45.0, 0.0, 30.0, 120.0, 180.0])
def test_lissajous_phase_does_not_need_whole_cycles(cycles, phase):
    angle = np.linspace(0, 2 * np.pi * cycles, 4000)
    result = lissajous(np.sin(angle) + 0.3, 0.5 * np.sin(angle + np.radians(phase)) - 1)
    assert (result.phase_deg - phase + 180) % 360 - 180 == pytest.approx(0, abs=0.05)
    assert result.roundness == pytest.approx(1, abs=1e-3)


def test_lissajous_with_converter_noise():
    rng = np.random.default_rng(1)
    angle = np.linspace(0, 2 * np.pi * 3.3, 5000)
    x = np.rint(60 * np.sin(angle) + rng.normal(0, 0.7, 5000))
    y = np.rint(40 * np.sin(angle - np.pi / 4) + rng.normal(0, 0.7, 5000))
    assert lissajous(x, y).phase_deg == pytest.approx(-45, abs=1.0)


@pytest.mark.parametrize(
    ("expression", "step"),
    [
        ("CH1", 0.04),
        ("CH1 + CH2", 0.05),
        ("CH1 - 2 * CH2", 0.06),
        ("-CH1 / 4 + 1", 0.01),
        ("pi * CH1", 0.04 * np.pi),
        ("CH1 * CH2", 0.0),
        ("abs(CH1)", 0.0),
        ("CH1 + REF1", 0.0),
        ("CH1 ** 2", 0.0),
        ("2 / CH1", 0.0),
    ],
)
def test_step_size_of_math_traces(expression, step):
    y = np.sin(np.arange(200.0))
    traces = {
        "CH1": Trace("CH1", y, 1e-3, lsb=0.04),
        "CH2": Trace("CH2", y, 1e-3, lsb=0.01),
        "REF1": Trace("REF1", y, 1e-3),
    }
    assert evaluate(expression, traces).lsb == pytest.approx(step)


def test_no_prefix_for_relative_units():
    assert format_compact(0.5, "div") == "0.5 div"
    assert format_compact(0.5, "%") == "0.5 %"
    assert format_compact(0.5, "dB/div") == "0.5 dB/div"
    assert format_compact(0.5, "V/div") == "500 mV/div"


@pytest.mark.parametrize("failure", [OSError("PortAudio library not found"), RuntimeError("no sound server")])
def test_computer_without_sound(monkeypatch, failure):
    """PortAudio starts when it is imported, and fails then on a PC without a sound system."""
    from scopestudio import audio

    class NoSound:
        def find_spec(self, name, path=None, target=None):
            if name == "sounddevice":
                raise failure

    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    monkeypatch.setattr(sys, "meta_path", [NoSound(), *sys.meta_path])
    with pytest.raises(audio.AudioError):
        audio.output_devices()
