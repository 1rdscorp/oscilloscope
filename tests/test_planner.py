# SPDX-License-Identifier: GPL-3.0-or-later
"""Acquisition planning: rates, ranges, record lengths, roll and burst mode."""

import itertools
import math

import pytest

from scopestudio.acquisition.planner import (
    DEFAULT_CAPABILITIES,
    MAX_RECORD,
    MEMORY_LIMIT,
    available_rates,
    gain_code,
    hardware_channels,
    next_lower_gain,
    output_channels,
    plan,
    trigger_sources,
)
from scopestudio.core.types import (
    SECONDS_PER_DIV,
    AcqMode,
    ChannelSettings,
    Coupling,
    DecoderSettings,
    MeasurementRequest,
    ScopeSettings,
    TimeCondition,
    TriggerMode,
    TriggerType,
)
from scopestudio.device.base import RANGES

CAPS = DEFAULT_CAPABILITIES


def make(seconds_per_div: float = 1e-3, channels: int = 1, **groups) -> ScopeSettings:
    """Settings with ``trigger={"mode": ...}`` style overrides."""
    s = ScopeSettings()
    s.ch2.enabled = channels == 2
    s.timebase.seconds_per_div = seconds_per_div
    for group, values in groups.items():
        for key, value in values.items():
            assert hasattr(getattr(s, group), key)
            setattr(getattr(s, group), key, value)
    return s


def check(p, seconds_per_div: float) -> None:
    """What must hold for every plan."""
    screen = 10 * seconds_per_div
    n = len(p.channels)
    assert p.sample_rate in CAPS.rates(n) or p.sample_rate in CAPS.experimental_rates_1ch
    if p.block == 0:
        assert p.sample_rate in CAPS.rates(n, burst=False)
    assert p.effective_rate == pytest.approx(p.sample_rate / p.stream_decimation / p.frame_decimation)
    after = p.record_samples - p.pre_samples
    assert p.pre_samples >= p.position * screen * p.effective_rate - 1
    assert after >= (1 - p.position) * screen * p.effective_rate - 1
    stored_bytes = (1 if p.stream_decimation == 1 else 6) * n
    assert p.capacity * stored_bytes <= MEMORY_LIMIT
    assert p.capacity >= 1.2 * p.stored_record
    assert p.block == 0 or p.block > p.stored_record


def test_there_are_35_timebases():
    assert len(SECONDS_PER_DIV) == 35
    assert (SECONDS_PER_DIV[0], SECONDS_PER_DIV[-1]) == (5e-9, 1000.0)


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("seconds_per_div", SECONDS_PER_DIV)
def test_every_timebase_has_a_valid_plan(seconds_per_div, channels):
    for mode, roll, position in itertools.product(AcqMode, ("auto", "off", "on"), (0.0, 0.3, 1.0)):
        s = make(
            seconds_per_div,
            channels,
            acquisition={"mode": mode},
            timebase={"roll": roll},
            trigger={"position": position},
        )
        p = plan(s, CAPS)
        check(p, seconds_per_div)
        assert p.outputs == ("CH1", "CH2")[:channels]
        assert p.record_samples <= 1_100_000
        # Even the slowest timebase gets at least 2 new points per pixel column.
        assert p.record_samples >= 2048
        if roll == "off":
            assert not p.roll


@pytest.mark.parametrize(
    ("seconds_per_div", "one", "two"),
    [
        (5e-9, 24e6, 12e6),
        (1e-3, 24e6, 12e6),
        (2e-3, 24e6, 12e6),
        (5e-3, 16e6, 12e6),  # 50 ms of 1 M samples: at most 20 MS/s
        (10e-3, 10e6, 10e6),
        (50e-3, 2e6, 2e6),
        (100e-3, 1e6, 1e6),
    ],
)
def test_automatic_rate_is_the_fastest_gapless_one_that_fits(seconds_per_div, one, two):
    assert plan(make(seconds_per_div, 1), CAPS).sample_rate == one
    assert plan(make(seconds_per_div, 2), CAPS).sample_rate == two


@pytest.mark.parametrize(
    ("volts_per_div", "code"),
    [
        (5.0, 1), (2.0, 1), (1.0, 1), (0.5, 2), (0.2, 5),
        (0.1, 10), (0.05, 10), (0.02, 10), (0.01, 10), (0.005, 10),
        (0.12, 10), (0.13, 5), (0.26, 2), (0.7, 1),
    ],
)  # fmt: skip
def test_gain_from_volts_per_div(volts_per_div, code):
    assert gain_code(ChannelSettings(volts_per_div=volts_per_div)) == code
    # The most sensitive range that still covers four divisions.
    if 4 * volts_per_div <= 5:
        assert RANGES[code] >= 4 * volts_per_div * (1 - 1e-9)


def test_gain_follows_the_visible_window():
    assert gain_code(ChannelSettings(volts_per_div=0.1, position_div=0.9)) == 10  # up to 0.49 V
    assert gain_code(ChannelSettings(volts_per_div=0.1, position_div=-2)) == 5  # 0.6 V
    assert gain_code(ChannelSettings(volts_per_div=0.1, position_div=30)) == 1
    # A current clamp of 0.1 V/A whose zero is at 0.4 V: the screen centre is not 0 V.
    clamp = ChannelSettings(volts_per_div=0.05, unit_per_volt=10.0, unit_offset=-4.0)
    assert clamp.units_per_div == 0.5
    assert gain_code(clamp) == 5  # needs 0.4 V + 4 * 0.05 V = 0.6 V
    assert gain_code(ChannelSettings(volts_per_div=0.05, unit_per_volt=0.0)) == 10


def test_probe_does_not_change_the_range_but_an_override_does():
    assert gain_code(ChannelSettings(volts_per_div=0.1, probe=10)) == 10
    assert gain_code(ChannelSettings(volts_per_div=0.1, hw_range=2)) == 2
    assert gain_code(ChannelSettings(volts_per_div=0.1, hw_range=3)) == 10  # no such range
    assert [next_lower_gain(g) for g in (10, 5, 2, 1)] == [5, 2, 1, 1]


def test_gain_limit_yields_to_a_manual_range():
    s = make(ch1={"volts_per_div": 0.05})
    assert plan(s, CAPS).range_ch1 == 10
    assert plan(s, CAPS, gain_limit={"CH1": 2}).range_ch1 == 2
    s.ch1.hw_range = 5
    assert plan(s, CAPS, gain_limit={"CH1": 2}).range_ch1 == 5


def test_channels_that_the_hardware_must_sample():
    s = make(channels=1)
    assert hardware_channels(s) == ("CH1",)
    s.ch1.enabled, s.ch2.enabled = False, True
    assert (hardware_channels(s), output_channels(s)) == (("CH1", "CH2"), ("CH2",))
    s.ch2.enabled = False
    assert (hardware_channels(s), output_channels(s)) == (("CH1",), ())
    check(plan(s, CAPS), 1e-3)


def test_channels_needed_by_trigger_math_decoders_and_measurements():
    s = make(channels=1, trigger={"source": "CH2"})
    assert (hardware_channels(s), output_channels(s)) == (("CH1", "CH2"), ("CH1",))
    s.trigger.mode = TriggerMode.FREE
    assert hardware_channels(s) == ("CH1",)

    s = make(channels=1)
    s.math[0].expression, s.math[1].expression = "CH1 - CH2", "MATH1 * 2"
    assert output_channels(s) == ("CH1",)
    s.math[1].enabled = True  # needs CH2 through MATH1
    assert output_channels(s) == ("CH1", "CH2")

    s = make(channels=1, trigger={"source": "MATH3"})
    s.math[2].expression = "abs(CH2)"
    assert hardware_channels(s) == ("CH1", "CH2")

    s = make(channels=1)
    s.decoders = [DecoderSettings(sources={"rx": "CH2"})]
    assert output_channels(s) == ("CH1", "CH2")
    s.decoders[0].enabled = False
    s.measurements = [MeasurementRequest("delay", "CH1", "CH2")]
    assert output_channels(s) == ("CH1", "CH2")

    s = make(channels=1, mask={"enabled": True, "source": "CH2"})
    assert output_channels(s) == ("CH1", "CH2")


def test_long_trigger_times_lower_the_automatic_rate():
    s = make(1e-4, trigger={"type": TriggerType.TIMEOUT, "time_min": 1.0})
    assert plan(s, CAPS).sample_rate == 6e6
    s.trigger.time_min = 1e-3
    assert plan(s, CAPS).sample_rate == 24e6
    s.trigger.type, s.trigger.condition = TriggerType.PULSE, TimeCondition.INSIDE
    s.trigger.time_max = 3.0
    assert plan(s, CAPS).sample_rate == 2e6
    s.trigger.type = TriggerType.EDGE  # has no time condition
    assert plan(s, CAPS).sample_rate == 24e6


def test_circular_math_does_not_hang():
    s = make(trigger={"source": "MATH1"})
    s.math[0].expression, s.math[1].expression = "MATH2", "MATH1 + CH2"
    assert hardware_channels(s) == ("CH1", "CH2")


def test_trigger_sources():
    s = make(trigger={"type": TriggerType.PATTERN, "pattern_ch1": "X", "pattern_ch2": "H"})
    assert trigger_sources(s) == ("CH2",)
    s.trigger.pattern_ch1 = "r"
    assert trigger_sources(s) == ("CH1", "CH2")
    s.trigger.type = TriggerType.SERIAL
    assert trigger_sources(s) == ("CH1", "CH2")
    s.trigger.mode = TriggerMode.FREE
    assert trigger_sources(s) == ()


def test_roll_starts_at_200_ms_and_only_without_a_trigger_to_wait_for():
    assert not plan(make(0.1), CAPS).roll
    assert plan(make(0.2), CAPS).roll
    assert plan(make(1e-3, timebase={"roll": "on"}), CAPS).roll
    assert not plan(make(0.5, timebase={"roll": "off"}), CAPS).roll
    assert not plan(make(0.5, trigger={"mode": TriggerMode.NORMAL}), CAPS).roll
    assert not plan(make(0.5), CAPS, single=True).roll
    assert plan(make(0.5, trigger={"mode": TriggerMode.FREE}), CAPS).roll


def test_accumulating_modes_are_off_in_roll_mode():
    p = plan(make(1.0, acquisition={"mode": AcqMode.AVERAGE}), CAPS)
    assert p.mode is AcqMode.SAMPLE and p.notes


def test_slow_timebase_is_decimated_in_software():
    p = plan(make(1000.0), CAPS)
    assert p.sample_rate == 100e3
    assert p.effective_rate == 20.0  # 200 000 points in 10 000 s
    assert p.stream_decimation == 5000
    assert p.bits_gained == pytest.approx(0.5 * math.log2(5000))


def test_manual_rate():
    s = make(1e-3, timebase={"sample_rate": 1e6})
    assert plan(s, CAPS).sample_rate == 1e6
    s.timebase.sample_rate = 1.5e6  # not available: the next lower one
    assert plan(s, CAPS).sample_rate == 1e6
    s.timebase.sample_rate = 24e6
    s.ch2.enabled = True
    p = plan(s, CAPS)
    assert p.sample_rate == 15e6 and p.block > 0 and p.notes
    s.timebase.sample_rate = 5e3  # below the hardware: averaged
    p = plan(s, CAPS)
    assert (p.effective_rate, p.sample_rate) == (5e3, 100e3)


def test_manual_rate_that_would_not_fit_is_reduced():
    s = make(1.0, timebase={"sample_rate": 24e6, "roll": "off"})
    p = plan(s, CAPS)
    assert p.effective_rate * 10 <= MAX_RECORD
    assert p.sample_rate == 1e6 and p.notes


def test_manual_record_length():
    s = make(1e-3, timebase={"record_length": 1000})
    p = plan(s, CAPS)
    assert (p.record_samples, p.sample_rate) == (1000, 100e3)
    s.timebase.record_length = 16 * 1024 * 1024
    p = plan(s, CAPS)
    assert p.record_samples == 16 * 1024 * 1024 and p.sample_rate == 24e6
    check(p, 1e-3)
    s.ch2.enabled = True
    check(plan(s, CAPS), 1e-3)
    s.timebase.record_length = 10**12
    assert plan(s, CAPS).record_samples <= MAX_RECORD


def test_long_manual_record_at_the_slowest_timebase_stays_within_the_memory():
    s = make(1000.0, 2, timebase={"record_length": MAX_RECORD})
    p = plan(s, CAPS)
    assert p.capacity * 12 <= MEMORY_LIMIT
    assert p.capacity >= 1.2 * p.stored_record
    # Reduced per frame with a fixed amount of averaging: many raw samples per point.
    s = make(
        1e-3, 2, timebase={"record_length": MAX_RECORD}, acquisition={"mode": AcqMode.HIRES, "hires_bits": 4}
    )
    p = plan(s, CAPS)
    assert p.capacity * 2 <= MEMORY_LIMIT and p.capacity >= 1.2 * p.stored_record and p.notes


def test_burst_rates_only_on_request():
    s = make(1e-6)
    assert plan(s, CAPS).block == 0
    s.timebase.sample_rate = 30e6
    p = plan(s, CAPS)
    assert p.sample_rate == 30e6 and p.block >= 2 * p.record_samples and p.block % 1024 == 0
    s.device.stream_mode = "continuous"
    p = plan(s, CAPS)
    assert (p.sample_rate, p.block) == (24e6, 0)
    s.timebase.sample_rate = 0
    s.device.stream_mode = "burst"
    p = plan(s, CAPS)
    assert p.sample_rate == 30e6 and p.block


def test_burst_stream_mode_does_not_apply_to_roll():
    p = plan(make(0.5, device={"stream_mode": "burst"}), CAPS)
    assert p.roll and p.block == 0


def test_48_ms_per_second_is_experimental():
    s = make(1e-6, timebase={"sample_rate": 48e6})
    assert plan(s, CAPS).sample_rate == 30e6
    s.device.allow_experimental_rates = True
    p = plan(s, CAPS)
    assert (p.sample_rate, p.block) == (48e6, 2048)
    assert p.record_samples < 2048
    assert 48e6 in available_rates(s, CAPS)
    s.timebase.seconds_per_div = 1e-4  # longer than the 42 us that are possible
    p = plan(s, CAPS)
    assert p.record_samples < 2048 and p.notes
    s.ch2.enabled = True
    assert plan(s, CAPS).sample_rate == 15e6
    assert 48e6 not in available_rates(s, CAPS)


def test_high_resolution_uses_the_fast_rate():
    p = plan(make(1e-3, acquisition={"mode": AcqMode.HIRES}), CAPS)
    assert (p.sample_rate, p.frame_decimation, p.effective_rate) == (24e6, 24, 1e6)
    assert p.bits_gained == pytest.approx(0.5 * math.log2(24))
    p = plan(make(1e-3, acquisition={"mode": AcqMode.HIRES, "hires_bits": 3}), CAPS)
    assert p.decimation == 64 and p.bits_gained == pytest.approx(3)
    p = plan(make(1e-6, acquisition={"mode": AcqMode.HIRES, "hires_bits": 4}), CAPS)
    assert p.decimation < 256 and p.notes
    p = plan(make(1e-6, acquisition={"mode": AcqMode.HIRES}), CAPS)
    assert (p.decimation, p.bits_gained) == (1, 0)


def test_peak_detect_samples_fast_even_in_roll_mode():
    p = plan(make(1.0, acquisition={"mode": AcqMode.PEAK}), CAPS)
    assert p.roll and p.sample_rate == 24e6 and p.stream_decimation == 24_000
    assert p.bits_gained == 0
    p = plan(make(1e-3, acquisition={"mode": AcqMode.PEAK}), CAPS)
    assert (p.stream_decimation, p.frame_decimation) == (1, 24)


def test_equivalent_time_factor():
    assert plan(make(5e-9, acquisition={"mode": AcqMode.ETS}), CAPS).ets_factor == 50
    assert plan(make(1e-6, acquisition={"mode": AcqMode.ETS}), CAPS).ets_factor == math.ceil(2500 / 240)
    assert plan(make(1e-3, acquisition={"mode": AcqMode.ETS}), CAPS).ets_factor == 1
    assert plan(make(5e-9), CAPS).ets_factor == 1


def test_margin_covers_deskew():
    plain = plan(make(1e-4), CAPS)
    skewed = plan(make(1e-4, ch1={"deskew_s": -1e-5}), CAPS)
    assert skewed.pre_samples - plain.pre_samples in (240, 241)
    assert skewed.record_samples - plain.record_samples in (480, 482)


def test_negative_delay_needs_history_and_is_limited():
    s = make(1e-4, trigger={"delay_s": -0.5})
    p = plan(s, CAPS)
    assert p.delay_s == -0.5 and p.capacity >= 0.5 * 24e6 + p.record_samples
    s.trigger.delay_s = -1000.0
    p = plan(s, CAPS)
    assert -1000 < p.delay_s < -1 and p.notes and p.capacity <= MEMORY_LIMIT
    s.trigger.delay_s = 1000.0  # nothing has to be stored for this
    assert plan(s, CAPS).delay_s == 1000.0


def test_hardware_ac_coupling():
    s = make(channels=2, ch1={"coupling": Coupling.AC})
    assert not plan(s, CAPS).ac_ch1
    s.device.has_ac_mod = True
    p = plan(s, CAPS)
    assert (p.ac_ch1, p.ac_ch2) == (True, False)
    assert p.device_config.ac_ch1


def test_only_hardware_changes_alter_the_device_config():
    base = make(1e-4, 1)
    config = plan(base, CAPS).device_config
    for group, key, value in (
        ("trigger", "level", 1.0),
        ("trigger", "position", 0.1),
        ("ch1", "position_div", 1.0),
        ("ch1", "invert", True),
        ("ch1", "probe", 10.0),
        ("ch2", "volts_per_div", 0.1),  # CH2 is off
        ("timebase", "seconds_per_div", 2e-4),
    ):
        s = make(1e-4, 1, **{group: {key: value}})
        assert plan(s, CAPS).device_config == config, key
    for group, key, value in (
        ("ch1", "volts_per_div", 0.1),
        ("ch2", "enabled", True),
        ("timebase", "seconds_per_div", 1e-2),
    ):
        assert plan(make(1e-4, 1, **{group: {key: value}}), CAPS).device_config != config, key


def test_available_rates():
    rates = available_rates(make(1e-3, 1), CAPS)
    assert rates == tuple(sorted(rates))
    assert {1e3, 20e3, 24e6, 30e6} <= set(rates) and 48e6 not in rates
    assert max(available_rates(make(1e-3, 2), CAPS)) == 15e6
    assert max(available_rates(make(1e-3, 1, device={"stream_mode": "continuous"}), CAPS)) == 24e6
    assert max(available_rates(make(1000.0, 1), CAPS)) == 1e3  # 10 000 s in 16 M samples
    for seconds_per_div in SECONDS_PER_DIV:
        s = make(seconds_per_div, 1)
        for rate in available_rates(s, CAPS):
            s.timebase.sample_rate = rate
            assert plan(s, CAPS).effective_rate == pytest.approx(rate), (seconds_per_div, rate)


@pytest.mark.parametrize("value", [0.0, -1.0, 1e-30, 1e30])
def test_absurd_values_still_give_a_plan(value):
    s = make(1e-3, 2, ch1={"volts_per_div": value}, trigger={"position": value})
    s.acquisition.hires_bits = value
    s.acquisition.mode = AcqMode.HIRES
    s.timebase.record_length = int(max(min(value, 1e9), -5))
    p = plan(s, CAPS)
    assert p.record_samples >= 16 and 0 <= p.pre_samples <= p.record_samples
    assert p.range_ch1 in RANGES
