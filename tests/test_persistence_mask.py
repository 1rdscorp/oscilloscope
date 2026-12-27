# SPDX-License-Identifier: GPL-3.0-or-later
"""Digital phosphor map and mask testing."""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pytest

from scopestudio.core.types import Trace
from scopestudio.dsp import mask as mk
from scopestudio.dsp import persistence as ps

# ------------------------------------------------------------------ persistence


def pixel_map(width=100, height=80, **options):
    """Map whose plot coordinates are pixels; y = 0 is the lower edge."""
    options.setdefault("slew_dimming", 1.0)
    return ps.PersistenceMap(width, height, **options)


def test_horizontal_line_adds_one_per_column():
    m = pixel_map()
    m.add(np.linspace(0, 100, 1001), np.full(1001, 10.5))
    d = m.density
    assert d.shape == (80, 100)
    np.testing.assert_allclose(d[69], 1.0, rtol=1e-6)  # 10.5 from the bottom = row 69 from the top
    assert np.count_nonzero(d) == 100


@pytest.mark.parametrize("n", [2, 7, 60, 100, 350, 20_000])
def test_every_column_receives_the_same_exposure(n):
    """With physical dimming the beam deposits its time: 1 per column whatever the shape."""
    m = pixel_map()
    x = np.linspace(0, 100, n)
    m.add(x, 40 + 35 * np.sin(x * 0.7))
    np.testing.assert_allclose(m.density.sum(axis=0), 1.0, rtol=0.02 if n > 6400 else 1e-5)


def test_steep_edges_are_connected():
    m = pixel_map()
    m.add(np.arange(100) + 0.5, np.where(np.arange(100) < 50, 5.5, 74.5))
    touched = np.any(m.density > 0, axis=1)
    assert touched[5:75].all() and not touched[:5].any() and not touched[75:].any()
    edge = m.density[:, 49:51].sum(axis=1)
    assert np.all(edge[6:74] > 0)


def test_dimming_of_steep_parts():
    x, y = np.array([0.0, 1.0]), np.array([0.5, 79.5])  # one column, all rows
    for exponent, expected in ((1.0, 1 / 80), (0.5, 1 / math.sqrt(80)), (0.0, 1.0)):
        m = pixel_map(1, 80, slew_dimming=exponent)
        m.add(x, y)
        np.testing.assert_allclose(m.density[:, 0], expected, rtol=1e-6)


def test_density_of_noise_inside_a_column_follows_its_distribution():
    m = pixel_map(1, 100)
    y = np.repeat([20.5, 80.5], [900, 100])  # 90 % of the time low, 10 % high
    m.add(np.linspace(0, 1, 1000), y)
    d = m.density[:, 0]
    assert d[79] == pytest.approx(0.9, abs=0.01) and d[19] == pytest.approx(0.1, abs=0.01)


def test_very_dense_data_keeps_a_glitch():
    m = pixel_map()
    y = np.full(1_000_000, 40.5)
    y[654_321] = 70.5
    m.add(np.linspace(0, 100, 1_000_000), y)
    d = m.density
    assert d[9, 65] > 0 and np.count_nonzero(d[9]) == 1
    np.testing.assert_allclose(d.sum(axis=0), 1.0, rtol=0.01)


def test_view_maps_plot_coordinates():
    m = pixel_map()
    m.set_view((-1e-3, 1e-3), (-4.0, 4.0))
    m.add(np.linspace(-1e-3, 1e-3, 500), np.full(500, 2.05))
    assert np.flatnonzero(m.density.sum(axis=1)).tolist() == [19]  # (4 - 2.05) / 8 * 80
    m.set_view((-1e-3, 1e-3), (-4.0, 4.0))
    assert m.traces == 1  # unchanged view keeps the picture
    m.set_view((-1e-3, 1e-3), (-8.0, 8.0))
    assert m.traces == 0 and m.density.max() == 0
    with pytest.raises(ValueError, match="range"):
        m.set_view((1.0, 1.0), (0.0, 1.0))


def test_parts_outside_the_map_are_clipped():
    m = pixel_map()
    x = np.linspace(-200, 300, 5000)
    m.add(x, np.full(5000, 500.0))
    m.add(x, np.full(5000, -0.5))
    m.add(x + 1000, np.full(5000, 40.0))
    assert m.density.max() == 0
    m.add(np.array([50.2, 50.8]), np.array([-1000.0, 1000.0]))
    assert np.count_nonzero(m.density) == 80  # crosses the whole height in column 50


def test_nan_breaks_the_line():
    m = pixel_map()
    y = np.full(101, 40.5)
    y[30:60] = np.nan
    m.add(np.arange(101.0), y)
    assert np.flatnonzero(m.density.sum(axis=0) > 0).tolist() == [*range(29), *range(60, 100)]
    m.clear()
    m.add(np.arange(101.0), np.full(101, np.nan))
    m.add(np.empty(0), np.empty(0))
    m.add(np.arange(101.0), np.full(101, np.inf))
    assert m.density.max() == 0
    with pytest.raises(ValueError, match="same length"):
        m.add(np.arange(3.0), np.arange(4.0))


def test_xy_path_in_any_direction():
    m = pixel_map(200, 200)
    a = np.linspace(0, 2 * np.pi, 400)
    m.add(100 + 80 * np.cos(a), 100 + 80 * np.sin(a))
    row, col = np.nonzero(m.density)
    radius = np.hypot(col + 0.5 - 100, 200 - row - 0.5 - 100)
    assert np.all(np.abs(radius - 80) < 1.5)
    angle = np.arctan2(200 - row - 0.5 - 100, col + 0.5 - 100)
    assert np.max(np.diff(np.sort(angle))) < 0.03  # no gaps
    assert m.density.sum() == pytest.approx(399, rel=1e-3)  # one per segment


def test_decay_and_infinite_mode():
    m = pixel_map(time_constant=0.5)
    line = np.linspace(0, 100, 101), np.full(101, 40.5)
    m.add(*line)
    m.decay(0.5)
    assert m.density.max() == pytest.approx(math.exp(-1))
    m.add(*line)
    assert m.density.max() == pytest.approx(1 + math.exp(-1))
    for _ in range(100):
        m.decay(0.5)
    m.add(*line)  # crosses the point where the internal scale is renewed
    assert m.density.max() == pytest.approx(1.0)
    m.time_constant = math.inf
    m.decay(1e9)
    assert m.density.max() == pytest.approx(1.0)


def test_picture_fades_when_the_signal_stops_but_not_while_it_runs():
    m = pixel_map(time_constant=1.0)
    line = np.linspace(0, 100, 101), np.full(101, 40.5)
    for _ in range(50):
        m.decay(0.05)
        m.add(*line)
    assert m.normalised().max() == pytest.approx(1.0)
    m.decay(1.0)
    assert m.normalised(logarithmic=False).max() == pytest.approx(math.exp(-1), rel=1e-5)
    m.decay(30.0)
    assert m.to_rgba()[..., 3].max() == 0


def test_a_single_glitch_among_ten_thousand_traces_stays_visible():
    m = pixel_map(time_constant=math.inf, slew_dimming=0.5)
    x = np.linspace(0, 100, 101)
    m.add(x, np.full(101, 40.5), weight=10_000)
    m.add(x, np.full(101, 10.5))
    rgba = m.image
    assert rgba[69, 50, 3] > 60 and rgba[39, 50, 3] == 255 and rgba[20, 50, 3] == 0


def test_image_format_and_palettes():
    m = pixel_map(100, 80)
    m.add(np.linspace(0, 100, 101), np.full(101, 40.5))
    for name, table in ps.PALETTES.items():
        assert (
            table.shape == (256, 4) and table.dtype == np.uint8 and table[0, 3] == 0 and table[-1, 3] == 255
        )
        image = m.to_rgba(name)
        assert image.shape == (80, 100, 4) and image.dtype == np.uint8 and image.flags.c_contiguous
        assert tuple(image[39, 5]) == tuple(table[255])
        assert image[0, 0, 3] == 0
    ramp = ps.color_palette("#FFD500")
    assert tuple(ramp[191, :3]) == pytest.approx((255, 213, 0), abs=2)
    np.testing.assert_array_equal(ps.color_palette((255, 213, 0)), ramp)
    m.palette = ramp
    assert tuple(m.image[39, 5]) == tuple(ramp[255])
    m.palette = "unknown"  # falls back to heat
    with pytest.raises(ValueError, match="palette"):
        m.palette = np.zeros((3, 4))
    with pytest.raises(ValueError, match="colour"):
        ps.color_palette("red")


def test_brightness_perceived_increases_monotonically():
    for name in ("heat", "viridis", "green", "gray", "amber"):
        luminance = ps.PALETTES[name][:, :3] @ [0.2126, 0.7152, 0.0722]
        assert np.all(np.diff(luminance) >= -1), name


def test_resize_clears():
    m = pixel_map()
    m.add(np.arange(100.0), np.arange(100.0) * 0.5)
    m.resize(50, 40)
    assert m.density.shape == (40, 50) and m.traces == 0


def test_rasterising_speed():
    """More than 200 traces per second of processor time; about 2000 on a free core."""
    m = ps.PersistenceMap(1000, 640)
    m.set_view((0, 1), (-1, 1))
    x = np.linspace(0, 1, 10_000)
    y = np.sign(np.sin(40 * x)) * 0.8 + np.random.default_rng(0).normal(0, 0.02, 10_000)
    durations = []
    for _ in range(50):
        start = time.thread_time()
        m.add(x, y)
        durations.append(time.thread_time() - start)
    assert np.median(durations) < 1 / 200


# ------------------------------------------------------------------ mask


def wave(y, dt=1e-6, t0=0.0, **more):
    return Trace("CH1", np.asarray(y, dtype=float), dt, t0, **more)


T = np.arange(2000) * 1e-6


def test_tolerance_band_accepts_what_is_inside_and_only_that():
    golden = wave(np.sin(2 * np.pi * 1000 * T))
    m = mk.mask_from_trace(golden, dx=5e-6, dy=0.1)
    assert m.test(golden).passed
    assert m.test(golden).margin >= 0.1
    assert m.test(wave(np.sin(2 * np.pi * 1000 * (T - 5e-6)) + 0.0999)).passed
    assert not m.test(wave(golden.y + 0.14)).passed
    assert not m.test(wave(np.sin(2 * np.pi * 1000 * (T - 30e-6)))).passed


def test_band_equals_brute_force():
    rng = np.random.default_rng(0)
    y = rng.normal(size=300)
    m = mk.mask_from_trace(wave(y), dx=4e-6, dy=0.5)
    padded = np.pad(y, 4, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 9)
    np.testing.assert_allclose(m.upper, windows.max(axis=1) + 0.5)
    np.testing.assert_allclose(m.lower, windows.min(axis=1) - 0.5)


def test_tolerance_in_divisions():
    golden = wave(np.sin(2 * np.pi * 1000 * T))
    a = mk.mask_from_trace(golden, 0.05, 0.2, seconds_per_div=1e-4, units_per_div=0.5)
    b = mk.mask_from_trace(golden, 5e-6, 0.1)
    np.testing.assert_allclose(a.upper, b.upper)
    with pytest.raises(ValueError, match="negative"):
        mk.mask_from_trace(golden, -1, 0)


def test_zero_tolerance_accepts_the_original():
    golden = wave(np.random.default_rng(1).normal(size=5000) * 1e3, t0=-1.23456e-3)
    assert mk.mask_from_trace(golden, 0, 0).test(golden).passed


def test_long_records_are_reduced_without_cutting_into_the_band():
    y = np.random.default_rng(2).normal(size=100_000)
    full = mk.mask_from_trace(wave(y), 1e-6, 0.1, max_points=10**9)
    small = mk.mask_from_trace(wave(y), 1e-6, 0.1, max_points=500)
    assert len(small.t) == 500
    upper, lower = small.limits(full.t)
    assert np.all(upper >= full.upper - 1e-9) and np.all(lower <= full.lower + 1e-9)


def test_failing_ranges_margin_and_position():
    m = mk.mask_from_points([(0, 1), (2e-3, 1)], [(0, -1), (2e-3, -1)])
    y = np.zeros(2000)
    y[100:110] = 1.5
    y[700] = -1.25
    r = m.test(wave(y, t0=1e-9))
    assert not r.passed and r.failed == 11 and r.tested == 2000
    assert r.ranges.tolist() == [[100, 109], [700, 700]]
    np.testing.assert_allclose(r.times, [[100e-6, 109e-6], [700e-6, 700e-6]], atol=2e-9)
    assert r.margin == pytest.approx(-0.5) and 100e-6 <= r.margin_time <= 110e-6
    good = m.test(wave(np.full(2000, 0.75)))
    assert good.margin == pytest.approx(0.25) and good.coverage == pytest.approx(1.0)


def test_ranges_count_from_the_start_of_the_trace():
    m = mk.Mask([0, 1e-4], [1, 1], [-1, -1])
    y = np.zeros(1000)
    y[550] = 2
    r = m.test(wave(y, t0=-500e-6))
    assert r.ranges.tolist() == [[550, 550]] and r.tested == 101
    # Outside the span of the mask nothing is tested.
    y[550], y[10] = 0, 99
    assert m.test(wave(y, t0=-500e-6)).passed


def test_no_common_time_is_not_a_pass():
    m = mk.Mask([0, 1], [1, 1], [-1, -1])
    for trace in (wave(np.zeros(10), t0=100.0), wave([]), wave(np.full(10, np.nan))):
        r = m.test(trace)
        assert not r.valid and not r.passed
    assert not mk.Mask().test(wave(np.zeros(10))).valid


def test_nan_samples_are_skipped():
    m = mk.Mask([0, 1e-3], [1, 1], [-1, -1])
    y = np.zeros(1001)
    y[5] = np.nan
    r = m.test(wave(y))
    assert r.passed and r.tested == 1000


def test_envelope_is_tested_with_its_extremes():
    m = mk.Mask([0, 1e-3], [1, 1], [-1, -1])
    y = np.zeros(100)
    high = y.copy()
    high[40] = 1.2
    assert not m.test(wave(y, y_min=y, y_max=high)).passed
    band = mk.mask_from_trace(wave(y, y_min=y - 0.2, y_max=high), 0, 0)
    assert band.upper.max() == pytest.approx(1.2) and band.lower.min() == pytest.approx(-0.2)


def test_one_sided_and_stepped_limits():
    m = mk.mask_from_points([(0, 1), (1e-3, 1), (1e-3, 3), (2e-3, 3)], [(0, -9), (0.5e-3, -9)])
    upper, lower = m.limits(np.array([0.499e-3, 0.999e-3, 1e-3, 1.001e-3, 1.5e-3]))
    np.testing.assert_allclose(upper, [1, 1, 3, 3, 3])
    assert lower[0] == -9 and np.isneginf(lower[1:]).all()


def test_polygon_catches_edges_between_samples():
    # A narrow keep-out area in the middle of an edge that lies between two samples.
    m = mk.Mask(polygons=[[(100.2e-6, 0.4), (100.8e-6, 0.4), (100.8e-6, 0.6), (100.2e-6, 0.6)]])
    edge = np.where(np.arange(200) <= 100, 0.0, 1.0)
    r = m.test(wave(edge))
    assert not r.passed and r.ranges.tolist() == [[100, 100]]
    assert m.test(wave(np.zeros(200))).passed
    assert math.isnan(r.margin)


def test_polygon_contains_points():
    square = np.array([(0, 0), (2, 0), (2, 2), (0, 2)], dtype=float)
    x, y = np.array([1, 3, 1, -1, 1.99]), np.array([1, 1, 3, 1, 0.01])
    assert mk.points_in_polygon(x, y, square).tolist() == [True, False, False, False, True]
    concave = np.array([(0, 0), (4, 0), (4, 4), (2, 1), (0, 4)], dtype=float)
    assert mk.points_in_polygon(np.array([2.0, 2.0, 0.5]), np.array([0.5, 2.0, 2.0]), concave).tolist() == [
        True,
        False,
        True,
    ]


def test_polygon_and_envelope():
    m = mk.Mask(polygons=[[(9.5e-6, 0.4), (20.5e-6, 0.4), (20.5e-6, 0.6), (9.5e-6, 0.6)]])
    low, high = np.zeros(100), np.ones(100)
    r = m.test(wave(low, y_min=low, y_max=high))
    assert not r.passed and r.ranges.tolist() == [[10, 20]]


def test_statistics():
    m = mk.Mask([0, 1e-3], [1, 1], [-1, -1])
    stats = mk.MaskStatistics()
    for level in (0.0, 0.5, 2.0, 0.0):
        stats.add(m.test(wave(np.full(100, level))))
    stats.add(m.test(wave([])))
    assert (stats.tested, stats.passed, stats.failed, stats.failed_samples) == (4, 3, 1, 100)
    assert stats.fail_rate == 0.25 and stats.worst_margin == pytest.approx(-1.0)
    assert (stats.pass_run, stats.longest_pass_run) == (1, 2)
    stats.reset()
    assert stats.tested == 0 and math.isnan(stats.fail_rate)


def test_json_round_trip():
    m = mk.Mask(
        [0, 1e-6, 1e-6, 3e-6],
        [1, 1, math.inf, 2],
        [-math.inf, 0, 0, 0],
        [[(0, 0), (1, 0), (1, 1)]],
        "my \u00b5 mask",
        "A",
    )
    text = m.to_json()
    json.loads(text, parse_constant=lambda c: pytest.fail(f"{c} is not JSON"))
    back = mk.Mask.from_json(text)
    np.testing.assert_array_equal(back.t, m.t)
    np.testing.assert_array_equal(back.upper, m.upper)
    np.testing.assert_array_equal(back.lower, m.lower)
    np.testing.assert_array_equal(back.polygons[0], m.polygons[0])
    assert (back.name, back.unit) == (m.name, m.unit)


@pytest.mark.parametrize(
    "text",
    ["", "[]", "{}", '{"format": "scopestudio-mask", "version": 99}', '{"format": "scopestudio-mask", "version": 1}',
     '{"format": "scopestudio-mask", "version": 1, "t": [0, 1], "upper": [1], "lower": [0, 0]}',
     '{"format": "scopestudio-mask", "version": 1, "t": ["x", 1], "upper": [1, 1], "lower": [0, 0]}'],
)  # fmt: skip
def test_damaged_files_are_refused(text):
    with pytest.raises(ValueError, match="mask"):
        mk.Mask.from_json(text)


def test_invalid_masks_are_refused():
    for arguments in (
        ([0, 1], [0, 0], [1, 1]),  # upper below lower
        ([1, 0], [1, 1], [0, 0]),  # time runs backwards
        ([0], [1], [0]),
        ([0, 1], [1, math.nan], [0, 0]),
    ):
        with pytest.raises(ValueError):
            mk.Mask(*arguments)
    with pytest.raises(ValueError, match="polygon"):
        mk.Mask(polygons=[[(0, 0), (1, 1)]])


def test_shifted_copy():
    m = mk.Mask([0, 1], [1, 1], [0, 0], [[(0, 0), (1, 0), (1, 1)]]).shifted(2.0, 0.5)
    assert (
        m.t.tolist() == [2, 3] and m.upper.tolist() == [1.5, 1.5] and m.polygons[0][0].tolist() == [2.0, 0.5]
    )


def test_sine_template():
    m = mk.sine_mask(1000.0, 2.0, 1.0, 10.0)
    t = -1e-3 + np.arange(2001) * 1e-6
    ideal = 1 + 2 * np.sin(2 * np.pi * 1000 * t)
    assert m.test(wave(ideal, t0=t[0])).passed
    assert m.test(wave(1 + 2.15 * np.sin(2 * np.pi * 1000 * t), t0=t[0])).passed
    assert not m.test(wave(1 + 2.4 * np.sin(2 * np.pi * 1000 * t), t0=t[0])).passed
    triangle = 1 + 2 * (2 / np.pi) * np.arcsin(np.sin(2 * np.pi * 1000 * t))
    assert not m.test(wave(triangle, t0=t[0])).passed


@pytest.mark.parametrize("amplitude", [2.0, -2.0])
def test_pulse_template(amplitude):
    m = mk.pulse_mask(1e-3, amplitude, 0.5, 10.0, 5e-5)
    t = -0.5e-3 + np.arange(2001) * 1e-6

    def pulse(start, stop, height):
        return wave(
            0.5 + height * np.interp(t, [start - 1e-5, start + 1e-5, stop - 1e-5, stop + 1e-5], [0, 1, 1, 0]),
            t0=t[0],
        )

    assert m.test(pulse(0, 1e-3, amplitude)).passed
    assert m.test(pulse(3e-5, 1.03e-3, amplitude * 1.05)).passed
    assert not m.test(pulse(0, 1.2e-3, amplitude)).passed
    assert not m.test(pulse(2e-4, 1e-3, amplitude)).passed
    assert not m.test(pulse(0, 1e-3, amplitude * 1.2)).passed
    assert not m.test(pulse(0, 1e-3, amplitude * 0.8)).passed
    with pytest.raises(ValueError, match="edge time"):
        mk.pulse_mask(1e-3, edge_time=1e-3)


def test_square_template():
    m = mk.square_mask(1000.0, 1.0, duty=0.3)
    t = -1e-3 + np.arange(2001) * 1e-6

    def square(duty, amplitude=1.0):
        return wave(amplitude * np.where((t * 1000 + 1e-9) % 1.0 < duty, 1.0, -1.0), t0=t[0])

    assert m.test(square(0.3)).passed
    assert m.test(square(0.33, 0.95)).passed
    assert not m.test(square(0.5)).passed
    assert not m.test(square(0.3, 1.2)).passed
    assert not m.test(square(0.3, 0.8)).passed


def test_templates_build_with_their_defaults():
    for template in mk.TEMPLATES.values():
        built = template.build(**{key: default for key, _, default, _ in template.parameters})
        assert built.span[1] > built.span[0] and template.label
        assert mk.Mask.from_json(built.to_json()).span == built.span


def test_eye_mask_is_a_hexagon_around_the_centre():
    (polygon,) = mk.eye_mask(0.4, 0.5, 3.0, 1.0).polygons
    assert polygon.shape == (6, 2)
    assert polygon[:, 0].min() == pytest.approx(0.8) and polygon[:, 0].max() == pytest.approx(1.2)
    assert polygon[:, 1].min() == pytest.approx(1.5) and polygon[:, 1].max() == pytest.approx(2.5)
    with pytest.raises(ValueError, match="fractions"):
        mk.eye_mask(2.0)
