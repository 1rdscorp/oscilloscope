# SPDX-License-Identifier: GPL-3.0-or-later
"""The oscilloscope screen, driven like a user does: with the mouse, the wheel and the keys."""

import itertools
import math
import threading
import time
import xml.etree.ElementTree as ElementTree

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QWheelEvent
from PySide6.QtWidgets import QApplication

from scopestudio.core.types import CursorSettings, DecoderSettings, Frame, Interpolation, RunState, Trace
from scopestudio.decoders.base import Annotation
from scopestudio.device.base import Calibration
from scopestudio.dsp.mask import mask_from_points
from scopestudio.ui import theme
from scopestudio.ui.annotations import AnnotationLanes, Lane, annotation_color, decoder_title
from scopestudio.ui.cursors import Snapper, cursor_table, value_at
from scopestudio.ui.overview import gaps
from scopestudio.ui.scope_items import (
    Canvas,
    ExtremeCache,
    Fonts,
    Same,
    TraceItem,
    TraceStyle,
    Viewport,
    input_limits,
    phosphor_palette,
    shape_trace,
    spread,
    tick_text,
)
from scopestudio.ui.scope_view import CORNERS, Drafts, ScopeArea, failing_columns, tidy
from timing import budget

CTRL, SHIFT = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier
NONE = Qt.KeyboardModifier.NoModifier
LEFT = Qt.MouseButton.LeftButton


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


@pytest.fixture
def area(state, qtbot):
    widget = ScopeArea(state)
    qtbot.addWidget(widget)
    widget.resize(1000, 640)
    widget.show()
    qtbot.waitExposed(widget)
    yield widget
    widget._workers.release()


@pytest.fixture
def show(state, area, qtbot):
    """``show(CH1=array, ...)`` displays a stopped record of one screen, or longer with ``screens``."""
    numbers = itertools.count(1)

    def display(*, screens: float = 1.0, t0: float | None = None, traces=None, **signals):
        width = 10 * state.settings.timebase.seconds_per_div * screens
        made = dict(traces or {})
        for name, y in signals.items():
            y = np.asarray(y, dtype=np.float32)
            dt = width / max(len(y), 1)
            made[name] = Trace(name, y, dt, -width / 2 if t0 is None else t0, lsb=0.04)
        rate = 1 / next(iter(made.values())).dt if made else 1e6
        number = next(numbers)
        state.instrument.show_frame(Frame(number, made, rate, True))
        # The record before may be published once more, so wait for this very one.
        qtbot.waitUntil(lambda: state.latest is not None and state.latest.frame.seq == number, timeout=10_000)
        area.main.repaint()
        return state.latest

    return display


def sine(n=20_000, cycles=10, amplitude=2.0):
    return amplitude * np.sin(2 * np.pi * cycles * np.arange(n) / n)


def mouse(widget, kind, at, buttons=LEFT, modifiers=NONE, button=LEFT):
    at = QPointF(at)
    event = QMouseEvent(kind, at, QPointF(widget.mapToGlobal(at.toPoint())), button, buttons, modifiers)
    QApplication.sendEvent(widget, event)


def press(widget, at, modifiers=NONE):
    mouse(widget, QEvent.Type.MouseButtonPress, at, modifiers=modifiers)


def move(widget, at, modifiers=NONE):
    mouse(widget, QEvent.Type.MouseMove, at, modifiers=modifiers, button=Qt.MouseButton.NoButton)


def release(widget, at, modifiers=NONE):
    mouse(widget, QEvent.Type.MouseButtonRelease, at, Qt.MouseButton.NoButton, modifiers)


def drag(widget, start, stop, modifiers=NONE):
    start, stop = QPointF(start), QPointF(stop)
    press(widget, start, modifiers)
    for share in (0.4, 1.0):
        move(widget, start + (stop - start) * share, modifiers)
        widget.repaint()
    release(widget, stop, modifiers)


def double_click(widget, at):
    press(widget, at)
    release(widget, at)
    mouse(widget, QEvent.Type.MouseButtonDblClick, at)
    release(widget, at)


def wheel(widget, at, steps, modifiers=NONE):
    """Turn the wheel and wait until the gesture is over."""
    at = QPointF(at)
    event = QWheelEvent(
        at, QPointF(widget.mapToGlobal(at.toPoint())), QPoint(), QPoint(0, 120 * steps),
        Qt.MouseButton.NoButton, modifiers, Qt.ScrollPhase.NoScrollPhase, False,
    )  # fmt: skip
    QApplication.sendEvent(widget, event)
    widget.window().drafts.flush()


def colored_pixels(widget, color, rect=None):
    """How many pixels of the widget are close to ``color``."""
    image = widget.grab(rect.toAlignedRect() if rect is not None else widget.rect()).toImage()
    return count_color(image, color)


def count_color(image: QImage, color, tolerance=40):
    image = image.convertToFormat(QImage.Format.Format_RGB32)
    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine(), 1)
    pixels = pixels.reshape(image.height(), -1, 4)[:, : image.width(), :3].astype(np.int16)
    r, g, b = QColor(color).getRgb()[:3]
    return int((np.abs(pixels - (b, g, r)).max(axis=2) < tolerance).sum())


# --------------------------------------------------------------------------------------
# Small functions
# --------------------------------------------------------------------------------------


def test_viewport_maps_there_and_back():
    view = Viewport(50, 20, 400, 300, -1e-3, 3e-3, -2, 2)
    assert view.time(view.x(1.5e-3)) == pytest.approx(1.5e-3)
    assert view.div(view.y(-0.7)) == pytest.approx(-0.7)
    assert (view.y(2), view.y(-2)) == (20, 320)
    double = view.in_device_pixels(1.5)
    assert (double.left, double.top, double.right) == (75, 30, 675)


def test_tick_labels_have_the_digits_that_differ():
    assert [tick_text(v, 1e-3, "s") for v in (-2e-3, 1e-19, 1e-3)] == ["-2 ms", "0 s", "1 ms"]
    assert tick_text(123.45678e-3, 1e-6, "s") == "123.4568 ms"
    assert tick_text(5.2e-3, 2e-4, "s") != tick_text(5.4e-3, 2e-4, "s")


def test_tidy_and_spread():
    assert tidy(0.1234567, 0.01) == 0.12
    assert tidy(math.inf, 1) == math.inf
    placed = spread([100, 100, 101, 300], 20, 0, 320)
    assert placed == [100, 120, 140, 300]
    assert spread([310, 315], 20, 0, 320) == [300, 320]


def test_cache_keys_survive_a_reused_address():
    first = np.zeros(3)
    assert Same(first) == Same(first)
    assert Same(first) != Same(np.zeros(3))


@pytest.mark.parametrize("name", ["heat", "spectral", "#B7791F"])
def test_persistence_palettes_can_be_seen_on_paper(name):
    light, dark = phosphor_palette(name, dark=False), phosphor_palette(name, dark=True)
    assert light.shape == dark.shape == (256, 4)
    assert light[0, 3] == 0 and light[255, 3] == 255
    assert light[255, :3].min() < 128  # not white
    assert dark[255, :3].max() > 200


def test_input_limits_follow_probe_offset_and_inversion(state):
    settings = state.settings.copy().ch1
    settings.probe, settings.user_offset_v = 10.0, 0.1
    trace = Trace("CH1", np.zeros(4), 1e-6, lsb=10 / 24.75)
    low, high = input_limits(trace, settings, Calibration(), 1e6)
    assert (low, high) == (pytest.approx(10 * (-128 / 24.75 + 0.1)), pytest.approx(10 * (127 / 24.75 + 0.1)))
    settings.invert = True
    low, high = input_limits(trace, settings, Calibration(), 1e6)
    assert high == pytest.approx(-10 * (-128 / 24.75 + 0.1))
    trace.lsb = 0.0
    assert input_limits(trace, settings, Calibration(), 1e6) is None


# --------------------------------------------------------------------------------------
# Shapes and pixels
# --------------------------------------------------------------------------------------

VIEW = Viewport(10, 10, 800, 400, 0.0, 1.0)


def item(y, dt, t0=0.0, **extra):
    return TraceItem(
        "CH1", Trace("CH1", np.asarray(y, np.float32), dt, t0, **extra), 1.0, 0.0, QColor("yellow")
    )


def test_no_spike_is_lost_in_a_long_record(qtbot):
    y = np.zeros(4_000_000, np.float32)
    y[[7, 2_345_678, 3_999_999]] = 3.0, -3.0, 2.0
    cache = ExtremeCache()
    trace = item(y, 1 / len(y))
    for _ in range(2):  # at first straight from the samples, later from the reduced copy
        top, bottom = shape_trace(trace, VIEW, TraceStyle(), cache).band
        assert top[0] == pytest.approx(VIEW.y(3) - 0.25, abs=0.01)
        assert bottom[int(800 * 2_345_678 / 4_000_000)] == pytest.approx(VIEW.y(-3) + 0.25, abs=0.01)
        assert top[-1] == pytest.approx(VIEW.y(2) - 0.25, abs=0.01)
        qtbot.waitUntil(lambda: bool(cache._levels), timeout=3000)
    cache.close()


@pytest.mark.parametrize("kind", [Interpolation.SINC, Interpolation.LINEAR])
def test_the_trigger_instant_is_drawn_with_sub_sample_accuracy(kind):
    # Samples every 0.03 of the screen, none at t = 0; the signal crosses zero exactly there.
    t0 = -0.0137
    t = t0 + 0.03 * np.arange(-40, 40)
    view = Viewport(0, 0, 1000, 400, -0.5, 0.5)
    shape = shape_trace(item(np.sin(2 * np.pi * t), 0.03, t[0]), view, TraceStyle(kind), ExtremeCache())
    x, y = shape.line
    crossing = np.interp(0.0, view.div(y)[(x > 450) & (x < 550)], x[(x > 450) & (x < 550)])
    assert crossing == pytest.approx(500, abs=0.6)
    assert shape.dots is not None and shape.dots[0][0] == pytest.approx(view.x(t[40 - 17]), abs=31)


def test_sparse_modes_and_missing_samples():
    y = np.array([0, 1, np.nan, 1, 0, 1, 2, 3], float)
    cache = ExtremeCache()
    step = shape_trace(item(y, 0.125), VIEW, TraceStyle(Interpolation.STEP), cache)
    assert len(step.line[0]) == 16 and np.isnan(step.line[1]).sum() == 2
    dots = shape_trace(item(y, 0.125), VIEW, TraceStyle(Interpolation.DOTS), cache)
    assert dots.line is None and len(dots.dots[0]) == 8
    dense = shape_trace(item(np.zeros(5000), 1 / 5000), VIEW, TraceStyle(Interpolation.DOTS), cache)
    assert dense.band is None and dense.dots is not None
    outside = shape_trace(item(y, 0.001, t0=5.0), VIEW, TraceStyle(), cache)
    assert outside.empty or np.isnan(outside.band[0]).all()


def test_clipped_columns_are_found_at_both_ends():
    y = np.clip(4 * np.sin(2 * np.pi * np.arange(8000) / 8000), -3, 3)
    trace = item(y, 1 / 8000, lsb=0.04, clipped_low=True, clipped_high=True)
    trace.limits = (-3.0, 3.0)
    shape = shape_trace(trace, VIEW, TraceStyle(), ExtremeCache())
    (high, upper), (low, lower) = shape.clipped
    assert upper == VIEW.y(3) and lower == VIEW.y(-3)
    assert high[200] and not high[0] and not high[600] and low[600]


def test_wide_lines_and_dense_noise_are_painted_quickly():
    rng = np.random.default_rng(1)
    canvas = Canvas(820, 420)
    with QPainter(canvas.image) as painter:
        painter.setClipRect(VIEW.rect)
        for y in (sine(800, 3), rng.normal(0, 1.5, 800), rng.normal(0, 1.5, 400_000)):
            canvas.image.fill(QColor("black"))
            shape = shape_trace(item(y, 1 / len(y)), VIEW, TraceStyle(Interpolation.LINEAR), ExtremeCache())
            started = time.thread_time()
            canvas.trace(painter, shape, QColor("yellow"), TraceStyle(Interpolation.LINEAR), VIEW)
            assert time.thread_time() - started < budget(0.1)  # QPainter with a wide pen needs seconds
            columns = (canvas.pixels[10:410, 10:810] & 0xFF0000).any(axis=0)
            assert columns.all()
            assert not (canvas.pixels[:, :9] & 0xFF0000).any()


def test_dots_are_blended_around_their_exact_place():
    canvas = Canvas(820, 420)
    canvas.image.fill(QColor("black"))
    canvas._dots(np.array([100.5]), np.array([50.5]), 2.0, QColor("#FFFFFF"), VIEW)
    red = canvas.pixels >> 16 & 0xFF
    assert red[50, 100] == 255 and red[50, 97] == 0
    assert red[48, 100] == red[52, 100] == red[50, 98] > 0


# --------------------------------------------------------------------------------------
# Every kind of data, theme and size
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", list(Interpolation))
def test_all_curves_and_awkward_data(area, state, show, kind):
    rng = np.random.default_rng(2)
    state.set("display.interpolation", kind)
    broken = sine()
    broken[3000:9000] = np.nan
    for signals in (
        {},
        {"CH1": sine()},
        {"CH1": broken, "CH2": rng.normal(0, 1, 20_000)},
        {"CH1": np.full(500, np.nan), "CH2": [1.0]},
        {"CH1": sine(40, 2), "CH2": np.full(20_000, 1e30)},
    ):
        show(**signals)
        for widget in (area.overview, area.main):
            assert not widget.grab().isNull()


@pytest.mark.parametrize(
    "scenario_name", ["Clipped sine", "Rare glitch", "I2C sensor", "Equivalent-time sampling"]
)
def test_live_scenarios_in_all_themes(area, scenario, state, qapp, scenario_name):
    scenario(scenario_name)
    state.set("timebase.zoom_enabled", True)
    for name in theme.THEMES:
        theme.apply(qapp, name)
        image = area.grab().toImage()
        assert count_color(image, theme.current().screen, 6) > 50_000
        assert count_color(image, theme.trace_color(state.settings, "CH1"), 90) > 300


def test_envelopes_and_roll_mode(area, scenario, state, qtbot):
    scenario("Music")
    qtbot.waitUntil(lambda: state.latest.frame.roll, timeout=5000)
    assert not area.main.grab().isNull()
    names = [m.name for m in area.main.screen_painter.markers(area.scene("main"), layout_of(area.main))]
    assert names == ["zero:CH1"]  # nothing triggers in roll mode
    state.set_many({"timebase.roll": "off", "timebase.seconds_per_div": 1e-3, "acquisition.mode": "peak"})
    qtbot.waitUntil(lambda: state.latest.frame.traces["CH1"].y_min is not None, timeout=5000)
    area.main.repaint()


def layout_of(view):
    return view.geometry_of(view.scene())


def test_five_million_samples_pan_and_zoom(area, state, show, qtbot):
    show(CH1=sine(5_000_000, 5000), screens=5)
    qtbot.waitUntil(lambda: bool(area.extremes._levels), timeout=5000)
    at = area.main.viewport().rect.center()
    drag(area.main, at, at - QPointF(200, 0))
    assert area.main_window()[0] > -5e-3
    for steps in (3, 3, -6):
        wheel(area.main, at, steps)
        area.main.repaint()


def test_small_window_and_large_font(area, show, qapp):
    show(CH1=sine())
    font = qapp.font()
    large = qapp.font()
    large.setPointSizeF(font.pointSizeF() * 1.5)
    try:
        qapp.setFont(large)
        area.resize(420, 300)
        area.grab()
        assert area.main.viewport().height > 60
    finally:
        qapp.setFont(font)


# --------------------------------------------------------------------------------------
# Markers
# --------------------------------------------------------------------------------------


def test_drag_and_reset_zero_marker(area, state):
    view = area.main.viewport()
    start = area.main.handle_position("zero:CH2")
    drag(area.main, start, start - QPointF(0, 2 * view.pixels_per_div))
    assert state.settings.ch2.position_div == pytest.approx(2.0, abs=0.02)
    assert area.active_channel == "CH2"
    start = area.main.handle_position("zero:CH2")
    drag(area.main, start, start + QPointF(0, 0.6 * view.pixels_per_div), CTRL)
    assert state.settings.ch2.position_div == 1.5  # half divisions
    double_click(area.main, area.main.handle_position("zero:CH2"))
    assert state.settings.ch2.position_div == 0.0


def test_math_and_reference_markers(area, state, show):
    show(CH1=sine())
    state.instrument.store_reference("REF1", state.latest.frame["CH1"])
    state.set_many({"math.1.enabled": True, "math.1.expression": "CH1*2"})
    for key, path in (("MATH2", "math.1.position_div"), ("REF1", "references.0.position_div")):
        start = area.main.handle_position("zero:" + key)
        drag(area.main, start, start + QPointF(0, area.main.viewport().pixels_per_div))
        assert state.get(path) == pytest.approx(-1.0, abs=0.4)
        area.step_vertical(1)
        area.drafts.flush()
        assert state.get(path.replace("position_div", "units_per_div")) > 0


def test_trigger_level_to_the_middle(area, state, show, scenario, qtbot):
    scenario("UART 115200")
    qtbot.waitUntil(lambda: 3 < np.ptp(state.latest.frame["CH1"].y) < 4, timeout=5000)
    area.trigger_level_to_half()
    assert state.settings.trigger.level == pytest.approx(1.65, abs=0.2)
    state.set("trigger.type", "runt")
    area.trigger_level_to_half()
    assert state.settings.trigger.level > 2 and 0.5 < state.settings.trigger.level2 < 1.2
    messages = []
    state.message.connect(lambda text, _ms: messages.append(text))
    state.set("trigger.source", "MATH3")
    area.trigger_level_to_half()
    assert "no waveform of MATH3" in messages[-1]


def test_trigger_to_center_takes_the_delay_back(area, state):
    state.set_many({"trigger.position": 0.1, "trigger.delay_s": 2e-3})
    area.trigger_to_center()
    assert (state.settings.trigger.position, state.settings.trigger.delay_s) == (0.5, 0.0)


def test_trigger_level_respects_probe_position_and_coupling(area, state, show):
    state.set_many({"ch1.probe": 10.0, "ch1.position_div": -1.0})
    start = area.main.handle_position("level")
    drag(area.main, start, start - QPointF(0, 1.5 * area.main.viewport().pixels_per_div))
    assert state.settings.trigger.level == pytest.approx(15.0, abs=0.2)
    # With AC coupling the level counts from the mean of the signal.
    show(CH1=sine() + 5.0)
    state.set_many({"trigger.coupling": "AC", "trigger.level": 0.0, "ch1.position_div": 0.0})
    row = area.main.handle_position("level").y()
    assert area.main.viewport().div(row) == pytest.approx(0.5, abs=0.05)


def test_two_levels_and_pattern_levels(area, state):
    state.set_many({"trigger.type": "runt", "trigger.level": 1.0, "trigger.level2": -1.0})
    start = area.main.handle_position("level2")
    drag(area.main, start, start - QPointF(0, area.main.viewport().pixels_per_div))
    assert state.settings.trigger.level2 == pytest.approx(0.0, abs=0.02)
    assert state.settings.trigger.level == 1.0
    state.set_many({"trigger.type": "pattern", "trigger.pattern_ch2": "H"})
    with pytest.raises(KeyError):
        area.main.handle_position("level_ch1")
    start = area.main.handle_position("level_ch2")
    drag(area.main, start, start - QPointF(0, area.main.viewport().pixels_per_div))
    assert state.settings.trigger.level_ch2 == pytest.approx(1.0, abs=0.02)
    state.set("trigger.type", "video")
    with pytest.raises(KeyError):
        area.main.handle_position("level")


def test_level_off_the_screen_stays_reachable(area, state):
    state.set("trigger.level", 50.0)
    at = area.main.handle_position("level")
    assert area.main.rect().contains(at.toPoint())
    drag(area.main, at, area.main.viewport().rect.center() + QPointF(400, 0))
    assert abs(state.settings.trigger.level) < 0.1


def test_level_double_click_takes_the_middle_of_the_signal(area, state, show):
    show(CH1=np.sign(sine()) + 1.0)
    double_click(area.main, area.main.handle_position("level"))
    assert state.settings.trigger.level == pytest.approx(1.0, abs=0.05)


def test_changed_level_shows_its_line_for_a_moment(area, state):
    state.set("trigger.level", 1.0)
    assert area.main._flash == "level"
    area.main._end_flash()
    assert area.main._flash == ""


def test_trigger_position(area, state, scenario):
    scenario("RC low pass")
    view = area.main.viewport()
    start = area.main.handle_position("position")
    drag(area.main, start, start - QPointF(0.3 * view.width, 0))
    assert state.settings.trigger.position == pytest.approx(0.2, abs=0.005)
    at = view.rect.center() + QPointF(0, 100)
    drag(area.main, at, at + QPointF(0.1 * view.width, 0))  # background
    assert state.settings.trigger.position == pytest.approx(0.3, abs=0.01)
    double_click(area.main, area.main.handle_position("position"))
    assert state.settings.trigger.position == 0.5
    state.set("trigger.delay_s", 1e-4)
    area.main.repaint()
    assert area.main.viewport().time(area.main.handle_position("event").x()) == pytest.approx(-1e-4, abs=1e-5)


# --------------------------------------------------------------------------------------
# Moving and zooming
# --------------------------------------------------------------------------------------


def test_wheel_changes_scales(area, state):
    at = area.main.viewport().rect.center()
    wheel(area.main, at, 1)
    assert state.settings.timebase.seconds_per_div == 5e-4  # away from the user = closer look
    wheel(area.main, at, -1)
    assert state.settings.timebase.seconds_per_div == 1e-3
    area.active_channel = "CH2"
    wheel(area.main, at, 1, CTRL)
    assert state.settings.ch2.volts_per_div == 0.5 and state.settings.ch1.volts_per_div == 1.0


def test_wheel_keeps_the_instant_under_the_pointer_when_stopped(area, show):
    show(CH1=sine(100_000), screens=4)
    at = area.main.viewport().rect.center() + QPointF(250, 0)
    before = area.main.viewport().time(at.x())
    for steps in (2, 1, -1):
        wheel(area.main, at, steps)
        assert area.main.viewport().time(at.x()) == pytest.approx(before, rel=1e-6)


def test_pan_through_a_stopped_record(area, state, show):
    show(CH1=sine(100_000), screens=10)
    view = area.main.viewport()
    at = view.rect.center() + QPointF(0, 120)
    drag(area.main, at, at - QPointF(view.width / 2, 0))
    assert area.main_window()[0] == pytest.approx(0.0, abs=2e-5)
    assert area.view_moved and state.settings.trigger.position == 0.5
    for _ in range(20):
        drag(area.main, at, at - QPointF(view.width / 2, 0))
    assert area.main_window()[0] == pytest.approx(50e-3 - 5e-3, abs=1e-4)  # half a screen beyond the end
    double_click(area.main, at)
    assert not area.view_moved
    wheel(area.main, at, -2, SHIFT)
    assert area.main_window()[0] == pytest.approx(-5e-3 + 1e-3)
    area.main.setFocus()


def test_running_returns_to_the_trigger(area, state, show, qtbot):
    show(CH1=sine(100_000), screens=10)
    area.center_on(20e-3)
    assert area.view_moved
    state.instrument.run()
    qtbot.waitUntil(lambda: not area.view_moved, timeout=3000)


def test_zoom_rectangle_opens_the_zoom_view(area, state, show):
    show(CH1=sine())
    view = area.main.viewport()
    start = QPointF(view.x(1e-3), view.y(2))
    drag(area.main, start, QPointF(view.x(2e-3), view.y(0)), SHIFT)
    timebase = state.settings.timebase
    assert timebase.zoom_enabled and area.zoom.isVisible()
    assert timebase.zoom_seconds_per_div == pytest.approx(1e-4, rel=0.02)
    assert timebase.zoom_center == pytest.approx(1.5e-3, rel=0.01)
    assert area.zoom_divs == (pytest.approx(0, abs=0.02), pytest.approx(2, abs=0.02))
    # A flat rectangle stands for the full height.
    view = area.main.viewport()
    drag(area.main, QPointF(view.x(-4e-3), view.y(2)), QPointF(view.x(-3e-3), view.y(2) + 3), SHIFT)
    assert area.zoom_divs == (-4, 4)


def test_zoom_view_navigation(area, state, show):
    show(CH1=sine(200_000), screens=5)
    state.set_many(
        {"timebase.zoom_enabled": True, "timebase.zoom_seconds_per_div": 1e-4, "timebase.zoom_center": 1e-3}
    )
    view = area.zoom.viewport()
    assert view.duration == pytest.approx(1e-3)
    at = view.rect.center() + QPointF(200, 0)
    before = view.time(at.x())
    wheel(area.zoom, at, 1)
    assert state.settings.timebase.zoom_seconds_per_div == 5e-5
    assert area.zoom.viewport().time(at.x()) == pytest.approx(before, abs=1e-7)
    wheel(area.zoom, at, 2, CTRL)
    assert area.zoom_divs[1] - area.zoom_divs[0] == pytest.approx(1.6)
    center = state.settings.timebase.zoom_center
    drag(area.zoom, at, at - QPointF(view.width / 2, 0))
    assert state.settings.timebase.zoom_center == pytest.approx(center + 2.5e-4, rel=0.02)
    double_click(area.zoom, at)
    assert area.zoom_divs == (-4, 4) and state.settings.timebase.zoom_center == 0.0
    # Leaving the main view takes it along.
    area.set_zoom_center(20e-3)
    assert area.main_window()[1] >= 20e-3


def test_zoom_range_in_the_main_view(area, state, show):
    show(CH1=sine())
    state.set_many(
        {"timebase.zoom_enabled": True, "timebase.zoom_seconds_per_div": 2e-4, "timebase.zoom_center": 0.0}
    )
    view = area.main.viewport()
    drag(
        area.main,
        area.main.handle_position("zoom:move") + QPointF(0, 60),
        view.rect.center() + QPointF(view.width / 10, 60),
    )
    assert state.settings.timebase.zoom_center == pytest.approx(1e-3, rel=0.03)
    start = area.main.handle_position("zoom:right")
    drag(area.main, start, start + QPointF(view.width / 10, 0))
    assert state.settings.timebase.zoom_seconds_per_div == pytest.approx(3e-4, rel=0.03)
    assert area.zoom_window()[0] == pytest.approx(0.0, abs=5e-5)


def test_zoom_starts_with_a_useful_range(area, state, show):
    state.set("timebase.seconds_per_div", 1e-6)
    show(CH1=sine())
    area.toggle_zoom()
    a, b = area.zoom_window()
    t0, t1 = area.main_window()
    assert t0 <= a < b <= t1 and b - a == pytest.approx((t1 - t0) / 10)
    # A range that somebody chose for this record stays, and the main view follows.
    area.toggle_zoom()
    show(CH1=sine(), screens=20)
    state.set_many(
        {"timebase.zoom_enabled": True, "timebase.zoom_center": 8e-5, "timebase.zoom_seconds_per_div": 1e-7}
    )
    assert state.settings.timebase.zoom_center == 8e-5
    assert area.main_window()[1] >= 8e-5


def test_zoom_slides_into_the_record_when_it_opens(area, state, show):
    show(CH1=sine())
    state.set_many({"timebase.zoom_seconds_per_div": 5e-4, "timebase.zoom_center": -4e-3})
    area.toggle_zoom()
    a, b = area.zoom_window()
    assert a == pytest.approx(-5e-3, rel=1e-3) and b - a == pytest.approx(5e-3)


def test_zoom_stays_inside_when_the_timebase_changes(area, state, show):
    show(CH1=sine())
    state.set("timebase.zoom_enabled", True)
    for scale in (1e-5, 1e-3, 1e-6):
        state.set("timebase.seconds_per_div", scale)
        (a, b), (t0, t1) = area.zoom_window(), area.main_window()
        assert b - a < t1 - t0 and a < t1 and b > t0


def test_a_lost_release_ends_the_drag(area, state):
    start = area.main.handle_position("zero:CH1")
    press(area.main, start)
    move(area.main, start - QPointF(0, 60))
    level = state.settings.ch1.position_div
    mouse(area.main, QEvent.Type.MouseMove, QPointF(300, 300), Qt.MouseButton.NoButton)
    assert area.main._drag is None and state.settings.ch1.position_div == pytest.approx(level, abs=1.0)
    assert level > 0


def test_escape_and_page_keys(area, show, qtbot):
    show(CH1=sine(100_000), screens=10)
    at = area.main.viewport().rect.center()
    press(area.main, at, SHIFT)
    move(area.main, at + QPointF(80, 80), SHIFT)
    qtbot.keyClick(area.main, Qt.Key.Key_Escape)
    release(area.main, at + QPointF(80, 80))
    assert not area.settings.timebase.zoom_enabled
    qtbot.keyClick(area.main, Qt.Key.Key_PageDown)
    assert area.main_window()[0] == pytest.approx(3e-3)
    qtbot.keyClick(area.main, Qt.Key.Key_Home)
    assert not area.view_moved


# --------------------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------------------


def test_overview_moves_resizes_and_shows_everything(area, state, show):
    show(CH1=sine(100_000), screens=10)
    strip = area.overview
    box, view = strip.window_rect(), strip.view()
    assert view.t_start == pytest.approx(-50e-3) and box.width() == pytest.approx(view.width / 10, abs=1)
    drag(strip, box.center(), box.center() + QPointF(view.width / 4, 0))
    assert sum(area.main_window()) / 2 == pytest.approx(25e-3, rel=0.02)
    box = strip.window_rect()
    drag(strip, QPointF(box.right(), 20), QPointF(box.right() + view.width / 10, 20))
    assert state.settings.timebase.seconds_per_div == pytest.approx(2e-3, rel=0.03)
    assert area.main_window()[0] == pytest.approx(20e-3, rel=0.03)
    press(strip, QPointF(view.x(-30e-3), 20))  # beside the window: jump there
    release(strip, QPointF(view.x(-30e-3), 20))
    assert sum(area.main_window()) / 2 == pytest.approx(-30e-3, rel=0.03)
    double_click(strip, QPointF(view.x(40e-3), 20))
    t0, t1 = area.main_window()
    assert t0 <= -49.9e-3 and t1 >= 49.9e-3


def test_overview_marks_gaps_and_clipping(area, state, show):
    y = np.clip(sine(50_000, 5, 8.0), -5, 5)
    y[20_000:25_000] = np.nan
    trace = Trace("CH1", y.astype(np.float32), 1e-2 / 50_000, -5e-3, lsb=0.04, clipped_high=True)
    show(traces={"CH1": trace})
    (start, stop), *rest = gaps(trace)
    assert not rest and stop - start == pytest.approx(1e-3)
    colors = theme.current()
    assert colored_pixels(area.overview, colors.error) > 100
    assert colored_pixels(area.overview, colors.warn, None) > 50
    assert gaps(Trace("CH1", np.zeros(10), 1.0)) == []


# --------------------------------------------------------------------------------------
# Cursors
# --------------------------------------------------------------------------------------


def test_cursor_table_values():
    t = np.arange(1000) * 1e-6
    traces = {"CH1": Trace("CH1", 1000 * t, 1e-6), "CH2": Trace("CH2", np.ones(1000), 1e-6, unit="A")}
    rows = cursor_table(CursorSettings("time", "CH1", 1e-4, 3e-4), traces)
    assert [r.delta for r in rows] == ["200.0 µs", "5.000 kHz", "200.0 mV", "0.000 A"]
    track = cursor_table(CursorSettings("track", "CH1", 1e-4, 3e-4), traces)
    assert (track[2].first, track[2].second) == ("100.0 mV", "300.0 mV")
    assert track[-1].delta == "1.000 kV/s" and len(track) == 4
    both = cursor_table(CursorSettings("both", "CH1", 0.0, 0.0, -1.0, 2.0), traces)
    assert both[1].delta == "---" and both[2].delta == "3.000 V" and both[3].delta == "---"
    assert cursor_table(CursorSettings("off"), traces) == []
    assert cursor_table(CursorSettings("track", "MATH1"), traces)[2].first == "off"
    assert math.isnan(value_at(traces["CH1"], 1.0))
    assert value_at(traces["CH1"], 1.7e-6, Interpolation.STEP) == pytest.approx(1e-3)


def test_snapping():
    y = np.sign(np.sin(2 * np.pi * np.arange(10_000) / 1000 + 1e-9)) * 2 + 1
    snap = Snapper(Trace("CH1", y.astype(np.float32), 1e-6))
    assert snap.time(1.49e-3, 5e-5) == pytest.approx(1.5e-3, abs=1.1e-6)
    assert snap.time(1.25e-3, 5e-5) == 1.25e-3
    assert snap.level(2.9, 0.2) == pytest.approx(3.0, abs=0.05)
    assert snap.level(2.0, 0.2) == 2.0
    assert Snapper(Trace("CH1", np.zeros(100), 1e-6)).time(5e-5, 1e-5) == 5e-5


def test_drag_cursors(area, state, show):
    show(CH1=np.sign(sine()))
    state.set("cursors.mode", "both")
    view = area.main.viewport()
    t1 = state.settings.cursors.t1
    start = area.main.handle_position("t1")
    drag(area.main, start, start + QPointF(view.width / 10, 0))
    assert state.settings.cursors.t1 == pytest.approx(t1 + 1e-3, abs=2e-5)
    start = area.main.handle_position("y2")
    drag(area.main, start, start - QPointF(0, view.pixels_per_div))
    assert state.settings.cursors.y2 == pytest.approx(2.0, abs=0.02)
    # Shift moves both and keeps their distance.
    before = state.settings.cursors
    start = area.main.handle_position("t2")
    drag(area.main, start, start - QPointF(view.width / 20, 0), SHIFT)
    after = state.settings.cursors
    assert after.t2 - after.t1 == pytest.approx(before.t2 - before.t1)
    assert after.t2 < before.t2
    # Ctrl finds the edge at t = 0.
    drag(
        area.main, area.main.handle_position("t1"), QPointF(view.x(0) + 9, view.rect.center().y() + 31), CTRL
    )
    assert state.settings.cursors.t1 == pytest.approx(0.0, abs=2e-6)


def test_cursors_come_into_view_when_switched_on(area, state, show):
    state.set_many({"timebase.seconds_per_div": 1e-6, "ch1.volts_per_div": 0.05})
    show(CH1=sine())
    state.set("cursors.mode", "both")
    cursors, (t0, t1) = state.settings.cursors, area.main_window()
    assert t0 < cursors.t1 < cursors.t2 < t1
    assert -0.2 < cursors.y1 < cursors.y2 < 0.2
    double_click(area.main, area.main.handle_position("t1"))
    assert state.settings.cursors.t1 == cursors.t1


def test_track_mode_and_readout_corner(area, state, show):
    show(CH1=sine(), CH2=sine(20_000, 3))
    state.set("cursors.mode", "track")
    box = area.main._readout_box(area.main.scene(), layout_of(area.main))
    assert box.left() > area.main.viewport().rect.center().x()
    drag(area.main, box.center(), area.main.viewport().rect.bottomLeft() + QPointF(100, -60))
    assert area.scene("main").corner == "bottom-left" == state.preferences.value("scope/cursor_corner")
    area.set_readout_corner("nonsense")
    assert area.scene("main").corner == CORNERS[0]


# --------------------------------------------------------------------------------------
# Texts, mask, lanes
# --------------------------------------------------------------------------------------


def test_messages_tell_what_to_do(area, state, show, qtbot):
    assert area.message(area.scene("main"))[0] == "Ready"
    area.main.grab()
    show(CH1=sine())
    assert area.message(area.scene("main")) is None
    assert area.notes(area.scene("main"), "main")[0][0] == "Stopped"
    state.set_many({"ch1.enabled": False, "ch2.enabled": False})
    assert "switch a channel on" in area.message(area.scene("main"))[1]
    state.set_many({"ch1.enabled": True})
    with qtbot.waitSignal(state.device_changed):
        state.instrument.disconnect()
    assert "No signal source" in [text for text, _ in area.notes(area.scene("main"), "main")]
    state.latest = None
    assert area.message(area.scene("main"))[0] == "No signal source"
    area.main.grab()


def test_waiting_for_trigger_appears_after_a_moment(area, state, qtbot):
    state.set_many({"trigger.mode": "normal", "trigger.level": 4.9})
    state.instrument.run()
    qtbot.waitUntil(lambda: state.state is RunState.ARMED, timeout=3000)
    qtbot.waitUntil(
        lambda: any("Waiting for trigger" in text for text, _ in area.notes(area.scene("main"), "main")),
        timeout=3000,
    )


def test_mask_zones_and_failures(area, state, show):
    state.instrument.set_mask(mask_from_points([(-4e-3, 1.0), (4e-3, 1.0)], [(-4e-3, -3.0), (4e-3, -3.0)]))
    state.set_many({"mask.enabled": True, "mask.source": "CH1"})
    show(CH1=sine(20_000, 2))
    scene = area.scene("main")
    failed = failing_columns(scene, layout_of(area.main).view)
    assert failed.any() and not failed.all()
    assert any("Mask violated in 2 places" in text for text, _ in area.notes(scene, "main"))
    assert colored_pixels(area.main, theme.current().error) > 500
    show(CH1=sine(20_000, 2, 0.5))
    assert failing_columns(area.scene("main"), layout_of(area.main).view) is None
    assert any("Mask passed" in text for text, _ in area.notes(area.scene("main"), "main"))


def test_measurement_strip(area, state, show):
    from scopestudio.core.types import MeasurementRequest

    show(CH1=sine())
    height = area.main.viewport().height
    kinds = ("vpp", "freq", "vrms", "vmean", "vmax", "vmin", "period", "rise_time", "fall_time", "duty_pos")
    state.set("measurements", [MeasurementRequest(kind) for kind in kinds])
    assert layout_of(area.main).strip_rows == 2
    assert area.main.viewport().height < height
    area.main.grab()
    state.set("display.show_measurements", False)
    assert area.main.viewport().height == height


def test_decoder_lanes(area, scenario, state):
    scenario("I2C sensor")
    lanes = area.main.screen_painter.lanes
    area.main.repaint()
    assert [lane.row for lane in lanes.lanes][:3] == ["bits", "data", "frame"]
    layout = layout_of(area.main)
    transfer = next(a for a in lanes.lanes[2].items if a.t_start > 0)
    x = layout.view.x(0.5 * (transfer.t_start + transfer.t_stop))
    at = QPointF(x, layout.lanes_top + 2.5 * lanes._pitch)
    assert lanes.at(at) is transfer
    assert lanes.at(QPointF(x, 10)) is None
    # A double-click looks at it closely.
    state.instrument.stop()
    double_click(area.main, at)
    assert state.settings.timebase.zoom_enabled
    a, b = area.zoom_window()
    assert a < transfer.t_start and b > transfer.t_stop
    area.zoom.grab()


def test_lanes_without_annotations_say_why(area, state, show):
    show(CH1=np.zeros(1000))
    lanes = area.main.screen_painter.lanes
    state.set("decoders", [DecoderSettings(protocol="uart", sources={"tx": "CH1"}, label="Console")])
    lanes.update(state.latest, state.settings.decoders)
    assert lanes.lanes[0].message == "Nothing decoded in this record" and lanes.lanes[0].title == "Console"
    assert decoder_title(DecoderSettings(protocol="i2c")) == "I²C"
    area.main.grab()


def test_a_hundred_thousand_annotations(area):
    n = 100_000
    kinds = [
        Annotation(i * 1e-7, (i + 0.9) * 1e-7, "data", f"0x{i % 256:02X}", error=i == 50_000)
        for i in range(n)
    ]
    lanes, fonts, colors = AnnotationLanes(), Fonts(), theme.current()
    lanes.lanes = [Lane(0, "Bus", "data", kinds)]
    height = lanes.choose(fonts, 400)
    image = QImage(1000, 40, QImage.Format.Format_RGB32)
    with QPainter(image) as painter:
        for t0, t1 in ((0, 1e-2), (0, 1e-4), (4.99e-3, 5.01e-3), (1, 2)):
            image.fill(QColor(colors.screen))
            started = time.thread_time()
            lanes.draw(painter, Viewport(80, 0, 900, 1, t0, t1), 4, fonts, colors)
            assert time.thread_time() - started < budget(0.05)
            if t0 < 1:
                assert count_color(image, colors.error, 60) > 0 or t1 == 1e-4  # an error is never merged away
    assert height > 10
    assert annotation_color(Annotation(0, 1, "data", "", detail={"color": "#102030"}), colors) == QColor(
        "#102030"
    )


def test_tool_tips_and_pointer_readout(area, state, show):
    show(CH1=sine())
    assert "Trigger level" in area.main.handle_at(area.main.handle_position("level"))[1]
    at = area.main.viewport().rect.center() + QPointF(37, 40)
    move(area.main, at)
    before = area.main.grab().toImage()
    QApplication.sendEvent(area.main, QEvent(QEvent.Type.Leave))
    assert before != area.main.grab().toImage()


def test_click_on_a_trace_makes_it_active(area, state, show, qtbot):
    show(CH1=np.full(20_000, 2.0), CH2=np.full(20_000, -2.0))
    view = area.main.viewport()
    at = QPointF(view.rect.center().x() + 40, view.y(-2))
    with qtbot.waitSignal(area.active_channel_changed) as signal:
        press(area.main, at)
        release(area.main, at)
    assert signal.args == ["CH2"] and area.active_channel == "CH2"
    state.set("ch2.enabled", False)
    assert area.active_channel == "CH1"


# --------------------------------------------------------------------------------------
# Persistence, drafts, menu, images
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("mode", "roughly"), [("phosphor", 1), ("infinite", 1)])
def test_persistence(area, state, scenario, qtbot, mode, roughly):
    scenario("RC low pass")
    state.set("display.persistence", mode)
    maps = 2 if mode == "phosphor" else roughly  # a map per channel, or one for all
    qtbot.waitUntil(lambda: len(area.main.phosphor.images) == maps, timeout=5000)
    old = area.main.phosphor.images[0]
    area.main.repaint()
    state.set("ch1.volts_per_div", 2.0)
    area.main.repaint()
    assert all(image is not old for image in area.main.phosphor.images)
    qtbot.waitUntil(lambda: len(area.main.phosphor.images) == maps, timeout=5000)
    area.clear_persistence()
    area.main.repaint()
    state.set("display.persistence", "off")
    qtbot.waitUntil(lambda: not any(t.name == "phosphor" for t in threading.enumerate()), timeout=3000)
    assert area.main.phosphor.images == []


def test_slow_instruments_get_the_result_of_a_gesture_only(state, qtbot):
    drafts, calls = Drafts(state), []
    original = state.set_many

    def slow(changes):
        calls.append(changes)
        time.sleep(0.03)
        original(changes)

    state.set_many = slow
    drafts.put({"ch1.position_div": 0.1})
    for i in range(5):
        drafts.put({"ch1.position_div": 0.2 + i / 10})
        assert drafts.settings.ch1.position_div == 0.2 + i / 10  # the picture follows at once
    assert len(calls) == 1 and state.settings.ch1.position_div == 0.1
    qtbot.waitUntil(lambda: state.settings.ch1.position_div > 0.5, timeout=2000)
    assert len(calls) == 2 and drafts.settings is state.settings


def test_context_menu(area, state, show):
    show(CH1=sine())
    view = area.main.viewport()
    menu = area.context_menu(area.main, QPointF(view.x(1e-3), view.y(1.0)))
    entries = {}

    def collect(m):
        for action in m.actions():
            assert action.isSeparator() or action.menu() or action.toolTip()
            entries[action.text()] = action
            if action.menu():
                collect(action.menu())

    collect(menu)
    entries["Trigger level"].trigger()
    assert state.settings.trigger.level == pytest.approx(1.0, abs=0.02)
    entries["Cursor 1"].trigger()
    assert state.settings.cursors.mode == "time"
    assert state.settings.cursors.t1 == pytest.approx(1e-3, rel=0.01)
    entries["Infinite"].trigger()
    entries["Marks"].trigger()
    entries["Axis labels"].trigger()
    assert (state.settings.display.persistence, state.settings.display.grid) == ("infinite", "half")
    assert area.main.viewport().left < view.left
    entries["REF2"].trigger()
    assert "REF2" in state.instrument.references and state.settings.references[1].units_per_div == 1.0
    entries["Copy image"].trigger()
    assert QApplication.clipboard().image().width() == 1920
    entries["Zoom view"].trigger()
    assert state.settings.timebase.zoom_enabled


def test_pictures(area, state, scenario, tmp_path):
    scenario("I2C sensor")
    state.set_many({"timebase.zoom_enabled": True, "cursors.mode": "time"})
    image = area.render_image(1000, 700, "print", scale=1.5)
    assert (image.width(), image.height(), image.devicePixelRatio()) == (1500, 1050, 1.0)
    assert QColor(image.pixel(image.width() - 2, 2)).name().upper() == theme.THEMES["print"].window
    assert theme.current().name == "dark"  # the screen keeps its theme
    path = tmp_path / "screen.svg"
    area.render_svg(path, theme_name="light")
    root = ElementTree.parse(path).getroot()
    assert root.get("viewBox") == "0 0 1280 800"
    texts = " ".join("".join(node.itertext()) for node in root.iter() if node.tag.endswith("text"))
    assert "CH1 2 V/div DC +1 div" in texts and "Trigger: Edge CH2 falling" in texts
    with pytest.raises(OSError):
        area.render_svg(tmp_path / "missing" / "screen.svg")


def test_an_error_while_painting_is_harmless(area, show, monkeypatch):
    """A painter that stays open when its picture is freed would crash the program."""
    from scopestudio.ui import scope_view

    show(CH1=sine())

    def broken(*_):
        raise ValueError("cannot draw")

    monkeypatch.setattr(scope_view, "shape_trace", broken)
    for size in (900, 800, 700):
        area.resize(size, 500)
        with pytest.raises(ValueError):
            area.render_image(size, 500)
        with pytest.raises(ValueError):
            area.main.repaint()
    monkeypatch.undo()
    assert not area.render_image(700, 500).isNull()


def test_picture_without_data(area, state):
    assert not area.render_image(640, 400).isNull()


def test_nothing_is_left_running(state, qtbot):
    widget = ScopeArea(state)
    widget.show()
    state.set("display.persistence", "phosphor")
    state.instrument.run()
    qtbot.waitUntil(lambda: bool(widget.main.phosphor.images), timeout=5000)
    taps = len(state.instrument.engine._frame_taps)
    widget.deleteLater()
    qtbot.waitUntil(lambda: len(state.instrument.engine._frame_taps) == taps - 1, timeout=3000)
    qtbot.waitUntil(lambda: not any(t.name == "phosphor" for t in threading.enumerate()), timeout=3000)
