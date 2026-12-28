# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the findings of the second review about the screen."""

import re

import numpy as np
import pytest
import test_scope_view as screen_tests
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer
from test_scope_view import SHIFT, count_color, double_click, drag, layout_of, move, sine, wheel

from scopestudio.core.types import MeasurementRequest, RunState, Trace
from scopestudio.dsp.mask import mask_from_points
from scopestudio.ui import theme
from scopestudio.ui.control_panel import ControlPanel
from scopestudio.ui.scope_view import Drafts, ScopeArea

area, show = screen_tests.area, screen_tests.show  # fixtures

BACKGROUND = QPointF(0, 120)  # from the middle of the screen to a place where nothing can be grabbed


@pytest.fixture
def running(monkeypatch):
    """``running(True)``: the screen believes that the scope is running, but the record stays."""

    def pretend(value: bool) -> None:
        monkeypatch.setattr(ScopeArea, "running", property(lambda _: value))

    return pretend


def crop(image: QImage, rect: QRectF) -> QImage:
    return image.copy(rect.toAlignedRect())


def svg_picture(area, path, theme_name=None) -> QImage:
    """The SVG file of the screen as a viewer shows it."""
    area.render_svg(path, 1000, 640, theme_name)
    renderer = QSvgRenderer(str(path))
    assert renderer.isValid()
    image = QImage(1000, 640, QImage.Format.Format_RGB32)
    with QPainter(image) as painter:
        renderer.render(painter)
    return image


# --------------------------------------------------------------------------------------
# References that go away
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["time", "voltage", "both", "track"])
def test_a_reference_can_be_cleared_while_no_new_record_comes(area, state, show, qtbot, mode):
    show(CH1=sine())
    area._store_reference("REF1")
    qtbot.waitUntil(lambda: "REF1" in state.latest.frame.traces, timeout=5000)
    state.set_many({"cursors.mode": mode, "cursors.source": "REF1"})
    area.active_channel = "REF1"
    area.main.grab()
    # As in Normal mode without a trigger: the reference is gone, the result on the screen still has it.
    old = state.latest
    del state.instrument.references["REF1"]
    state.references_changed.emit("REF1")
    assert state.latest is old and "REF1" in old.frame.traces
    scene = area.scene("main")
    assert scene.keys == ("CH1", "CH2")
    assert [item.key for item in scene.items] == ["CH1"]
    assert scene.active == area.active_channel == "CH1"  # so the value axis keeps its numbers
    labels = [row.label for row in area.main.screen_painter.cursor_rows(scene)]
    assert "CH1" in labels or mode != "time"
    area.main.grab()
    move(area.main, area.main.viewport().rect.center())
    assert not area.render_image(640, 400).isNull()


def test_cursors_find_another_trace_when_theirs_is_gone(area, state, show, qtbot):
    show(CH1=sine())
    state.set_many({"cursors.mode": "voltage", "cursors.source": "REF1", "ch1.volts_per_div": 0.5})
    area.place_cursors()
    cursors = state.settings.cursors
    assert cursors.source == "CH1" and abs(cursors.y1) == abs(cursors.y2) == 1.0
    state.set_many({"cursors.source": "REF1", "cursors.y1": 50.0})
    panel = ControlPanel(state)
    qtbot.addWidget(panel)
    panel.cursors.reset.click()
    cursors = state.settings.cursors
    assert cursors.source == "CH1" and abs(cursors.y1) == abs(cursors.y2) == 1.0


# --------------------------------------------------------------------------------------
# The place of the view on the record
# --------------------------------------------------------------------------------------


def test_the_place_of_the_view_is_a_setting(area, state, show):
    show(CH1=sine(100_000), screens=10)
    timebase = lambda: state.settings.timebase  # noqa: E731
    view = area.main.viewport()
    at = view.rect.center() + BACKGROUND
    drag(area.main, at, at - QPointF(view.width / 2, 0))
    assert timebase().view_offset_s == pytest.approx(5e-3, abs=2e-5)
    assert area.main_window()[0] == pytest.approx(timebase().view_offset_s - 5e-3)
    wheel(area.main, at, -2, SHIFT)
    assert timebase().view_offset_s == pytest.approx(6e-3, abs=2e-5)
    area.center_on(-20e-3)
    area.drafts.flush()
    assert timebase().view_offset_s == pytest.approx(-20e-3)
    # The other direction: a session or a command moves the view.
    state.set("timebase.view_offset_s", 30e-3)
    assert area.main_window() == pytest.approx((25e-3, 35e-3))
    assert area.view_moved
    double_click(area.main, at)
    assert timebase().view_offset_s == 0.0 and not area.view_moved


def test_a_new_scale_and_its_place_are_one_step(area, state, show):
    """In between the screen would show, and the zoom window would be fitted to, a part nobody asked for."""
    show(CH1=sine(100_000), screens=10)
    area.center_on(30e-3)
    area.drafts.flush()
    steps = []
    state.settings_changed.connect(steps.append)
    area.show_range(40e-3, 42e-3)
    area.drafts.flush()
    assert area.main_window() == pytest.approx((40e-3, 42e-3))
    assert steps == [{"timebase.seconds_per_div", "timebase.view_offset_s"}]
    wheel(area.main, area.main.viewport().rect.center(), 1)
    assert area.main_window() == pytest.approx((40.5e-3, 41.5e-3))
    assert len(steps) == 2


def test_measurements_belong_to_the_part_on_the_screen(area, state, show, qtbot):
    state.set("measurements", [MeasurementRequest("vmax", "CH1")])
    y = sine(100_000, 100, 1.0)
    y[70_000:] *= 3
    show(CH1=y, screens=10)
    value = lambda: state.latest.measurements[0].value  # noqa: E731
    qtbot.waitUntil(lambda: value() == pytest.approx(1.0, abs=0.01), timeout=5000)
    view = area.main.viewport()
    at = view.rect.center() + BACKGROUND
    for _ in range(4):
        drag(area.main, at, at - QPointF(0.9 * view.width, 0))
    assert area.main_window()[0] > 25e-3
    qtbot.waitUntil(lambda: value() == pytest.approx(3.0, abs=0.01), timeout=5000)
    area.reset_view()
    qtbot.waitUntil(lambda: value() == pytest.approx(1.0, abs=0.01), timeout=5000)


def test_only_a_shorter_record_takes_the_view_back(area, state, show):
    show(CH1=sine(100_000), screens=10)
    area.center_on(1.0)  # as far as it goes
    area.drafts.flush()
    offset = state.settings.timebase.view_offset_s
    assert offset == pytest.approx(50e-3)
    show(CH1=sine(99_990), t0=-50e-3 - 3e-7, screens=9.999)
    area.drafts.flush()
    assert state.settings.timebase.view_offset_s == offset
    show(CH1=sine(), screens=1)
    area.drafts.flush()
    assert state.settings.timebase.view_offset_s == pytest.approx(5e-3)


def test_rare_triggers_leave_the_view_where_it_is(area, state, show, running):
    show(CH1=sine(100_000), screens=10)
    running(True)
    wheel(area.main, area.main.viewport().rect.center(), -20, SHIFT)
    window = area.main_window()
    assert window == pytest.approx((5e-3, 15e-3))
    for step in (RunState.ARMED, RunState.TRIGGERED, RunState.ARMED, RunState.TRIGGERED):
        state.run_state.emit(step)
        state.result.emit(state.latest)
        assert area.main_window() == window


def test_a_record_that_fits_the_screen_cannot_be_scrolled_while_running(area, state, show, running):
    show(CH1=sine(20_010), screens=1.0005, t0=-5e-3)
    running(True)
    wheel(area.main, area.main.viewport().rect.center(), -3, SHIFT)
    assert not area.view_moved


def test_what_happened_last_decides_where_the_view_is(area, state, show):
    show(CH1=sine(100_000), screens=10)
    drafts = Drafts(state)
    state.settings_changed.connect(drafts.forget)
    drafts._cost = 1.0  # a slow instrument gets the result of a gesture only
    drafts.put({"timebase.view_offset_s": 20e-3, "ch1.position_div": 1.0})
    state.set("timebase.view_offset_s", 1e-3)  # somebody else, e.g. a new acquisition
    drafts.flush()
    assert state.settings.timebase.view_offset_s == 1e-3
    assert state.settings.ch1.position_div == 1.0
    # The screen does the same with its own.
    area.drafts._cost = 1.0
    area.move_window(20e-3)
    state.set("timebase.view_offset_s", 0.0)
    state.set("timebase.view_offset_s", 1e-3)
    area.drafts.flush()
    assert state.settings.timebase.view_offset_s == 1e-3


def test_choosing_a_range_far_from_the_trigger_while_running(area, state, show, running):
    show(CH1=sine(100_000), screens=10)
    running(True)
    area.center_on(25e-3)
    area.drafts.flush()
    area.show_range(20e-3, 25e-3)
    area.drafts.flush()
    assert area.main_window() == pytest.approx((20e-3, 25e-3))
    area.show_range(-2e-3, 8e-3)
    area.drafts.flush()
    assert area.main_window() == pytest.approx((-2e-3, 8e-3))
    assert state.settings.timebase.view_offset_s == 0.0


# --------------------------------------------------------------------------------------
# The trigger marker
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("is_running", [True, False])
def test_trigger_marker_of_the_zoom_window_follows_the_mouse(area, state, show, running, is_running):
    show(CH1=sine())
    running(is_running)
    area.zoom_to(-5e-4, 5e-4)
    area.zoom.grab()
    main, position = area.main_window(), state.settings.trigger.position
    start, width = area.zoom.handle_position("position"), area.zoom.viewport().width
    drag(area.zoom, start, start + QPointF(0.2 * width, 0))
    assert area.zoom.handle_position("position").x() == pytest.approx(start.x() + 0.2 * width, abs=1)
    assert area.zoom_window() == pytest.approx((-7e-4, 3e-4), abs=2e-6)
    assert area.main_window() == main and state.settings.trigger.position == position
    assert "zoom window" in area.zoom.handle_at(area.zoom.handle_position("position"))[1]
    double_click(area.zoom, area.zoom.handle_position("position"))
    assert area.zoom_window() == pytest.approx((-5e-4, 5e-4))
    assert area.main_window() == main and state.settings.trigger.position == position


def test_arrow_at_the_edge_of_the_zoom_window_brings_the_trigger_in(area, state, show):
    show(CH1=sine())
    area.zoom_to(2e-3, 3e-3)
    area.zoom.grab()
    start = area.zoom.handle_position("position")
    drag(area.zoom, start, start + QPointF(80, 0))
    assert state.settings.trigger.position == 0.5
    assert area.main_window() == pytest.approx((-5e-3, 5e-3))
    view = area.zoom.viewport()
    assert view.x(0.0) == pytest.approx(view.left + 80, abs=1)


def test_trigger_marker_follows_the_mouse_on_a_moved_view(area, state, show, running):
    show(CH1=sine(100_000), screens=10)
    running(True)
    area.move_window(-3e-3)
    area.drafts.flush()
    start, width = area.main.handle_position("position"), area.main.viewport().width
    drag(area.main, start, start + QPointF(0.2 * width, 0))
    assert area.main.handle_position("position").x() == pytest.approx(start.x() + 0.2 * width, abs=1)
    assert state.settings.trigger.position == pytest.approx(0.7, abs=2e-3)


# --------------------------------------------------------------------------------------
# Cursors
# --------------------------------------------------------------------------------------


def test_bring_into_view_knows_where_the_view_is(area, state, show, qtbot):
    show(CH1=sine(100_000), screens=10)
    panel = ControlPanel(state)
    qtbot.addWidget(panel)
    state.set("cursors.mode", "time")
    area.move_window(20e-3)
    area.drafts.flush()
    assert not 20e-3 < state.settings.cursors.t1 < 30e-3
    panel.cursors.reset.click()
    cursors = state.settings.cursors
    assert (cursors.t1, cursors.t2) == pytest.approx((22.5e-3, 27.5e-3))
    # Double-clicking a cursor puts them at the same places.
    state.set_many({"cursors.t1": 21e-3, "cursors.t2": 22e-3})
    area.place_cursors()
    assert (state.settings.cursors.t1, state.settings.cursors.t2) == (cursors.t1, cursors.t2)


# --------------------------------------------------------------------------------------
# Names of the traces
# --------------------------------------------------------------------------------------


def test_names_stand_beside_the_zero_markers(area, state, show, tmp_path):
    far = np.full(1000, 1.6, np.float32)  # each trace runs 1.6 divisions above its zero line
    show(CH1=far, CH2=far)
    state.instrument.references["REF1"] = Trace("REF1", far, 1e-5, -5e-3)
    state.set_many({
        "math.0.enabled": True, "references.0.units_per_div": 1.0, "display.show_trigger_marker": False,
        "ch1.position_div": 1.0, "ch2.position_div": -1.0, "math.0.position_div": -2.0,
        "references.0.position_div": -3.0,
    })  # fmt: skip
    names = {"CH1": "ch1", "CH2": "ch2", "MATH1": "math.0", "REF1": "references.0"}
    view = area.main.viewport()

    def ink(key: str) -> int:
        """Pixels in the colour of the trace just above its zero line."""
        row = area.main.handle_position("zero:" + key).y()
        box = QRectF(view.left + 7, row - 16, 90, 15)
        color = theme.trace_color(state.settings, key)
        return count_color(crop(area.main.grab().toImage(), box), color, 60)

    assert [ink(key) for key in names] == [0, 0, 0, 0]
    for key, path in names.items():
        state.set(f"{path}.label", f"My {key}")
        assert ink(key) > 20, key
    area.render_svg(tmp_path / "names.svg")
    text = (tmp_path / "names.svg").read_text("utf-8")
    assert all(f">My {key}</text>" in text for key in names)
    # The caption names a reference like the screen does.
    assert "REF1 1 V/div -3 div “My REF1”" in text


def test_names_keep_clear_of_the_notes(area, state, show, monkeypatch):
    """The chip "Stopped" is in the corner where the name of a trace at the top would be."""
    show(CH1=np.full(1000, -3.0))
    state.set_many({"ch2.enabled": False, "ch1.position_div": 3.6, "ch1.label": "Clock",
                    "display.show_trigger_marker": False})  # fmt: skip
    scene = area.scene("main")
    layout = layout_of(area.main)
    notes = area.main._place_notes(scene, layout)
    assert notes[0][1] == "Stopped"
    chip = notes[0][0]
    row = area.main.handle_position("zero:CH1").y()
    assert chip.top() < row - 8 < chip.bottom()
    beside = QRectF(chip.right() + 4, row - 16, 60, 15)
    color = theme.trace_color(state.settings, "CH1")
    assert count_color(crop(area.main.grab().toImage(), beside), color, 60) > 20


# --------------------------------------------------------------------------------------
# Pictures
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["infinite", "phosphor"])
def test_persistence_is_printed_in_colours_for_paper(area, state, show, qtbot, tmp_path, mode):
    state.set_many({"display.persistence": mode, "ch2.enabled": False, "display.grid": "none"})
    # The flat tops are hit by far the most, which is white on a dark screen.
    show(CH1=np.clip(sine(20_000, 4, 6.0), -2.2, 2.2))
    state.result.emit(state.latest)
    qtbot.waitUntil(lambda: bool(area.main.phosphor.images), timeout=5000)
    screen = area.main.phosphor.images
    paper = area.render_image(1000, 640, "print")
    assert area.main.phosphor.images == screen  # the live picture is not touched
    view = area.main.screen_painter.layout(area.scene("main"), 1000, 640).view
    x = round(view.x(-5e-3 + 2.5e-3 * 0.25))  # the middle of a flat top
    for picture in (paper, svg_picture(area, tmp_path / "paper.svg", "print")):
        column = [QColor(picture.pixel(x, row)).lightness() for row in range(40, 250)]
        assert min(column) < 140


def test_a_stopped_record_is_collected_once(area, state, show, qtbot):
    """It is published again whenever something about its measurements changes."""
    state.set_many({"display.persistence": "infinite"})
    show(CH1=sine(), CH2=sine(20_000, 3))
    phosphor = area.main.phosphor

    def collected() -> int:
        with phosphor._maps_lock:
            return sum(one.traces for one in phosphor._maps.values())

    state.result.emit(state.latest)
    qtbot.waitUntil(lambda: collected() == 2, timeout=5000)
    for _ in range(5):
        state.result.emit(state.latest)
    qtbot.wait(150)
    assert collected() == 2
    show(CH1=sine(), CH2=sine(20_000, 3))
    qtbot.waitUntil(lambda: collected() == 4, timeout=5000)


def test_moving_the_zoom_window_keeps_the_persistence_of_the_main_view(area, state, show):
    show(CH1=sine())
    generation = area.generation
    state.set_many({"timebase.zoom_enabled": True, "timebase.zoom_center": 1e-3})
    state.set("timebase.view_offset_s", 1e-3)
    assert area.generation == generation
    state.set("timebase.seconds_per_div", 2e-3)
    assert area.generation == generation + 1


def test_svg_shows_clipping_like_png(area, state, show, tmp_path):
    y = np.clip(sine(20_000, 4, 4.0), -2.0, 2.0)
    trace = Trace("CH1", y.astype(np.float32), 5e-7, -5e-3, clipped_low=True, clipped_high=True)
    show(traces={"CH1": trace})
    error = QColor(theme.current().error)
    pixels = count_color(area.render_image(1000, 640), error)
    vectors = count_color(svg_picture(area, tmp_path / "clipped.svg"), error)
    assert pixels > 500
    assert vectors == pytest.approx(pixels, rel=0.4)


def test_svg_shows_mask_violations_like_png(area, state, show, tmp_path):
    state.instrument.set_mask(mask_from_points([(-4e-3, 1.0), (4e-3, 1.0)], [(-4e-3, -3.0), (4e-3, -3.0)]))
    state.set_many({"mask.enabled": True, "mask.source": "CH1", "ch2.enabled": False})
    show(CH1=sine(20_000, 2))
    error = QColor(theme.current().error)
    picture, vectors = area.render_image(1000, 640), svg_picture(area, tmp_path / "mask.svg")
    layout = area.main.screen_painter.layout(area.scene("main"), 1000, 640)
    border = QRectF(layout.view.left, layout.view.top + 1, layout.view.width, 3)
    assert count_color(crop(picture, border), error) > 200
    assert count_color(crop(vectors, border), error) > 200  # the bars above the failing columns
    below = QRectF(layout.view.left, layout.view.top + 8, layout.view.width, layout.view.height / 2)
    red = count_color(crop(picture, below), error, 60)
    assert red > 300
    assert count_color(crop(vectors, below), error, 60) == pytest.approx(red, rel=0.5)
    show(CH1=sine(20_000, 2, 0.5))
    assert count_color(crop(svg_picture(area, tmp_path / "passed.svg"), border), error) == 0


def test_svg_texts_have_the_size_that_was_planned_for_them(area, show, tmp_path):
    show(CH1=sine())
    area.render_svg(tmp_path / "text.svg")
    sizes = {float(size) for size in re.findall(r'<text [^>]*font-size="([\d.]+)"', (tmp_path / "text.svg").read_text("utf-8"))}  # fmt: skip
    points = area.main.screen_painter.fonts.small.pointSizeF()
    assert [*sizes] == [pytest.approx(points * area.logicalDpiY() / 72, abs=0.02)]


def test_wishes_of_a_gesture_do_not_leak_into_the_settings(state):
    drafts = Drafts(state)
    drafts._cost = 1.0  # so that they stay wishes for a moment
    live = state.settings
    before = live.copy()
    drafts.put({"timebase.view_offset_s": 1e-3, "math.1.position_div": 2.0, "math.1.units_per_div": 5.0})
    drafts.put({"math.0.position_div": 1.0, "ch1.position_div": 3.0})
    wanted = drafts.settings
    assert (wanted.timebase.view_offset_s, wanted.ch1.position_div) == (1e-3, 3.0)
    assert (wanted.math[0].position_div, wanted.math[1].position_div) == (1.0, 2.0)
    assert wanted.math[1].units_per_div == 5.0
    assert state.settings is live and live == before
    drafts.flush()
    assert state.settings == wanted
