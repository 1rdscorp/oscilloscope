# SPDX-License-Identifier: GPL-3.0-or-later
"""Takes the pictures in ``docs/images`` from the real program with its demo device.

    python docs/make_screenshots.py                 # all pictures for the README, docs/images
    python docs/make_screenshots.py main i2c        # only these
    python docs/make_screenshots.py --manual        # small ones for the manual, docs/images/manual
    python docs/make_screenshots.py --list

It needs no display and no scope, and it does not touch the settings of the user.  Run it again after a
change of the user interface and look at every picture before it is committed.
"""

from __future__ import annotations

import argparse
import atexit
import io
import os
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

# All of this has to be set before Qt starts.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# The help window shows pictures in their real size, so those of the manual have to fit into it.
os.environ.setdefault("QT_SCALE_FACTOR", "1" if "--manual" in sys.argv else "2")
os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.*=false")
os.environ["SCOPESTUDIO_HOME"] = tempfile.mkdtemp(prefix="scopestudio-screenshots-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image
from PySide6.QtCore import QBuffer, QEventLoop, QPoint, QRect, QSettings, Qt
from PySide6.QtWidgets import QAbstractButton, QApplication, QTableView, QTabWidget, QWidget

from scopestudio.core.types import (
    CursorSettings,
    MeasurementRequest,
    TriggerMode,
    TriggerType,
)
from scopestudio.device.demo import DemoDevice
from scopestudio.instrument import Instrument
from scopestudio.ui.app import create_application
from scopestudio.ui.main_window import MainWindow
from scopestudio.ui.state import AppState

IMAGES = Path(__file__).with_name("images")
SIZE = (1440, 900)  # logical pixels; QT_SCALE_FACTOR doubles them
MANUAL_WIDTH = 655  # pixels of a picture in the manual
MANUAL_MODE = "--manual" in sys.argv
MAX_BYTES = 400_000
ATTEMPTS = 3

atexit.register(shutil.rmtree, os.environ["SCOPESTUDIO_HOME"], ignore_errors=True)


class Studio:
    """A main window with the demo device, and what is needed to bring it into a certain state."""

    def __init__(self, app: QApplication, size: tuple[int, int] = SIZE) -> None:
        self.app = app
        self.instrument = Instrument()
        self.instrument.connect(DemoDevice())
        preferences = QSettings(f"{os.environ['SCOPESTUDIO_HOME']}/shots.ini", QSettings.Format.IniFormat)
        preferences.clear()
        preferences.setValue("welcome/show", False)
        self.state = AppState(self.instrument, preferences)
        self.window = MainWindow(self.state, safe_mode=True)
        self.window.resize(*size)
        self.window.show()
        self.wait(0.2)

    def wait(self, seconds: float, until: Callable[[], object] | None = None) -> bool:
        """Let the program run, at most ``seconds``, until the condition is met."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            if until is not None and until():
                return True
            time.sleep(0.004)
        return until is None

    def scenario(self, name: str, settle: float = 1.0) -> None:
        self.window.load_scenario(name)
        self.wait(8.0, lambda: not self.window.connector.busy)
        self.wait(8.0, lambda: self.state.latest is not None)
        self.wait(settle)
        self.window.connector.stop()

    def set(self, **changes: object) -> None:
        """``set(ch1__volts_per_div=1)`` changes ``ch1.volts_per_div``."""
        self.state.set_many({name.replace("__", "."): value for name, value in changes.items()})

    def panel(self, key: str, height: int = 0, settle: float = 1.0) -> QWidget:
        """Show one panel below the waveform and close the others."""
        for name, dock in self.window.docks.items():
            if name != key:
                dock.close()
        widget = self.window.show_dock(key)
        self.wait(0.1)
        if height:
            self.window.resizeDocks([self.window.docks[key]], [height], Qt.Orientation.Vertical)
        self.wait(settle)
        return widget

    def stop(self) -> None:
        """Stop, so that waveform, tables and numbers in the picture belong together."""
        self.window.stop()
        self.wait(3.0, lambda: not self.instrument.running)
        self.wait(1.0)

    def is_clean(self) -> bool:
        """Whether the status bar shows an undisturbed stream; a busy computer spoils the picture."""
        status = self.window.status
        self.wait(5.0, lambda: "busy" not in status.lost.text())
        share = re.search(r"\d+", status.link.text())  # no number while the scope is stopped
        return status.lost.text() == "0 dropped" and (share is None or int(share[0]) >= 99)

    def without_controls(self) -> QRect:
        """The part of the window with the waveform and the panel below it."""
        center, status = self.window.centralWidget(), self.window.statusBar()
        top = center.mapTo(self.window, QPoint(0, 0)).y()
        return QRect(0, top, center.width(), status.geometry().top() - top)

    def close(self) -> None:
        self.window.close()
        self.wait(0.1)
        self.window.deleteLater()
        self.state.close()
        self.instrument.close()
        self.wait(0.1)


def reduced(image: Image.Image, colors: int) -> Image.Image:
    """``image`` with a palette: the most frequent colours exactly, the rest as median cut chooses them.

    Median cut alone gives nearly all entries to the traces and shifts the colours of small texts.
    """
    counted = sorted(image.getcolors(image.width * image.height), reverse=True)
    exact = [color for _, color in counted[: colors // 2]]
    rest = image.quantize(colors - len(exact), Image.Quantize.MEDIANCUT).getpalette()
    palette = Image.new("P", (1, 1))
    palette.putpalette([value for color in exact for value in color] + rest[: 3 * (colors - len(exact))])
    return image.quantize(palette=palette, dither=Image.Dither.NONE)


def save(widget: QWidget, name: str, folder: Path, area: QRect | None = None) -> Path:
    """Grab ``widget``, or an ``area`` of it, and write a small PNG."""
    buffer = QBuffer()
    buffer.open(QBuffer.OpenModeFlag.WriteOnly)
    widget.grab(area if area is not None else widget.rect()).toImage().save(buffer, "PNG")
    image = Image.open(io.BytesIO(bytes(buffer.data()))).convert("RGB")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    for colors in (256, 128, 64):
        reduced(image, colors).save(path, optimize=True)
        if path.stat().st_size <= MAX_BYTES:
            break
    return path


def measure(*requests: str) -> list[MeasurementRequest]:
    """``measure("vpp CH1", "phase_fft CH1 CH2")``"""
    return [MeasurementRequest(*request.split()) for request in requests]


# --------------------------------------------------------------------------------------
# The pictures.  Every function gets a fresh window and returns the widget to be saved.
# --------------------------------------------------------------------------------------


Shot = Callable[[Studio], "QWidget | tuple[QWidget, QRect]"]


def main_window(s: Studio) -> QWidget:
    """Input and output of a filter with cursors, names and measurements."""
    s.scenario("RC low pass", 0.3)
    s.set(ch1__label="Input", ch2__label="Output")
    s.state.set(
        "measurements", measure("vpp CH1", "vpp CH2", "freq CH1", "phase_fft CH1 CH2", "ratio CH1 CH2")
    )
    s.set(cursors=CursorSettings(mode="both", source="CH1", t1=-0.25e-3, t2=0.75e-3, y1=-2.0, y2=2.0))
    s.panel("measurements", 230, 4.0)
    if MANUAL_MODE:  # the readout covers a part of the waveform if the screen is low
        s.window.docks["measurements"].close()
    s.stop()
    return s.window


def i2c(s: Studio) -> QWidget:
    """Address, data and acknowledge bits of an I2C transfer."""
    s.scenario("I2C sensor", 0.5)
    s.panel("decoder", 330, 2.0)
    return s.window


def spectrum(s: Studio) -> QWidget:
    """Two tones and their intermodulation products."""
    s.scenario("Audio two-tone", 0.3)
    panel = s.panel("spectrum", 420, 0.5)
    if MANUAL_MODE:
        panel.splitter.setSizes([400, 250])
    s.set(spectrum__average="rms", spectrum__average_count=16)
    s.set(spectrum__ref_level_db=20.0, spectrum__db_per_div=15.0, spectrum__peak_count=6)
    s.wait(3.0)
    return s.window


def measurements(s: Studio) -> QWidget:
    """Statistics and a histogram of a square wave that rings."""
    s.scenario("Ringing edge", 0.3)
    s.set(timebase__seconds_per_div=5e-6)
    s.state.set(
        "measurements",
        measure("freq CH1", "vpp CH1", "vamp CH1", "overshoot_pos CH1", "rise_time CH1", "duty_pos CH1"),
    )
    panel = s.panel("measurements", 360, 0.5)
    panel.splitter.setSizes([360, 290] if MANUAL_MODE else [616, 490])
    next(b for b in panel.findChildren(QAbstractButton) if b.text() == "Histogram").click()
    panel.findChild(QTableView).selectRow(3)
    panel.reset_statistics()  # without the records from before the change of the time base
    s.wait(8.0)
    s.stop()
    return s.window


def eye(s: Studio) -> QWidget:
    """Persistence above, eye diagram with height, width and jitter below."""
    s.scenario("PRBS eye", 0.3)
    s.set(jitter__kind="eye", display__persistence="infinite", timebase__record_length=100_000)
    s.panel("jitter", 420, 3.0)
    return s.window


def power(s: Studio) -> QWidget:
    """Mains voltage, the current of a rectifier, and its harmonics against the limits."""
    s.scenario("Mains power", 0.3)
    panel = s.panel("power", 420, 1.0)
    panel.findChild(QTabWidget).setCurrentIndex(1)
    s.wait(1.0)
    return s.window


def lissajous(s: Studio) -> QWidget:
    """XY plot of the filter: the ellipse shows a phase of 45 degrees."""
    s.scenario("RC low pass", 0.3)
    panel = s.panel("xy", 0, 0.5)
    next(b for b in panel.findChildren(QAbstractButton) if b.text() == "Density").click()
    s.window.resizeDocks([s.window.docks["xy"]], [450], Qt.Orientation.Horizontal)
    s.wait(3.0)
    return s.window


def bode(s: Studio) -> QWidget:
    """Gain and phase of the simulated RC low pass."""
    s.scenario("RC low pass", 0.3)
    s.set(bode__start_hz=50.0, bode__stop_hz=20e3, bode__points=30)
    panel = s.panel("bode", 520, 0.5)
    if MANUAL_MODE:  # the settings would leave no room for the plots
        panel.splitter.widget(0).hide()
    panel.start_sweep()
    s.wait(1.0)
    s.wait(90.0, lambda: not panel.running)
    s.wait(0.5)
    return s.window


def mask(s: Studio) -> QWidget:
    """A mask test that finds the runt pulses."""
    s.scenario("Runt pulses", 0.3)
    s.set(trigger__type=TriggerType.EDGE, trigger__mode=TriggerMode.NORMAL)
    panel = s.panel("mask", 360, 0.8)
    panel.create_from_trace()
    s.wait(1.0)
    s.set(mask__stop_on_fail=True)
    s.wait(10.0, lambda: not s.instrument.running)
    s.wait(1.0)
    return s.window


def glitch(s: Studio) -> QWidget:
    """The pulse width trigger holds a spike that comes once in 1000 pulses."""
    s.scenario("Rare glitch", 1.0)
    s.set(display__persistence="off")
    s.panel("history", 260, 3.0)
    s.stop()
    return s.window


def calibration(s: Studio) -> QWidget | tuple[QWidget, QRect]:
    """Result of the zero calibration."""
    s.scenario("RC low pass", 0.3)
    wizard = s.window.open_dialog("calibration", page="zero")
    wizard.resize(760, 620)  # the virtual screen is so small that dialogs open smaller
    s.wait(1.5)
    next(b for b in wizard.findChildren(QAbstractButton) if b.text() == "Measure zero").click()
    s.wait(30.0, lambda: any(b.text() == "Use these values" and b.isVisible() and b.isEnabled()
                             for b in wizard.findChildren(QAbstractButton)))  # fmt: skip
    s.wait(0.5)
    steps = next(b for b in wizard.findChildren(QAbstractButton) if b.text() == "Measure zero")
    left = steps.mapTo(wizard, QPoint(0, 0)).x() - 12
    # The whole window is too wide for the manual, but the list of the steps is not needed there.
    return (wizard, QRect(left, 8, 760 - left, 506)) if MANUAL_MODE else wizard


def probe(s: Studio) -> QWidget:
    """The probe assistant with a probe that is not adjusted yet."""
    s.scenario("RC low pass", 0.3)
    dialog = s.window.open_dialog("probe")
    dialog.resize(MANUAL_WIDTH, 620)
    s.wait(3.0)
    return dialog


def light(s: Studio) -> QWidget:
    """Light theme with the zoom window on one character of a serial line."""
    s.set(display__theme="light")
    s.scenario("UART 115200", 0.5)
    s.set(timebase__zoom_enabled=True)
    s.window.scope_area.set_zoom_window(-20e-6, 180e-6)
    s.panel("decoder", 250, 1.5)
    return s.window


SHOTS: dict[str, Shot] = {
    "main": main_window,
    "i2c": i2c,
    "spectrum": spectrum,
    "measurements": measurements,
    "eye": eye,
    "power": power,
    "xy": lissajous,
    "bode": bode,
    "mask": mask,
    "glitch": glitch,
    "calibration": calibration,
    "light": light,
}


#: Pictures of the manual: the same scenes in a narrow window, without the controls at the right.
MANUAL_SHOTS: dict[str, Shot] = {
    "cursors": main_window,
    "decoder": i2c,
    "spectrum": spectrum,
    "measurements": measurements,
    "eye": eye,
    "power": power,
    "bode": bode,
    "mask": mask,
    "calibration": calibration,
    "probe": probe,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("names", nargs="*", help="pictures to take, default: all")
    parser.add_argument("--manual", action="store_true", help="take the pictures of the manual")
    parser.add_argument("--list", action="store_true", help="show the names and stop")
    parser.add_argument("--out", type=Path, help="other folder for the pictures")
    args = parser.parse_args()
    shots, folder = (MANUAL_SHOTS, IMAGES / "manual") if args.manual else (SHOTS, IMAGES)
    if args.list:
        for name, shot in shots.items():
            print(f"{name:14}{shot.__doc__}")
        return 0
    unknown = set(args.names) - shots.keys()
    if unknown:
        parser.error(f"unknown: {', '.join(sorted(unknown))}; see --list")
    app = create_application(["scopestudio"])
    for name in args.names or shots:
        for _ in range(ATTEMPTS):
            studio = Studio(app)
            try:
                if args.manual:
                    controls = studio.window.controls_dock.width()
                    studio.window.resize(MANUAL_WIDTH + controls + 4, 800)
                shot = shots[name](studio)
                clean = studio.is_clean()
                widget, area = shot if isinstance(shot, tuple) else (shot, None)
                if args.manual and widget is studio.window:
                    area = studio.without_controls()
                path = save(widget, name, args.out or folder, area)
            finally:
                studio.close()
            if clean:
                break
        with Image.open(path) as picture:
            size = f"{picture.width} x {picture.height}, {path.stat().st_size / 1000:.0f} KB"
        print(f"{path.name}: {size}{'' if clean else '  SAMPLES WERE LOST, take it again'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
