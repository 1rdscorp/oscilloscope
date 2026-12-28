# SPDX-License-Identifier: GPL-3.0-or-later
"""Films the setup on a real Windows desktop, with a visible mouse, for the tutorial video.

Writes ``film.mkv``, one picture per step, and ``steps.json`` with the time of every step.
"""

import contextlib
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg
import pyautogui
from PIL import ImageGrab
from pywinauto import Desktop

setup, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
out.mkdir(exist_ok=True)
pyautogui.FAILSAFE = False
steps, desktop = [], Desktop(backend="win32")


def say(*text):
    print(f"{time.time() - begin:7.1f}", *text, flush=True)


def step(name, pause=1.5):
    time.sleep(pause)
    steps.append({"name": name, "t": round(time.time() - begin, 2), "mouse": list(pyautogui.position())})
    ImageGrab.grab().save(out / f"{len(steps):02d}_{name}.png")
    say("STEP", name)


def move(x, y, seconds=0.9):
    pyautogui.moveTo(x, y, seconds, pyautogui.easeInOutQuad)


def click(control, dx=None, name="click", double=False):
    r = control.rectangle()
    x = r.left + dx if dx is not None else (r.left + r.right) // 2
    move(x, (r.top + r.bottom) // 2)
    time.sleep(0.25)
    steps.append({"name": name, "t": round(time.time() - begin, 2), "mouse": list(pyautogui.position())})
    pyautogui.click(clicks=2 if double else 1, interval=0.12)
    say("CLICK", name, r)


def wait_window(pattern, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        found = [
            w for w in desktop.windows(title_re=pattern, visible_only=True) if w.rectangle().width() > 50
        ]
        if found:
            return found[0]
        time.sleep(0.2)
    raise SystemExit(f"no window {pattern}: {[w.window_text() for w in desktop.windows()]}")


def button(window, text):
    for control in window.descendants():
        if control.is_visible() and control.window_text().replace("&", "").strip().lower() == text.lower():
            return control
    raise LookupError(f"{text}: {[c.window_text() for c in window.descendants() if c.is_visible()]}")


# A clean desktop in full HD.
class DEVMODE(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_wchar * 32), ("ver", ctypes.c_ushort), ("drv", ctypes.c_ushort),
        ("size", ctypes.c_ushort), ("extra", ctypes.c_ushort), ("fields", ctypes.c_uint),
        ("pos", ctypes.c_byte * 16), ("color", ctypes.c_short), ("duplex", ctypes.c_short),
        ("yres", ctypes.c_short), ("tt", ctypes.c_short), ("collate", ctypes.c_short),
        ("form", ctypes.c_wchar * 32), ("logpix", ctypes.c_ushort), ("bpp", ctypes.c_uint),
        ("w", ctypes.c_uint), ("h", ctypes.c_uint), ("flags", ctypes.c_uint), ("freq", ctypes.c_uint),
        ("rest", ctypes.c_uint * 8),
    ]  # fmt: skip


mode = DEVMODE()
mode.size = ctypes.sizeof(DEVMODE)
mode.w, mode.h, mode.fields = 1920, 1080, 0x80000 | 0x100000
print("resolution:", ctypes.windll.user32.ChangeDisplaySettingsW(ctypes.byref(mode), 0), pyautogui.size())
time.sleep(2)
# Larger text: 0x9F is the slider "Scale" of the display settings, in steps above the recommended one.
for steps_up in (3, 2, 1):
    if ctypes.windll.user32.SystemParametersInfoW(0x009F, steps_up, None, 1):
        break
time.sleep(4)
print("scaled up by", steps_up, "dpi", ctypes.windll.user32.GetDpiForSystem())
for window in desktop.windows(visible_only=True):
    print("open:", repr(window.window_text()), window.class_name(), window.rectangle())
    if window.window_text() == "System Properties":  # a note about the paging file of the build machine
        window.close()
subprocess.run(["taskkill", "/f", "/im", "ServerManager.exe"], capture_output=True)
ctypes.windll.shell32.ShellExecuteW(
    None, "open", "powershell", "-c (New-Object -ComObject Shell.Application).MinimizeAll()", None, 0
)
time.sleep(3)

camera = subprocess.Popen(
    [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "warning", "-f", "gdigrab", "-framerate", "20",
        "-draw_mouse", "1", "-i", "desktop", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "14",
        "-pix_fmt", "yuv444p", str(out / "film.mkv"),
    ],
    stdin=subprocess.PIPE,
)  # fmt: skip
begin = time.time()
try:
    step("desktop", 2)
    subprocess.Popen(["explorer.exe", str(setup.parent)])
    folder = wait_window(".*" + setup.parent.name + ".*")
    folder.move_window(180, 90, 1560, 860)
    step("folder", 3)
    from pywinauto import Desktop as UiDesktop

    item = None
    for control in UiDesktop(backend="uia").window(handle=folder.handle).descendants(control_type="ListItem"):
        if setup.stem in control.window_text():
            item = control
    if item is None:
        raise LookupError("the file is not in the list")
    click(item, dx=90, name="open setup", double=True)
    try:
        language = wait_window("Select Setup Language", 20)
        step("language", 1.5)
        click(button(language, "OK"), name="language ok")
    except SystemExit as error:
        print(error)
    wizard = wait_window("Setup - Scope Studio.*", 40)
    try:
        folder.close()
    except Exception as error:
        print("folder:", error)
    step("license", 3)
    click(button(wizard, "I accept the agreement"), dx=9, name="accept")
    step("accepted", 1)
    for page in range(6):
        texts = [c.window_text() for c in wizard.descendants() if c.is_visible() and c.window_text()]
        say(texts)
        try:
            install = button(wizard, "Install")
        except LookupError:
            click(button(wizard, "Next"), name=f"next {page}")
            step(f"page{page}", 3)
            continue
        step("ready", 1)
        click(install, name="install")
        break
    for k in range(4):
        step(f"installing{k}", 1.2)
    end = time.time() + 240
    while time.time() < end:
        try:
            finish = button(wizard, "Finish")
            break
        except LookupError:
            time.sleep(0.5)
    step("finished", 2)
    click(finish, name="finish")
    program = wait_window("(Scope Studio 6022|Welcome).*", 60)
    say("program", program.window_text(), program.rectangle())
    move(960, 980)
    step("started", 6)
    welcome = wait_window("Welcome.*", 30)
    from pywinauto import Desktop as UiDesktop

    seen = UiDesktop(backend="uia").window(handle=welcome.handle).descendants()
    for control in seen:
        say(control.element_info.control_type, repr(control.window_text()[:60]), control.rectangle())
    for name in ("Connect the scope", "Demo mode"):
        with contextlib.suppress(StopIteration):
            found = next(
                c for c in seen if name in c.window_text() and c.element_info.control_type == "Button"
            )
            area = found.rectangle()
            move((area.left + area.right) // 2, (area.top + area.bottom) // 2)
            step("over " + name.split()[0], 2)
    click(found, name="demo mode")
    step("demo", 10)
    for window in desktop.windows(visible_only=True):
        say("open:", repr(window.window_text()), window.class_name(), window.rectangle())
    step("started_later", 6)
finally:
    (out / "steps.json").write_text(json.dumps(steps, indent=1))
    ImageGrab.grab().save(out / "last.png")
    camera.communicate(b"q", timeout=60)
