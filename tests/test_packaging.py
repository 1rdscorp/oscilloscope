# SPDX-License-Identifier: GPL-3.0-or-later
"""The Windows package: licence texts, pinned packages, and that spec, scripts, installer and workflow fit together.

The package itself is built, installed, tested and removed by the Windows jobs of the workflow.
"""

import ast
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from importlib import metadata
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "licenses"))

import collect_licenses
import lock_requirements
import qt_notices
from collect_licenses import LicenceError, collect, normal

ROOT = Path(__file__).resolve().parents[1]
PACKAGING = ROOT / "packaging"
SPEC = (PACKAGING / "scopestudio.spec").read_text(encoding="utf-8")
BUILD = (PACKAGING / "windows" / "build.ps1").read_text(encoding="utf-8")
INSTALLER = (PACKAGING / "windows" / "installer.iss").read_text(encoding="utf-8")
DRIVER = (PACKAGING / "windows" / "driver" / "scope-driver.ps1").read_text(encoding="utf-8")
WORKFLOW = (ROOT / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")
LOCK = (PACKAGING / "requirements-windows.txt").read_text(encoding="utf-8")
PINNED = {normal(name): version for name, version in re.findall(r"^([\w.-]+)==(\S+) \\$", LOCK, re.MULTILINE)}
COMPONENTS = collect_licenses.TABLE["component"]
#: Packages that build the program and are not part of it.
BUILD_ONLY = {"altgraph", "packaging", "pefile", "pywin32-ctypes", "setuptools"}


def spec_value(name):
    """A constant of the spec file, which cannot be imported."""
    for node in ast.parse(SPEC).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name:
            return eval(compile(ast.Expression(node.value), "scopestudio.spec", "eval"), {"re": re})
    raise AssertionError(f"scopestudio.spec has no {name}")


@pytest.fixture
def pinned_versions(monkeypatch):
    """The versions of the package instead of those that are installed for the tests."""
    monkeypatch.setattr(collect_licenses.metadata, "version", lambda name: PINNED[normal(name)])
    monkeypatch.setattr(collect_licenses.platform, "python_version", lambda: f"{lock_requirements.PYTHON}.0")


def fake_distribution(folder, name, files):
    """Install ``files`` as a distribution; returns the entry of its module in the package."""
    info = f"{name}-1.0.dist-info"
    files = {
        f"{name}.py": "",
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n",
        **files,
    }
    for path, text in files.items():
        target = folder / path.format(info=info)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    record = "".join(f"{path.format(info=info)},,\n" for path in [*files, f"{info}/RECORD"])
    (folder / info / "RECORD").write_text(record)
    return name, str(folder / f"{name}.py")


# --------------------------------------------------------------------------------------
# Licence texts
# --------------------------------------------------------------------------------------


def test_every_library_of_the_program_has_its_licence_text(pinned_versions, tmp_path):
    libraries = set(PINNED) - BUILD_ONLY - {"pyinstaller", "pyinstaller-hooks-contrib"}
    entries = [
        ("libusb-1.0.dll", None),
        ("PySide6\\Qt6Core.dll", None),
        ("scipy.libs\\libscipy_openblas-1.dll", None),
        ("_sounddevice_data\\portaudio-binaries\\libportaudio64bit.dll", None),
        ("scopestudio\\device\\firmware\\dso6022be-firmware.hex", None),
        ("json\\__init__.py", os.__file__),
        ("libcrypto-3.dll", None),
        ("VCRUNTIME140.dll", None),
    ]
    for name in libraries:
        files = metadata.distribution(name).files
        entries += [(str(f), str(f.locate())) for f in files if f.suffix == ".py"][:1]
    items = collect(entries)
    collect_licenses.write(items, tmp_path / "licenses", "1.0.0")
    overview = (tmp_path / "licenses" / "README.txt").read_text(encoding="utf-8")
    covered = {normal(item.name) for item in items} | {"pyside6-essentials", "shiboken6"}
    assert libraries <= covered
    for name in ("Qt", "Qt for Python", "libusb", "PortAudio", "OpenBLAS", "OpenSSL", "Python"):
        assert name in {item.name for item in items}
    for item in items:
        assert item.licence and item.homepage and item.name in overview
        for path in [*item.texts, *item.text_in]:
            assert (tmp_path / "licenses" / path).stat().st_size > 300, path
            assert path in overview
    texts = {p.name: p.read_text(encoding="utf-8") for p in (tmp_path / "licenses" / "Qt").iterdir()}
    assert "GNU LESSER GENERAL PUBLIC LICENSE" in texts["LGPL-3.0.txt"]
    assert "GNU GENERAL PUBLIC LICENSE" in texts["GPL-3.0.txt"]
    assert "The FreeType" in texts[f"qt-notices-{PINNED['pyside6-essentials']}.txt"]


def test_components_under_the_gpl_and_lgpl_lead_to_their_source_code(pinned_versions):
    problems = []
    items = {c["name"]: collect_licenses.component_item(c, problems) for c in COMPONENTS}
    assert not problems
    for item in items.values():
        if "GPL" in item.licence:
            assert item.source.startswith("https://"), item.name
    assert PINNED["pyside6-essentials"] in items["Qt"].source
    assert items["libusb"].source.endswith(f"libusb-{items['libusb'].version}.tar.bz2")
    commit = re.search(r"archive/([0-9a-f]{40})\.tar\.gz", items["Firmware of Hantek6022API"].source)[1]
    readme = (ROOT / "src/scopestudio/device/firmware/README.md").read_text(encoding="utf-8")
    assert commit in readme and commit in (ROOT / "THIRD-PARTY.md").read_text(encoding="utf-8")


def test_a_distribution_without_licence_text_stops_the_build(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(tmp_path)
    entry = fake_distribution(tmp_path, "secretive", {})
    with pytest.raises(LicenceError, match=r"secretive 1\.0 has no licence text"):
        collect([entry])
    entry = fake_distribution(tmp_path, "friendly", {"{info}/licenses/LICENSE": "Do what you like"})
    (item,) = collect([entry])
    assert item.texts == {"friendly/LICENSE.txt": b"Do what you like"}


def test_an_offer_to_buy_a_licence_is_no_licence_text(tmp_path, monkeypatch):
    """The wheels of PySide6 bring nothing else."""
    monkeypatch.syspath_prepend(tmp_path)
    entry = fake_distribution(
        tmp_path, "shop", {"{info}/licenses/LicenseRef-Qt-Commercial.txt": "Ask our sales team"}
    )
    with pytest.raises(LicenceError, match="shop"):
        collect([entry])


def test_a_file_of_unknown_origin_stops_the_build(tmp_path):
    entry = ("mystery.dll", str(tmp_path / "Other Program" / "mystery.dll"))
    with pytest.raises(LicenceError, match=r"mystery\.dll"):
        collect([entry])
    assert collect([entry], strict=False) == []


def test_a_new_version_of_qt_needs_new_notices(monkeypatch):
    monkeypatch.setattr(collect_licenses.metadata, "version", lambda name: "6.99.0")
    with pytest.raises(LicenceError, match=r"qt_notices\.py 6\.99\.0"):
        collect([("PySide6/Qt6Core.dll", None)])


def test_every_text_of_the_folder_is_used(pinned_versions):
    used = {
        name.format(version=PINNED["pyside6-essentials"], series=lock_requirements.PYTHON)
        for component in COMPONENTS
        for name in component.get("texts", ())
    }
    assert used - {"GPL-3.0.txt"} == {path.name for path in (PACKAGING / "licenses" / "texts").iterdir()}


def test_third_party_list_names_every_component():
    text = (ROOT / "THIRD-PARTY.md").read_text(encoding="utf-8").lower()
    names = {name.removesuffix("-essentials") for name in set(PINNED) - BUILD_ONLY}
    names = {"python-libusb1" if name == "libusb1" else name for name in names}
    names |= {
        component["name"].removeprefix("Firmware of ").removesuffix(" (liblzma)") for component in COMPONENTS
    }
    names -= {"Qt for Python"}  # listed as PySide6 and shiboken6
    names = {re.sub(r"^Microsoft .*", "Microsoft Visual C++", name) for name in names}
    assert not {name for name in names if name.lower() not in text}


def test_notices_of_qt_are_read_from_its_source_code():
    files = {
        "src/3rdparty/one/qt_attribution.json": b"""{"Name": "One", "Version": "1.2", "QtUsage": "Used in\\n Qt Gui.",
            "License": "MIT License", "LicenseId": "MIT", "LicenseFile": "../LICENSE", "Copyright": "(C) Ann"}""",
        "src/3rdparty/LICENSE": b"text of one\r\n",
        "src/gui/qt_attribution.json": b"""[{"Name": "Two", "License": "Zlib", "LicenseId": "Zlib", "Copyright": "(C) Bob"},
            {"Name": "Build tool", "LicenseId": "MIT", "QtParts": ["tools"]}]""",
        "LICENSES/Zlib.txt": b"text of zlib",
        "src/3rdparty/wayland/x/qt_attribution.json": b'{"Name": "Not on Windows", "LicenseId": "MIT"}',
    }
    parts = qt_notices.notices(files)
    assert [text for _, text in parts] == ["text of one", "text of zlib"]
    assert (
        parts[0][0].startswith("One 1.2\n") and "Used in Qt Gui." in parts[0][0] and "(C) Ann" in parts[0][0]
    )
    document = qt_notices.document("6.0.0", [*parts, ("Three", "text of one")])
    assert document.count("text of one") == 1 and "same as in number 1" in document


# --------------------------------------------------------------------------------------
# What goes into the package
# --------------------------------------------------------------------------------------


def test_lgpl_packages_stay_separate_files():
    separate = spec_value("SEPARATE")
    assert separate == dict.fromkeys(("usb1", "PySide6", "shiboken6"), "py")
    assert "module_collection_mode=SEPARATE" in SPEC


@pytest.mark.parametrize(
    ("name", "dropped"),
    [
        (r"PySide6\opengl32sw.dll", True),
        (r"PySide6\plugins\tls\qopensslbackend.dll", True),
        ("libcrypto-3-x64.dll", True),
        ("libssl-3-x64.dll", True),
        (r"_sounddevice_data\portaudio-binaries\libportaudio.dylib", True),
        (r"_sounddevice_data\portaudio-binaries\libportaudio64bit-asio.dll", True),
        (r"_sounddevice_data\portaudio-binaries\libportaudio64bit.dll", False),
        (r"PySide6\plugins\tls\qschannelbackend.dll", False),
        (r"PySide6\plugins\platforms\qwindows.dll", False),
        (r"PySide6\Qt6OpenGL.dll", False),
        ("libcrypto-3.dll", False),  # Python's own
        ("libssl-3.dll", False),
    ],
)
def test_files_that_are_not_needed_are_left_out(name, dropped):
    assert bool(spec_value("DROP").search(name)) is dropped


def test_no_fonts_without_a_free_licence():
    """ReportLab brings fonts of Adobe and Monotype, which may not be distributed."""
    hooks = pytest.importorskip("PyInstaller.utils.hooks")
    (call,) = (
        node
        for node in ast.walk(ast.parse(SPEC))
        if isinstance(node, ast.Call) and node.args and getattr(node.args[0], "value", "") == "reportlab"
    )
    includes = ast.literal_eval(call.keywords[0].value)
    names = {Path(source).name for source, _ in hooks.collect_data_files("reportlab", includes=includes)}
    assert {"Vera.ttf", "VeraBd.ttf", "bitstream-vera-license.txt"} <= names
    assert all("vera" in name.lower() for name in names)


# --------------------------------------------------------------------------------------
# Pinned packages
# --------------------------------------------------------------------------------------


def test_pinned_packages_have_one_exact_version_and_a_hash():
    body = "".join(line for line in LOCK.splitlines(keepends=True) if not line.startswith("#"))
    entries = re.findall(r"([\w.-]+)==([\w.]+) \\\n    --hash=sha256:([0-9a-f]{64})\n", body)
    assert "".join(f"{n}=={v} \\\n    --hash=sha256:{h}\n" for n, v, h in entries) == body
    assert len(PINNED) == len(entries) == len({digest for *_, digest in entries})


def test_pinned_packages_are_what_the_program_asks_for():
    from packaging.requirements import Requirement

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    for text in (*project["dependencies"], *lock_requirements.BUILD):
        wanted = Requirement(text)
        assert PINNED[normal(wanted.name)] in wanted.specifier, text
    assert project["requires-python"] == ">=3.12"
    # Needed on Windows only; pip on another system does not mention them.
    assert {"pefile", "pywin32-ctypes"} <= set(PINNED)


def test_lock_follows_the_markers_of_windows(monkeypatch, tmp_path):
    needs = {
        "program": [
            "winonly>=1; sys_platform == 'win32'",
            "linuxonly; sys_platform == 'linux'",
            "extra; extra == 'x'",
        ],
        "winonly": ["both"],
        "both": [],
        "linuxonly": [],
    }
    asked = []

    def download(requirements, folder):
        asked.append(list(requirements))
        for name in {re.match(r"\w+", r)[0] for r in requirements} | {"linuxonly"}:
            lines = "".join(f"Requires-Dist: {r}\n" for r in needs[name])
            with zipfile.ZipFile(folder / f"{name}-1.0-py3-none-any.whl", "w") as wheel:
                wheel.writestr(f"{name}-1.0.dist-info/METADATA", f"Name: {name}\nVersion: 1.0\n{lines}")

    monkeypatch.setattr(lock_requirements, "download", download)
    packages = lock_requirements.resolve(["program>=0.5"], tmp_path)
    assert [name for name, *_ in packages] == ["both", "program", "winonly"]
    assert asked[1] == ["program>=0.5", "winonly>=1"]
    wheel = tmp_path / "both-1.0-py3-none-any.whl"
    assert packages[0] == ("both", "1.0", hashlib.sha256(wheel.read_bytes()).hexdigest())


def test_the_build_installs_nothing_unchecked():
    commands = re.findall(r"pip install (.*?) }", BUILD)
    assert commands, "build.ps1 does not call pip"
    for command in commands:
        assert "--require-hashes" in command or "--no-index" in command, command
    assert any(r"-r packaging\requirements-windows.txt" in command for command in commands)
    assert any(
        "--no-build-isolation" in command for command in commands
    )  # it would load the newest setuptools
    libusb = next(c["version"] for c in COMPONENTS if c["name"] == "libusb")
    assert f"/v{libusb}/libusb-{libusb}.7z" in BUILD
    assert f"-notlike '{lock_requirements.PYTHON}.* AMD64'" in BUILD


def test_actions_of_the_workflow_are_pinned_to_commits():
    uses = re.findall(r"uses: *(.*)", WORKFLOW)
    assert uses
    for line in uses:
        assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+", line), line
    package = WORKFLOW[WORKFLOW.index("\n  package:") : WORKFLOW.index("\n  install-test:")]
    version = re.search(r'python-version: "([\d.]+)"', package)[1]
    assert re.fullmatch(re.escape(lock_requirements.PYTHON) + r"\.\d+", version)
    assert "cache-dependency-path: packaging/requirements-windows.txt" in package


# --------------------------------------------------------------------------------------
# Installer and driver script
# --------------------------------------------------------------------------------------


def test_a_silent_uninstall_deletes_every_shortcut_itself():
    """For a shortcut that is still there, the uninstaller waits for the Windows shell, on servers for minutes."""
    icons = INSTALLER[INSTALLER.index("[Icons]") : INSTALLER.index("[Registry]")]
    created = set(re.findall(r'^Name: "([^"]+)"', icons, re.MULTILINE))
    code = INSTALLER[INSTALLER.index("procedure CurUninstallStepChanged") :]
    assert len(created) == 5
    assert set(re.findall(r"DeleteFile\(ExpandConstant\('(.+?)\.lnk'\)\)", code)) == created
    assert "(CurUninstallStep = usUninstall) and UninstallSilent" in code


def test_the_uninstall_of_the_workflow_is_measured():
    assert r"/LOG=$PWD\uninstall.log" in WORKFLOW
    assert re.search(r"if \(\$seconds -gt 60\) \{ throw", WORKFLOW)
    assert re.search(r"^ +uninstall\.log$", WORKFLOW, re.MULTILINE)


def test_installer_and_driver_script_agree_on_the_second_log():
    spare = re.search(r"\$SpareLog\s*= Join-Path \$env:SystemRoot '(.+?)'", DRIVER)[1]
    assert f'#define SpareDriverLog "{{win}}\\{spare}"' in INSTALLER
    assert 'Type: files; Name: "{#SpareDriverLog}"' in INSTALLER


def test_driver_setup_goes_on_when_the_log_cannot_be_written(tmp_path):
    shell = shutil.which("powershell") or shutil.which("pwsh")
    if shell is None:
        pytest.skip("needs PowerShell")
    log = re.search(r"^function Log\(.*?^}$", DRIVER.replace("\r", ""), re.MULTILINE | re.DOTALL)[0]
    script = tmp_path / "test.ps1"
    script.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "$Action = 'Install'\n"
        f"$LogPath = '{tmp_path / 'missing' / 'driver-setup.log'}'\n"
        f"$SpareLog = '{tmp_path / 'spare.log'}'\n"
        f"{log}\n"
        "function Step { $ErrorActionPreference = 'Continue'; Log 'second' }\n"
        "Log 'first'; Step\n"
        f"$SpareLog = $LogPath = '{tmp_path / 'missing' / 'spare.log'}'\n"
        "Log 'third'\n"
        "'finished'\n",
        encoding="ascii",
    )
    done = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        capture_output=True, text=True, timeout=60, env={**os.environ, "DOTNET_SYSTEM_GLOBALIZATION_INVARIANT": "1"},
    )  # fmt: skip
    assert done.returncode == 0 and "finished" in done.stdout, done.stdout + done.stderr
    lines = (tmp_path / "spare.log").read_text(encoding="utf-8-sig").splitlines()
    assert "driver-setup.log cannot be written" in lines[0]
    assert [line.split()[-1] for line in lines[1:]] == ["first", "second"]
