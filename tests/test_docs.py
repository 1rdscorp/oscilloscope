# SPDX-License-Identifier: GPL-3.0-or-later
"""The documentation: links, pictures, anchors, tables and commands must fit the program."""

import ast
import json
import re
import shlex
import socket
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs"))

import make_html
import make_tables

from scopestudio import cli
from scopestudio.core.types import ScopeSettings, TriggerType

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
MANUAL = DOCS / "MANUAL.md"
PAGES = [ROOT / "README.md", ROOT / "THIRD-PARTY.md", ROOT / "PROMPT.md", *sorted(DOCS.glob("*.md"))]


def without_code(text):
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    return re.sub(r"`[^`\n]*`", "", text)


def links(path):
    """(is a picture, target) of every link; pictures inside of links count too."""
    text = without_code(path.read_text(encoding="utf-8"))
    return [(m[1] == "!", m[2]) for m in re.finditer(r"(!?)\[[^\[\]]*\]\(([^)\s]+)\)", text)]


def anchors(path):
    converter = make_html.Converter(path.parent)
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    for line in text.splitlines():
        if m := re.match(r"(#{1,6})\s+(.*)", line):
            converter._heading(len(m[1]), m[2])
    return {anchor for _, _, anchor in converter.headings}


def code_blocks(path, language=""):
    text = path.read_text(encoding="utf-8")
    return [m[2] for m in re.finditer(r"^```(\w*)\n(.*?)^```", text, re.M | re.DOTALL) if m[1] == language]


# --------------------------------------------------------------------------------------
# Links and pictures
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_relative_links_and_pictures_exist(path):
    missing = []
    for _, target in links(path):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        name, _, anchor = target.partition("#")
        file = (path.parent / name).resolve() if name else path
        if not file.exists() or (anchor and file.suffix == ".md" and anchor not in anchors(file)):
            missing.append(target)
    assert not missing


def test_pictures_are_small_and_used():
    used = {(page.parent / target).resolve() for page in PAGES for picture, target in links(page) if picture}
    linked = {(page.parent / target).resolve() for page in PAGES for _, target in links(page)}
    pictures = sorted((DOCS / "images").rglob("*.png"))
    assert pictures and used <= set(pictures)
    assert not [p.name for p in pictures if p.resolve() not in linked]
    assert not [p.name for p in pictures if p.stat().st_size > 400_000]
    for picture in (DOCS / "images" / "manual").glob("*.png"):
        width = int.from_bytes(picture.read_bytes()[16:20], "big")
        assert width <= 660, f"{picture.name} does not fit into the help window"


def test_code_fits_into_the_help_window():
    lines = [
        line for language in ("", "python") for b in code_blocks(MANUAL, language) for line in b.splitlines()
    ]
    assert lines and max(map(len, lines)) <= 88


def test_help_buttons_find_their_chapter():
    wanted = set()
    for file in (ROOT / "src" / "scopestudio" / "ui").rglob("*.py"):
        text = file.read_text(encoding="utf-8")
        wanted |= set(re.findall(r"help_anchor(?:: \w+)? = \"([\w-]+)\"", text))
        wanted |= set(re.findall(r"(?:show_help|open_at)\([^)]*?\"([\w-]+)\"", text))
    assert {"safety", "calibration", "connecting-the-scope"} <= wanted
    assert wanted <= anchors(MANUAL)


def test_the_help_window_uses_the_same_anchors():
    from scopestudio.ui.dialogs.help import slug

    for heading in re.findall(r"^#+ (.*)", MANUAL.read_text(encoding="utf-8"), re.M):
        assert slug(heading) == make_html.slug(heading)


# --------------------------------------------------------------------------------------
# Tables and numbers
# --------------------------------------------------------------------------------------


def test_tables_match_the_program():
    text = MANUAL.read_text(encoding="utf-8")
    assert {name for _, name, _, _ in make_tables._BLOCK.findall(text)} == make_tables.TABLES.keys()
    assert make_tables.updated(text) == text, "run python docs/make_tables.py"


def test_table_cells_with_a_bar_stay_together():
    line = make_tables.table(("a", "b"), [("`|x|`", "y")]).splitlines()[-1]
    assert make_html.split_row(line) == ["`|x|`", "y"]


def test_sample_rates_in_the_manual_are_those_of_the_planner():
    from scopestudio.acquisition.planner import DEFAULT_CAPABILITIES, plan
    from scopestudio.core.units import parse_si

    rows = re.findall(
        r"^\| (up to )?(\d+ ms) \| (\d+ MS/s) \| (\d+ MS/s) \|$", MANUAL.read_text("utf-8"), re.M
    )
    assert len(rows) == 6
    for _, scale, *rates in rows:
        for channels, rate in enumerate(rates, 1):
            settings = ScopeSettings()
            settings.timebase.seconds_per_div = parse_si(scale, "s")
            settings.ch2.enabled = channels == 2
            assert plan(settings, DEFAULT_CAPABILITIES).sample_rate == parse_si(rate, "S/s"), scale


def test_numbers_in_the_readme():
    from scopestudio.decoders import decoder_list
    from scopestudio.device.demo import SCENARIOS
    from scopestudio.dsp.math_channels import FUNCTIONS
    from scopestudio.dsp.measurements import REGISTRY
    from scopestudio.dsp.spectrum import WINDOWS

    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    for wording, number in (
        ("{} trigger types", len(TriggerType)),
        ("{} protocol decoders", len(decoder_list())),
        ("{} example signals", len(SCENARIOS)),
        ("{} examples", len(SCENARIOS)),
        ("{} automatic measurements", len(REGISTRY)),
        ("{} functions", len(FUNCTIONS)),
        ("{} windows", len(WINDOWS)),
    ):
        assert wording.format(number) in text


def test_modules_in_the_architecture_are_those_of_the_program():
    """Decoders, panels and dialogs are described as a group, everything else by its name."""
    source = ROOT / "src" / "scopestudio"
    text = (DOCS / "ARCHITECTURE.md").read_text(encoding="utf-8")
    named = set(re.findall(r"`(?:[\w./]+/)?(\w+\.py)`", text))
    groups = {source / "decoders", source / "ui" / "docks", source / "ui" / "dialogs"}
    single = {f.name for f in source.rglob("*.py") if f.parent not in groups and not f.name.startswith("__")}
    assert not single - named, "missing in docs/ARCHITECTURE.md"
    present = {f.name for top in ("src", "packaging", "docs", "tests") for f in (ROOT / top).rglob("*.py")}
    assert not named - present, "does not exist any more"


def test_settings_file_in_the_manual_is_accepted():
    from scopestudio.core.types import from_dict, to_dict

    example = json.loads(re.search(r"for example `(\{.*?\})`; the others", MANUAL.read_text("utf-8"))[1])
    usual, changed = to_dict(ScopeSettings()), to_dict(from_dict(ScopeSettings, example))
    assert {key for key in usual if usual[key] != changed[key]} == example.keys()


def test_every_trigger_type_and_mode_is_explained():
    from scopestudio.ui.control_panel import _TRIGGER_TYPES
    from scopestudio.ui.info_strip import MODE_NAMES

    text = MANUAL.read_text(encoding="utf-8")
    for name in [*(name for _, name in _TRIGGER_TYPES), *MODE_NAMES.values()]:
        assert re.search(rf"^\| {re.escape(name)} \|", text, re.M), name


def test_shortcuts_in_the_manual():
    from scopestudio.ui.actions import ACTIONS
    from scopestudio.ui.docks.registry import SPECS

    text = MANUAL.read_text(encoding="utf-8")
    table = text.split("### Keyboard shortcuts")[1].split("###")[0]
    listed = {key.strip() for row in re.findall(r"^\| ([^|]+) \|", table, re.M) for key in row.split(", ")}
    listed = {"," if key == "" else key for key in listed} | ({"Ctrl+,"} if "| Ctrl+, |" in table else set())
    keys = {key for spec in ACTIONS for key in spec.shortcuts} | {s.shortcut for s in SPECS if s.shortcut}
    unlisted = {"Return", "Ctrl+Shift+Z"} | {f"Shift+{arrow}" for arrow in ("Left", "Right", "Up", "Down")}
    assert keys - unlisted <= listed
    assert listed - keys <= {"Key", "---", "Shift+arrow keys", ",", "Ctrl+"}


# --------------------------------------------------------------------------------------
# Menus and commands
# --------------------------------------------------------------------------------------


def _titles(menu):
    """Tree of the texts of a menu without marks, as {text: tree}."""
    entries = {}
    for action in menu.actions():
        name = action.text().replace("&", "").rstrip("…").split("\t")[0]
        if name:
            entries[name] = _titles(action.menu()) if action.menu() is not None else {}
    return entries


def test_menu_paths_exist(qapp, tmp_path):
    from PySide6.QtCore import QSettings

    from scopestudio.instrument import Instrument
    from scopestudio.ui.main_window import MainWindow
    from scopestudio.ui.state import AppState

    instrument = Instrument()
    state = AppState(instrument, QSettings(str(tmp_path / "p.ini"), QSettings.Format.IniFormat))
    window = MainWindow(state, safe_mode=True)
    try:
        menus = _titles(window.menuBar())
    finally:
        window.close()
        window.deleteLater()
        state.close()
        instrument.close()
    wrong = []
    for page in (MANUAL, ROOT / "README.md", DOCS / "TESTING.md", DOCS / "SCRIPTING.md"):
        text = " ".join(without_code(page.read_text(encoding="utf-8")).split())
        for path in re.findall(r"(?<!\*)\*([A-Z][^*]* > [^*]+)\*", text):
            parts = path.split(" > ")
            tree = menus.get(parts[0])
            if tree is None:
                continue  # a window or panel, not a menu
            for part in parts[1:]:
                if part not in tree:
                    wrong.append(path)
                    break
                tree = tree[part]
                if not tree:
                    break  # what follows is inside the window that opens
    assert not wrong


#: Texts of Windows, and names that the documents put together from parts.
_NOT_OURS = {"More info", "Run anyway", "Windows protected your PC", "Probe ×10", "CLIP + / -"}
_NOT_OURS |= {"Store … as reference", "peak-peak above 4 V"}


@pytest.mark.parametrize("page", [MANUAL, ROOT / "README.md", DOCS / "TESTING.md"], ids=lambda p: p.name)
def test_names_of_buttons_and_settings_exist(page):
    """Everything in italics is a text of the program."""
    texts = [(ROOT / "packaging" / "windows" / "installer.iss").read_text(encoding="utf-8")]
    for folder in ("ui", "device", "io"):
        for file in (ROOT / "src" / "scopestudio" / folder).rglob("*.py"):
            tree = ast.parse(file.read_text(encoding="utf-8"))
            texts += [
                n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            ]
    program = " ".join("\n".join(texts).replace("&", "").split()).lower()
    text = " ".join(without_code(page.read_text(encoding="utf-8")).split())
    names = {part for m in re.findall(r"(?<!\*)\*([^*\s][^*]*)\*(?!\*)", text) for part in m.split(" > ")}
    assert len(names) > 10
    assert not {name for name in names - _NOT_OURS if name.lower() not in program}


def _commands():
    """Every ``scopestudio-cli`` line in the examples."""
    found = {}
    for page in (ROOT / "README.md", MANUAL, DOCS / "TESTING.md", DOCS / "SCRIPTING.md"):
        for block in code_blocks(page):
            for line in block.splitlines():
                if line.startswith("scopestudio-cli "):
                    found[line] = shlex.split(line, comments=True)[1:]
    return found


@pytest.mark.parametrize("line", _commands())
def test_commands_and_options_exist(line, capsys):
    command, *arguments = _commands()[line]
    if command == "COMMAND":
        return
    with pytest.raises(SystemExit) as end:
        cli.main([command, "--help"])
    assert end.value.code == 0
    text = capsys.readouterr().out
    for option in (a for a in arguments if a.startswith("--")):
        assert option in text, line


def test_options_of_the_program(capsys):
    from scopestudio.__main__ import parse_arguments

    with pytest.raises(SystemExit):
        parse_arguments(["--help"])
    text = capsys.readouterr().out
    line = next(
        s for s in MANUAL.read_text("utf-8").splitlines() if s.startswith("The program itself also has")
    )
    options = re.findall(r"`(--[\w-]+)", line)
    assert len(options) == 5 and all(option in text for option in options)


def test_examples_of_the_readme_run(monkeypatch, tmp_path):
    from scopestudio.automation.scpi import ScpiServer
    from scopestudio.automation.script import ScriptRunner
    from scopestudio.device.demo import DemoDevice
    from scopestudio.instrument import Instrument

    script, remote = code_blocks(ROOT / "README.md", "python")
    instrument = Instrument()
    server = ScpiServer(instrument, port=0)
    try:
        device = DemoDevice()
        device.set_signal("CH1", "sine", frequency=1000.0, amplitude=4.0)
        instrument.connect(device)
        printed = []
        runner = ScriptRunner(instrument, printed.append, folder=tmp_path)
        outcome = runner.run(script, "README")
        assert outcome.status == "finished", outcome.message
        assert "Frequency: 1000" in "".join(printed) or "Frequency: 999" in "".join(printed)
        assert (tmp_path / "trace.csv").is_file()

        host, port = server.start()
        connect = socket.create_connection
        monkeypatch.setattr(socket, "create_connection", lambda _, timeout: connect((host, port), timeout))
        answers = []
        exec(remote, {"print": answers.append})
        assert "Scope Studio" in answers[0] and ";" in answers[0]
    finally:
        server.stop()
        instrument.close()


# --------------------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------------------


class _Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.open, self.ids, self.targets, self.words, self.items = [], [], [], [], 0
        self.feed(text)

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if "id" in attributes:
            self.ids.append(attributes["id"])
        if tag == "a":
            self.targets.append(attributes["href"])
        if tag == "img":
            assert attributes["src"].startswith("data:image/png;base64,")
        if tag == "li" and "nav" not in self.open:
            self.items += 1
        if tag not in ("img", "meta", "hr"):
            self.open.append(tag)

    def handle_endtag(self, tag):
        assert self.open.pop() == tag

    def handle_data(self, data):
        if not {"code", "style"} & set(self.open):
            self.words.append(data)


@pytest.mark.parametrize("name", make_html.PAGES)
def test_html_pages(name, tmp_path):
    source = DOCS / name
    target = make_html.convert(source, tmp_path / Path(name).with_suffix(".html"))
    page = _Page(target.read_text(encoding="utf-8"))
    assert not page.open
    assert len(page.ids) == len(set(page.ids)) and set(page.ids) == anchors(source)
    for link in page.targets:
        if link.startswith("#"):
            assert link[1:] in page.ids
        else:
            assert (
                link.startswith("https://") or link.split("#")[0].replace(".html", ".md") in make_html.PAGES
            )
    words = "\x00".join(page.words)
    assert not re.search(r"\*\*|`|\]\(|<!--|^\s*\|", words)
    lines = re.sub(r"```.*?```", "", source.read_text(encoding="utf-8"), flags=re.DOTALL).splitlines()
    assert page.items == sum(bool(re.match(r"\s*([*-]|\d+\.) ", line)) for line in lines)


@pytest.mark.parametrize(
    ("markdown", "html"),
    [
        ("a *b* **c** `d*e*`", "<p>a <em>b</em> <strong>c</strong> <code>d*e*</code></p>"),
        ("2 * 3 * 4 < 5 & 6", "<p>2 * 3 * 4 &lt; 5 &amp; 6</p>"),
        ("1. one\n2. two\n   more", "<ol><li>one</li>\n<li>two more</li></ol>"),
        ("- a\n  - b\n- c", "<ul><li>a\n<ul><li>b</li></ul></li>\n<li>c</li></ul>"),
        ("> **a**\n> b", "<blockquote><p><strong>a</strong> b</p></blockquote>"),
        ("```\na < b\n\n# c\n```", "<pre><code>a &lt; b\n\n# c</code></pre>"),
        ("[x](SCPI.md#rules) [y](../LICENSE)", '<p><a href="SCPI.html#rules">x</a> <a href="'
         'https://github.com/1rdscorp/oscilloscope/blob/HEAD/LICENSE">y</a></p>'),
    ],
)  # fmt: skip
def test_markdown_converter(markdown, html):
    assert make_html.Converter(DOCS).body(markdown) == html


def test_missing_picture_is_an_error():
    with pytest.raises(OSError, match="nothing"):
        make_html.Converter(DOCS).body("![x](images/nothing.png)")
